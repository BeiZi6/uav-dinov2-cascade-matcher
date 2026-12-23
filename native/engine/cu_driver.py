"""CUDA primary context, streams and stream-ordered device memory. All sizes are bytes
unless a shape and dtype are supplied. Keep the context open while using its buffers.
"""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import math
import operator
import os
from pathlib import Path
import weakref

import numpy as np

PTX_FILES = {"vision": "aero_img.cubin", "nn": "aero_nn.cubin"}
PTX_DIR = Path(os.environ.get("AERO_BIN", "/opt/aeroloc/bin"))

P, U, S = C.c_void_p, C.c_uint, C.c_size_t
_driver = None


def prefer_local_cpus():
    if not hasattr(os,"sched_setaffinity"):
        return
    try:
        _cu("cuInit", U(0))
        bus = C.create_string_buffer(32)
        _cu("cuDeviceGetPCIBusId",bus,len(bus),0)
        mask = Path("/sys/bus/pci/devices",bus.value.decode().lower(),"local_cpulist").read_text()
        local = set()
        for item in mask.strip().split(","):
            lo,_,hi = item.partition("-")
            local.update(range(int(lo),int(hi or lo)+1))
        allowed = os.sched_getaffinity(0)
        if local & allowed and local & allowed != allowed:
            os.sched_setaffinity(0,local & allowed)
    except (OSError,RuntimeError,ValueError,AttributeError):
        pass


def _cu(name, *args):
    global _driver
    if _driver is None:
        _driver = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
    status = getattr(_driver, name)(*args)
    if status:
        msg = C.c_char_p()
        _driver.cuGetErrorString(status, C.byref(msg))
        if status == 2 and name == "cuMemAlloc_v2":
            raise MemoryError(msg.value)
        raise RuntimeError(f"{name} failed ({status}): {msg.value!r}")


def _handle(name, *args):
    p = P()
    _cu(name, C.byref(p), *args)
    return p


class CudaContext:
    """Use the primary context for interoperability. Bind on each new calling thread."""

    def __init__(self, device=0):
        _cu("cuInit", U(0))
        self.device = device
        self.handle = _handle("cuDevicePrimaryCtxRetain", device)
        self.previous = _handle("cuCtxGetCurrent")
        self.bind()
        self.modules = {}
        self.lib = C.CDLL(str(PTX_DIR / "libaero_rt.so"))
        self.lib.loc_error.restype = C.c_char_p
        self.call("init")
        free, total = S(), S()
        _cu("cuMemGetInfo_v2", C.byref(free), C.byref(total))
        self.free_bytes = free.value
        self.large = free.value >= 16 << 30
        self.cache_bytes = min((7500 if self.large else 1900) << 20, free.value * 2 // 5)
        self.stream = CudaStream(self)
        self.arena = GpuArena(self.stream)

    def call(self, name, *args):
        values = [P(x.ptr) if isinstance(x, DeviceBuf) else x for x in args]
        if getattr(self.lib, "loc_" + name)(*values):
            raise RuntimeError(name, self.lib.loc_error())

    def bind(self):
        if not self.handle:
            raise RuntimeError("closed context")
        _cu("cuCtxSetCurrent", self.handle)

    def load_modules(self, directory=PTX_DIR):
        if all(key in self.modules for key in PTX_FILES):
            return self.modules

        def load(item):
            self.bind()
            key, filename = item
            return key, PtxModule((Path(directory) / filename).read_bytes())

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.modules.update(pool.map(load, PTX_FILES.items()))
        return self.modules

    def close(self):
        if self.handle:
            self.bind()
            self.stream.close()
            self.arena.close()
            for mod in self.modules.values():
                mod.close()
            self.modules.clear()
            self.call("destroy")
            _cu("cuCtxSetCurrent", self.previous)
            _cu("cuDevicePrimaryCtxRelease_v2", self.device)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class CudaStream:
    """Pinned uploads may be reused only after the stream reaches a sync point."""

    def __init__(self, context):
        self.context = context
        self.handle = _handle("cuStreamCreate", U(1))
        self._pinned = []
        self._owned = set()

    def stage(self, n):
        if not self.handle or n <= 0:
            raise ValueError("invalid staging request")
        # Pack small metadata transfers together.
        for i, (p, size, offset) in enumerate(self._pinned):
            if offset + n <= size:
                break
        else:
            size, offset = max(65536, n), 0
            if size>16<<20:
                size = (size+(16<<20)-1) & -(16<<20)
            p = _handle("cuMemHostAlloc", S(size), U(0))
            i = len(self._pinned)
            self._pinned.append((p, size, offset))
        self._pinned[i] = p, size, (offset + n + 63) & ~63
        return p.value + offset

    def synchronize(self):
        _cu("cuStreamSynchronize", self.handle)
        self._pinned = [(p, size, 0) for p, size, _ in self._pinned]

    def trim_staging(self):
        # Consecutive JPEG chunks can grow by a few KiB per image.
        for p, size, _ in self._pinned:
            if size > 64 << 20:
                _cu("cuMemFreeHost", p)
        self._pinned = [block for block in self._pinned if block[1] <= 64 << 20]

    def close(self):
        if self.handle:
            self.synchronize()
            for ptr in self._owned:
                _cu("cuMemFree_v2", P(ptr))
            self._owned.clear()
            for p, _, _ in self._pinned:
                _cu("cuMemFreeHost", p)
            self._pinned.clear()
            _cu("cuStreamDestroy_v2", self.handle)
            self.handle = None


def _layout(shape, dtype):
    shape = (shape,) if np.isscalar(shape) else shape
    shape = tuple(map(operator.index, shape))
    dtype = np.dtype(dtype)
    n = math.prod(shape) * dtype.itemsize
    if dtype.hasobject or any(d <= 0 for d in shape) or not 0 < n < 2**63:
        raise ValueError("invalid device layout")
    return shape, dtype, n


class DeviceBuf:
    """Contiguous device array. Views keep their backing allocation alive."""

    def __init__(self, stream, shape, dtype=np.uint8, *, arena=None, parent=None, offset=0):
        if not stream.handle:
            raise RuntimeError("closed stream")
        self.stream = stream
        self.shape, self.dtype, self.nbytes = _layout(shape, dtype)
        self.parent = parent
        self.arena = arena
        if parent is not None:
            self._ptr = parent.slice_ptr(offset, self.nbytes)
        elif arena is None:
            p = _handle("cuMemAlloc_v2", S(self.nbytes))
            self._ptr = p.value
            stream._owned.add(p.value)
            weakref.finalize(self, self._release_owned, stream, p)
        else:
            self._ptr = arena._take(self)

    @staticmethod
    def _release_owned(stream, p):
        if stream.handle:
            _cu("cuMemFree_v2", p)
            stream._owned.remove(p.value)

    @property
    def ptr(self):
        if not self.stream.handle or (self.arena and self.arena.closed):
            raise RuntimeError("expired device buffer")
        return self._ptr

    def slice_ptr(self, offset=0, size=1):
        offset, size = operator.index(offset), operator.index(size)
        if offset < 0 or size <= 0 or offset + size > self.nbytes:
            raise ValueError("device slice outside buffer")
        return self.ptr + offset

    def view(self, offset, shape, dtype=None):
        return DeviceBuf(self.stream, shape, self.dtype if dtype is None else dtype,
                         parent=self, offset=offset, arena=self.arena)

    @classmethod
    def from_numpy(cls, array, stream, arena=None):
        a = np.ascontiguousarray(array)
        buf = cls(stream, a.shape, a.dtype, arena=arena)
        host = stream.stage(a.nbytes)
        C.memmove(host, a.ctypes.data, a.nbytes)
        return buf.upload_staged(host)

    def upload_staged(self, host):
        _cu("cuMemcpyHtoDAsync_v2", P(self.ptr), P(host), S(self.nbytes), self.stream.handle)
        return self

    def to_numpy(self):
        host = self.stream.stage(self.nbytes)
        _cu("cuMemcpyDtoHAsync_v2", P(host), P(self.ptr), S(self.nbytes), self.stream.handle)
        self.stream.synchronize()
        out = np.empty(self.shape, self.dtype)
        C.memmove(out.ctypes.data, host, self.nbytes)
        return out

    def memset_zero(self):
        _cu("cuMemsetD8Async", P(self.ptr), C.c_ubyte(0), S(self.nbytes), self.stream.handle)
        return self

    def copy_d2d(self, src):
        if src.stream is not self.stream or src.nbytes != self.nbytes:
            raise ValueError("D2D requires equal sizes and a shared stream")
        _cu("cuMemcpyDtoDAsync_v2", P(self.ptr), P(src.ptr), S(self.nbytes), self.stream.handle)
        return self


class GpuArena:
    """Single-stream slab allocator. Reclaim and coalesce ranges on last reference."""

    def __init__(self, stream, slab_bytes=32 << 20):
        self.stream = stream
        self.slab_bytes = slab_bytes
        ctx = stream.context
        self.trim_limit = ctx.free_bytes - (2 << 30) if ctx.large else 4096 << 20
        self.slabs = []
        self.reserved_bytes = 0
        self.closed = False

    def _take(self, buf):
        if self.closed or buf.stream is not self.stream or not self.stream.handle:
            raise ValueError("invalid arena or stream")
        n = (buf.nbytes + 255) & ~255
        for base, ranges, capacity in self.slabs:
            for i, (lo, hi) in enumerate(ranges):
                if hi - lo >= n:
                    ranges[i:i+1] = [(lo + n, hi)] if hi - lo > n else []
                    weakref.finalize(buf, self._release, ranges, lo, lo + n)
                    return base.value + lo
        size = max(self.slab_bytes, n)
        if size>32<<20:
            size = (size+(32<<20)-1) & -(32<<20)
        if self.reserved_bytes + size > self.trim_limit:
            self.trim()
        try:
            base = _handle("cuMemAlloc_v2", S(size))
        except MemoryError:
            self.trim()
            base = _handle("cuMemAlloc_v2", S(size))
        self.slabs.append((base, [(0, size)], size))
        self.reserved_bytes += size
        return self._take(buf)

    @staticmethod
    def _release(ranges, lo, hi):
        i = 0
        while i < len(ranges) and ranges[i][1] < lo:
            i += 1
        if i < len(ranges) and ranges[i][1] == lo:
            lo = ranges.pop(i)[0]
        if i < len(ranges) and ranges[i][0] == hi:
            hi = ranges.pop(i)[1]
        ranges.insert(i, (lo, hi))

    def alloc(self, shape, dtype=np.uint8):
        return DeviceBuf(self.stream, shape, dtype, arena=self)

    def upload(self, array):
        return DeviceBuf.from_numpy(array, self.stream, self)

    def trim(self):
        self.stream.synchronize()
        for base,ranges,size in self.slabs.copy():
            if ranges == [(0,size)]:
                _cu("cuMemFree_v2",base)
                self.slabs.remove((base,ranges,size))
                self.reserved_bytes -= size

    def close(self):
        if not self.closed:
            if self.stream.handle:
                self.stream.synchronize()
            for p, _, _ in self.slabs:
                _cu("cuMemFree_v2", p)
            self.slabs.clear()
            self.reserved_bytes = 0
            self.closed = True


def _dims(dims):
    dims = (dims,) if np.isscalar(dims) else dims
    if not 1 <= len(dims) <= 3 or any(not 0 < d < 2**32 for d in dims):
        raise ValueError("invalid CUDA launch dimensions")
    return (*map(U, dims), *(U(1) for _ in range(3 - len(dims))))


class PtxModule:
    def __init__(self, ptx: bytes):
        self.handle = _handle("cuModuleLoadData", C.c_char_p(ptx))
        self.functions = {}

    def launch(self, name, grid, block, args, shared_mem=0, *, stream):
        """DeviceBuf or None for pointers, Python int/float for i32/f32, ctypes otherwise."""
        if not self.handle or not stream.handle:
            raise RuntimeError("closed module or stream")
        if name not in self.functions:
            self.functions[name] = _handle("cuModuleGetFunction", self.handle, name.encode())
        values = []
        for arg in args:
            if isinstance(arg, DeviceBuf):
                if arg.stream is not stream:
                    raise ValueError("cross-stream buffer")
                arg = P(arg.ptr)
            elif arg is None:
                arg = P()
            elif isinstance(arg, (int, np.integer)):
                arg = C.c_int(arg)
            elif isinstance(arg, (float, np.floating)):
                arg = C.c_float(arg)
            values.append(arg)
        params = (P * len(values))(*map(C.addressof, values))
        _cu("cuLaunchKernel", self.functions[name], *_dims(grid), *_dims(block),
            U(shared_mem), stream.handle, params, None)

    def close(self):
        if self.handle:
            _cu("cuModuleUnload", self.handle)
            self.handle = None
            self.functions.clear()
