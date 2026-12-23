"""Replay JPEG buffer lifetimes without allocating CUDA memory. Run as a standalone script."""
from itertools import count
from types import SimpleNamespace

import numpy as np

import cu_driver as cu
import jpeg


class Arena(cu.GpuArena):
    peak = growth_trims = 0

    def trim(self):
        self.growth_trims += 1
        super().trim()

    def _take(self, buf):
        ptr = super()._take(buf)
        self.peak = max(self.peak, self.reserved_bytes)
        return ptr


class Raw:
    def __init__(self, chunk):
        self.size = (12 << 20) + chunk * (64 << 10)

    def __len__(self):
        return self.size + 1


def launch(ctx, key, grid, *args, **kw):
    if key == "unstuff_prefix_imgs":
        args[-2].host = np.full(args[-2].shape, ctx.size, np.int32)
    elif key == "decode_batch_420":
        args[-1].host = np.ones(args[-1].shape, np.int32)


def replay(cap,chunk):
    ctx = SimpleNamespace(large=True, free_bytes=22 << 30)
    ctx.stream = cu.CudaStream(ctx)
    arena = ctx.arena = Arena(ctx.stream)
    cache = jpeg.GpuJpegPreSyncCache(cap << 20)
    thumbs = []
    slots = [jpeg.ThumbnailSlot(ctx.stream,chunk) for _ in range(2)]
    previous = None
    for i in range(0, 1048, chunk):
        keys = list(range(i, min(i + chunk, 1048)))
        raw = Raw(i // chunk)
        ctx.size = raw.size
        slot = slots[(i//chunk)%2]
        jpeg.decode_batch_420_gpu_rgb8([raw] * len(keys),ctx,cache_keys=keys,slot=slot)
        if previous:
            batch = previous.finish(cache)
            thumbs.extend(batch.get_gpu_hwc(j) for j in range(len(batch.widths)))
        previous = slot
    batch = previous.finish(cache)
    thumbs.extend(batch.get_gpu_hwc(j) for j in range(len(batch.widths)))
    for slot in slots:
        slot.close()
    assert len(thumbs)==1048 and all(thumbs)
    assert not arena.growth_trims and arena.peak <= ctx.free_bytes - (2 << 30)
    print("growth trims",arena.growth_trims,"arena headroom MiB",(ctx.free_bytes-arena.peak)//2**20)
    peak = round(arena.peak / 2**20)
    print(f"chunk={chunk} cache={cap} MiB cached={len(cache.key_map)} peak={peak} MiB")
    return peak


if __name__ == "__main__":
    seq = count(1)
    cu._handle = lambda *_: cu.P(next(seq) << 34)
    cu._cu = lambda *_: None
    cu.CudaStream.stage = lambda *_: 1
    cu.DeviceBuf.from_numpy = classmethod(lambda cls, a, stream, arena: arena.alloc(a.shape, a.dtype))
    cu.DeviceBuf.to_numpy = lambda b: getattr(b, "host", np.zeros(b.shape, b.dtype))
    pinned = []
    def handle(name,*args):
        if name=="cuMemHostAlloc":
            pinned.append(np.zeros(args[0].value//4,np.int32))
            return cu.P(pinned[-1].ctypes.data)
        return cu._handle(name,*args)
    def call(name,*args):
        if name=="cuMemcpyDtoHAsync_v2":
            n = args[2].value//4
            buf = next(p for p in pinned if p.ctypes.data<=args[0].value<p.ctypes.data+p.nbytes)
            buf[:n],buf[n:2*n] = 0,1
    jpeg._handle, jpeg._cu = handle,call
    jpeg.ctypes = SimpleNamespace(memmove=lambda *_: None, cast=lambda *_: cu.P(1), c_void_p=cu.P,
                                  c_int=cu.C.c_int, c_long=cu.C.c_long)
    header = jpeg.JpegHeader420(4032, 3024, 252, 189, 252*189*6, 1, bytes(6*1424), np.zeros((3,64), np.float32))
    jpeg.parse_jpeg_420 = lambda raw: header
    jpeg._launch = launch
    ctx = SimpleNamespace(large=True, free_bytes=22 << 30)
    arena = Arena(cu.CudaStream(ctx))
    original = cu._handle
    def fail_once(name, *args):
        assert name == "cuMemAlloc_v2"
        cu._handle = original
        raise MemoryError("simulated OOM")
    cu._handle = fail_once
    assert arena.alloc(1).ptr and arena.growth_trims == 1
    print("OOM trim and retry passed")
    for cap in (8500,7500):
        replay(cap,24)
        replay(cap,48)
