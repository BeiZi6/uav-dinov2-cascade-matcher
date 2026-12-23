"""Zero-dependency in-memory NVRTC + CUDA Driver API loader via ctypes.

Works on Linux (Colab Torch 2.14+cu130 & container Torch 2.6.0+cu124) and Windows
using either pre-baked cubins/PTX (libcuda.so.1 only) or
libnvrtc shipped with PyTorch/nvidia wheels + system libcuda.
No nvcc, no g++ required.
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import tempfile
import threading
from typing import Any

import torch

_LOCK = threading.RLock()
_KEY_LOCKS: dict[tuple[int, str], threading.Lock] = {}
_CUDA_DRIVER: ctypes.CDLL | None = None
_CUDA_FAILED = False
_NVRTC_LIB: ctypes.CDLL | None = None
_NVRTC_FAILED = False
_MODULE_CACHE: dict[tuple[int, str], tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]] = {}


def _find_nvrtc() -> ctypes.CDLL:
    tdir = os.path.dirname(torch.__file__)
    site = os.path.dirname(tdir)
    if os.name == "nt":
        candidates = (
            glob.glob(os.path.join(tdir, "lib", "nvrtc64_*.dll"))
            + glob.glob(os.path.join(site, "nvidia", "cuda_nvrtc", "bin", "nvrtc64_*.dll"))
        )
        candidates = [p for p in candidates if ".alt." not in os.path.basename(p).lower()]
        for p in sorted(candidates, reverse=True):
            try:
                return ctypes.CDLL(p)
            except OSError:
                continue
        for name in ("nvrtc64_120_0.dll", "nvrtc64_130_0.dll"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
    else:
        candidates = (
            glob.glob(os.path.join(site, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so.*"))
            + glob.glob(os.path.join(tdir, "lib", "libnvrtc.so.*"))
            + ["/usr/local/cuda/lib64/libnvrtc.so"]
        )
        for p in sorted(candidates, reverse=True):
            if "builtins" in os.path.basename(p):
                continue
            try:
                return ctypes.CDLL(p)
            except OSError:
                continue
        for name in ("libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
    raise OSError("libnvrtc not found")


def _find_cuda_driver() -> ctypes.CDLL:
    if os.name == "nt":
        return ctypes.CDLL("nvcuda.dll")
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("libcuda not found")


def _get_cuda_driver() -> ctypes.CDLL | None:
    global _CUDA_DRIVER, _CUDA_FAILED
    if _CUDA_DRIVER is not None:
        return _CUDA_DRIVER
    if _CUDA_FAILED:
        return None
    with _LOCK:
        if _CUDA_DRIVER is not None:
            return _CUDA_DRIVER
        if _CUDA_FAILED:
            return None
        try:
            cuda = _find_cuda_driver()
            cuda.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
            cuda.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
            cuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
            cuda.cuCtxSetCurrent.restype = ctypes.c_int
            cuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            cuda.cuCtxGetCurrent.restype = ctypes.c_int
            cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            cuda.cuModuleLoadData.restype = ctypes.c_int
            cuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
            cuda.cuModuleGetFunction.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_char_p,
            ]
            cuda.cuModuleGetFunction.restype = ctypes.c_int
            cuda.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ]
            cuda.cuLaunchKernel.restype = ctypes.c_int
            _CUDA_DRIVER = cuda
            return _CUDA_DRIVER
        except Exception:
            _CUDA_FAILED = True
            return None


def _get_nvrtc() -> ctypes.CDLL | None:
    global _NVRTC_LIB, _NVRTC_FAILED
    if _NVRTC_LIB is not None:
        return _NVRTC_LIB
    if _NVRTC_FAILED:
        return None
    with _LOCK:
        if _NVRTC_LIB is not None:
            return _NVRTC_LIB
        if _NVRTC_FAILED:
            return None
        try:
            nvrtc = _find_nvrtc()
            nvrtc.nvrtcCreateProgram.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
            nvrtc.nvrtcCompileProgram.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_char_p),
            ]
            nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
            nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
            nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
            nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
            nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            nvrtc.nvrtcGetPTX.restype = ctypes.c_int
            nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int
            _NVRTC_LIB = nvrtc
            return _NVRTC_LIB
        except Exception:
            _NVRTC_FAILED = True
            return None


def ptx_filename(cache_key: str, major: int, minor: int, source: str) -> str:
    h = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    return f"{cache_key}_sm{major}{minor}_{h}.ptx"


def _ptx_read_dirs() -> list[str]:
    dirs: list[str] = []
    env_dir = os.environ.get("ZM_NVRTC_CACHE_DIR")
    if env_dir:
        dirs.append(env_dir)
    if os.name != "nt":
        dirs.append("/workspace/ptx_cache")
    pkg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ptx_cache")
    dirs.append(pkg_dir)
    dirs.append(os.path.join(tempfile.gettempdir(), "zm_nvrtc_ptx_v1"))
    out: list[str] = []
    for d in dirs:
        if d and d not in out:
            out.append(d)
    return out


def _ptx_write_path(fname: str) -> str | None:
    if os.environ.get("ZM_NVRTC_CACHE", "1") == "0":
        return None
    env_dir = os.environ.get("ZM_NVRTC_CACHE_DIR")
    cdir = env_dir if env_dir else os.path.join(tempfile.gettempdir(), "zm_nvrtc_ptx_v1")
    return os.path.join(cdir, fname)


def compile_ptx_for_arch(
    cache_key: str,
    source: str,
    major: int,
    minor: int,
) -> bytes:
    """Compile CUDA C++ source to PTX bytes for compute_{major}{minor} (used at runtime and build-time pre-bake)."""
    nvrtc = _get_nvrtc()
    if nvrtc is None:
        raise RuntimeError("libnvrtc not available")
    return _compile_ptx(nvrtc, cache_key, source, major, minor)


def _compile_ptx(
    nvrtc: ctypes.CDLL,
    cache_key: str,
    source: str,
    major: int,
    minor: int,
) -> bytes:
    arch_opt = f"--gpu-architecture=compute_{major}{minor}".encode("ascii")
    opts = (ctypes.c_char_p * 1)(arch_opt)
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog),
        source.encode("utf-8"),
        f"{cache_key}.cu".encode("ascii"),
        0,
        None,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
    try:
        rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if rc != 0:
            log_sz = ctypes.c_size_t(0)
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(max(1, log_sz.value))
            nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(f"nvrtcCompileProgram failed ({rc}):\n{buf.value.decode('utf-8', 'replace')}")
        ptx_sz = ctypes.c_size_t(0)
        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx)
        return ptx.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))


_PRIMARY_CTXS: dict[int, ctypes.c_void_p] = {}
_THREAD_CTX_BOUND: set[tuple[int, int]] = set()


def _ensure_thread_cuda_ctx(cuda: ctypes.CDLL, dev_idx: int, device: torch.device) -> None:
    """Guarantee the calling thread has the device primary CUcontext bound (safe for background warmup threads)."""
    tkey = (threading.get_ident(), dev_idx)
    if tkey in _THREAD_CTX_BOUND:
        return
    cur = ctypes.c_void_p()
    if cuda.cuCtxGetCurrent(ctypes.byref(cur)) == 0 and cur.value:
        _THREAD_CTX_BOUND.add(tkey)
        return
    ctx = _PRIMARY_CTXS.get(dev_idx)
    if ctx is None:
        torch.cuda.set_device(dev_idx)
        _ = torch.empty(1, device=device)
        c_new = ctypes.c_void_p()
        if cuda.cuDevicePrimaryCtxRetain(ctypes.byref(c_new), int(dev_idx)) == 0 and c_new.value:
            _PRIMARY_CTXS[dev_idx] = c_new
            ctx = c_new
    if ctx is not None:
        cuda.cuCtxSetCurrent(ctx)
        _THREAD_CTX_BOUND.add(tkey)


def _load_cuda_module(
    cuda: ctypes.CDLL,
    image: bytes,
    kernel_names: tuple[str, ...],
) -> tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]:
    mod = ctypes.c_void_p()
    rc = cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(image))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData failed: {rc}")
    funcs: dict[str, ctypes.c_void_p] = {}
    for name in kernel_names:
        fn = ctypes.c_void_p()
        rc = cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("ascii"))
        if rc != 0:
            cuda.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction({name}) failed: {rc}")
        funcs[name] = fn
    return mod, funcs


def compile_kernels(
    cache_key: str,
    source: str,
    kernel_names: tuple[str, ...],
    device: torch.device,
) -> dict[str, ctypes.c_void_p] | None:
    if device.type != "cuda":
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, cache_key)
    cached = _MODULE_CACHE.get(key)
    if cached is not None:
        return cached[1]
    cuda = _get_cuda_driver()
    if cuda is None:
        return None

    with _LOCK:
        cached = _MODULE_CACHE.get(key)
        if cached is not None:
            return cached[1]
        klock = _KEY_LOCKS.get(key)
        if klock is None:
            klock = threading.Lock()
            _KEY_LOCKS[key] = klock
        major, minor = torch.cuda.get_device_capability(dev_idx)

    with klock:
        cached = _MODULE_CACHE.get(key)
        if cached is not None:
            return cached[1]

        fname = ptx_filename(cache_key, major, minor, source)
        torch.cuda.set_device(dev_idx)
        _ensure_thread_cuda_ctx(cuda, dev_idx, device)
        if os.environ.get("ZM_NVRTC_CACHE", "1") != "0":
            dirs = _ptx_read_dirs()
            packaged = os.path.isdir("/workspace/ptx_cache")
            no_jit = os.getenv("CUDA_DISABLE_PTX_JIT") == "1"
            # Try native sm_89 cubin first (zero JIT); fall back to prebaked PTX if cubin load fails
            # unless CUDA_DISABLE_PTX_JIT=1 explicitly forbids JIT fallback.
            candidates = [fname[:-4] + ".cubin"]
            if (major, minor) > (8, 9):
                bundled = ptx_filename(cache_key, 8, 9, source)
                candidates.append(bundled[:-4] + ".cubin")
            if not no_jit:
                candidates.append(fname)
                if (major, minor) > (8, 9):
                    candidates.append(bundled)
            for name in candidates:
                for cdir in dirs:
                    try:
                        with open(os.path.join(cdir, name), "rb") as fh:
                            image = fh.read()
                    except FileNotFoundError:
                        continue
                    try:
                        module = _load_cuda_module(cuda, image, kernel_names)
                    except RuntimeError:
                        if no_jit and (major, minor) == (8, 9) and name.endswith(".cubin"):
                            raise
                        continue
                    _MODULE_CACHE[key] = module
                    return module[1]
            if packaged or no_jit:
                raise RuntimeError(f"No compatible native image for {fname}")

        # Development checkouts with no pre-baked modules still support NVRTC.
        nvrtc = _get_nvrtc()
        if nvrtc is None:
            return None
        ptx_bytes = _compile_ptx(nvrtc, cache_key, source, major, minor)
        mod, funcs = _load_cuda_module(cuda, ptx_bytes, kernel_names)
        _MODULE_CACHE[key] = (mod, funcs)
        wpath = _ptx_write_path(fname)
        if wpath is not None:
            try:
                os.makedirs(os.path.dirname(wpath), exist_ok=True)
                tmp_path = f"{wpath}.{os.getpid()}.{threading.get_ident()}.tmp"
                with open(tmp_path, "wb") as fh:
                    fh.write(ptx_bytes)
                os.replace(tmp_path, wpath)
            except OSError:
                pass
        return funcs


def launch_kernel(
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: tuple[Any, ...],
    device: torch.device,
    shared_mem: int = 0,
) -> None:
    cuda = _get_cuda_driver()
    assert cuda is not None
    dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    _ensure_thread_cuda_ctx(cuda, dev_idx, device)
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))
    c_ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
    rc = cuda.cuLaunchKernel(
        fn,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        int(shared_mem),
        stream_ptr,
        c_ptrs,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed: {rc}")
