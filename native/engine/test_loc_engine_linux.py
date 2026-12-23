"""Run in an isolated Linux container with /libloc, /weights and /cases mounted."""
import ctypes as c
from importlib.util import find_spec
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np


def check(code):
    if code:
        raise RuntimeError(code, engine.loc_error())


def allocate(size):
    ptr = c.c_uint64()
    check(driver.cuMemAlloc_v2(c.byref(ptr), c.c_size_t(size)))
    return ptr


def compare(ref, actual, valid=None):
    if valid is not None:
        assert np.all(actual[~valid] == -10000)
        ref, actual = ref[valid], actual[valid]
    x, y = ref.astype(np.float64).ravel(), actual.astype(np.float64).ravel()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))), float(np.max(np.abs(x-y)))


def check_gemm():
    x = np.arange(24, dtype=np.float16).reshape(3, 8)
    w = np.arange(16, dtype=np.float16).reshape(2, 8)
    expected = x @ w.T
    out = np.empty_like(expected)
    ptrs = []
    try:
        for data in (x, w, out):
            ptrs.append(allocate(data.nbytes))
            check(driver.cuMemcpyHtoD_v2(ptrs[-1], c.c_void_p(data.ctypes.data), c.c_size_t(data.nbytes)))
        check(engine.loc_gemm_f16(ptrs[0], ptrs[1], 3, 2, 8, ptrs[2], None, 1))
        check(driver.cuMemcpyDtoH_v2(c.c_void_p(out.ctypes.data), ptrs[2], c.c_size_t(out.nbytes)))
        np.testing.assert_array_equal(out, expected)
        wt = w.T.copy()
        check(driver.cuMemcpyHtoD_v2(ptrs[1], c.c_void_p(wt.ctypes.data), c.c_size_t(wt.nbytes)))
        check(engine.loc_gemm_f16(ptrs[0], ptrs[1], 3, 2, 8, ptrs[2], None, 0))
        check(driver.cuMemcpyDtoH_v2(c.c_void_p(out.ctypes.data), ptrs[2], c.c_size_t(out.nbytes)))
        np.testing.assert_array_equal(out, expected)
    finally:
        for p in ptrs:
            check(driver.cuMemFree_v2(p))


def check_fine():
    os.environ['AERO_BIN'] = '/libloc'
    from cu_driver import CudaContext
    with CudaContext() as ctx:
        from refine import template_peaks, texture_peaks
        rng = np.random.default_rng(17)
        images = [rng.normal(size=(77,83)).astype(np.float32),np.zeros((62,65),np.float32)]
        bank = [(images[0][:41,:41].copy(),-7),(images[0][-44:,-44:].copy(),7),
                (np.ones((96,96),np.float32),0)]
        for im,rows in zip(images,texture_peaks(ctx,images,bank,3)):
            expected = sorted(((s*w,x,y,w,a) for t,a in bank
                               for s,x,y,w,_ in template_peaks(im,t,8,3)),reverse=True)
            np.testing.assert_array_equal(rows[:len(expected)],expected)
            assert np.isneginf(rows[len(expected):]).all()
        print("native template peaks identical",flush=True)
        from cu_driver import PtxModule
        mod = PtxModule(Path("/libloc/aero_nn.cubin").read_bytes())
        try:
            src = ctx.arena.upload(np.random.default_rng(42).normal(size=(2,96,96,64)).astype(np.float16))
            pairs = ctx.arena.upload(np.array([[1,525,525,0],[0,50,50,0],[2,50,50,0],
                                               [1,-1,50,0],[0,50,576,0]],np.int32))
            out = ctx.arena.alloc((5,4),np.float32)
            for attempt in range(16):
                mod.launch("al_nn_fine",5,256,(src,src,pairs,out,192,2),stream=ctx.stream)
                rows = out.to_numpy()
                assert np.isnan(rows[2:]).all()
                if attempt:
                    np.testing.assert_array_equal(p, rows[:2])
                p = rows[:2]
            assert np.isfinite(p).all() and np.all(abs(p[:,:2]-p[:,2:])<1.01), p
            assert np.all(abs(p[:,:2]-np.array([[168,168],[16,16]]))<4), p
            print("fine windows",p,flush=True)
        finally:
            mod.close()


def run_case(path, stage):
    batch, baseline = (path / (stage + ".txt")).read_text().split()
    b = int(batch)
    inputs, outputs = [[np.load(p) for p in sorted(path.glob(stage + "_" + kind + "*.npy"))]
                       for kind in ("in", "out")]
    ptrs = []
    try:
        for x in inputs + outputs:
            ptrs.append(allocate(x.nbytes * (max(b,64) if stage.startswith("dense_") else b)))
        for x, p in zip(inputs, ptrs):
            data = np.repeat(x, b, axis=0)
            check(driver.cuMemcpyHtoD_v2(p, c.c_void_p(data.ctypes.data), c.c_size_t(data.nbytes)))
        dims = [b, *inputs[0].shape[1:3]]
        if stage == "lg":
            dims = [b, inputs[0].shape[1], inputs[3].shape[1]]
        elif stage == "dense_fpn":
            dims = [b, inputs[0].shape[1]*8, inputs[0].shape[2]*8]
        elif stage == "dense_coarse":
            dims.extend(inputs[1].shape[1:3])
        fn = getattr(engine, "loc_run_" + stage)
        args = ptrs[:len(inputs)] + dims + ptrs[len(inputs):] + [None]
        if path.name in ("enc_b-196","kp_net","match_sparse","match_dense"):
            stream = c.c_void_p()
            check(driver.cuStreamCreate(c.byref(stream), 1))
            try:
                counts = (8,8,64,64,3) if stage.startswith("dense_") else (16,16,3)
                for attempt,count in enumerate(counts):
                    for x, p in zip(inputs[1:],ptrs[1:]):
                        extra = np.repeat(x,count,axis=0)
                        check(driver.cuMemcpyHtoD_v2(p,c.c_void_p(extra.ctypes.data),c.c_size_t(extra.nbytes)))
                    data = np.repeat(inputs[0],count,axis=0)
                    if attempt%2:
                        data[0] = 0
                    check(driver.cuMemcpyHtoD_v2(ptrs[0],c.c_void_p(data.ctypes.data),c.c_size_t(data.nbytes)))
                    args[len(inputs)] = count
                    args[-1] = None
                    check(fn(*args))
                    check(driver.cuCtxSynchronize())
                    def snapshot():
                        result = []
                        for p, ref in zip(ptrs[len(inputs):], outputs):
                            a = np.empty(count * ref.nbytes, np.uint8)
                            check(driver.cuMemcpyDtoH_v2(c.c_void_p(a.ctypes.data), p, c.c_size_t(a.nbytes)))
                            result.append(a)
                            check(driver.cuMemsetD8_v2(p, 0, c.c_size_t(a.nbytes)))
                        return result
                    eager = snapshot()
                    if not attempt%2:
                        original = eager
                    else:
                        assert any(not np.array_equal(a,b) for a,b in zip(original,eager))
                    args[-1] = stream
                    check(fn(*args))
                    check(driver.cuStreamSynchronize(stream))
                    for x,y in zip(eager,snapshot()):
                        np.testing.assert_array_equal(x,y)
                    print(stage, count, "byte identical",flush=True)
                args[len(inputs)] = b
                args[-1] = stream
                for x,p in zip(inputs,ptrs):
                    data = np.repeat(x,b,axis=0)
                    check(driver.cuMemcpyHtoD_v2(p,c.c_void_p(data.ctypes.data),c.c_size_t(data.nbytes)))
            except Exception:
                check(driver.cuStreamDestroy_v2(stream))
                raise
        times = []
        for _ in range(4):
            start = perf_counter()
            check(fn(*args))
            check(driver.cuCtxSynchronize())
            times.append((perf_counter()-start)*1000)
        duration = median(times[1:])
        if args[-1]:
            check(driver.cuStreamDestroy_v2(args[-1]))
        metrics = []
        for ref, p in zip(outputs, ptrs[len(inputs):]):
            out = np.empty_like(ref)
            valid = inputs[2][:, :, None] & inputs[5][:, None, :] if stage == "lg" else None
            ends = []
            for index in sorted({0, b-1}):
                src = c.c_uint64(p.value + index * out.nbytes)
                check(driver.cuMemcpyDtoH_v2(c.c_void_p(out.ctypes.data), src, c.c_size_t(out.nbytes)))
                ends.append(compare(ref, out, valid))
            assert np.isfinite(ends).all()
            metrics.append((min(v[0] for v in ends), max(v[1] for v in ends)))
        print(path.name, stage, b, float(baseline), duration, float(baseline)/duration, metrics, flush=True)
        return bool(metrics) and all(cos > .9995 for cos, diff in metrics)
    finally:
        for p in ptrs:
            check(driver.cuMemFree_v2(p))


if __name__ == "__main__":
    assert all(os.environ[k] == "1" for k in ("CUDA_DISABLE_PTX_JIT", "CUDA_CACHE_DISABLE"))
    assert not any(find_spec(k) for k in ("torch", "tensorrt", "cupy"))
    header = Path("/libloc/aero_nn.ptx").read_bytes()[:512]
    assert b".version 8.4\n" in header and b".target sm_89\n" in header
    check_fine()
    driver = c.CDLL("libcuda.so.1")
    start = perf_counter()
    engine = c.CDLL("/libloc/libaero_rt.so")
    engine.loc_error.restype = c.c_char_p
    check(engine.loc_init())
    print("init ms", (perf_counter()-start)*1000, flush=True)
    success = True
    try:
        check_gemm()
        for case in sys.argv[1:] or ["enc_b-196", "enc_b-224", "enc_b-252", "enc_b-364",
                                     "kp_net", "match_sparse", "match_dense"]:
            name = case.split("-")[0]
            key = {"kp_net": "kp", "match_sparse": "lg", "match_dense": "dense"}.get(name, name)
            start = perf_counter()
            check(getattr(engine, "loc_load_" + key)(f"/weights/{name}.bin".encode()))
            print(name, "load ms", (perf_counter()-start)*1000, flush=True)
            stages = ("dense_bb", "dense_coarse", "dense_fpn") if key == "dense" else (key,)
            for stage in stages:
                success &= run_case(Path("/cases") / case, stage)
        maps = Path("/proc/self/maps").read_text()
        assert not any(name in maps for name in ("libtorch", "libcudnn", "libnvinfer", "libnvrtc", "libcudart"))
        assert success, "cosine threshold failed"
    finally:
        check(engine.loc_destroy())
