import ctypes, hashlib, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".audit" / "runtime" / "native"
NVRTC_BIN = ROOT / ".audit" / "v66" / "cuda_nvrtc-windows-x86_64-12.4.127-archive" / "bin"
PTXAS = ROOT / ".audit" / "v66" / "cuda_nvcc-windows-x86_64-12.4.99-archive" / "bin" / "ptxas.exe"

os.environ["PATH"] = str(NVRTC_BIN) + os.pathsep + os.environ.get("PATH", "")
os.add_dll_directory(str(NVRTC_BIN))
ctypes.CDLL(str(NVRTC_BIN / "nvrtc-builtins64_124.dll"))
nvrtc = ctypes.CDLL(str(NVRTC_BIN / "nvrtc64_120_0.dll"))

sys.path.insert(0, str(ROOT / "tools" / "v54_pack"))
from ptx_prebake import discover_kernel_sources, parse_ptx_header


def compile_124(name: str, src: str, arch: str = "sm_89") -> bytes:
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), f"{name}.cu".encode("utf-8"), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram rc={rc}")
    opts = [f"--gpu-architecture={arch}".encode("utf-8"), b"--use_fast_math"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
    if rc != 0:
        sz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"nvrtcCompileProgram {name} rc={rc}:\n{buf.value.decode('utf-8', 'replace')}")
    psz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
    pbuf = ctypes.create_string_buffer(psz.value)
    nvrtc.nvrtcGetPTX(prog, pbuf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return pbuf.raw.rstrip(b"\x00")


if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True, exist_ok=True)

kernels = discover_kernel_sources(str(ROOT / "v17"))
tot_cubin = 0
for mod, key, src in kernels:
    ptx = compile_124(key, src, "sm_89")
    ver, tgt = parse_ptx_header(ptx)
    h = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    stem = f"{key}_sm89_{h}"
    ptx_p = OUT / f"{stem}.ptx"
    cubin_p = OUT / f"{stem}.cubin"
    ptx_p.write_bytes(ptx)
    subprocess.run([str(PTXAS), "-arch=sm_89", "-O3", str(ptx_p), "-o", str(cubin_p)], check=True)
    tot_cubin += cubin_p.stat().st_size
    print(f"  {key:18s} PTX={ver} {tgt} {len(ptx):7d}B  CUBIN={cubin_p.stat().st_size:7d}B  {stem}")
print(f"TOTAL {len(kernels)} cubins = {tot_cubin:,d} B")
