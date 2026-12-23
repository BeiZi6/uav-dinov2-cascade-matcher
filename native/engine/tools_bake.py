"""Run in the Linux build container with the CUDA 12.4 compiler libraries mounted."""
import ctypes as c
from pathlib import Path
import re
import sys

out = Path(sys.argv[1])
kernels = Path(__file__).with_name("kernels")
c.CDLL("/nvrtc124/libnvrtc-builtins.so.12.4", mode=c.RTLD_GLOBAL)
lib = c.CDLL("/nvrtc124/libnvrtc.so.12")


def check(code):
    if code:
        raise RuntimeError(f"compiler status {code}")


major, minor = c.c_int(), c.c_int()
check(lib.nvrtcVersion(c.byref(major), c.byref(minor)))
if (major.value, minor.value) != (12, 4):
    raise RuntimeError("CUDA 12.4 required")


def read(kind):
    n = c.c_size_t()
    check(getattr(lib, "nvrtcGet" + kind + "Size")(prog, c.byref(n)))
    buf = c.create_string_buffer(n.value)
    check(getattr(lib, "nvrtcGet" + kind)(prog, buf))
    return buf.raw


options = (c.c_char_p * 2)(b"--gpu-architecture=sm_89", b"--std=c++17")
for name, files in (("aero_img", ("jpg", "align", "corr", "direct")), ("aero_nn", ("nn_ops",))):
    source = b"\n".join((kernels / (f + ".cu")).read_bytes() for f in files)
    prog = c.c_void_p()
    check(lib.nvrtcCreateProgram(c.byref(prog), source, (name + ".cu").encode(), 0, None, None))
    rc = lib.nvrtcCompileProgram(prog, len(options), options)
    print(read("ProgramLog").rstrip(b"\0").decode())
    check(rc)
    ptx = read("PTX").rstrip(b"\0")
    if not re.search(rb"(?m)^\.version 8\.4\s", ptx) or not re.search(rb"(?m)^\.target sm_89\s", ptx):
        raise RuntimeError(ptx[:512])
    print(ptx[:256].decode())
    (out / f"{name}.ptx").write_bytes(ptx)
    (out / f"{name}.cubin").write_bytes(read("CUBIN"))
    check(lib.nvrtcDestroyProgram(c.byref(prog)))
