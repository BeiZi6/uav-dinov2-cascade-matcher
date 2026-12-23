"""Discover and pre-bake PTX and native cubins for v17/zmatch/t0_native/.

Uses AST to discover every compile_kernels("<cache_key>", <SRC>, ...) call under
zmatch/t0_native/ (so new kernels added in T0-4+ are picked up automatically), compiles
them via nvrtc_loader.compile_ptx_for_arch() (pure CPU NVRTC, zero GPU execution), and
parses the PTX `.version X.Y` and `.target sm_XX` headers for driver compatibility checks.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

DEFAULT_VENV_PY = os.environ.get("VIRTUAL_ENV_PYTHON", sys.executable)


def parse_ptx_header(ptx_bytes: bytes) -> tuple[tuple[int, int] | None, str | None]:
    head = ptx_bytes[:1024].decode("utf-8", "replace")
    vm = re.search(r"^\s*\.version\s+(\d+)\.(\d+)", head, re.M)
    tm = re.search(r"^\s*\.target\s+(sm_\d+)", head, re.M)
    ver = (int(vm.group(1)), int(vm.group(2))) if vm else None
    tgt = tm.group(1) if tm else None
    return ver, tgt


def discover_kernel_sources(staged_v17: str) -> list[tuple[str, str, str]]:
    """Return sorted list of (rel_module, cache_key, cuda_source) from zmatch/t0_native/*.py."""
    t0_dir = os.path.join(staged_v17, "zmatch", "t0_native")
    if not os.path.isdir(t0_dir):
        return []
    found: dict[str, tuple[str, str, str]] = {}
    for root, dirs, files in os.walk(t0_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if not fn.endswith(".py") or fn == "nvrtc_loader.py":
                continue
            p = os.path.join(root, fn)
            txt = open(p, "r", encoding="utf-8").read()
            tree = ast.parse(txt, filename=p)
            # Collect top-level string constants
            str_consts: dict[str, str] = {}
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        str_consts[node.targets[0].id] = node.value.value
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        str_consts[node.target.id] = node.value.value
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn_node = node.func
                    fn_name = fn_node.id if isinstance(fn_node, ast.Name) else (fn_node.attr if isinstance(fn_node, ast.Attribute) else "")
                    if fn_name != "compile_kernels" or len(node.args) < 2:
                        continue
                    k_arg, s_arg = node.args[0], node.args[1]
                    key_val = k_arg.value if isinstance(k_arg, ast.Constant) and isinstance(k_arg.value, str) else None
                    if key_val is None and isinstance(k_arg, ast.Name):
                        key_val = str_consts.get(k_arg.id)
                    src_val = s_arg.value if isinstance(s_arg, ast.Constant) and isinstance(s_arg.value, str) else None
                    if src_val is None and isinstance(s_arg, ast.Name):
                        src_val = str_consts.get(s_arg.id)
                    if not key_val or not src_val:
                        raise ValueError(f"Unresolved compile_kernels call in {p}:{node.lineno}")
                    if key_val in found and found[key_val][2] != src_val:
                        raise ValueError(f"Conflicting kernel cache key: {key_val}")
                    rel = os.path.relpath(p, staged_v17).replace(os.sep, "/")
                    found[key_val] = (rel, key_val, src_val)
    return [found[k] for k in sorted(found)]


def ptx_filename(cache_key: str, major: int, minor: int, source: str) -> str:
    h = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    return f"{cache_key}_sm{major}{minor}_{h}.ptx"


def check_cubin(data: bytes, sm: int) -> None:
    # ELF64 little-endian, EM_CUDA, low byte of e_flags is the real SM.
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01" or data[18:20] != b"\xbe\0" or data[48] != sm:
        raise ValueError(f"Invalid CUDA ELF for sm_{sm}")


def assemble_cubins(ptx_dir, filenames, ptxas, sm=89):
    def version(header):
        match = re.search(rb"release 12\.4, V12\.4\.(\d+)\b", header)
        if not match or int(match[1]) > 127:
            raise ValueError("CUDA 12.4 through 12.4.127 required")
        return "12.4." + match[1].decode()

    assembler = version(subprocess.check_output([ptxas, "--version"]))
    result = {}
    for filename in sorted(filenames):
        path = Path(ptx_dir) / filename
        ptx = path.read_bytes()
        compiler = version(ptx[:1024])
        if parse_ptx_header(ptx) != ((8, 4), f"sm_{sm}"):
            raise ValueError(f"Expected PTX 8.4 sm_{sm} in {path}")
        out = path.with_suffix(".cubin")
        subprocess.run([ptxas, f"-arch=sm_{sm}", str(path), "-o", str(out)], check=True)
        data = out.read_bytes()
        check_cubin(data, sm)
        result[out.name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                ptxas=assembler, compiler=compiler, ptx_sha256=hashlib.sha256(ptx).hexdigest())
    return result


def _compile_worker_main(staged_v17: str, target_sm: int, out_dir: str) -> int:
    major, minor = target_sm // 10, target_sm % 10
    sys.path.insert(0, staged_v17)
    from zmatch.t0_native import nvrtc_loader  # type: ignore[import-not-found]

    # The build host's PyTorch may ship a newer NVRTC than the target driver.
    if directory := os.environ.get("ZM_NVRTC_124_DIR"):
        lib = Path(directory).resolve()
        if os.name == "nt":
            ctypes.CDLL(str(lib / "nvrtc-builtins64_124.dll"))
        dll = lib / ("nvrtc64_120_0.dll" if os.name == "nt" else "libnvrtc.so.12")
        nvrtc_loader._find_nvrtc = lambda: ctypes.CDLL(str(dll))

    kernels = discover_kernel_sources(staged_v17)
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for rel, key, src in kernels:
        fname = nvrtc_loader.ptx_filename(key, major, minor, src)
        ptx = nvrtc_loader.compile_ptx_for_arch(key, src, major, minor)
        ver, tgt = parse_ptx_header(ptx)
        out_p = os.path.join(out_dir, fname)
        with open(out_p, "wb") as f:
            f.write(ptx)
        results.append(
            {
                "module": rel,
                "cache_key": key,
                "filename": fname,
                "bytes": len(ptx),
                "ptx_version": f"{ver[0]}.{ver[1]}" if ver else None,
                "ptx_target": tgt,
            }
        )
    print(json.dumps(results))
    return 0


def prebake_ptx(
    staged_v17: str,
    target_sm: int,
    out_dir: str,
    nvrtc_python: str | None = None,
) -> list[dict[str, object]]:
    """Compile all discovered t0_native kernels to sm_{target_sm} PTX in out_dir."""
    kernels = discover_kernel_sources(staged_v17)
    if not kernels:
        return []
    candidates: list[str] = []
    if nvrtc_python:
        candidates.append(nvrtc_python)
    else:
        has_cuda_torch = False
        try:
            import torch

            has_cuda_torch = bool(getattr(torch.version, "cuda", None))
        except ImportError:
            pass
        if has_cuda_torch:
            candidates.append(sys.executable)
        if os.path.isfile(DEFAULT_VENV_PY) and DEFAULT_VENV_PY not in candidates:
            candidates.append(DEFAULT_VENV_PY)
        if sys.executable not in candidates:
            candidates.append(sys.executable)

    last_err = ""
    for py in candidates:
        cmd = [py, os.path.abspath(__file__), staged_v17, str(target_sm), out_dir]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return json.loads(r.stdout)
        last_err = f"(py={py}):\n{r.stderr or r.stdout}"
    raise RuntimeError(f"PTX prebake failed {last_err}")


if __name__ == "__main__":
    raise SystemExit(_compile_worker_main(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
