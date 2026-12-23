"""Static AST & wheel-backed Torch 2.6.0+cu124 compatibility + container-safety linter.

Verifies every Python file under v17/ against:
  1. Syntax (ast.parse), UTF-8, LF-only line endings.
  2. No hardcoded time.sleep(60) in run.py.
  3. Fork-safety: cpu_verify.py / io_utils.py must not import torch.
  4. Container stripped/stubbed library bans (torch.linalg, torch.compile, torch._inductor,
     torch.onnx, torch.distributed.init_process_group, torch.sparse).
  5. Exact Torch 2.6.0+cu124 module & torch.nn.functional attribute validation directly
     against the local PyTorch wheel (catches
     Colab torch 2.14-only APIs before submission!).
"""
from __future__ import annotations

import ast
import os
import re
import sys
import zipfile
from dataclasses import dataclass, field

DEFAULT_TORCH_WHEEL = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets", "wheels", "torch-2.6.0-cp311-cp311-manylinux1_x86_64.whl")

# Known post-2.6 / 2.7-2.14-only APIs that appear on Colab 2.14.1+cu130 but fail on 2.6.0+cu124
POST_26_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\btorch\.float8_e8m0fnu\b", "torch.float8_e8m0fnu requires PyTorch >= 2.7"),
    (r"\btorch\.cuda\.gds\b", "torch.cuda.gds requires PyTorch >= 2.7"),
    (r"\btorch\.nn\.attention\.varlen\b", "torch.nn.attention.varlen requires PyTorch >= 2.9"),
    (r"\btorch\.backends\.cuda\.matmul\.fp32_precision\b", "fp32_precision API requires PyTorch >= 2.9"),
    (r"\btorch\.backends\.cudnn\.conv\.fp32_precision\b", "conv.fp32_precision requires PyTorch >= 2.9"),
    (r"\btorch\.accelerator\.set_device_index\b", "torch.accelerator.set_device_index requires PyTorch >= 2.7"),
    (r"\bSDPBackend\.OVERRIDEABLE\b", "SDPBackend.OVERRIDEABLE requires PyTorch >= 2.7"),
)

# Banned APIs due to container stripping / stubbing
BANNED_CONTAINER_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\btorch\.linalg\b", "libtorch_cuda_linalg.so is stripped from slim container"),
    (r"\btorch\.compile\s*\(", "torch._inductor is stripped from slim container"),
    (r"\btorch\._inductor\b", "torch._inductor is stripped from slim container"),
    (r"\btorch\.onnx\b", "torch.onnx is stripped from slim container"),
    (r"\btorch\.distributed\.init_process_group\b", "libnccl.so.2 is stubbed in slim container"),
    (r"\btorch\.sparse\.", "libcusparse.so.12 is stubbed in slim container"),
)


@dataclass
class LintResult:
    files_checked: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _load_torch26_index(torch_wheel: str) -> tuple[set[str], set[str]]:
    """Extract valid torch.* module paths and torch.nn.functional attribute names from the 2.6.0 wheel."""
    mods: set[str] = {"torch"}
    fn_attrs: set[str] = set()
    if not torch_wheel or not os.path.isfile(torch_wheel):
        return mods, fn_attrs
    with zipfile.ZipFile(torch_wheel) as z:
        for name in z.namelist():
            if not name.startswith("torch/") or not name.endswith(".py"):
                continue
            rel = name[:-3]
            if rel.endswith("/__init__"):
                rel = rel[: -len("/__init__")]
            mods.add(rel.replace("/", "."))
        # Also include C extension submodules exposed in torch/__init__.py / _C
        mods.update({"torch._C", "torch._VF", "torch.ops"})
        if "torch/nn/functional.py" in z.namelist():
            ftxt = z.read("torch/nn/functional.py").decode("utf-8", "replace")
            tree = ast.parse(ftxt, filename="torch/nn/functional.py")
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    fn_attrs.add(node.name)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            fn_attrs.add(t.id)
                elif isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        fn_attrs.add(a.asname or a.name)
        if "torch/_C/_nn.pyi" in z.namelist():
            pyi = z.read("torch/_C/_nn.pyi").decode("utf-8", "replace")
            for m in re.finditer(r"^\s*def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", pyi, re.M):
                fn_attrs.add(m.group(1))
    return mods, fn_attrs


def lint_tree(
    app_dir: str,
    torch_wheel: str = DEFAULT_TORCH_WHEEL,
    allow_sleep: bool = False,
    dropped_wheels: tuple[str, ...] = (),
) -> LintResult:
    res = LintResult()
    torch_mods, fn_attrs = _load_torch26_index(torch_wheel)
    dropped_pkgs = {w.split("-")[0].replace("_", "").lower() for w in dropped_wheels}

    for root, dirs, files in os.walk(app_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, app_dir).replace(os.sep, "/")
            is_core = rel == "run.py" or rel.startswith("zmatch/")
            # Skip unused dinov2 training/eval scripts (only dinov2/models/vision_transformer.py + dinov2/layers/* are imported)
            is_dinov2_active = rel.startswith(("models/dinov2/layers/", "models/dinov2/models/vision_transformer.py", "models/dinov2/__init__.py", "models/dinov2/models/__init__.py"))
            if not is_core and not is_dinov2_active:
                continue

            res.files_checked += 1
            raw = open(full, "rb").read()
            if b"\r\n" in raw:
                res.errors.append(f"{rel}: CRLF line endings detected (must be LF)")
            try:
                txt = raw.decode("utf-8")
                tree = ast.parse(txt, filename=rel)
            except (UnicodeDecodeError, SyntaxError) as exc:
                res.errors.append(f"{rel}: parse error: {exc}")
                continue

            if rel == "run.py" and not allow_sleep and re.search(r"time\.sleep\(\s*60", txt):
                res.errors.append(f"{rel}: hardcoded time.sleep(60) forbidden")

            if is_core:
                for pat, msg in POST_26_PATTERNS:
                    if re.search(pat, txt):
                        res.errors.append(f"{rel}: {msg}")
                for pat, msg in BANNED_CONTAINER_PATTERNS:
                    if re.search(pat, txt):
                        res.errors.append(f"{rel}: {msg}")
                if "torch.fft" in txt:
                    res.warnings.append(f"{rel}: references torch.fft (ensure ZM_TPL13_GPU_FFT=0 / ZM_T0C_FFTLOCK=0 / ZM_T1_LGFAST_FFT=0)")

            # AST checks: fork safety, torch 2.6 module existence, F.<attr> existence, dropped wheel imports
            f_aliases: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        top = a.name.split(".")[0]
                        if os.path.basename(rel) in ("cpu_verify.py", "io_utils.py") and top == "torch":
                            res.errors.append(f"{rel}:{node.lineno}: fork-unsafe import torch")
                        if is_core and top.lower() in dropped_pkgs:
                            res.errors.append(f"{rel}:{node.lineno}: imports dropped wheel package {top!r}")
                        if a.name == "torch.nn.functional":
                            f_aliases.add(a.asname or "torch.nn.functional")
                        if len(torch_mods) > 1 and a.name.startswith("torch.") and a.name not in torch_mods:
                            # Allow importing attributes from a valid parent module? `import a.b` must be a module.
                            res.errors.append(f"{rel}:{node.lineno}: module {a.name!r} does not exist in torch 2.6.0")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mod = node.module
                    top = mod.split(".")[0]
                    if os.path.basename(rel) in ("cpu_verify.py", "io_utils.py") and top == "torch":
                        res.errors.append(f"{rel}:{node.lineno}: fork-unsafe from {mod} import ...")
                    if is_core and top.lower() in dropped_pkgs:
                        res.errors.append(f"{rel}:{node.lineno}: imports dropped wheel package {top!r}")
                    if mod == "torch.nn":
                        for a in node.names:
                            if a.name == "functional":
                                f_aliases.add(a.asname or "functional")
                    if len(torch_mods) > 1 and mod.startswith("torch.") and mod not in torch_mods:
                        res.errors.append(f"{rel}:{node.lineno}: module {mod!r} does not exist in torch 2.6.0")
                    if mod == "torch.nn.functional" and fn_attrs:
                        for a in node.names:
                            if a.name != "*" and a.name not in fn_attrs:
                                res.errors.append(f"{rel}:{node.lineno}: torch.nn.functional.{a.name} not found in torch 2.6.0")

            if fn_attrs and f_aliases:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in f_aliases:
                        if node.attr not in fn_attrs:
                            res.errors.append(f"{rel}:{node.lineno}: {node.value.id}.{node.attr} not found in torch 2.6.0 F")

    return res


def main() -> int:
    app_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "v17")
    res = lint_tree(app_dir)
    print(f"torch26_lint: checked={res.files_checked} errors={len(res.errors)} warnings={len(res.warnings)}")
    for w in res.warnings:
        print(f"  WARN: {w}")
    for e in res.errors:
        print(f"  FAIL: {e}")
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
