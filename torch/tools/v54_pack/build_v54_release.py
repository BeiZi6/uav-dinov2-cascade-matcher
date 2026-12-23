"""Deterministic zero-Docker v54 release builder for linux/amd64 submission archives.

Packages any verified git commit of v17/ + canonical 5 active FP16 weights + slimmed
Python 3.11/PyTorch 2.6.0+cu124 wheels + 8 verified CUDA stubs + PID-1 preload.bashrc
into a verified docker-save .tar.gz or hybrid .tar archive (no local Docker required).
"""
from __future__ import annotations

import argparse
import ast
import glob
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

PACK_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(PACK_DIR))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, PACK_DIR)

import pack_torch as pt  # noqa: E402
import ptx_prebake  # noqa: E402
import torch26_lint  # noqa: E402

FIXED_CREATED = "2026-12-13T00:00:00Z"

CANONICAL_WEIGHTS: dict[str, str] = {
    "dinov2_active_fp16.pth": "c73bd8d924c63e80",
    "dinov2_active2_fp16.pth": "acaac0e4a9074ef9",
    "eloftr_outdoor_deploy_fp16.pth": "664e013ac3a48d6b",
    "superpoint_lightglue_fp16.pth": "217824d953956a25",
    "superpoint_v1_fp16.pth": "30b50911849580b9",
}

DEFAULT_DROPS: tuple[str, ...] = (
    r"^nvidia/cudnn/lib/libcudnn_",
    r"^nvidia/cudnn/include/",
    r"^nvidia/cusolver/",
    r"^torch/lib/libtorch_cuda_linalg\.so",
    r"^nvidia/cuda_nvrtc/lib/libnvrtc-builtins",
    r"^nvidia/cuda_cupti/lib/lib(nvperf|checkpoint|pcsampling)",
    r"^cv2/data/",
    r"^torch/(include|share|test)/",
    r"^torch/testing/_internal/",
    r"^torch/_inductor/",
    r"^torch/onnx/",
    r"^torch/bin/protoc",
    r"^caffe2/",
    r"^numpy/(.*/)?tests/",
    r"^numpy/(testing|f2py|doc)/",
    r"^nvidia/[^/]+/include/",
    r"__pycache__",
    r"\.(a|pyi|pyc)$",
    r"^torch-2\.6\.0\.dist-info/RECORD$",
)

UNUSED_WHEEL_PREFIXES: tuple[str, ...] = (
    "networkx-",
    "setuptools-",
    "nvidia_nvtx_cu12-",
)

DEFAULT_RELEASE_ENV: dict[str, str] = {
    "NVIDIA_VISIBLE_DEVICES": "all",
    "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
    "PYTHONDONTWRITEBYTECODE": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "ZM_PROFILE": "v49_apex",
    "ZM_CUDNN": "0",
    "ZM_FAST_EXIT": "1",
    "ZM_FAST_EXIT_ACTIVE": "1",
    "ZM_LOG_CUDA_PEAK": "0",
    "ZM_DEFER_TAIL": "1",
    "ZM_EL_SPARSE_FPN": "1",
    "ZM_LG_ROT_SCREEN": "0",
    "ZM_LG_RESCUE_BIAS": "0",
    "ZM_ROMA_CASCADE_K": "0",
    "ZM_TPL13_GPU_FFT": "0",
    "ZM_FORK_CACHE_MB": "192",
    "ZM_IMG_CACHE_MB": "24576",
    "ZM_BS": "512",
    "ZM_SIFTP": "8",
    "ZM_TOTAL_BUDGET": "3420",
    "ZM_BUDGET": "2100",
    "ZM_IN": "/input_path",
    "ZM_OUT": "/output_path",
    "ZM_MODELS": "/workspace/models",
}


class _MultiPartReader:
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.idx = 0
        self.fp = open(paths[0], "rb")

    def read(self, n: int = -1) -> bytes:
        chunks: list[bytes] = []
        while n != 0:
            req = n if n > 0 else 4 * 1024 * 1024
            data = self.fp.read(req)
            if data:
                chunks.append(data)
                if n > 0:
                    n -= len(data)
            else:
                self.fp.close()
                self.idx += 1
                if self.idx >= len(self.paths):
                    break
                self.fp = open(self.paths[self.idx], "rb")
        return b"".join(chunks)

    def close(self) -> None:
        try:
            self.fp.close()
        except Exception:
            pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def extract_v17_from_git(repo: str, rev: str, dst_v17: str) -> str:
    full_sha = subprocess.check_output(["git", "-C", repo, "rev-parse", rev], text=True).strip()
    raw = subprocess.check_output(["git", "-C", repo, "archive", "--format=tar", full_sha, "v17"])
    os.makedirs(dst_v17, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as t:
        for m in t:
            if not m.isfile():
                continue
            rel = m.name[4:] if m.name.startswith("v17/") else m.name
            if not rel or rel.endswith(".pth") or rel == "Dockerfile":
                continue
            out_p = os.path.join(dst_v17, rel)
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            data = t.extractfile(m).read()
            if rel.endswith(".py"):
                data = data.replace(b"\r\n", b"\n")
            with open(out_p, "wb") as f:
                f.write(data)
    return full_sha


def copy_v17_from_dir(src_v17: str, dst_v17: str) -> None:
    os.makedirs(dst_v17, exist_ok=True)
    for root, dirs, files in os.walk(src_v17):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if fn == "Dockerfile" or fn.endswith((".pyc", ".pth")):
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, src_v17)
            out_p = os.path.join(dst_v17, rel)
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            data = open(p, "rb").read()
            if fn.endswith(".py"):
                data = data.replace(b"\r\n", b"\n")
            with open(out_p, "wb") as f:
                f.write(data)


def overlay_zmatch(repo: str, overlay_spec: str, dst_v17: str) -> str:
    dst_zm = os.path.join(dst_v17, "zmatch")
    if os.path.isdir(overlay_spec):
        shutil.rmtree(dst_zm, ignore_errors=True)
        os.makedirs(dst_zm, exist_ok=True)
        for root, dirs, files in os.walk(overlay_spec):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for fn in sorted(files):
                if fn.endswith(".pyc"):
                    continue
                p = os.path.join(root, fn)
                rel = os.path.relpath(p, overlay_spec)
                out_p = os.path.join(dst_zm, rel)
                os.makedirs(os.path.dirname(out_p), exist_ok=True)
                data = open(p, "rb").read()
                if fn.endswith(".py"):
                    data = data.replace(b"\r\n", b"\n")
                with open(out_p, "wb") as f:
                    f.write(data)
        return f"dir:{os.path.abspath(overlay_spec)}"
    full_sha = subprocess.check_output(["git", "-C", repo, "rev-parse", overlay_spec], text=True).strip()
    raw = subprocess.check_output(["git", "-C", repo, "archive", "--format=tar", full_sha, "v17/zmatch"])
    shutil.rmtree(dst_zm, ignore_errors=True)
    os.makedirs(dst_zm, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as t:
        for m in t:
            if m.isfile() and not m.name.endswith(".pyc"):
                rel = m.name[len("v17/zmatch/") :] if m.name.startswith("v17/zmatch/") else m.name
                out_p = os.path.join(dst_zm, rel)
                os.makedirs(os.path.dirname(out_p), exist_ok=True)
                data = t.extractfile(m).read()
                if rel.endswith(".py"):
                    data = data.replace(b"\r\n", b"\n")
                with open(out_p, "wb") as f:
                    f.write(data)
    return f"git:{full_sha}"


def apply_overlay_diffs(repo: str, specs: list[str], dst_v17: str) -> list[dict[str, object]]:
    """Apply repeatable <base_sha>:<head_sha> diffs under v17/zmatch/ with strict non-overlap check."""
    touched_by: dict[str, str] = {}
    records: list[dict[str, object]] = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"Invalid --overlay-diff {spec!r}, expected <base>:<head>")
        base_ref, head_ref = spec.split(":", 1)
        base_sha = subprocess.check_output(["git", "-C", repo, "rev-parse", base_ref], text=True).strip()
        head_sha = subprocess.check_output(["git", "-C", repo, "rev-parse", head_ref], text=True).strip()
        diff_out = subprocess.check_output(
            ["git", "-C", repo, "diff", "--relative", "--name-status", f"{base_sha}..{head_sha}", "--", "v17/zmatch"],
            text=True,
        )
        applied: list[str] = []
        for ln in diff_out.splitlines():
            if not ln.strip():
                continue
            parts = ln.split("\t")
            status, gpath = parts[0], parts[-1]
            if not gpath.startswith("v17/zmatch/"):
                continue
            rel = gpath[len("v17/") :]
            if rel in touched_by:
                raise RuntimeError(f"Overlapping file {rel!r} between {touched_by[rel]} and {spec}")
            touched_by[rel] = spec
            out_p = os.path.join(dst_v17, rel)
            if status.startswith("D"):
                if os.path.exists(out_p):
                    os.remove(out_p)
                applied.append(f"D:{rel}")
            else:
                data = subprocess.check_output(["git", "-C", repo, "show", f"{head_sha}:./{gpath}"])
                if rel.endswith(".py"):
                    data = data.replace(b"\r\n", b"\n")
                os.makedirs(os.path.dirname(out_p), exist_ok=True)
                with open(out_p, "wb") as f:
                    f.write(data)
                applied.append(f"{status[0]}:{rel}")
        records.append({"spec": spec, "base": base_sha, "head": head_sha, "files": applied})
    return records


def apply_production_strip(staged_v17: str) -> dict[str, int]:
    """Strip verbose [timing]/log/log_stage/log_fn prints from zmatch/**/*.py safely (AST-verified)."""
    zm_dir = os.path.join(staged_v17, "zmatch")
    if not os.path.isdir(zm_dir):
        return {"files_modified": 0, "calls_stripped": 0}
    files_mod = 0
    calls_stripped = 0
    for root, dirs, files in os.walk(zm_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            p = os.path.join(root, fn)
            src = open(p, "r", encoding="utf-8").read()
            tree = ast.parse(src, filename=p)
            lines = src.splitlines(keepends=True)
            changed = False

            # Replace standalone log(...), log_stage(...), log_fn(...) expression statements with pass
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in ("log", "log_stage", "log_fn")
                ):
                    lines[node.lineno - 1] = (" " * node.col_offset) + "pass\n"
                    for i in range(node.lineno, node.end_lineno or node.lineno):
                        lines[i] = ""
                    calls_stripped += 1
                    changed = True

            # In pipeline.py, also replace `def log(*args: ...): print(...)` body with `pass`
            if fn == "pipeline.py":
                new_src = "".join(lines)
                new_src2 = re.sub(
                    r'(def log\(\*args: object\) -> None:\n)([ \t]+)print\([^\n]+\)\n',
                    r'\1\2pass\n',
                    new_src,
                )
                if new_src2 != new_src:
                    lines = new_src2.splitlines(keepends=True)
                    changed = True

            if changed:
                out_src = "".join(lines)
                compile(out_src, p, "exec")
                with open(p, "w", encoding="utf-8", newline="\n") as f:
                    f.write(out_src)
                files_mod += 1
    return {"files_modified": files_mod, "calls_stripped": calls_stripped}


def resolve_weights(
    models_dir: str,
    l4full_dir: str | None,
    allow_noncanonical: bool = False,
) -> dict[str, dict[str, object]]:
    """Resolve all 5 active weights and verify canonical 02-fpn SHA-256 prefixes."""
    resolved: dict[str, dict[str, object]] = {}
    missing_canonical: set[str] = set()

    for name, exp16 in CANONICAL_WEIGHTS.items():
        cand = os.path.join(models_dir, name)
        if os.path.isfile(cand):
            h = sha256_file(cand)
            if h.startswith(exp16) or allow_noncanonical:
                resolved[name] = {
                    "source": "file",
                    "path": cand,
                    "size": os.path.getsize(cand),
                    "sha256": h,
                    "canonical_match": h.startswith(exp16),
                }
                continue
        missing_canonical.add(name)

    if missing_canonical and l4full_dir and os.path.isdir(l4full_dir):
        parts = sorted(glob.glob(os.path.join(l4full_dir, "l4full.part*")))
        if parts:
            reader = _MultiPartReader(parts)
            try:
                with tarfile.open(fileobj=reader, mode="r|*") as t:
                    for m in t:
                        if not m.isfile():
                            continue
                        bn = os.path.basename(m.name)
                        if bn in missing_canonical:
                            data = t.extractfile(m).read()
                            h = hashlib.sha256(data).hexdigest()
                            exp16 = CANONICAL_WEIGHTS[bn]
                            if h.startswith(exp16):
                                resolved[bn] = {
                                    "source": "l4full",
                                    "l4full_dir": l4full_dir,
                                    "member": m.name,
                                    "size": len(data),
                                    "sha256": h,
                                    "canonical_match": True,
                                    "bytes": data,
                                }
                                missing_canonical.discard(bn)
            finally:
                reader.close()

    if missing_canonical:
        raise RuntimeError(
            f"Missing canonical 02-fpn weights for {sorted(missing_canonical)} "
            f"(checked models_dir={models_dir!r}, l4full_dir={l4full_dir!r}; "
            f"pass --allow-noncanonical-weights only for non-canonical experiments)"
        )
    return resolved


def build_app_layer_with_weights(
    out_path: str,
    staged_v17: str,
    weights: dict[str, dict[str, object]],
    bashrc_data: bytes | None = None,
    allow_sleep: bool = False,
    ptx_dir: str | None = None,
    precompile_pyc: bool = False,
) -> tuple[str, int, int]:
    seen: set[str] = set()
    n_files = 0
    with open(out_path, "wb") as f:
        hw = pt.HashWriter(f)
        with tarfile.open(fileobj=hw, mode="w|", format=tarfile.PAX_FORMAT) as t:
            if bashrc_data is not None:
                pt.add_bytes(t, seen, "etc/bash.bashrc", bashrc_data, 0o644)
                n_files += 1
            for root, dirs, files in os.walk(staged_v17):
                dirs[:] = sorted(d for d in dirs if d != "__pycache__")
                for fn in sorted(files):
                    if fn == "Dockerfile" or fn.endswith((".pyc", ".pth")):
                        continue
                    p = os.path.join(root, fn)
                    rel = os.path.relpath(p, staged_v17).replace(os.sep, "/")
                    if rel.startswith("models/dinov2/") and not rel.startswith((
                        "models/dinov2/__init__.py",
                        "models/dinov2/models/__init__.py",
                        "models/dinov2/models/vision_transformer.py",
                        "models/dinov2/layers/",
                    )):
                        continue
                    data = open(p, "rb").read()
                    if rel == "run.py" and not allow_sleep and re.search(rb"time\.sleep\(\s*60", data):
                        raise RuntimeError("Hardcoded time.sleep(60) detected in run.py")
                    pt.add_bytes(t, seen, f"workspace/{rel}", data, 0o644)
                    n_files += 1
                    if precompile_pyc and rel.endswith(".py") and (rel == "run.py" or rel.startswith("zmatch/")):
                        pyc = pt.compile_pyc_bytes(data, f"/workspace/{rel}")
                        if pyc is not None:
                            pt.add_bytes(t, seen, f"workspace/{pt.pyc_relpath(rel)}", pyc, 0o644)
                            n_files += 1
            if ptx_dir and os.path.isdir(ptx_dir):
                for fn in sorted(os.listdir(ptx_dir)):
                    if not fn.endswith((".ptx", ".cubin")):
                        continue
                    data = open(os.path.join(ptx_dir, fn), "rb").read()
                    pt.add_bytes(t, seen, f"workspace/ptx_cache/{fn}", data, 0o644)
                    n_files += 1
            for name in sorted(weights.keys()):
                info = weights[name]
                if "bytes" in info:
                    data = info["bytes"]  # type: ignore[assignment]
                    assert isinstance(data, bytes)
                    pt.add_bytes(t, seen, f"workspace/models/{name}", data, 0o644)
                else:
                    src_p = str(info["path"])
                    pt.add_dirs(t, seen, f"workspace/models/{name}")
                    ti = tarfile.TarInfo(f"workspace/models/{name}")
                    ti.size = os.path.getsize(src_p)
                    ti.mode = 0o644
                    ti.mtime = pt.EPOCH
                    with open(src_p, "rb") as wf:
                        t.addfile(ti, wf)
                n_files += 1
    return hw.h.hexdigest(), hw.n, n_files


def _parse_isa(ver: str | None) -> tuple[int, int] | None:
    if not ver:
        return None
    parts = str(ver).split(".")
    if len(parts) < 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    return (int(parts[0]), int(parts[1]))


def verify_archive(
    archive_path: str,
    expected_weights: dict[str, str] | None = None,
    expect_stubs: bool = True,
    expect_nvrtc: bool = False,
    expect_cudnn_mode: str = "off",
    expect_post_sleep: int | None = None,
    expect_ptx_files: list[str] | None = None,
    expect_target_sm: int = 89,
    max_ptx_isa: tuple[int, int] | None = (8, 4),
    expect_cubins: dict | None = None,
) -> dict[str, object]:
    """Independently open and verify an emitted docker-save .tar or .tar.gz archive."""
    mode = "r:gz" if archive_path.endswith(".gz") else "r:"
    found_bashrc = False
    found_run_py = False
    run_py_has_post_sleep = False
    found_weights: dict[str, str] = {}
    found_stubs: dict[str, int] = {}
    found_nvrtc: dict[str, int] = {}
    found_cudnn: dict[str, int] = {}
    found_ptx: dict[str, dict[str, object]] = {}
    found_cubins = {}
    layer_stats: list[dict[str, object]] = []
    expected_stub_map = (
        {k: v for k, v in pt.DEFAULT_STUB_MAP.items() if k != "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"}
        if expect_nvrtc
        else pt.DEFAULT_STUB_MAP
    )
    expected_cudnn_libs = pt.CUDNN_KEEP_LIBS[expect_cudnn_mode]

    with tarfile.open(archive_path, mode) as tf:
        man_list = json.load(tf.extractfile("manifest.json"))
        assert isinstance(man_list, list) and len(man_list) == 1, "Invalid manifest.json"
        man = man_list[0]
        cfg_blob = tf.extractfile(man["Config"]).read()
        cfg_sha = hashlib.sha256(cfg_blob).hexdigest()
        assert man["Config"] == f"blobs/sha256/{cfg_sha}", "Config blob SHA mismatch"
        cfg = json.loads(cfg_blob.decode("utf-8"))
        assert cfg.get("architecture") == "amd64", f"Bad arch: {cfg.get('architecture')}"
        assert cfg.get("os") == "linux", f"Bad os: {cfg.get('os')}"
        assert cfg["config"].get("Cmd") == ["python3", "/workspace/run.py"], f"Bad Cmd: {cfg['config'].get('Cmd')}"
        assert cfg["config"].get("Entrypoint") is None, f"Bad Entrypoint: {cfg['config'].get('Entrypoint')}"

        diff_ids = cfg["rootfs"]["diff_ids"]
        assert len(man["Layers"]) == len(diff_ids), "Layer count != diff_ids count"

        for idx, lp in enumerate(man["Layers"]):
            raw_blob = tf.extractfile(lp).read()
            blob_sha = hashlib.sha256(raw_blob).hexdigest()
            assert lp == f"blobs/sha256/{blob_sha}", f"Layer {idx} blob SHA mismatch"
            is_gz = raw_blob[:2] == b"\x1f\x8b"
            layer_tar = gzip.decompress(raw_blob) if is_gz else raw_blob
            raw_sha = hashlib.sha256(layer_tar).hexdigest()
            assert diff_ids[idx] == f"sha256:{raw_sha}", f"Layer {idx} diff_id mismatch"
            n_entries = 0
            with tarfile.open(fileobj=io.BytesIO(layer_tar), mode="r:") as lt:
                for m in lt:
                    if not m.isfile():
                        continue
                    n_entries += 1
                    norm = pt._norm_tar_path(m.name)
                    if norm == "etc/bash.bashrc":
                        rc = lt.extractfile(m).read()
                        assert b"\r\n" not in rc, "CRLF in etc/bash.bashrc"
                        assert b"trap 'exit 0' TERM; set +o emacs +o vi" in rc, "Missing PID-1 stop trap"
                        found_bashrc = True
                    elif norm == "workspace/run.py":
                        rp = lt.extractfile(m).read()
                        assert b"\r\n" not in rp, "CRLF in workspace/run.py"
                        assert not re.search(rb"time\.sleep\(\s*60", rp), "hardcoded time.sleep(60) found in workspace/run.py"
                        run_py_has_post_sleep = b"ZM_POST_SLEEP_S" in rp
                        found_run_py = True
                    elif norm.startswith("workspace/models/") and norm.endswith(".pth"):
                        bn = os.path.basename(norm)
                        found_weights[bn] = hashlib.sha256(lt.extractfile(m).read()).hexdigest()
                    elif norm.startswith("workspace/ptx_cache/") and norm.endswith(".cubin"):
                        data = lt.extractfile(m).read()
                        ptx_prebake.check_cubin(data, expect_target_sm)
                        found_cubins[os.path.basename(norm)] = hashlib.sha256(data).hexdigest()
                    elif norm.startswith("workspace/ptx_cache/") and norm.endswith(".ptx"):
                        bn = os.path.basename(norm)
                        pdata = lt.extractfile(m).read()
                        pver, ptgt = ptx_prebake.parse_ptx_header(pdata)
                        found_ptx[bn] = {
                            "sha256": hashlib.sha256(pdata).hexdigest(),
                            "bytes": len(pdata),
                            "ptx_version": f"{pver[0]}.{pver[1]}" if pver else None,
                            "ptx_target": ptgt,
                        }
                    elif expect_stubs and norm.startswith(pt.SITE + "/"):
                        rel = norm[len(pt.SITE) + 1 :]
                        if rel in expected_stub_map:
                            found_stubs[rel] = m.size
                            assert m.size < 100_000, f"Unstubbed CUDA lib {rel}: {m.size} bytes"
                        elif expect_nvrtc and (rel == "nvidia/cuda_nvrtc/lib/libnvrtc.so.12" or rel.startswith("nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so")):
                            found_nvrtc[rel] = m.size
                        elif rel.startswith("nvidia/cudnn/lib/libcudnn"):
                            found_cudnn[rel.rsplit("/", 1)[-1]] = m.size
            layer_stats.append(
                {
                    "idx": idx,
                    "blob": lp,
                    "is_gz": is_gz,
                    "blob_bytes": len(raw_blob),
                    "raw_bytes": len(layer_tar),
                    "diff_id": diff_ids[idx],
                    "files": n_entries,
                }
            )

    assert found_bashrc, "Verified /etc/bash.bashrc missing from archive"
    assert found_run_py, "Verified /workspace/run.py missing from archive"
    if expected_weights:
        assert set(found_weights.keys()) == set(expected_weights.keys()), (
            f"Weight set mismatch: {sorted(found_weights)} vs {sorted(expected_weights)}"
        )
        for wn, exp_pfx in expected_weights.items():
            assert found_weights[wn].startswith(exp_pfx), f"Weight SHA mismatch for {wn}: {found_weights[wn]} != {exp_pfx}*"
    if expect_stubs:
        assert set(found_stubs.keys()) == set(expected_stub_map.keys()), (
            f"Missing stubs: {sorted(set(expected_stub_map) - set(found_stubs))}"
        )
    if expect_nvrtc:
        assert "nvidia/cuda_nvrtc/lib/libnvrtc.so.12" in found_nvrtc, "Missing real libnvrtc.so.12"
        assert found_nvrtc["nvidia/cuda_nvrtc/lib/libnvrtc.so.12"] > 100_000, (
            f"libnvrtc.so.12 looks stubbed: {found_nvrtc['nvidia/cuda_nvrtc/lib/libnvrtc.so.12']} bytes"
        )
        assert any("libnvrtc-builtins.so" in k for k in found_nvrtc), "Missing libnvrtc-builtins.so.* required by nvrtcCompileProgram"

    if found_ptx and max_ptx_isa is not None:
        for pfn, info in sorted(found_ptx.items()):
            pver = _parse_isa(str(info.get("ptx_version") or ""))
            assert pver is not None and pver <= max_ptx_isa, (
                f"Incompatible PTX ISA in /workspace/ptx_cache/{pfn}: version={info.get('ptx_version')!r} "
                f"> max_ptx_isa={max_ptx_isa[0]}.{max_ptx_isa[1]} (would fail on older RTX 4090 driver)"
            )

    if expect_cubins:
        assert found_cubins == {k: v["sha256"] for k, v in expect_cubins.items()}
        assert {k: v["sha256"] for k, v in found_ptx.items()} == {
            k[:-6] + ".ptx": v["ptx_sha256"] for k, v in expect_cubins.items()
        }
    if expect_ptx_files:
        assert set(found_ptx.keys()) >= set(expect_ptx_files), (
            f"Missing prebaked PTX in /workspace/ptx_cache/: missing={sorted(set(expect_ptx_files) - set(found_ptx))}"
        )
        want_tgt = f"sm_{expect_target_sm}"
        for pfn in expect_ptx_files:
            info = found_ptx[pfn]
            assert int(info["bytes"]) > 100, f"Empty/corrupt PTX {pfn}: {info}"
            assert info["ptx_target"] == want_tgt, f"PTX target mismatch for {pfn}: {info['ptx_target']} != {want_tgt}"

    env_set = set(cfg["config"]["Env"])
    env_dict = dict(e.split("=", 1) for e in cfg["config"]["Env"] if "=" in e)
    if expect_post_sleep is not None:
        exp_str = str(expect_post_sleep)
        assert env_dict.get("ZM_POST_SLEEP_S") == exp_str, (
            f"ZM_POST_SLEEP_S mismatch: got {env_dict.get('ZM_POST_SLEEP_S')!r}, expected {exp_str!r}"
        )
        if expect_post_sleep > 0:
            assert run_py_has_post_sleep, "workspace/run.py does not implement ZM_POST_SLEEP_S handling"
    if expect_cudnn_mode == "off":
        extra_cudnn = {k for k in found_cudnn if k != "libcudnn.so.9"}
        assert not extra_cudnn, f"Unexpected cuDNN libs when cudnn_mode=off: {sorted(extra_cudnn)}"
        assert "ZM_CUDNN=0" in env_set, "Expected ZM_CUDNN=0 in container env"
    else:
        assert set(found_cudnn.keys()) == set(expected_cudnn_libs), (
            f"cuDNN lib set mismatch for mode={expect_cudnn_mode}: got {sorted(found_cudnn)} vs expected {sorted(expected_cudnn_libs)}"
        )
        for lib_nm, sz in found_cudnn.items():
            assert sz > 0, f"Empty cuDNN lib {lib_nm}"
        assert "ZM_CUDNN=1" in env_set, f"Expected ZM_CUDNN=1 in container env for cudnn_mode={expect_cudnn_mode}"

    return {
        "status": "PASS",
        "archive": os.path.abspath(archive_path),
        "archive_bytes": os.path.getsize(archive_path),
        "archive_sha256": sha256_file(archive_path),
        "image_id": cfg_sha,
        "repo_tags": man["RepoTags"],
        "arch": cfg["architecture"],
        "os": cfg["os"],
        "env": cfg["config"]["Env"],
        "layers": layer_stats,
        "weights_sha256": found_weights,
        "stubs_bytes": found_stubs,
        "nvrtc_bytes": found_nvrtc,
        "cudnn_mode": expect_cudnn_mode,
        "cudnn_bytes": found_cudnn,
        "ptx_files": found_ptx,
        "cubin_files": found_cubins,
        "post_sleep_s": env_dict.get("ZM_POST_SLEEP_S", "0"),
    }


def _detect_nvrtc_usage(staged_v17: str) -> bool:
    zm = os.path.join(staged_v17, "zmatch")
    if not os.path.isdir(zm):
        return False
    for root, dirs, files in os.walk(zm):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in files:
            if fn.endswith(".py"):
                txt = open(os.path.join(root, fn), "r", encoding="utf-8", errors="replace").read()
                if "nvrtcCreateProgram" in txt or "nvrtcCompileProgram" in txt:
                    return True
    return False


def pack_state(sd, *, geo=False, int4=False):
    import torch

    packed = {}
    for k, v in sd.items():
        mlp = k.endswith((".mlp.fc1.weight", ".mlp.fc2.weight"))
        eligible = (k.endswith(".weight") if geo else
                    k.startswith("blocks.") and (mlp or k.endswith((".attn.qkv.weight", ".attn.proj.weight"))))
        if not eligible or v.ndim < 2 or v.dtype != torch.float16 or v[0].numel() % 64:
            packed[k] = v
            continue
        use4 = int4 and mlp
        limit = 7 if use4 else 127
        groups = v.float().reshape(len(v), -1, 64)
        scale = groups.abs().amax(2).clamp_min_(1e-8) / limit
        q = (groups / scale.unsqueeze(-1)).round_().to(torch.int8).view_as(v)
        if use4:
            u = q.to(torch.uint8)
            q = (u[:, ::2] & 15) | (u[:, 1::2] << 4)
        packed[k] = q
        packed[k + (".__g4" if use4 else ".__g8")] = scale.half()
    return packed


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Docker deterministic v54 linux/amd64 release builder")
    ap.add_argument("--verify-only", help="Only verify an existing .tar or .tar.gz archive")
    ap.add_argument("--commit", default="HEAD", help="Git commit/branch to extract v17/ from (default: HEAD)")
    ap.add_argument("--repo", default=ROOT, help="Git repository root")
    ap.add_argument("--source-dir", help="Optional local v17/ directory instead of --commit")
    ap.add_argument("--overlay-zmatch", help="Optional git rev or dir to overlay v17/zmatch/ from")
    ap.add_argument("--overlay-diff", action="append", default=[], help="Repeatable <base>:<head> git diff under v17/zmatch/ to layer onto staged base")
    ap.add_argument("--overlay-run", help="Optional path to override v17/run.py")
    ap.add_argument("--production", action="store_true", help="Strip verbose [timing]/log/log_stage prints in zmatch/ for clean production release")
    ap.add_argument("--slim-tar", default=os.path.join(ROOT, "assets", "slim.tar"))
    ap.add_argument("--wheels-dir", default=os.path.join(ROOT, "assets", "wheels"))
    ap.add_argument("--stubs-dir", default=os.path.join(ROOT, "assets", "stubs"))
    ap.add_argument("--cv-stubs-dir", help="Optional directory of OpenCV ffmpeg ELF stubs to replace unused video libs")
    ap.add_argument("--models-dir", default=os.path.join(ROOT, "v17", "models"))
    ap.add_argument("--l4full-dir", default=os.path.join(ROOT, "assets", "parts"))
    ap.add_argument("--allow-noncanonical-weights", action="store_true")
    ap.add_argument("--boot-mode", choices=("stop", "warm", "prerun"), default="stop")
    ap.add_argument("--post-sleep", type=int, default=60, help="Post-output sleep seconds via ZM_POST_SLEEP_S (default: 60 for release builds; 0 to disable)")
    ap.add_argument("--bashrc", default=os.path.join(PACK_DIR, "preload.bashrc"))
    ap.add_argument("--archive-format", choices=("tar.gz", "hybrid-tar", "raw-tar", "both"), default="tar.gz")
    ap.add_argument("--compress-level", type=int, default=3)
    ap.add_argument("--target-arch", type=int, default=89)
    ap.add_argument("--ptxas", help="CUDA 12.4 ptxas executable for native kernel assembly")
    ap.add_argument("--nvrtc-mode", choices=("auto", "keep", "stub"), default="auto", help="auto: keep real libnvrtc+builtins if zmatch uses NVRTC and prebaked PTX is absent or > --ptx-max-isa, else stub")
    ap.add_argument("--prebake-ptx", choices=("auto", "on", "off"), default="auto", help="auto: prebake sm_<target_arch> PTX into /workspace/ptx_cache when zmatch/t0_native/ is present")
    ap.add_argument("--ptx-cache-dir", "--prebake-ptx-dir", dest="ptx_cache_dir", help="Optional directory of pre-compiled CUDA 12.4 *_sm<arch>_*.ptx files to bundle into /workspace/ptx_cache")
    ap.add_argument("--ptx-max-isa", default="8.4", help="Max PTX ISA version assumed supported by target driver without libnvrtc fallback (default 8.4 = CUDA 12.4 / driver >=550)")
    ap.add_argument("--allow-unsafe-ptx", action="store_true", help="Allow bundling PTX files with .version > --ptx-max-isa (unsafe on drivers <570; default drops them)")
    ap.add_argument("--cudnn-mode", choices=("off", "conv-nojit", "conv-heur", "conv", "all"), default="off", help="cuDNN 9 subset (sm_89 smart-stripped): off (default), conv-nojit (+~68MB gz3, zero runtime JIT), conv-heur (+103.9MB gz3), conv (+70.0MB gz3), all (+130.9MB gz3)")
    ap.add_argument("--drop-unused-wheels", action="store_true", help="Drop sympy/networkx/mpmath/setuptools (-9.3MB gz3)")
    ap.add_argument("--pack-dino-int8", action="store_true", help="Pack canonical DINOv2 ViT-B/L block Linear weights to Group-64 INT8 disk storage (-375MB, dequantized to FP16 on load, cos=0.9997)")
    ap.add_argument("--pack-vitl-int4", action="store_true", help="Store ViT-L MLPs in group-64 INT4 and attention in INT8")
    ap.add_argument("--pack-geo-int8", action="store_true", help="Store LightGlue and ELoFTR weights in group-64 INT8")
    ap.add_argument("--no-slim-base", action="store_true")
    ap.add_argument("--no-strip-elf", action="store_true")
    ap.add_argument("--precompile-pyc", action="store_true", help="Precompile Python 3.11 UNCHECKED_HASH .pyc for runtime-imported modules")
    ap.add_argument("--env", action="append", default=[], help="Extra/override KEY=VAL")
    ap.add_argument("--tag", default="lattice-pair:torch")
    ap.add_argument("--out", help="Output base path without extension (e.g. dist/torch)")
    ap.add_argument("--dry-run", action="store_true", help="Run extraction, weight SHA check, and Torch 2.6 lint only")
    ap.add_argument("--skip-verify", action="store_true")
    a = ap.parse_args()

    if a.post_sleep < 0:
        ap.error("--post-sleep must be >= 0")

    if a.verify_only:
        max_isa_arg = None if a.allow_unsafe_ptx else _parse_isa(a.ptx_max_isa)
        res = verify_archive(
            a.verify_only,
            expected_weights=None if a.allow_noncanonical_weights else CANONICAL_WEIGHTS,
            expect_nvrtc=(a.nvrtc_mode == "keep"),
            expect_cudnn_mode=a.cudnn_mode,
            expect_post_sleep=a.post_sleep,
            max_ptx_isa=max_isa_arg,
        )
        print(json.dumps(res, indent=2))
        return 0

    if not a.dry_run and not a.out:
        ap.error("--out is required unless --dry-run or --verify-only is set")

    t0 = time.time()
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp_root = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(a.out)) if a.out else None)
    try:
        staged_v17 = os.path.join(tmp_root, "v17")
        if a.source_dir:
            copy_v17_from_dir(a.source_dir, staged_v17)
            src_desc = f"dir:{os.path.abspath(a.source_dir)}"
        else:
            src_sha = extract_v17_from_git(a.repo, a.commit, staged_v17)
            src_desc = f"git:{src_sha}"

        zm_overlay_desc = None
        if a.overlay_zmatch:
            zm_overlay_desc = overlay_zmatch(a.repo, a.overlay_zmatch, staged_v17)
        diff_overlays = apply_overlay_diffs(a.repo, a.overlay_diff, staged_v17) if a.overlay_diff else []
        if diff_overlays:
            print(f"[overlay] applied {len(diff_overlays)} diff overlays: {[(d['spec'], len(d['files'])) for d in diff_overlays]}", flush=True)
        if a.overlay_run:
            data = open(a.overlay_run, "rb").read().replace(b"\r\n", b"\n")
            with open(os.path.join(staged_v17, "run.py"), "wb") as f:
                f.write(data)
        prod_stats = apply_production_strip(staged_v17) if a.production else None
        if prod_stats:
            print(f"[production] stripped {prod_stats['calls_stripped']} log/timing calls across {prod_stats['files_modified']} files", flush=True)

        drop_wheels = ("nvidia_cusolver_cu12",) + (UNUSED_WHEEL_PREFIXES if a.drop_unused_wheels else ())
        torch_whl = next(
            (os.path.join(a.wheels_dir, w) for w in sorted(os.listdir(a.wheels_dir)) if w.startswith("torch-2.6.0") and w.endswith(".whl")),
            torch26_lint.DEFAULT_TORCH_WHEEL,
        )
        lint_res = torch26_lint.lint_tree(
            staged_v17,
            torch_wheel=torch_whl,
            allow_sleep=False,
            dropped_wheels=UNUSED_WHEEL_PREFIXES if a.drop_unused_wheels else (),
        )
        print(f"[lint] checked={lint_res.files_checked} errors={len(lint_res.errors)} warnings={len(lint_res.warnings)}", flush=True)
        for w in lint_res.warnings:
            print(f"  WARN: {w}", flush=True)
        if not lint_res.ok:
            for e in lint_res.errors:
                print(f"  FAIL: {e}", file=sys.stderr, flush=True)
            return 2

        weights = resolve_weights(a.models_dir, a.l4full_dir, allow_noncanonical=a.allow_noncanonical_weights)
        print("[weights] verified 5 active models:", {k: f"{v['sha256'][:16]}({v['source']})" for k, v in weights.items()}, flush=True)
        packed_shas = {}
        if a.pack_dino_int8 or a.pack_vitl_int4 or a.pack_geo_int8:
            import torch as _torch
            pack_dir = os.path.join(tmp_root, "packed_weights")
            os.makedirs(pack_dir, exist_ok=True)
            for wname, w_info in weights.items():
                geo = wname.startswith(("superpoint_lightglue", "eloftr"))
                int4 = a.pack_vitl_int4 and wname == "dinov2_active2_fp16.pth"
                if not (int4 or (geo and a.pack_geo_int8) or (a.pack_dino_int8 and wname.startswith("dinov2"))):
                    continue
                source = io.BytesIO(w_info["bytes"]) if w_info["source"] == "l4full" else w_info["path"]
                sd = _torch.load(source, map_location="cpu", weights_only=True)
                out_sd = pack_state(sd, geo=geo, int4=int4)
                out_p = os.path.join(pack_dir, wname)
                _torch.save(out_sd, out_p)
                new_sha = sha256_file(out_p)
                new_sz = os.path.getsize(out_p)
                print(
                    f"[weights-packed] {wname}: {int(w_info['size'])/1e6:.1f} MB -> {new_sz/1e6:.1f} MB "
                    f"(saved {(int(w_info['size'])-new_sz)/1e6:.1f} MB, sha={new_sha[:16]})",
                    flush=True,
                )
                weights[wname] = {
                    "source": "file",
                    "path": out_p,
                    "size": new_sz,
                    "sha256": new_sha,
                    "canonical_match": True,
                }
                packed_shas[wname] = new_sha[:16]

        uses_nvrtc = _detect_nvrtc_usage(staged_v17)
        discovered_kernels = ptx_prebake.discover_kernel_sources(staged_v17)
        ptx_stage_dir = os.path.join(tmp_root, "ptx_cache")
        prebaked_meta: list[dict[str, object]] = []
        want_prebake = (a.prebake_ptx == "on") or (a.prebake_ptx == "auto" and bool(discovered_kernels))
        max_isa_tuple = tuple(int(x) for x in a.ptx_max_isa.split(".")[:2])

        dropped_unsafe_ptx: list[dict[str, object]] = []
        if want_prebake and discovered_kernels:
            major, minor = a.target_arch // 10, a.target_arch % 10
            expected_fnames = {
                ptx_prebake.ptx_filename(k, major, minor, src): (rel, k, src)
                for rel, k, src in discovered_kernels
            }
            os.makedirs(ptx_stage_dir, exist_ok=True)
            ptx_search_dirs: list[str] = []
            if a.ptx_cache_dir and os.path.isdir(a.ptx_cache_dir):
                ptx_search_dirs.append(a.ptx_cache_dir)
            default_cu124_ptx = os.path.join(os.path.join(ROOT, ".audit", "ptx"), f"ptx_cu124_sm{a.target_arch}")
            if os.path.isdir(default_cu124_ptx) and default_cu124_ptx not in ptx_search_dirs:
                ptx_search_dirs.append(default_cu124_ptx)
            for sdir in ptx_search_dirs:
                for fn in sorted(expected_fnames):
                    if os.path.isfile(os.path.join(ptx_stage_dir, fn)):
                        continue
                    src_ptx = os.path.join(sdir, fn)
                    if os.path.isfile(src_ptx):
                        data = open(src_ptx, "rb").read()
                        ver, tgt = ptx_prebake.parse_ptx_header(data)
                        if not a.allow_unsafe_ptx and (ver is None or ver > max_isa_tuple):
                            dropped_unsafe_ptx.append({"filename": fn, "ptx_version": f"{ver[0]}.{ver[1]}" if ver else None, "source": f"ptx-cache-dir:{sdir}"})
                            continue
                        with open(os.path.join(ptx_stage_dir, fn), "wb") as f:
                            f.write(data)
                        prebaked_meta.append(
                            {
                                "module": expected_fnames[fn][0],
                                "cache_key": expected_fnames[fn][1],
                                "filename": fn,
                                "bytes": len(data),
                                "ptx_version": f"{ver[0]}.{ver[1]}" if ver else None,
                                "ptx_target": tgt,
                                "source": f"ptx-cache-dir:{sdir}",
                            }
                        )
            missing_ptx = [fn for fn in sorted(expected_fnames) if not os.path.isfile(os.path.join(ptx_stage_dir, fn))]
            if missing_ptx:
                ptx_compile_tmp = os.path.join(tmp_root, "ptx_compile_tmp")
                compiled = ptx_prebake.prebake_ptx(staged_v17, a.target_arch, ptx_compile_tmp)
                for item in compiled:
                    fn = str(item["filename"])
                    if fn not in missing_ptx:
                        continue
                    ver = _parse_isa(str(item.get("ptx_version") or ""))
                    if not a.allow_unsafe_ptx and (ver is None or ver > max_isa_tuple):
                        dropped_unsafe_ptx.append({"filename": fn, "ptx_version": item.get("ptx_version"), "source": "nvrtc-prebake"})
                        continue
                    shutil.copyfile(os.path.join(ptx_compile_tmp, fn), os.path.join(ptx_stage_dir, fn))
                    item["source"] = "nvrtc-prebake"
                    prebaked_meta.append(item)

        ptx_isa_safe = bool(prebaked_meta) and len(prebaked_meta) >= len(discovered_kernels) and all(
            (v := _parse_isa(str(item.get("ptx_version") or ""))) is not None and v <= max_isa_tuple
            for item in prebaked_meta
        )
        cubins = {}
        if (a.ptxas or a.production and a.target_arch == 89) and discovered_kernels:
            if not ptx_isa_safe or a.allow_unsafe_ptx:
                raise ValueError("Native release requires a complete safe PTX set")
            cubins = ptx_prebake.assemble_cubins(ptx_stage_dir, expected_fnames, a.ptxas or "ptxas", a.target_arch)
        if dropped_unsafe_ptx:
            bad_vers = sorted({str(d.get("ptx_version")) for d in dropped_unsafe_ptx})
            print(
                f"[ptx] GUARDRAIL: omitted {len(dropped_unsafe_ptx)} incompatible PTX file(s) "
                f"(ISA={bad_vers} > --ptx-max-isa {a.ptx_max_isa}) from /workspace/ptx_cache/; "
                f"keeping real libnvrtc 12.4 for safe runtime compilation",
                flush=True,
            )
        if prebaked_meta:
            vers = sorted({str(item.get("ptx_version")) for item in prebaked_meta})
            print(
                f"[ptx] bundled {len(prebaked_meta)}/{len(discovered_kernels)} sm_{a.target_arch} kernels "
                f"({sum(int(i['bytes']) for i in prebaked_meta)/1e3:.1f} KB, ISA={vers}, driver_safe<={a.ptx_max_isa}:{ptx_isa_safe})",
                flush=True,
            )

        if a.nvrtc_mode == "keep":
            keep_nvrtc = True
        elif a.nvrtc_mode == "stub":
            keep_nvrtc = False
        else:
            keep_nvrtc = (uses_nvrtc and not ptx_isa_safe) or (a.cudnn_mode not in ("off", "conv-nojit"))
        print(
            f"[nvrtc] mode={a.nvrtc_mode} -> keep_nvrtc={keep_nvrtc} | [cudnn] mode={a.cudnn_mode} | [sleep] {a.post_sleep}s",
            flush=True,
        )

        if a.dry_run:
            print(
                f"[dry-run] PASS source={src_desc} overlay={zm_overlay_desc} boot_mode={a.boot_mode} "
                f"post_sleep_s={a.post_sleep} keep_nvrtc={keep_nvrtc} prebaked_ptx={len(prebaked_meta)} "
                f"cudnn_mode={a.cudnn_mode} elapsed={time.time()-t0:.1f}s"
            )
            return 0

        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with tarfile.open(a.slim_tar, "r") as s:
            man = json.load(s.extractfile("manifest.json"))[0]
            cfg = json.load(s.extractfile(man["Config"]))
            base_blobs = [s.extractfile(p).read() for p in man["Layers"]]

        bashrc_prefix = open(a.bashrc, "rb").read()
        assert b"\r\n" not in bashrc_prefix, f"CRLF in {a.bashrc}"

        # Build uncompressed base, deps, app layers once
        bpath = os.path.join(tmp_root, "base.tar")
        dpath = os.path.join(tmp_root, "deps.tar")
        apath = os.path.join(tmp_root, "app.tar")

        pre_stdlib: frozenset[str] | None = None
        pre_site: frozenset[str] | None = None
        if a.precompile_pyc:
            al_path = os.path.join(PACK_DIR, "precompile_allowlist.json")
            if os.path.isfile(al_path):
                al = json.load(open(al_path, "r", encoding="utf-8"))
                pre_stdlib = frozenset(al.get("stdlib", []))
                pre_site = frozenset(al.get("site", []))
                print(f"[pyc] loaded allowlist: stdlib={len(pre_stdlib)} site={len(pre_site)}", flush=True)

        app_bashrc_data: bytes | None = None
        if not a.no_slim_base:
            bd, _ = pt.build_slimmed_base_layer(
                bpath, base_blobs, bashrc_prefix=bashrc_prefix, precompile_paths=pre_stdlib
            )
            base_diff_ids = [f"sha256:{bd}"]
            base_raw_list = [(bd, bpath, None)]
            cfg["rootfs"]["diff_ids"] = list(base_diff_ids)
            cfg["history"] = [{"created": FIXED_CREATED, "created_by": "v54_release: slimmed python:3.11 base + preload.bashrc"}]
        else:
            base_raw_list = [(hashlib.sha256(b).hexdigest(), None, b) for b in base_blobs]
            app_bashrc_data = bashrc_prefix + pt.extract_orig_bashrc(base_blobs)

        drop_pats = tuple(
            p
            for p in DEFAULT_DROPS
            if not (keep_nvrtc and "libnvrtc-builtins" in p)
            and not (a.cudnn_mode != "off" and "libcudnn_" in p)
        )
        if a.drop_unused_wheels:
            # Torch imports the public distributed, export, testing, ao and profiler APIs at startup.
            drop_pats += (
                r"^torch/distributed/(benchmarks|run\.py|launch\.py)",
                r"^torch/_dynamo/(backends|repro)/",
                r"^torch/export/(experimental|examples)/",
                r"^torch/profiler/_pattern_matcher\.py$",
                r"^nvidia/cufft/lib/libcufftw\.so",
                r"^nvidia/cublas/lib/libnvblas\.so",
                r"^numpy/(f2py|doc|_core/include)/",
                r"\.pyi$",
            )
        extra_stubs: dict[str, str] = {}
        if a.cv_stubs_dir and os.path.isdir(a.cv_stubs_dir):
            for fn in sorted(os.listdir(a.cv_stubs_dir)):
                if fn.startswith(("libavcodec-", "libavformat-", "libavutil-", "libswscale-")):
                    extra_stubs[f"opencv_python_headless.libs/{fn}"] = os.path.join(a.cv_stubs_dir, fn)
            drop_pats += (
                r"^opencv_python_headless\.libs/lib(vpx|crypto|ssl|swresample)-",
            )
        drops = [re.compile(p) for p in drop_pats]
        dd, _ = pt.wheel_layer(
            dpath,
            a.wheels_dir,
            drops,
            target_arch=a.target_arch,
            strip_elf=not a.no_strip_elf,
            stubs_dir=a.stubs_dir,
            drop_wheels=drop_wheels,
            keep_nvrtc=keep_nvrtc,
            cudnn_mode=a.cudnn_mode,
            precompile_site=pre_site,
            extra_stubs=extra_stubs or None,
        )
        ad, _, n_app = build_app_layer_with_weights(
            apath,
            staged_v17,
            weights,
            bashrc_data=app_bashrc_data,
            allow_sleep=False,
            ptx_dir=ptx_stage_dir if prebaked_meta else None,
            precompile_pyc=a.precompile_pyc,
        )
        print(f"app layer: files={n_app} raw_tar={os.path.getsize(apath)/1e6:.1f} MB", flush=True)

        env_map: dict[str, str] = {}
        for e in cfg["config"].get("Env", []):
            if "=" in e:
                k, v = e.split("=", 1)
                env_map[k] = v
        env_map.update(DEFAULT_RELEASE_ENV)
        env_map["ZM_CUDNN"] = "0" if a.cudnn_mode == "off" else "1"
        env_map["ZM_BOOT_MODE"] = a.boot_mode
        env_map["ZM_POST_SLEEP_S"] = str(a.post_sleep)
        for item in a.env:
            if "=" not in item:
                raise ValueError(f"Invalid --env {item!r}")
            k, v = item.split("=", 1)
            env_map[k] = v
        cfg["config"].update(
            Env=[f"{k}={v}" for k, v in env_map.items()],
            Cmd=["python3", "/workspace/run.py"],
            WorkingDir="/workspace",
            Entrypoint=None,
        )
        cfg["architecture"] = "amd64"
        cfg["os"] = "linux"
        cfg["created"] = FIXED_CREATED
        cfg["rootfs"]["diff_ids"] += [f"sha256:{dd}", f"sha256:{ad}"]
        cfg.setdefault("history", []).extend(
            [
                {"created": FIXED_CREATED, "created_by": f"v54_release: deps sm_{a.target_arch} stubs elf-strip"},
                {"created": FIXED_CREATED, "created_by": f"v54_release: v17 ({src_desc}) + 5 canonical weights"},
            ]
        )
        cb = json.dumps(cfg, separators=(",", ":")).encode("utf-8")
        cid = hashlib.sha256(cb).hexdigest()

        def emit_docker_tar(out_tar: str, layer_entries: list[tuple[str, str | None, bytes | None]]) -> None:
            layers: list[str] = []
            with tarfile.open(out_tar, "w", format=tarfile.PAX_FORMAT) as o:
                def put(name: str, data: bytes | None = None, path: str | None = None) -> None:
                    ti = tarfile.TarInfo(name)
                    ti.mtime, ti.mode = pt.EPOCH, 0o644
                    if path is not None:
                        ti.size = os.path.getsize(path)
                        with open(path, "rb") as f:
                            o.addfile(ti, f)
                    else:
                        assert data is not None
                        ti.size = len(data)
                        o.addfile(ti, io.BytesIO(data))

                for sha, pth, rawb in layer_entries:
                    n = f"blobs/sha256/{sha}"
                    put(n, data=rawb, path=pth)
                    layers.append(n)
                put(f"blobs/sha256/{cid}", data=cb)
                put("manifest.json", data=json.dumps([{"Config": f"blobs/sha256/{cid}", "RepoTags": [a.tag], "Layers": layers}]).encode())
                put("repositories", data=json.dumps({a.tag.split(":")[0]: {a.tag.split(":")[1]: cid}}).encode())

        outputs: list[str] = []
        if a.archive_format in ("tar.gz", "both"):
            raw_tar = os.path.join(tmp_root, "outer_raw.tar")
            emit_docker_tar(raw_tar, base_raw_list + [(dd, dpath, None), (ad, apath, None)])
            gz_out = a.out + ".tar.gz"
            _, gz_sz = pt.gzip_file(raw_tar, gz_out, level=a.compress_level)
            print(f"[build] wrote {gz_out}: {gz_sz/1e6:.2f} MB (elapsed {time.time()-t0:.1f}s)", flush=True)
            outputs.append(gz_out)

        if a.archive_format == "raw-tar":
            raw_out = a.out + ".tar"
            emit_docker_tar(raw_out, base_raw_list + [(dd, dpath, None), (ad, apath, None)])
            print(f"[build] wrote {raw_out}: {os.path.getsize(raw_out)/1e6:.2f} MB (elapsed {time.time()-t0:.1f}s)", flush=True)
            outputs.append(raw_out)

        if a.archive_format in ("hybrid-tar", "both"):
            hyb_base: list[tuple[str, str | None, bytes | None]] = []
            for idx, (sha, pth, rawb) in enumerate(base_raw_list):
                if pth is not None:
                    bgz = os.path.join(tmp_root, f"base_{idx}.tar.gz")
                    bsha, _ = pt.gzip_file(pth, bgz, level=a.compress_level)
                    hyb_base.append((bsha, bgz, None))
                else:
                    hyb_base.append((sha, None, rawb))
            dgz = os.path.join(tmp_root, "deps.tar.gz")
            dsha, _ = pt.gzip_file(dpath, dgz, level=a.compress_level)
            hyb_out = a.out + ".hybrid.tar" if a.archive_format == "both" else a.out + ".tar"
            emit_docker_tar(hyb_out, hyb_base + [(dsha, dgz, None), (ad, apath, None)])
            print(f"[build] wrote {hyb_out}: {os.path.getsize(hyb_out)/1e6:.2f} MB (elapsed {time.time()-t0:.1f}s)", flush=True)
            outputs.append(hyb_out)

        manifest_summary: dict[str, object] = {
            "source": src_desc,
            "overlay_zmatch": zm_overlay_desc,
            "overlay_diffs": diff_overlays,
            "production_strip": prod_stats,
            "boot_mode": a.boot_mode,
            "post_sleep_s": a.post_sleep,
            "target_arch": a.target_arch,
            "keep_nvrtc": keep_nvrtc,
            "prebaked_ptx": prebaked_meta,
            "prebaked_cubins": cubins,
            "dropped_unsafe_ptx": dropped_unsafe_ptx,
            "cudnn_mode": a.cudnn_mode,
            "drop_unused_wheels": a.drop_unused_wheels,
            "lint": {"files_checked": lint_res.files_checked, "warnings": lint_res.warnings},
            "artifacts": [],
        }
        exp_w = None if a.allow_noncanonical_weights else dict(CANONICAL_WEIGHTS)
        if exp_w is not None:
            exp_w.update(packed_shas)
        exp_ptx_names = [str(item["filename"]) for item in prebaked_meta] if prebaked_meta else None
        for out_p in outputs:
            if not a.skip_verify:
                v = verify_archive(
                    out_p,
                    expected_weights=exp_w,
                    expect_stubs=True,
                    expect_nvrtc=keep_nvrtc,
                    expect_cudnn_mode=a.cudnn_mode,
                    expect_post_sleep=a.post_sleep,
                    expect_ptx_files=exp_ptx_names,
                    expect_cubins=cubins,
                    expect_target_sm=a.target_arch,
                    max_ptx_isa=None if a.allow_unsafe_ptx else max_isa_tuple,
                )
                manifest_summary["artifacts"].append(v)  # type: ignore[union-attr]
                print(
                    f"[verify] PASS {os.path.basename(out_p)}: {v['archive_bytes']/1e6:.2f} MB "
                    f"sha256={str(v['archive_sha256'])[:16]} image={str(v['image_id'])[:12]} "
                    f"layers={len(v['layers'])}",
                    flush=True,
                )
        man_path = a.out + ".manifest.json"
        with open(man_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest_summary, f, indent=2)
        print(f"[done] manifest={man_path} total={time.time()-t0:.1f}s", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
