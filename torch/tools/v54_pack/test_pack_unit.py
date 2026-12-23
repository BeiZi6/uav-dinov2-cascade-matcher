from __future__ import annotations

import gzip
import json
import os
import sys
import tarfile
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pack_torch as pt  # noqa: E402


def test_fatbin_and_elf() -> None:
    targets = [
        (os.path.join(ROOT, "assets", "wheels", "torch-2.6.0-cp311-cp311-manylinux1_x86_64.whl"), "torch/lib/libtorch_cuda.so", [86]),
        (os.path.join(ROOT, "assets", "wheels", "nvidia_cublas_cu12-12.4.5.8-py3-none-manylinux2014_x86_64.whl"), "nvidia/cublas/lib/libcublas.so.12", [80, 86]),
        (os.path.join(ROOT, "assets", "wheels", "nvidia_cublas_cu12-12.4.5.8-py3-none-manylinux2014_x86_64.whl"), "nvidia/cublas/lib/libcublasLt.so.12", [80, 86, 89]),
    ]
    for whl, mem, exp_arches in targets:
        with zipfile.ZipFile(whl) as z:
            raw = z.read(mem)
        d1, zfb = pt.strip_fatbin_target(raw, 89)
        d2, zelf = pt.strip_elf_nonalloc(d1)
        assert len(d2) == len(raw), f"Length changed for {mem}"
        kept_arches: set[int] = set()
        for items in pt.fatbin_containers(raw):
            c80s = [a for _, _, k, a in items if k == 2 and a in (80, 86, 89)]
            if not c80s:
                continue
            want = max(c80s)
            kept_arches.add(want)
            for off, sz, k, a in items:
                if k == 2 and a == want:
                    assert d2[off : off + sz] == raw[off : off + sz], f"Corrupted kept arch {want} in {mem}"
                elif k == 2:
                    assert d2[off : off + sz] == bytes(sz), f"Failed to zero arch {a} in {mem}"
        assert sorted(kept_arches) == exp_arches, f"{mem}: kept {sorted(kept_arches)} != {exp_arches}"
        g_after = len(gzip.compress(d2, 3))
        print(
            f"PASS {mem}: kept={sorted(kept_arches)} fb_zero={zfb/1e6:.2f}MB "
            f"elf_zero={zelf/1e6:.2f}MB gz3={g_after/1e6:.2f}MB",
            flush=True,
        )


def test_slim_base_and_bashrc() -> None:
    with tarfile.open(os.path.join(ROOT, "assets", "slim.tar"), "r") as s:
        man = json.load(s.extractfile("manifest.json"))[0]
        blobs = [s.extractfile(p).read() for p in man["Layers"]]
    stop_b = open(os.path.join(ROOT, "v16", "min", "stop.bashrc"), "rb").read()
    with tempfile.TemporaryDirectory() as td:
        bp = os.path.join(td, "base.tar")
        _sha, sz = pt.build_slimmed_base_layer(bp, blobs, bashrc_prefix=stop_b)
        with tarfile.open(bp, "r") as t:
            names = set(t.getnames())
            rc = t.extractfile("etc/bash.bashrc").read()
            assert b"\r\n" not in rc, "CRLF in etc/bash.bashrc"
            assert b"trap 'exit 0' TERM; set +o emacs +o vi" in rc, "Missing stop trap"
            assert "usr/local/bin/python3.11" in names, "Missing python3.11"
            assert "usr/bin/bash" in names or "bin/bash" in names, "Missing bash"
            assert "usr/sbin/ldconfig" in names or "sbin/ldconfig" in names, "Missing ldconfig"
            assert not any(n.startswith("var/lib/dpkg/") for n in names), "dpkg not stripped"
            assert not any(n.startswith("usr/bin/perl") for n in names), "perl not stripped"
        _gsha, gz_sz = pt.gzip_file(bp, bp + ".gz", level=3)
        print(f"PASS slimmed base: raw={sz/1e6:.2f}MB gz3={gz_sz/1e6:.2f}MB bashrc_len={len(rc)}", flush=True)


def test_sleep_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "bad_app")
        os.makedirs(bad)
        with open(os.path.join(bad, "run.py"), "w", encoding="utf-8") as f:
            f.write("import time\ntime.sleep(60)\n")
        try:
            pt.app_layer(os.path.join(td, "a.tar"), bad, allow_sleep=False)
            raise AssertionError("Expected sleep guard to fire")
        except RuntimeError as e:
            assert "time.sleep(60)" in str(e)
        print("PASS sleep(60) guard blocks accidental sandbag", flush=True)

    run_py = open(os.path.join(ROOT, "v17", "run.py"), "rb").read()
    assert b"time.sleep(60)" not in run_py, "v17/run.py contains time.sleep(60)!"
    print("PASS v17/run.py has zero time.sleep(60)", flush=True)


if __name__ == "__main__":
    test_fatbin_and_elf()
    test_slim_base_and_bashrc()
    test_sleep_guard()
    print("ALL UNIT P-1 TESTS PASSED")
