from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

PACK_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(PACK_DIR))
sys.path.insert(0, PACK_DIR)

import build_v54_release as br  # noqa: E402
import torch26_lint  # noqa: E402


def test_lint_negative_cases() -> None:
    cases = [
        ("run.py", "import time\ntime.sleep(60)\n", "time.sleep(60)"),
        ("zmatch/foo.py", "import torch\nx = torch.linalg.norm(torch.zeros(2))\n", "libtorch_cuda_linalg"),
        ("zmatch/foo.py", "import torch\nf = torch.compile(lambda x: x)\n", "_inductor"),
        ("zmatch/foo.py", "import torch\nd = torch.float8_e8m0fnu\n", "PyTorch >= 2.7"),
        ("zmatch/foo.py", "import torch.nonexistent_mod_214\n", "does not exist in torch 2.6.0"),
        ("zmatch/foo.py", "import torch.nn.functional as F\nF.fake_op_214(None)\n", "not found in torch 2.6.0"),
        ("zmatch/cpu_verify.py", "import torch\n", "fork-unsafe"),
        ("zmatch/foo.py", "import sympy\n", "dropped wheel"),
    ]
    for rel, code, exp in cases:
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(code.encode("utf-8"))
            res = torch26_lint.lint_tree(td, dropped_wheels=("sympy-",))
            assert not res.ok, f"Expected lint failure for {rel} ({exp})"
            assert any(exp in e for e in res.errors), f"Expected {exp!r} in {res.errors}"
    print(f"PASS torch26_lint caught all {len(cases)} negative cases", flush=True)


def test_dry_run_real_assets() -> None:
    cmd = [
        sys.executable,
        os.path.join(PACK_DIR, "build_v54_release.py"),
        "--commit",
        "HEAD",
        "--boot-mode",
        "prerun",
        "--drop-unused-wheels",
        "--dry-run",
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    assert "[lint]" in r.stdout and "errors=0" in r.stdout, r.stdout
    assert "c73bd8d924c63e80(l4full)" in r.stdout, r.stdout
    assert "acaac0e4a9074ef9(l4full)" in r.stdout, r.stdout
    assert "664e013ac3a48d6b(file)" in r.stdout, r.stdout
    assert "[dry-run] PASS" in r.stdout, r.stdout
    print("PASS dry-run on HEAD + canonical 5-weight SHA-256 verification + Torch 2.6 lint", flush=True)


def test_deterministic_e2e_synthetic() -> None:
    """Build twice with synthetic mini-wheels & weights to prove bit-exact determinism & verify_archive()."""
    with tempfile.TemporaryDirectory() as td:
        wheels = os.path.join(td, "wheels")
        models = os.path.join(td, "models")
        stubs = os.path.join(ROOT, "assets", "stubs")
        os.makedirs(wheels)
        os.makedirs(models)

        # Mini wheel containing all 8 stub paths + libnvrtc-builtins + all 8 cuDNN .so libs
        whl_path = os.path.join(wheels, "fake_cuda-1.0-py3-none-any.whl")
        with zipfile.ZipFile(whl_path, "w") as z:
            for rel_so in br.pt.DEFAULT_STUB_MAP:
                z.writestr(rel_so, b"\x7fELF" + b"\x00" * 200000)
            z.writestr("nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.12.4", b"\x7fELF" + b"\x00" * 150000)
            for cudnn_so in sorted(br.pt.CUDNN_KEEP_LIBS["all"]):
                z.writestr(f"nvidia/cudnn/lib/{cudnn_so}", b"\x7fELF" + b"\x00" * 50000)
            z.writestr("dummy_pkg/__init__.py", b"x = 1\n")

        # Mini dummy weights
        for name in br.CANONICAL_WEIGHTS:
            with open(os.path.join(models, name), "wb") as f:
                f.write(f"dummy-weight-{name}".encode("utf-8") * 1024)

        out1 = os.path.join(td, "rel1")
        out2 = os.path.join(td, "rel2")
        for out_p in (out1, out2):
            cmd = [
                sys.executable,
                os.path.join(PACK_DIR, "build_v54_release.py"),
                "--commit",
                "HEAD",
                "--wheels-dir",
                wheels,
                "--models-dir",
                models,
                "--l4full-dir",
                os.path.join(td, "none"),
                "--stubs-dir",
                stubs,
                "--allow-noncanonical-weights",
                "--boot-mode",
                "prerun",
                "--archive-format",
                "both",
                "--tag",
                "lattice-pair:torch-test",
                "--out",
                out_p,
            ]
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)

        gz1, gz2 = br.sha256_file(out1 + ".tar.gz"), br.sha256_file(out2 + ".tar.gz")
        hy1, hy2 = br.sha256_file(out1 + ".hybrid.tar"), br.sha256_file(out2 + ".hybrid.tar")
        assert gz1 == gz2, f"Non-deterministic tar.gz: {gz1} != {gz2}"
        assert hy1 == hy2, f"Non-deterministic hybrid.tar: {hy1} != {hy2}"
        # Verify default --post-sleep 60 in emitted manifest + mismatch rejection
        m1 = br.json.loads(open(out1 + ".manifest.json", encoding="utf-8").read())
        assert m1["post_sleep_s"] == 60 and m1["artifacts"][0]["post_sleep_s"] == "60"
        assert "ZM_POST_SLEEP_S=60" in m1["artifacts"][0]["env"]
        try:
            br.verify_archive(out1 + ".tar.gz", expected_weights=None, expect_post_sleep=0)
            raise AssertionError("Expected verify_archive to reject post-sleep mismatch")
        except AssertionError as e:
            assert "ZM_POST_SLEEP_S mismatch" in str(e)
        print(f"PASS bit-exact deterministic build (default ZM_POST_SLEEP_S=60 verified): tar.gz={gz1[:16]} hybrid.tar={hy1[:16]}", flush=True)

        # Also test --nvrtc-mode auto with overlay of 2e531b8 (pre-prebake t0_native/nvrtc_loader.py)
        out_nvrtc = os.path.join(td, "rel_nvrtc")
        cmd_nv = [
            sys.executable,
            os.path.join(PACK_DIR, "build_v54_release.py"),
            "--commit",
            "HEAD",
            "--overlay-zmatch",
            "2e531b8",
            "--prebake-ptx",
            "off",
            "--wheels-dir",
            wheels,
            "--models-dir",
            models,
            "--l4full-dir",
            os.path.join(td, "none"),
            "--stubs-dir",
            stubs,
            "--allow-noncanonical-weights",
            "--nvrtc-mode",
            "auto",
            "--archive-format",
            "tar.gz",
            "--tag",
            "lattice-pair:torch-nvrtc",
            "--out",
            out_nvrtc,
        ]
        r_nv = subprocess.run(cmd_nv, cwd=ROOT, check=True, capture_output=True, text=True)
        assert "keep_nvrtc=True" in r_nv.stdout, r_nv.stdout
        assert "[verify] PASS" in r_nv.stdout, r_nv.stdout
        print("PASS --nvrtc-mode auto (prebake off) detected t0_native -> kept real libnvrtc + builtins + verified", flush=True)

        # Test d63adbd with --prebake-ptx auto:
        # 1) Default safe guardrail drops any local .version > 8.4 PTX and keeps libnvrtc.so.12
        out_safe = os.path.join(td, "rel_d63_safe")
        cmd_safe = [
            sys.executable,
            os.path.join(PACK_DIR, "build_v54_release.py"),
            "--commit",
            "HEAD",
            "--overlay-zmatch",
            "d63adbd",
            "--prebake-ptx",
            "auto",
            "--nvrtc-mode",
            "auto",
            "--wheels-dir",
            wheels,
            "--models-dir",
            models,
            "--l4full-dir",
            os.path.join(td, "none"),
            "--stubs-dir",
            stubs,
            "--allow-noncanonical-weights",
            "--archive-format",
            "hybrid-tar",
            "--tag",
            "lattice-pair:torch-ptx-safe",
            "--out",
            out_safe,
        ]
        r_safe = subprocess.run(cmd_safe, cwd=ROOT, check=True, capture_output=True, text=True)
        assert "[verify] PASS" in r_safe.stdout, r_safe.stdout
        assert "keep_nvrtc=True" in r_safe.stdout, r_safe.stdout
        assert "GUARDRAIL: omitted" in r_safe.stdout, r_safe.stdout
        m_safe = br.json.loads(open(out_safe + ".manifest.json", encoding="utf-8").read())
        assert len(m_safe["dropped_unsafe_ptx"]) >= 2, m_safe["dropped_unsafe_ptx"]
        # Every bundled PTX must be <= 8.4
        for pfn, pinfo in m_safe["artifacts"][0]["ptx_files"].items():
            pver = br._parse_isa(pinfo["ptx_version"])
            assert pver is not None and pver <= (8, 4), (pfn, pinfo)

        # 2) Explicit --allow-unsafe-ptx bundles all 3, and verify_archive(max_ptx_isa=(8, 4)) MUST reject it!
        out_unsafe = os.path.join(td, "rel_d63_unsafe")
        cmd_unsafe = cmd_safe[:-4] + ["--allow-unsafe-ptx", "--tag", "lattice-pair:torch-ptx-unsafe", "--out", out_unsafe]
        r_unsafe = subprocess.run(cmd_unsafe, cwd=ROOT, check=True, capture_output=True, text=True)
        assert "[verify] PASS" in r_unsafe.stdout, r_unsafe.stdout
        m_ptx = br.json.loads(open(out_unsafe + ".manifest.json", encoding="utf-8").read())
        ptx_map = m_ptx["artifacts"][0]["ptx_files"]
        assert len(ptx_map) == 3, f"Expected 3 prebaked PTX files, got {ptx_map}"
        assert all(k.startswith(("gjpeg_batch_420_v2_sm89_", "tier0b_verify_v4_sm89_", "zncc_fused_2d_v2_sm89_")) for k in ptx_map)
        rejected = False
        try:
            br.verify_archive(out_unsafe + ".tar", expected_weights=None, expect_nvrtc=True, max_ptx_isa=(8, 4))
        except AssertionError as exc:
            rejected = "Incompatible PTX ISA" in str(exc)
        assert rejected, "verify_archive(max_ptx_isa=(8, 4)) failed to reject .version 8.7 PTX!"
        print("PASS d63adbd PTX ISA<=8.4 guardrail: drops >8.4 by default & verify_archive() rejects >8.4", flush=True)

        # Test --prebake-ptx-dir with CUDA 12.4 (.version 8.4) PTX -> --nvrtc-mode auto automatically stubs libnvrtc!
        cu124_ptx_dir = os.path.join(td, "ptx_cu124_sm89")
        os.makedirs(cu124_ptx_dir)
        for pfn in m_ptx["artifacts"][0]["ptx_files"]:
            with open(os.path.join(cu124_ptx_dir, pfn), "wb") as f:
                f.write(b"// CUDA 12.4 synthetic PTX\n.version 8.4\n.target sm_89\n.address_size 64\n" + b" " * 128)
        out_cu124 = os.path.join(td, "rel_cu124_auto")
        cmd_cu124 = [
            sys.executable,
            os.path.join(PACK_DIR, "build_v54_release.py"),
            "--commit",
            "HEAD",
            "--overlay-zmatch",
            "d63adbd",
            "--prebake-ptx",
            "auto",
            "--prebake-ptx-dir",
            cu124_ptx_dir,
            "--nvrtc-mode",
            "auto",
            "--wheels-dir",
            wheels,
            "--models-dir",
            models,
            "--l4full-dir",
            os.path.join(td, "none"),
            "--stubs-dir",
            stubs,
            "--allow-noncanonical-weights",
            "--archive-format",
            "tar.gz",
            "--tag",
            "lattice-pair:torch-cu124-ptx",
            "--out",
            out_cu124,
        ]
        r_cu124 = subprocess.run(cmd_cu124, cwd=ROOT, check=True, capture_output=True, text=True)
        assert "driver_safe<=8.4:True" in r_cu124.stdout, r_cu124.stdout
        assert "keep_nvrtc=False" in r_cu124.stdout, r_cu124.stdout
        assert "[verify] PASS" in r_cu124.stdout, r_cu124.stdout
        print("PASS --prebake-ptx-dir CUDA 12.4 (.version 8.4) -> --nvrtc-mode auto stubbed libnvrtc (-25.9MB gz3)", flush=True)

        # Test all cuDNN modes (conv, conv-heur, all) with hybrid-tar format + verify_archive()
        for cmode in ("conv", "conv-heur", "all"):
            out_cd = os.path.join(td, f"rel_cudnn_{cmode}")
            cmd_cd = [
                sys.executable,
                os.path.join(PACK_DIR, "build_v54_release.py"),
                "--commit",
                "HEAD",
                "--wheels-dir",
                wheels,
                "--models-dir",
                models,
                "--l4full-dir",
                os.path.join(td, "none"),
                "--stubs-dir",
                stubs,
                "--allow-noncanonical-weights",
                "--cudnn-mode",
                cmode,
                "--post-sleep",
                "0" if cmode == "conv" else "60",
                "--archive-format",
                "hybrid-tar",
                "--tag",
                f"lattice-pair:torch-cudnn-{cmode}",
                "--out",
                out_cd,
            ]
            r_cd = subprocess.run(cmd_cd, cwd=ROOT, check=True, capture_output=True, text=True)
            assert "[verify] PASS" in r_cd.stdout, r_cd.stdout
            man_data = br.json.loads(open(out_cd + ".manifest.json", encoding="utf-8").read())
            art = man_data["artifacts"][0]
            assert art["cudnn_mode"] == cmode
            assert set(art["cudnn_bytes"].keys()) == set(br.pt.CUDNN_KEEP_LIBS[cmode])
            assert "ZM_CUDNN=1" in art["env"]
            exp_ps = "0" if cmode == "conv" else "60"
            assert art["post_sleep_s"] == exp_ps and f"ZM_POST_SLEEP_S={exp_ps}" in art["env"]
            assert art["layers"][1]["is_gz"] is True and art["layers"][2]["is_gz"] is False
        print("PASS --cudnn-mode conv|conv-heur|all + --post-sleep 0|60 with hybrid-tar + verify_archive()", flush=True)


if __name__ == "__main__":
    test_lint_negative_cases()
    test_dry_run_real_assets()
    test_deterministic_e2e_synthetic()
    print("ALL UNIT P-3 TESTS PASSED")
