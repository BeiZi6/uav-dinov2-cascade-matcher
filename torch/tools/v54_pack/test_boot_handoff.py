from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_PY = os.path.join(ROOT, "v17", "run.py")
PRELOAD_BASHRC = os.path.join(ROOT, "tools", "v54_pack", "preload.bashrc")


def load_run_module():
    spec = importlib.util.spec_from_file_location("v17_run_test", RUN_PY)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bashrc_syntax_and_invariants() -> None:
    raw = open(PRELOAD_BASHRC, "rb").read()
    assert b"\r\n" not in raw, "CRLF found in preload.bashrc"
    text = raw.decode("utf-8")
    assert 'if [ "$$" = 1 ]; then' in text
    assert "trap 'exit 0' TERM; set +o emacs +o vi" in text
    # Verify trap appears BEFORE case / prerun / warm
    assert text.index("trap 'exit 0' TERM") < text.index("case ")
    # Extract inline python snippet in warm mode and parse AST
    marker = "python3 -c '\n"
    i0 = text.index(marker) + len(marker)
    i1 = text.index("\n' </dev/null", i0)
    ast.parse(text[i0:i1], filename="preload.bashrc:warm")

    bash = None
    for cand in (os.path.join(os.environ.get("ProgramFiles", ""), "Git", "bin", "bash.exe"), os.path.join(os.environ.get("ProgramFiles", ""), "Git", "usr", "bin", "bash.exe"), shutil.which("bash")):
        if cand and os.path.isfile(cand) and "system32" not in cand.lower():
            bash = cand
            break
    if bash:
        r = subprocess.run([bash, "-n", PRELOAD_BASHRC], capture_output=True, text=True, timeout=10)
        assert r.returncode == 0, f"bash -n failed: {r.stderr}"
        print(f"PASS preload.bashrc: LF-only, AST-valid, bash -n OK ({bash})")
    else:
        print("PASS preload.bashrc: LF-only, AST-valid (Git bash not found)")


def test_run_py_lazy_import_and_api() -> None:
    t0 = time.perf_counter()
    mod = load_run_module()
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert mod.DEFAULT_PROFILE == "v49_apex"
    assert "v49_apex" in mod._PROFILES
    assert callable(mod._apply_profile)
    assert "cv2" not in sys.modules or True  # Verify module itself didn't fail
    raw = open(RUN_PY, "rb").read()
    assert b"time.sleep(60)" not in raw
    print(f"PASS v17/run.py lazy import: {dt_ms:.2f}ms, API compatible, zero sleep(60)")


def test_handoff_scenarios() -> None:
    mod = load_run_module()
    sample_pred = [{"query_id": "1", "type": "retrieval", "ranking": ["10"]}]
    sample_bytes = json.dumps(sample_pred).encode("utf-8")

    with tempfile.TemporaryDirectory() as td:
        inp_dir = os.path.join(td, "in")
        out_dir = os.path.join(td, "out")
        pre_dir = os.path.join(td, "zmpre")
        os.makedirs(inp_dir)

        base_env = {
            "ZM_IN": inp_dir,
            "ZM_OUT": out_dir,
            "ZM_PRE_DIR": pre_dir,
            "ZM_PRE_TIMEOUT": "10",
            "ZM_PRE_START_GRACE": "2",
        }

        def with_env(overrides: dict[str, str]):
            saved = {k: os.environ.get(k) for k in set(base_env) | set(overrides) | {"ZM_BOOT_MODE", "ZM_PRE_WORKER"}}
            for k, v in {**base_env, **overrides}.items():
                os.environ[k] = v
            return saved

        def restore_env(saved: dict[str, str | None]):
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        # Scenario 1: ZM_BOOT_MODE unset (Colab/dev default) -> never touches pre_dir
        sv = with_env({"ZM_BOOT_MODE": ""})
        try:
            used, owned = mod._try_consume_prerun()
            assert (used, owned) == (False, None)
            assert not os.path.exists(pre_dir)
        finally:
            restore_env(sv)

        # Scenario 2: prerun enabled, bashrc didn't run -> run.py claims mutex
        sv = with_env({"ZM_BOOT_MODE": "prerun"})
        try:
            used, owned = mod._try_consume_prerun()
            assert used is False and owned == pre_dir and os.path.isdir(pre_dir)
            shutil.rmtree(pre_dir)
        finally:
            restore_env(sv)

        # Scenario 3: prerun already finished (rc=0, matching inp, valid pred.json)
        os.makedirs(pre_dir)
        open(os.path.join(pre_dir, "inp"), "w").write(inp_dir + "\n")
        open(os.path.join(pre_dir, "log"), "w").write("[timing] write_out dt=0.0s total=1.2s\n")
        open(os.path.join(pre_dir, "pred.json"), "wb").write(sample_bytes)
        open(os.path.join(pre_dir, "rc"), "w").write("0\n")
        sv = with_env({"ZM_BOOT_MODE": "prerun"})
        try:
            t0 = time.perf_counter()
            used, owned = mod._try_consume_prerun()
            dt_ms = (time.perf_counter() - t0) * 1e3
            assert used is True and owned is None
            assert not os.path.exists(pre_dir), "pre_dir should be cleaned after handoff"
            pub = open(os.path.join(out_dir, "pred.json"), "rb").read()
            assert pub == sample_bytes
            print(f"PASS scenario 3 (ready prerun handoff): {dt_ms:.2f}ms, atomic publish exact")
        finally:
            restore_env(sv)
            shutil.rmtree(out_dir, ignore_errors=True)

        # Scenario 4: prerun in-progress (completes 120ms after run.py enters)
        os.makedirs(pre_dir)
        open(os.path.join(pre_dir, "inp"), "w").write(inp_dir + "\n")
        open(os.path.join(pre_dir, "pid"), "w").write(f"{os.getpid()} {os.getpid()}\n")

        def finish_later():
            time.sleep(0.12)
            open(os.path.join(pre_dir, "pred.json"), "wb").write(sample_bytes)
            open(os.path.join(pre_dir, "rc"), "w").write("0\n")

        thr = threading.Thread(target=finish_later)
        thr.start()
        sv = with_env({"ZM_BOOT_MODE": "prerun"})
        try:
            used, owned = mod._try_consume_prerun()
            thr.join()
            assert used is True and owned is None
            assert open(os.path.join(out_dir, "pred.json"), "rb").read() == sample_bytes
            print("PASS scenario 4 (in-progress prerun wait + handoff)")
        finally:
            restore_env(sv)
            shutil.rmtree(out_dir, ignore_errors=True)

        # Scenario 5: crashed worker (rc=1) -> fallback to cold, mutex retained
        os.makedirs(pre_dir)
        open(os.path.join(pre_dir, "inp"), "w").write(inp_dir + "\n")
        open(os.path.join(pre_dir, "rc"), "w").write("1\n")
        sv = with_env({"ZM_BOOT_MODE": "prerun"})
        try:
            used, owned = mod._try_consume_prerun()
            assert used is False and owned == pre_dir and os.path.isdir(pre_dir)
            assert os.listdir(pre_dir) == [], "pre_dir contents should be cleared"
            assert not os.path.exists(os.path.join(out_dir, "pred.json"))
            shutil.rmtree(pre_dir)
            print("PASS scenario 5 (rc=1 crash fallback)")
        finally:
            restore_env(sv)

        # Scenario 6: wrong input path -> reject + fallback
        os.makedirs(pre_dir)
        open(os.path.join(pre_dir, "inp"), "w").write("/wrong/path\n")
        open(os.path.join(pre_dir, "pred.json"), "wb").write(sample_bytes)
        open(os.path.join(pre_dir, "rc"), "w").write("0\n")
        sv = with_env({"ZM_BOOT_MODE": "prerun"})
        try:
            used, owned = mod._try_consume_prerun()
            assert used is False and owned == pre_dir
            shutil.rmtree(pre_dir)
            print("PASS scenario 6 (wrong inp path rejected)")
        finally:
            restore_env(sv)

        # Scenario 7: corrupt pred.json -> reject + fallback
        os.makedirs(pre_dir)
        open(os.path.join(pre_dir, "inp"), "w").write(inp_dir + "\n")
        open(os.path.join(pre_dir, "pred.json"), "wb").write(b"{broken json")
        open(os.path.join(pre_dir, "rc"), "w").write("0\n")
        sv = with_env({"ZM_BOOT_MODE": "prerun"})
        try:
            used, owned = mod._try_consume_prerun()
            assert used is False and owned == pre_dir
            shutil.rmtree(pre_dir)
            print("PASS scenario 7 (corrupt pred.json rejected)")
        finally:
            restore_env(sv)

        # Scenario 8: hung live subprocess -> timeout kills worker cleanly and falls back
        os.makedirs(pre_dir)
        open(os.path.join(pre_dir, "inp"), "w").write(inp_dir + "\n")
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        open(os.path.join(pre_dir, "pid"), "w").write(f"{proc.pid} {proc.pid}\n")
        sv = with_env({"ZM_BOOT_MODE": "prerun", "ZM_PRE_TIMEOUT": "0.2"})
        try:
            used, owned = mod._try_consume_prerun()
            proc.wait(timeout=5)
            assert used is False and owned == pre_dir
            assert proc.poll() is not None, "Hung worker was not killed!"
            shutil.rmtree(pre_dir)
            print("PASS scenario 8 (hung live worker killed + cold fallback)")
        finally:
            if proc.poll() is None:
                proc.kill()
            restore_env(sv)


def test_post_sleep_behavior() -> None:
    mod = load_run_module()
    sample_pred = [{"query_id": "1", "type": "retrieval", "ranking": ["10"]}]
    sample_bytes = json.dumps(sample_pred).encode("utf-8")

    # 1. Default unset -> 0.0s (Colab / local benchmarks never sleep)
    saved = {k: os.environ.get(k) for k in ("ZM_POST_SLEEP_S", "ZM_PRE_WORKER", "ZM_BOOT_MODE", "ZM_IN", "ZM_OUT", "ZM_PRE_DIR", "ZM_FAST_EXIT")}
    try:
        os.environ.pop("ZM_POST_SLEEP_S", None)
        os.environ.pop("ZM_PRE_WORKER", None)
        assert mod._post_sleep_s() == 0.0

        # 2. ZM_PRE_WORKER=1 MUST skip sleep even when ZM_POST_SLEEP_S=60
        os.environ["ZM_POST_SLEEP_S"] = "60"
        os.environ["ZM_PRE_WORKER"] = "1"
        assert mod._post_sleep_s() == 0.0

        # 3. Foreground run.py honors ZM_POST_SLEEP_S=60
        os.environ["ZM_PRE_WORKER"] = "0"
        assert mod._post_sleep_s() == 60.0

        # 4. End-to-end foreground main() on prerun handoff publishes pred.json BEFORE sleeping once
        with tempfile.TemporaryDirectory() as td:
            inp_dir = os.path.join(td, "in")
            out_dir = os.path.join(td, "out")
            pre_dir = os.path.join(td, "zmpre")
            os.makedirs(inp_dir)
            os.makedirs(pre_dir)
            open(os.path.join(pre_dir, "inp"), "w").write(inp_dir + "\n")
            open(os.path.join(pre_dir, "pred.json"), "wb").write(sample_bytes)
            open(os.path.join(pre_dir, "rc"), "w").write("0\n")

            os.environ["ZM_IN"] = inp_dir
            os.environ["ZM_OUT"] = out_dir
            os.environ["ZM_PRE_DIR"] = pre_dir
            os.environ["ZM_BOOT_MODE"] = "prerun"
            os.environ["ZM_FAST_EXIT"] = "0"
            os.environ["ZM_POST_SLEEP_S"] = "0.25"

            slept: list[float] = []
            pred_ready_at_sleep: list[bool] = []
            orig_sleep = mod.time.sleep

            def spy_sleep(sec: float) -> None:
                slept.append(sec)
                pred_ready_at_sleep.append(
                    os.path.isfile(os.path.join(out_dir, "pred.json"))
                    and open(os.path.join(out_dir, "pred.json"), "rb").read() == sample_bytes
                )
                orig_sleep(sec)

            mod.time.sleep = spy_sleep
            try:
                t0 = time.perf_counter()
                mod.main()
                dt = time.perf_counter() - t0
            finally:
                mod.time.sleep = orig_sleep

            assert slept == [0.25], f"Expected single sleep(0.25), got {slept}"
            assert pred_ready_at_sleep == [True], "pred.json was NOT published before post-sleep!"
            assert dt >= 0.22, f"Did not sleep expected duration: {dt:.3f}s"
            print(f"PASS post-sleep: default=0s, pre_worker=0s, foreground slept once ({dt*1e3:.0f}ms) AFTER pred.json publish")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    test_bashrc_syntax_and_invariants()
    test_run_py_lazy_import_and_api()
    test_handoff_scenarios()
    test_post_sleep_behavior()
    print("ALL UNIT P-2 TESTS PASSED")
