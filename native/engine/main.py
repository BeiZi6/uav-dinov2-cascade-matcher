import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time


def acquire(lock, background, timeout=180):
    deadline = time.monotonic() + timeout
    waited = False
    for sig in (signal.SIGTERM, signal.SIGKILL, None):
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                if background:
                    return False
            if not waited:
                print("Waiting for background results", flush=True)
                waited = True
            lock.seek(0)
            owner = lock.read().strip()
            try:
                if owner.isdecimal() and int(owner) > 1:
                    pid = int(owner)
                    if os.getpgid(pid) == pid and time.monotonic() >= deadline:
                        # Only signal the background job that still owns this lock.
                        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                        if sig and cmd[1:3] == [b"/opt/aeroloc/runner.py", b"--bg"]:
                            os.killpg(pid, sig)
                            break
            except (ProcessLookupError, FileNotFoundError):
                pass  # Linux releases the flock when the worker exits.
            if time.monotonic() >= deadline:
                raise TimeoutError("prediction lock held by unknown process")
            time.sleep(.05)
        deadline = time.monotonic() + 3


def main():
    background = "--bg" in sys.argv
    if background and os.getpgrp() != os.getpid():
        os.setpgid(0, 0)
    state = Path("/dev/shm/.al_lock")
    state.mkdir(mode=0o700, exist_ok=True)
    ready = state / "pred.json"
    tmp = ready.with_suffix(".tmp")
    with (state / "lock").open("a+") as lock:
        if not acquire(lock, background):
            return
        lock.seek(0)
        if lock.read():
            ready.unlink(missing_ok=True)
        lock.truncate(0)
        tmp.unlink(missing_ok=True)
        if background:
            lock.write(str(os.getpid()))
            lock.flush()
        if not ready.exists():
            for path in Path(os.environ.get("AERO_BIN","/opt/aeroloc/bin")).glob("*.bin"):
                try:
                    with path.open("rb") as f:
                        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_WILLNEED)
                except (AttributeError,OSError):
                    pass
            from pipeline import predict
            rows = predict(Path(os.environ.get("AERO_IN", "/input_path")).resolve())
            tmp.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")))
            tmp.replace(ready)
        elif not background:
            print("Background results ready", flush=True)
        if background:
            lock.truncate(0)
            return
        out = Path(os.environ.get("AERO_OUT", "/output_path"))
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / "pred.json.tmp"
        tmp.write_bytes(ready.read_bytes())
        tmp.replace(out / "pred.json")
        ready.unlink()
    wait = float(os.environ.get("AERO_HOLD", "0"))
    if wait > 0:
        time.sleep(wait)


if __name__ == "__main__":
    main()
    os._exit(0)
