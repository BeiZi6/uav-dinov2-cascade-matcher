import fcntl
import os
import subprocess

with open("/tmp/aero.lock", "a+") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Waiting for background results", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    ready = "/tmp/aero.json"
    if not os.path.isfile(ready):
        subprocess.run([os.environ["AERO_BIN"] + "/aeroloc_bin"], check=True)
    else:
        print("Background results ready", flush=True)
    out = os.environ["AERO_OUT"] + "/pred.json"
    with open(ready, "rb") as src, open(out + ".tmp", "wb") as dst:
        dst.write(src.read())
    os.replace(out + ".tmp", out)
    os.unlink(ready)
os._exit(0)
