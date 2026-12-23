"""Assemble the Ubuntu runtime inside the Noble builder, without its build toolchain."""
from pathlib import Path
import io
import re
import subprocess
import sys
import tarfile
import zipfile

assert sys.version_info[:2] == (3, 12) and "Ubuntu 24.04" in Path("/etc/os-release").read_text()
lib = Path("/usr/lib/x86_64-linux-gnu")
stdlib = Path("/usr/lib/python3.12")
with tarfile.open("/build/geo/noble.tar", "w", dereference=True) as layer:
    def add(path, name=None):
        layer.add(path, name or str(path).lstrip("/"), recursive=False)

    for name in ("tmp", "workspace", "etc", "usr/bin", "usr/lib", "usr/lib/python3.12"):
        entry = tarfile.TarInfo(name)
        entry.type = tarfile.DIRTYPE
        entry.mode = 0o1777 if name == "tmp" else 0o755
        layer.addfile(entry)
    for name, target in (("bin","usr/bin"), ("lib","usr/lib"), ("lib64","usr/lib64"),
                         ("usr/bin/python3","python3.12"), ("usr/bin/sh","bash")):
        entry = tarfile.TarInfo(name)
        entry.type, entry.linkname = tarfile.SYMTYPE, target
        layer.addfile(entry)
    add("/etc/os-release")
    add("/usr/share/doc/python3.12/copyright")
    add("/usr/share/doc/bash/copyright")
    add("/usr/share/doc/libc6/copyright")
    add("/usr/lib64/ld-linux-x86-64.so.2")
    inputs = [Path("/usr/bin/bash"), Path("/usr/bin/python3.12")]
    inputs.extend(p for p in (stdlib/"lib-dynload").glob("*.so")
                  if p.name.split(".")[0] not in {"_ssl", "_hashlib", "_tkinter", "_curses", "_curses_panel"})
    for path in sorted(inputs):
        add(path)
    # Include runtime dependencies resolved on Noble, including libraries opened by CUDA.
    names = {"libpthread.so.0", "librt.so.1", "libdl.so.2", "libutil.so.1", "libgomp.so.1"}
    deps = subprocess.check_output(["ldd", *inputs, lib/"libstdc++.so.6"], text=True)
    names.update(re.findall(r"=> /(?:usr/)?lib/x86_64-linux-gnu/([^ ]+) ", deps))
    for name in sorted(names | {"libstdc++.so.6"}):
        add(lib / name)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for path in sorted(stdlib.rglob("*.py")):
            rel = path.relative_to(stdlib)
            if rel.parts[0] not in {"test","idlelib","ensurepip","tkinter","venv","distutils","lib2to3"}:
                z.write(path, str(rel))
    entry = tarfile.TarInfo("usr/lib/python312.zip")
    entry.size = data.tell()
    data.seek(0)
    layer.addfile(entry, data)
