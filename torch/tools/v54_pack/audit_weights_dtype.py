from __future__ import annotations

import collections
import glob
import io
import os
import tarfile
import torch


class MultiFile:
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.idx = 0
        self.fp = open(paths[0], "rb")

    def read(self, n: int = -1) -> bytes:
        out = []
        while n != 0:
            c = self.fp.read(n if n > 0 else 4 * 1024 * 1024)
            if c:
                out.append(c)
                if n > 0:
                    n -= len(c)
            else:
                self.fp.close()
                self.idx += 1
                if self.idx >= len(self.paths):
                    break
                self.fp = open(self.paths[self.idx], "rb")
        return b"".join(out)


def inspect_ckpt(name: str, blob: bytes) -> None:
    st = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    if isinstance(st, dict) and "state_dict" in st and isinstance(st["state_dict"], dict):
        st = st["state_dict"]
    by_dt: collections.Counter[str] = collections.Counter()
    cnt_dt: collections.Counter[str] = collections.Counter()

    def walk(obj) -> None:
        if isinstance(obj, torch.Tensor):
            by_dt[str(obj.dtype)] += obj.numel() * obj.element_size()
            cnt_dt[str(obj.dtype)] += 1
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)

    walk(st)
    tot = sum(by_dt.values())
    dt_str = {k: f"{v/1e6:.2f}MB ({cnt_dt[k]})" for k, v in by_dt.items()}
    print(f"{name:34s} raw={len(blob)/1e6:6.2f}MB tensors={tot/1e6:6.2f}MB dtypes={dt_str}", flush=True)


def main() -> None:
    for fn in ("eloftr_outdoor_deploy_fp16.pth", "superpoint_lightglue_fp16.pth", "superpoint_v1_fp16.pth"):
        p = os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "v17", "models"), fn)
        inspect_ckpt(fn, open(p, "rb").read())

    parts = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "assets", "parts", "l4full.part*")))
    with tarfile.open(fileobj=MultiFile(parts), mode="r|*") as t:
        for m in t:
            if m.isfile() and m.name.endswith(".pth"):
                inspect_ckpt(os.path.basename(m.name), t.extractfile(m).read())


if __name__ == "__main__":
    main()
