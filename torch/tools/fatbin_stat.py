"""统计 .so 里 CUDA fatbin 各架构（sm_XX / PTX）占的字节数，评估清零无用架构能省多少压缩体积。

用法: python -I tools/fatbin_stat.py <wheel> <成员路径正则>
"""
import collections, re, struct, sys, zipfile

MAGIC = 0xBA55ED50


def entries(data):
    """遍历所有 fatbin 容器里的条目：(payload 起点, 长度, kind, arch)。"""
    pos = 0
    while True:
        k = data.find(struct.pack("<I", MAGIC), pos)
        if k < 0:
            return
        ver, hsz, fsz = struct.unpack_from("<HHQ", data, k + 4)
        if hsz != 16 or fsz <= 0 or k + 16 + fsz > len(data):
            pos = k + 4
            continue
        e, end = k + 16, k + 16 + fsz
        while e + 64 <= end:
            kind, _, ehsz, psz = struct.unpack_from("<HHIQ", data, e)
            arch, = struct.unpack_from("<I", data, e + 28)
            if ehsz < 64 or psz == 0 or e + ehsz + psz > end:
                break
            yield e + ehsz, psz, kind, arch
            e += ehsz + psz
        pos = end


if __name__ == "__main__":
    z = zipfile.ZipFile(sys.argv[1])
    pat = re.compile(sys.argv[2])
    for zi in z.infolist():
        if not pat.search(zi.filename):
            continue
        data = z.read(zi)
        st = collections.Counter()
        for off, n, kind, arch in entries(data):
            st[("ptx" if kind == 1 else "sm") + str(arch)] += n
        tot = sum(st.values())
        print(zi.filename, f"{len(data) / 1e6:.0f}MB fatbin {tot / 1e6:.0f}MB",
              " ".join(f"{k}:{v / 1e6:.0f}" for k, v in sorted(st.items())))
