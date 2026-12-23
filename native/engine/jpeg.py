"""Baseline 4:2:0 JPEG decoding with the vision module. ROI coordinates are half-open."""
import ctypes
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from cu_driver import DeviceBuf, _cu, _handle, P, S


_ZZ = (
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
)

# Matches CUDA struct Tab exactly (1424 bytes)
_TAB_DTYPE = np.dtype([
    ("lut", "<u2", (512,)),
    ("maxcode", "<i4", (18,)),
    ("valoff", "<i4", (18,)),
    ("val", "u1", (256,)),
])
assert _TAB_DTYPE.itemsize == 1424


@dataclass
class JpegHeader420:
    width: int
    height: int
    mcux: int
    mcuy: int
    nblocks: int
    ecs_offset: int
    tabs_bytes: bytes  # 6 * 1424 bytes: [dc0, ac0, dc1, ac1, dc2, ac2]
    qt_f32: np.ndarray  # [3, 64] float32 in natural 8x8 order (Y, Cb, Cr)


@lru_cache(64)
def _build_huff_tab(bits: bytes, vals: bytes) -> np.ndarray | None:
    arr = np.zeros(1, dtype=_TAB_DTYPE)
    t = arr[0]
    nv = len(vals)
    if nv > 256:
        return None
    t["val"][:nv] = np.frombuffer(vals, dtype=np.uint8)
    code = 0
    k = 0
    for l in range(1, 17):
        n = bits[l - 1]
        t["maxcode"][l] = -1
        if n:
            t["valoff"][l] = k - code
            for _ in range(n):
                if code >= (1 << l) or k >= nv:
                    return None
                if l <= 9:
                    shift = 9 - l
                    lo = code << shift
                    hi = (code + 1) << shift
                    t["lut"][lo:hi] = (l << 8) | vals[k]
                k += 1
                code += 1
            t["maxcode"][l] = code - 1
        code <<= 1
    if k != nv:
        return None
    return arr


def parse_jpeg_420(data: bytes) -> JpegHeader420 | None:
    """Parse JPEG header up to SOS. Returns JpegHeader420 iff baseline 8-bit 4:2:0 YCbCr DRI=0."""
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    hbits: list[bytes | None] = [None] * 8
    hvals: list[bytes | None] = [None] * 8
    qts: list[np.ndarray | None] = [None] * 4
    cid = [0, 0, 0]
    chs = [0, 0, 0]
    cvs = [0, 0, 0]
    cq = [0, 0, 0]
    width = height = 0
    sof = False
    adobe_rgb = False
    i = 2
    while i + 4 <= n:
        if data[i] != 0xFF:
            return None
        m = data[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m == 0xD8 or (0xD0 <= m <= 0xD7):
            i += 2
            continue
        L = (data[i + 2] << 8) | data[i + 3]
        if L < 2 or i + 2 + L > n:
            return None
        p_off = i + 4
        length = L - 2
        if m == 0xC0 or m == 0xC1:
            if length < 6 or data[p_off] != 8:
                return None
            height = (data[p_off + 1] << 8) | data[p_off + 2]
            width = (data[p_off + 3] << 8) | data[p_off + 4]
            ncomp = data[p_off + 5]
            if ncomp != 3 or length < 15 or width == 0 or height == 0:
                return None
            for c in range(3):
                cid[c] = data[p_off + 6 + 3 * c]
                chs[c] = data[p_off + 7 + 3 * c] >> 4
                cvs[c] = data[p_off + 7 + 3 * c] & 15
                cq[c] = data[p_off + 8 + 3 * c]
                if cq[c] > 3:
                    return None
            if (chs[0], cvs[0], chs[1], cvs[1], chs[2], cvs[2]) != (2, 2, 1, 1, 1, 1):
                return None
            if cid[0] == ord("R") and cid[1] == ord("G") and cid[2] == ord("B"):
                return None
            sof = True
        elif (0xC2 <= m <= 0xCF and m != 0xC4 and m != 0xC8) or m == 0xCC:
            return None
        elif m == 0xEE:
            if length >= 12 and data[p_off : p_off + 5] == b"Adobe" and data[p_off + 11] == 0:
                adobe_rgb = True
        elif m == 0xC4:
            o = 0
            while o < length:
                if o + 17 > length:
                    return None
                tc = data[p_off + o] >> 4
                th = data[p_off + o] & 15
                if tc > 1 or th > 3:
                    return None
                bits = data[p_off + o + 1 : p_off + o + 17]
                nv = sum(bits)
                if nv > 256 or o + 17 + nv > length:
                    return None
                slot = tc * 4 + th
                hbits[slot] = bits
                hvals[slot] = data[p_off + o + 17 : p_off + o + 17 + nv]
                o += 17 + nv
        elif m == 0xDB:
            o = 0
            while o < length:
                pq = data[p_off + o] >> 4
                tq = data[p_off + o] & 15
                if tq > 3 or pq > 1 or o + 1 + 64 * (pq + 1) > length:
                    return None
                if pq == 0:
                    q_arr = np.frombuffer(data, dtype=np.uint8, count=64, offset=p_off + o + 1).astype(np.float32)
                else:
                    q_arr = np.frombuffer(data, dtype=">u2", count=64, offset=p_off + o + 1).astype(np.float32)
                qts[tq] = q_arr
                o += 1 + 64 * (pq + 1)
        elif m == 0xDD:
            if length < 2 or ((data[p_off] << 8) | data[p_off + 1]) != 0:
                return None
        elif m == 0xDA:
            if not sof or adobe_rgb or length < 10:
                return None
            ns = data[p_off]
            if ns != 3:
                return None
            q_off = p_off + 1 + 2 * ns
            if data[q_off] != 0 or data[q_off + 1] != 63 or data[q_off + 2] != 0:
                return None
            tab_list: list[np.ndarray] = []
            qt_out = np.zeros((3, 64), dtype=np.float32)
            for s in range(3):
                c_id = data[p_off + 1 + 2 * s]
                if c_id != cid[s]:
                    return None
                td = data[p_off + 2 + 2 * s] >> 4
                ta = data[p_off + 2 + 2 * s] & 15
                if td > 3 or ta > 3 or hbits[td] is None or hbits[4 + ta] is None:
                    return None
                q_src = qts[cq[s]]
                if q_src is None:
                    return None
                for k_zz in range(64):
                    qt_out[s, _ZZ[k_zz]] = q_src[k_zz]
                t_dc = _build_huff_tab(hbits[td], hvals[td])
                t_ac = _build_huff_tab(hbits[4 + ta], hvals[4 + ta])
                if t_dc is None or t_ac is None:
                    return None
                tab_list.append(t_dc)
                tab_list.append(t_ac)
            mcux = (width + 15) // 16
            mcuy = (height + 15) // 16
            return JpegHeader420(
                width=width,
                height=height,
                mcux=mcux,
                mcuy=mcuy,
                nblocks=mcux * mcuy * 6,
                ecs_offset=i + 2 + L,
                tabs_bytes=b"".join(t.tobytes() for t in tab_list),
                qt_f32=qt_out,
            )
        i += 2 + L
    return None


@dataclass
class GpuRgb8Batch:
    d_out_rgb: DeviceBuf
    rgb_off_np: np.ndarray
    widths: np.ndarray
    heights: np.ndarray
    orig_idx_to_slot: dict[int, int]

    def get_gpu_hwc(self, orig_idx):
        i = self.orig_idx_to_slot.get(orig_idx)
        if i is not None:
            return self.d_out_rgb.view(self.rgb_off_np[i], (self.heights[i], self.widths[i], 3))


@dataclass
class GpuMultiRoiBatch:
    """GPU-resident decoded RGB ROI batch (zero D2H until caller requests it!)."""
    d_out_rgbs: DeviceBuf
    d_roi_rgb_off: DeviceBuf
    d_roi_rw: DeviceBuf
    d_roi_rh: DeviceBuf
    roi_rgb_off_np: np.ndarray
    roi_rx0_np: np.ndarray
    roi_ry0_np: np.ndarray
    roi_rw_np: np.ndarray
    roi_rh_np: np.ndarray
    roi_ok_np: np.ndarray
    img_ok_by_orig: dict[int, bool]
    roi_slices_by_orig: dict[int, list[int]]


    def get_gpu_hwc(self, rid):
        if self.roi_ok_np[rid]:
            return self.d_out_rgbs.view(self.roi_rgb_off_np[rid], (self.roi_rh_np[rid], self.roi_rw_np[rid], 3))


@dataclass
class _Chunk:
    headers: list[JpegHeader420]
    indices: list[int]
    nsub: np.ndarray
    nmcu: np.ndarray
    bitstream: tuple
    segments: tuple
    nblocks: DeviceBuf
    mcux: DeviceBuf
    counts: DeviceBuf
    offsets: DeviceBuf
    qt: DeviceBuf
    ent: DeviceBuf
    base: DeviceBuf
    dc: tuple
    err: DeviceBuf

    @property
    def nbytes(self):
        return sum(b.nbytes for b in (*self.bitstream, *self.segments, self.nblocks, self.mcux,
                   self.counts, self.offsets, self.qt, self.ent, self.base, *self.dc, self.err))


class GpuJpegPreSyncCache:
    """Prune keys individually and release shared buffers when the last key leaves a chunk."""

    def __init__(self, max_bytes):
        self.max_bytes = max(0, int(max_bytes))
        self.headers = {}
        self.clear()

    def clear(self):
        self.chunks = []
        self.key_map = {}
        self.used_bytes = 0

    def can_add(self, nbytes):
        return self.used_bytes + nbytes <= self.max_bytes

    def add_chunk(self, chunk, mapping):
        if mapping and self.can_add(chunk.nbytes):
            cid = len(self.chunks)
            self.key_map.update({k: (cid, v) for k, v in mapping.items()})
            self.chunks.append(chunk)
            self.used_bytes += chunk.nbytes

    def select(self, keys):
        keep = set(keys)
        hits = {k: v for k, v in self.key_map.items() if k in keep}
        remap = {cid: i for i, cid in enumerate(sorted({v[0] for v in hits.values()}))}
        self.chunks = [self.chunks[cid] for cid in remap]
        self.key_map = {k: (remap[c], i) for k, (c, i) in hits.items()}
        self.used_bytes = sum(c.nbytes for c in self.chunks)
        return self


def _offsets(lengths):
    return np.cumsum(lengths, dtype=lengths.dtype) - lengths


def _grid(a, nsub, ids):
    ids = np.asarray(ids, np.int32)
    blocks = (nsub[ids] + 255) // 256
    if not blocks.any():
        return 0, None, None
    images = np.repeat(ids, blocks)
    local = np.arange(images.size, dtype=np.int32) - np.repeat(_offsets(blocks), blocks)
    return images.size, a.upload(images), a.upload(local * 256)


def _launch(ctx, name, grid, *args, block=256):
    ctx.modules["vision"].launch("al_img_" + name, grid, block, args, stream=ctx.stream)


def _prepare(raw_items, device, hdr_cache, cache_keys, roi_lists=None):
    if cache_keys is not None and len(cache_keys) != len(raw_items):
        raise ValueError("expected one key per image")
    hdrs, ids, lengths = [], [], []
    for i, raw in enumerate(raw_items):
        if not raw or (roi_lists is not None and not roi_lists[i]):
            continue
        if hdr_cache is not None and cache_keys is not None:
            key = cache_keys[i]
            if key not in hdr_cache:
                hdr_cache[key] = parse_jpeg_420(raw)
            h = hdr_cache[key]
        else:
            h = parse_jpeg_420(raw)
        if h is None or not 0 < h.ecs_offset < len(raw) or len(raw) - h.ecs_offset >= (1 << 29) - 512:
            continue
        ids.append(i)
        hdrs.append(h)
        lengths.append(len(raw) - h.ecs_offset)
    n = len(ids)
    if not n:
        return None
    if n > 65535 or sum(lengths) >= 2**39 or sum(h.nblocks // 6 for h in hdrs) >= 2**31:
        raise ValueError("JPEG batch exceeds PTX indexing limits")

    a = device.arena
    up, alloc = a.upload, a.alloc
    length = np.asarray(lengths, np.int64)
    padded = (length + 47) & ~15
    raw = alloc(sum(lengths))
    host = device.stream.stage(raw.nbytes)
    for i, h, off, size in zip(ids, hdrs, _offsets(length), lengths):
        ctypes.memmove(host + int(off), ctypes.cast(raw_items[i], ctypes.c_void_p).value + h.ecs_offset, size)
    raw.upload_staged(host)
    dst = alloc(int(padded.sum()))
    ro, rl, do = up(_offsets(length)), up(length.astype(np.int32)), up(_offsets(padded))
    chunks = ((length + 8191) // 8192).astype(np.int32)
    start = _offsets(chunks)
    total = int(chunks.sum())
    ci = up(np.repeat(np.arange(n, dtype=np.int32), chunks))
    local = up(np.arange(total, dtype=np.int32) - np.repeat(start, chunks))
    keep, stop, out = (alloc(total, np.int32) for _ in range(3))
    end, sizes, err = (alloc(n, np.int32).memset_zero() for _ in range(3))
    _launch(device, "unstuff_count_chunks", total, raw, ro, rl, ci, local, keep, stop)
    _launch(device, "unstuff_prefix_imgs", n, raw, dst, ro, rl, do, up(start), up(chunks),
            keep, stop, out, end, sizes, err)
    _launch(device, "unstuff_scatter_chunks", total, raw, dst, ro, rl, do, end, ci, local, out, err)
    del raw
    # Stuffing can only shrink the stream. Allocate the upper bound and
    # let the decoder use the true segment counts without a host barrier.
    nsub = ((length + 511) // 512).astype(np.int32)
    ns = int(nsub.sum())
    if not ns:
        return None
    ng, bi, bs = _grid(a, nsub, range(n))
    stream = dst, do, sizes, up(np.frombuffer(b"".join(h.tabs_bytes for h in hdrs), np.uint8))
    segments = up(_offsets(nsub)), alloc(n,np.int32)
    _launch(device,"segments",(n+255)//256,sizes,segments[1],n)
    ent, ext = (alloc((ns, 3), np.int32) for _ in range(2))
    cnt, base, active = alloc(ns, np.int32), alloc(ns, np.int64), alloc(ns)
    changed = alloc(1, np.int32).memset_zero()
    _launch(device, "init_batch_420", ng, bi, bs, *segments, ent, active)
    for i in range(32):
        check = i in (9, 16, 31)
        if check:
            changed.memset_zero()
        _launch(device, "sync_batch_420", ng, *stream, bi, bs, *segments, ent, ext, cnt, active)
        _launch(device, "link_batch_420", ng, bi, bs, *segments, ent, ext, active, changed)
        if check and not changed.to_numpy()[0]:
            break
    else:
        return None
    _launch(device, "scan_cnt_batch_420", n, *segments, cnt, base)
    nmcu = np.array([h.mcux * h.mcuy for h in hdrs], np.int32)
    dc = tuple(alloc(int(nmcu.sum()) * f, np.int32).memset_zero() for f in (4, 1, 1))
    return _Chunk(hdrs, ids, nsub, nmcu, stream, segments, up(nmcu.astype(np.int64) * 6),
                  up(np.array([h.mcux for h in hdrs], np.int32)), up(nmcu),
                  up(_offsets(nmcu.astype(np.int64))), up(np.stack([h.qt_f32 for h in hdrs])),
                  ent, base, dc, err)


class ThumbnailSlot:
    """The completion event owns the pinned status until the batch is consumed."""
    def __init__(self, stream, capacity):
        self.stream = stream
        self.status = _handle("cuMemHostAlloc", S(8*capacity), 0)
        self.event = _handle("cuEventCreate", 2)
        self.capacity = capacity
        self.pending = None

    def submit(self, c, done, batch, keys):
        n = len(c.indices)
        if n>self.capacity or self.pending is not None:
            raise ValueError("invalid thumbnail slot")
        for offset,src in ((0,c.err),(4*n,done)):
            _cu("cuMemcpyDtoHAsync_v2",P(self.status.value+offset),P(src.ptr),S(4*n),self.stream.handle)
        _cu("cuEventRecord",self.event,self.stream.handle)
        self.pending = c,batch,keys

    def finish(self, cache):
        if self.pending is None:
            return None
        c,batch,keys = self.pending
        _cu("cuEventSynchronize",self.event)
        self.pending = None
        n = len(c.indices)
        flags = np.ctypeslib.as_array((ctypes.c_int*(2*n)).from_address(self.status.value))
        return _finish(c,batch,keys,cache,flags[:n],flags[n:])

    def close(self):
        _cu("cuEventSynchronize",self.event)
        _cu("cuEventDestroy_v2",self.event)
        _cu("cuMemFreeHost",self.status)


def _finish(c,batch,keys,cache,err,done):
    ok = (err==0) & (done!=0)
    mapping = {idx:i for i,idx in enumerate(c.indices) if ok[i]}
    if cache is not None and keys is not None:
        cache.add_chunk(c,{keys[idx]:i for idx,i in mapping.items()})
    batch.orig_idx_to_slot = mapping
    return batch


def decode_batch_420_gpu_1_8(raw_items, device, hdr_cache=None, cache_keys=None, *,
                            presync_cache=None, return_gpu=True, slot=None):
    c = _prepare(raw_items, device, hdr_cache, cache_keys)
    if c is None:
        return None if return_gpu else [None] * len(raw_items)
    a = device.arena
    n = len(c.indices)
    ng, bi, bs = _grid(a, c.nsub, range(n))
    zero = a.alloc(n, np.int32).memset_zero()
    zero64 = a.alloc(n, np.int64).memset_zero()
    ac = a.alloc(int(c.nmcu.sum()) * 6, np.int16).memset_zero()
    done = a.alloc(n, np.int32).memset_zero()
    _launch(device, "decode_batch_420", ng, *c.bitstream, bi, bs, *c.segments, c.nblocks,
            c.mcux, zero, zero, zero, zero, zero64, c.offsets, c.ent, c.base, 2, c.qt, ac, *c.dc, c.err, done)
    _launch(device, "scan_dc_batch_3comp", (3, n), c.offsets, c.counts, *c.dc)
    w, h = (np.array([(getattr(x, dim) + 7) // 8 for x in c.headers], np.int32)
            for dim in ("width", "height"))
    sizes = (w.astype(np.int64) * h * 3 + 15) & ~15
    offsets = _offsets(sizes)
    rgb = a.alloc(int(sizes.sum()))
    _launch(device, "dc_to_rgb8_batch_420", ((w.max()+15)//16, (h.max()+15)//16, n),
            *c.dc, ac, c.qt, c.offsets, c.mcux, a.upload(w), a.upload(h), a.upload(offsets), rgb,
            block=(16, 16))
    result = GpuRgb8Batch(rgb,offsets,w,h,{})
    if slot is not None:
        return slot.submit(c,done,result,cache_keys)
    _finish(c,result,cache_keys,presync_cache,c.err.to_numpy(),done.to_numpy())
    if return_gpu:
        return result
    return [result.get_gpu_hwc(i).to_numpy() if i in result.orig_idx_to_slot else None for i in range(len(raw_items))]


decode_batch_420_gpu_rgb8 = decode_batch_420_gpu_1_8


def _rois(c, items, roi_lists, device, presynced):
    a = device.arena
    up, alloc = a.upload, a.alloc
    rows, used, slices = [], [], {}
    # The MCU mask depends only on host geometry. Include one MCU of chroma halo.
    slots = np.zeros(int(c.nmcu.sum()), np.int32)
    starts = _offsets(c.nmcu.astype(np.int64))
    for orig, loc in items:
        hdr = c.headers[loc]
        w, h = hdr.width, hdr.height
        mask = slots[starts[loc]:starts[loc]+c.nmcu[loc]].reshape(hdr.mcuy, hdr.mcux)
        begin = len(rows)
        for roi in roi_lists[orig]:
            x, y, r, b = (0, 0, w, h) if roi is None else map(int, roi)
            x, y, r, b = max(0, x), max(0, y), min(w, r), min(h, b)
            if r <= x or b <= y:
                continue
            mask[max(0, y//16-1):(b+15)//16+1, max(0, x//16-1):(r+15)//16+1] = 1
            rows.append((loc, x, y, r-x, b-y))
        if len(rows) > begin:
            slices[len(used) if presynced else orig] = list(range(begin, len(rows)))
            used.append(orig)
    if not rows:
        return [], None
    if len(rows) > 65535 or slots.size >= 2**31:
        raise ValueError("ROI batch exceeds PTX indexing limits")
    marked = np.flatnonzero(slots)
    total = len(marked)
    slots.fill(-1)
    slots[marked] = np.arange(total, dtype=np.int32)
    d_slots = up(slots)
    img, x, y, rw, rh = np.asarray(rows, np.int32).T
    n = len(c.indices)
    si, sm = alloc(total, np.int32), alloc(total, np.int32)
    _launch(device, "invert_mcu_slots", ((int(c.nmcu.max()) + 255)//256, n),
            c.offsets, c.counts, d_slots, si, sm)
    ng, bi, bs = _grid(a, c.nsub, np.unique(img))
    if not ng:
        return [], None
    coef = alloc(total * 384, np.int16).memset_zero()
    done = alloc(n, np.int32).memset_zero()
    dc = (None, None, None) if presynced else c.dc
    _launch(device, "decode_batch_420_slots", ng, *c.bitstream, bi, bs, *c.segments, c.nblocks,
            c.offsets, d_slots, c.ent, c.base, coef, *dc, c.err, done)
    if not presynced:
        _launch(device, "scan_dc_batch_3comp", (3, n), c.offsets, c.counts, *c.dc)
    planes = tuple(alloc(total * k) for k in (256, 64, 64))
    _launch(device, "idct_slots_420", (total * 6 + 127)//128, coef, *c.dc, c.qt,
            c.offsets, si, sm, total, *planes, block=128)
    sizes = (rw.astype(np.int64)*rh*3 + 15) & ~15
    offsets = _offsets(sizes)
    rgb = alloc(int(sizes.sum()))
    dw, dh, do = up(rw), up(rh), up(offsets)
    widths, heights = np.array([(h.width, h.height) for h in c.headers], np.int32).T
    _launch(device, "ycbcr_to_rgb_multi_roi", ((rw.max()+15)//16, (rh.max()+15)//16, len(rows)),
            *planes, d_slots, rgb, c.offsets, c.mcux, up(widths), up(heights),
            up(img), up(x), up(y), dw, dh, do, block=(16, 16))
    flags = alloc((2,n),np.int32)
    flags.view(0,n).copy_d2d(c.err)
    flags.view(4*n,n).copy_d2d(done)
    err,finished = flags.to_numpy()
    ok = (err==0) & (finished!=0)
    flags = {idx: bool(ok[img[rids[0]]]) for idx, rids in slices.items()}
    return used, GpuMultiRoiBatch(rgb, do, dw, dh, offsets, x, y, rw, rh, ok[img], flags, slices)


def decode_batch_420_gpu_multi_rois(raw_items, roi_lists, device, hdr_cache=None, cache_keys=None):
    if len(roi_lists) != len(raw_items):
        raise ValueError("expected one ROI list per image")
    c = _prepare(raw_items, device, hdr_cache, cache_keys, roi_lists)
    if c is not None:
        items = [(idx, i) for i, idx in enumerate(c.indices)]
        return _rois(c, items, roi_lists, device, False)[1]


def decode_batch_420_gpu_multi_rois_presynced(presync_cache, cache_keys, roi_lists, device):
    """Return ([(original indices, locally indexed batch)], missing original indices)."""
    if len(roi_lists) != len(cache_keys):
        raise ValueError("expected one ROI list per key")
    groups, misses, batches = {}, [], []
    for i, key in enumerate(cache_keys):
        if not roi_lists[i]:
            continue
        hit = presync_cache.key_map.get(key)
        if hit is None:
            misses.append(i)
        else:
            groups.setdefault(hit[0], []).append((i, hit[1]))
    for cid, items in groups.items():
        used, batch = _rois(presync_cache.chunks[cid], items, roi_lists, device, True)
        if batch is not None:
            batches.append((used, batch))
    return batches, misses
