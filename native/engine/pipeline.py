from __future__ import annotations
from collections import defaultdict
from contextlib import ExitStack, closing
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

import align
import photo
from photo import burst_variance
import jpeg
from cu_driver import CudaContext, CudaStream, PTX_DIR, prefer_local_cpus


def rgb(path, flags=cv2.IMREAD_COLOR):
    im = cv2.imread(str(path), flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError(f"invalid image {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def templates(images, angles):
    rows = []
    for im in images:
        for angle in angles:
            if angle % 90 == 0:
                rot = np.rot90(im, -int(angle/90))
            else:
                mat = cv2.getRotationMatrix2D((63.5, 63.5), angle, 1.)
                rot = cv2.warpAffine(im, mat, (128, 128), borderMode=cv2.BORDER_REFLECT_101)
            rows.append(cv2.resize(rot, (16, 16), interpolation=cv2.INTER_AREA))
    x = np.array(rows, np.float32).transpose(0, 3, 1, 2)
    x = .25 * (x[:, :, :, :-2] + x[:, :, :, 2:]) + .5 * x[:, :, :, 1:-1]
    x = .25 * (x[:, :, :-2] + x[:, :, 2:]) + .5 * x[:, :, 1:-1]
    gray = .299*x[:, 0] + .587*x[:, 1] + .114*x[:, 2]
    hp = gray - np.stack([cv2.blur(g, (3, 3), borderType=cv2.BORDER_REPLICATE) for g in gray])
    raw = align._normalize(x.reshape(len(rows), -1))[0]
    hp = align._normalize(hp.reshape(len(rows), -1))[0]
    return np.concatenate((raw*.72, hp*.28), axis=1).astype(np.float16)


def launch(ctx, name, n, *args):
    ctx.modules["nn"].launch("al_nn_"+name, (n+255)//256, 256, (*args, n), stream=ctx.stream)


def nms(rows):
    # Preserve the first maximum on ties across scales and scan passes.
    shape = rows.shape[:-2]
    a = rows.reshape(-1, rows.shape[-2], 5)
    scores = a[:,:,0].copy()
    out = np.zeros((len(a),4,5), np.float32)
    out[:,:,0] = -np.inf
    for k in range(4):
        best = a[np.arange(len(a)),scores.argmax(1)]
        mask = np.isfinite(scores.max(1))
        out[mask,k] = best[mask]
        dist = (a[:,:,1]-best[:,None,1])**2 + (a[:,:,2]-best[:,None,2])**2
        scores[dist <= (.55*np.maximum(a[:,:,3],best[:,None,3]))**2] = -np.inf
    return out.reshape(*shape,4,5)


def scan(ctx, small, dims, queries, angles, scales, runner_up, prior=None):
    arena = ctx.arena
    bank = arena.upload(templates(queries, angles))
    ang = arena.upload(np.array(angles, np.float32))
    count = len(queries)
    if prior is None:
        merged = arena.alloc((len(small),count,4,5),np.float32)
    else:
        merged = arena.upload(np.concatenate((prior[:,:,None],runner_up),axis=2).transpose(1,0,2,3))
    groups = defaultdict(list)
    for j, dim in enumerate(dims):
        groups[dim].append(j)
    for (width, height), ids in groups.items():
        h, w, _ = small[ids[0]].shape
        for scale in scales:
            oh, ow = max(16, round(height*16/scale)), max(16, round(width*16/scale))
            gh, gw = oh-15, ow-15
            step = max(1, min(32, (96 << 20)//(gh*gw*max(784, bank.shape[0]))))
            for start in range(0, len(ids), step):
                js = ids[start:start+step]
                b = len(js)
                src = arena.alloc((b, h, w, 3))
                for i, j in enumerate(js):
                    src.view(i*h*w*3, (h,w,3)).copy_d2d(small[j])
                resized = arena.alloc((b, oh, ow, 3), np.float32)
                mono = arena.alloc((b, oh-2, ow-2), np.float32)
                features = arena.alloc((b, 4, oh-2, ow-2), np.float32)
                launch(ctx, "area", b*oh*ow, src, resized, h, w, oh, ow)
                pixels = b*(oh-2)*(ow-2)
                launch(ctx, "lowpass", pixels, resized, features, mono, oh, ow)
                launch(ctx, "highpass", pixels, features, mono, oh-2, ow-2)
                patches = align.fused_unfold_norm_fp16_2d(features, 14, 1, gh, gw)
                sim = align.zncc_gemm(bank, patches)
                del patches
                vals = align.fused_amax_pool5x5_topk4_2d(
                    sim, ang, b, count, len(angles), gh, gw, 0, 1, 14, width/ow, height/oh)
                del sim
                pairs = b*count
                ctx.modules["vision"].launch("al_corr_merge",(pairs+127)//128,128,
                    (vals,merged,arena.upload(np.asarray(js,np.int32)),count,pairs,vals.shape[-1],
                     float(scale),int(prior is not None or scale!=scales[0])),stream=ctx.stream)
    kept = merged.to_numpy().transpose(1,0,2,3)
    runner_up[:] = kept[:,:,1:]
    return kept[:,:,0].copy()


def _compute_cal_orders(sc_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np_cnt = len(sc_mat)
    cal_m = sc_mat.copy()
    if np_cnt >= 16:
        k_hub = min(32, max(4, np_cnt // 4))
        m_ex = min(4, max(1, np_cnt // 16))
        s_sorted = np.sort(sc_mat, axis=0)
        hub = s_sorted[-(m_ex + k_hub) : -m_ex].mean(axis=0, keepdims=True)
        cal_m = sc_mat - 0.35 * hub
    return cal_m, np.argsort(-cal_m, axis=1, kind="stable"), np.argsort(-sc_mat, axis=1, kind="stable")




def _excess_snr(val: float, base: float = 0.60, cap: float = 0.992, max_val: float = 4.2) -> float:
    v = max(0.0, min(cap, float(val)))
    if v <= base:
        return 0.0
    raw = -math.log(max(1e-4, 1.0 - v)) + math.log(1.0 - base)
    return max_val * math.tanh(raw / max_val)


def _score_aligned_group(
    q_rgb: np.ndarray, res_by_j: dict[int, dict[str, object]], burst_ecc_dz: float = 0.006
) -> list[tuple[float, int, dict[str, object]]]:
    valid_items = {
        j: r
        for j, r in res_by_j.items()
        if float(r["valid_mask"]) >= 0.45 and r["w128"] is not None
    }
    if not valid_items:
        return []
    scored_hp = sorted(
        [
            (max(float(r["ecc_hp"]), float(r["direct_hp"]) if bool(r["direct_valid"]) else 0.0), j)
            for j, r in valid_items.items()
        ],
        reverse=True,
    )
    max_hp = scored_hp[0][0]
    contenders = [j for hp, j in scored_hp if hp >= max_hp - 0.08]
    if len(contenders) < 2 and len(scored_hp) >= 2 and scored_hp[1][0] >= max_hp - 0.15:
        contenders = [scored_hp[0][1], scored_hp[1][1]]
    bdiff_map: dict[int, float] = {}
    if len(contenders) >= 2:
        bdiffs = burst_variance(q_rgb, [valid_items[j]["w128"] for j in contenders])
        for j, bd in zip(contenders, bdiffs):
            bdiff_map[j] = float(bd)

    n_burst = sum(1 for hp, _ in scored_hp if hp >= 0.78)
    burst_mode = (n_burst >= 2) and (max_hp >= 0.80)
    ecc_top = max(float(r["ecc_hp"]) for r in valid_items.values())
    min_raw_l1 = min((float(r["raw_l1"]) for r in valid_items.values() if float(r["ecc_hp"]) >= 0.72), default=999.0)
    max_dir_hp = max((float(r["direct_hp"]) for r in valid_items.values() if bool(r["direct_valid"])), default=0.0)
    min_dir_l1 = min(
        (
            float(r["direct_raw_l1"])
            for r in valid_items.values()
            if bool(r["direct_valid"]) and float(r["direct_hp"]) >= 0.80
        ),
        default=999.0,
    )
    l1_gate = max(0.0, min(1.0, (6.0 - min_raw_l1) / 3.0))
    direct_active = max_dir_hp >= max(0.92, max_hp - 0.01)
    direct_l1_gate = max(0.0, min(1.0, (4.0 - min_dir_l1) / 2.0)) if min_dir_l1 < 4.0 else 0.0

    out: list[tuple[float, int, dict[str, object]]] = []
    for j, r in valid_items.items():
        ecc_eff = float(r["ecc_hp"])
        if burst_mode and burst_ecc_dz > 0.0 and 0.0 <= ecc_top - ecc_eff <= burst_ecc_dz:
            ecc_eff = ecc_top
        vm_f = float(r["valid_mask"])
        vm = 1.0 if vm_f >= 0.55 else max(0.0, vm_f / 0.55)
        loc_hp = float(r["loc_hp"])
        ctr_hp = float(r["ctr_hp"])
        rgb_hp = float(r["rgb_hp"])
        lab_sim = float(r["lab_sim"])
        min_blk = float(r["min_blk_hp"])
        zncc_v = float(r["zncc"])
        raw_l1 = float(r["raw_l1"])
        photo = (
            0.35 * max(0.0, ecc_eff)
            + 0.20 * max(0.0, loc_hp)
            + 0.15 * max(0.0, ctr_hp)
            + 0.15 * max(0.0, rgb_hp)
            + 0.15 * max(0.0, lab_sim)
        ) * vm
        snr = (
            0.35 * _excess_snr(ecc_eff, 0.60, 0.992)
            + 0.25 * _excess_snr(loc_hp, 0.50, 0.992)
            + 0.15 * _excess_snr(ctr_hp, 0.55, 0.992)
            + 0.15 * _excess_snr(rgb_hp, 0.58, 0.992)
            + 0.10 * _excess_snr(lab_sim, 0.45, 0.990)
        ) * vm
        bdiff_t, l1_t, dir_t = 0.0, 0.0, 0.0
        if burst_mode:
            snr += (
                0.32 * _excess_snr(ecc_eff, 0.72, 0.992)
                + 0.20 * _excess_snr(loc_hp, 0.62, 0.992)
                + 0.10 * _excess_snr(min_blk, 0.58, 0.992)
                + 0.13 * _excess_snr(ctr_hp, 0.66, 0.992)
                + 0.12 * _excess_snr(rgb_hp, 0.68, 0.992)
                + 0.08 * _excess_snr(lab_sim, 0.50, 0.990)
                + 0.05 * _excess_snr(zncc_v, 0.68, 0.992)
            ) * vm
            bd = bdiff_map.get(j, 0.0)
            if bd > 0.0:
                bdiff_t = (bd + 0.35 * _excess_snr(bd, 0.68, 0.992)) * vm
            if l1_gate > 0.0 and raw_l1 < 25.0:
                l1_t = l1_gate * max(0.0, math.log(10.0 / (max(0.0, raw_l1) + 0.8))) * vm
            if direct_active and bool(r["direct_valid"]):
                dh_s = _excess_snr(float(r["direct_hp"]), 0.72, 0.996, 4.5)
                db_s = _excess_snr(float(r["direct_min_blk"]), 0.60, 0.994, 4.0)
                dl1_v = float(r["direct_raw_l1"])
                dl1_s = (
                    direct_l1_gate * min(2.5, max(0.0, math.log(8.0 / (max(0.0, dl1_v) + 0.5))))
                    if (direct_l1_gate > 0.0 and dl1_v < 25.0)
                    else 0.0
                )
                dir_t = (1.60 * dh_s + 0.75 * db_s + 0.65 * dl1_s) * vm
        sc = 1.25 * photo + 2.60 * snr + 0.85 * bdiff_t + 0.45 * l1_t + dir_t
        out.append((sc, j, r))
    out.sort(key=lambda x: -x[0])
    return out



def direct(ctx, mb, jobs, queries):
    rows, pairs = [], []
    for idx, (qi, j, rid, peak) in enumerate(jobs):
        _, cx, cy, scale, angle = peak
        if not (360 <= scale <= 408 and angle % 90 == 0):
            continue
        ox, oy = int(mb.roi_rx0_np[rid]), int(mb.roi_ry0_np[rid])
        w, h, off = int(mb.roi_rw_np[rid]), int(mb.roi_rh_np[rid]), int(mb.roi_rgb_off_np[rid])
        x, y = round(cx-ox), round(cy-oy)
        x0, y0 = max(0, x-228), max(0, y-228)
        rw, rh = (min(w, x+228)-x0)//3*3, (min(h, y+228)-y0)//3*3
        if min(rw, rh) < 384:
            continue
        k = round(angle/90) % 4
        stride = 3*w
        col, row = (rw-1 if k in (1, 2) else 0), (rh-1 if k in (2, 3) else 0)
        dx, dy = ((3, stride), (stride, -3), (-3, -stride), (-stride, 3))[k]
        tw, th = (rh, rw) if k%2 else (rw, rh)
        rows.append((off+(y0+row)*stride+3*(x0+col), dx, dy, tw//3, th//3, qi))
        pairs.append((idx, qi, k, ox+x0, oy+y0, rw, rh))
    if not rows:
        return {}
    n = len(rows)
    arena = ctx.arena
    stats = arena.alloc((n, 5), np.float32)
    patches = arena.alloc((n, 128, 128, 3))
    work = arena.alloc((n,9,2,129,129),np.float32)
    centers = arena.alloc((n,2),np.int32)
    phases = arena.alloc((n,9,4),np.float32)
    args = (mb.d_out_rgbs, arena.upload(np.array(rows, np.int32)), queries, work, centers)
    kernel = ctx.modules["vision"].launch
    kernel("al_direct_match",n,512,args,stream=ctx.stream)
    kernel("al_direct_phase",(n,9),512,(*args,phases),stream=ctx.stream)
    kernel("al_direct_finish",n,512,(*args,phases,patches,stats),stream=ctx.stream)
    out = {}
    values = stats.to_numpy()
    hits = np.flatnonzero((values[:,0] >= .985) & np.isfinite(values).all(axis=1))
    if hits.size:
        accepted = arena.alloc((len(hits),128,128,3))
        for pos,i in enumerate(hits):
            accepted.view(pos*49152,(49152,)).copy_d2d(patches.view(i*49152,(49152,)))
        pixels = accepted.to_numpy()
        for pos,i in enumerate(hits):
            idx, qi, k, ox, oy, w, h = pairs[i]
            hp, x, y, l1, rim = values[i]
            dx, dy = ((x,y), (w-y,x), (w-x,h-y), (y,h-x))[k]
            out[idx] = (float(ox+dx), float(oy+dy), float(hp), float(l1), float(rim), pixels[pos].copy())
    return out


def verify_batch(ctx, mb, jobs, bank, packed, results, photos):
    exact = direct(ctx, mb, jobs, packed)
    inputs = mb.d_out_rgbs, mb.d_roi_rgb_off, mb.d_roi_rw, mb.d_roi_rh, bank
    q, rid = np.array([(qi, r) for qi, _, r, _ in jobs], np.int32).T
    sc, x, y, scale, ang = np.array([p for _, _, _, p in jobs], np.float32).T
    ox, oy = mb.roi_rx0_np[rid], mb.roi_ry0_np[rid]
    for i, (xx, yy, hp, _, rim, patch) in list(exact.items()):
        qi, j, _, _ = jobs[i]
        m = photo._score_warped_patch(photos[qi], patch, 1., need_grad=False)
        if not np.isfinite(m).all():
            del exact[i]
            continue
        l1 = m[8]
        old = results[qi].get(j)
        if old and old["direct_valid"] and old["direct_raw_l1"] <= l1:
            continue
        results[qi][j] = dict(center=(xx, yy), direct_valid=True, direct_hp=hp,
            direct_raw_l1=l1, direct_min_blk=rim, valid_mask=1., w128=patch,
            ecc_hp=max(hp,m[3]), loc_hp=m[6], ctr_hp=m[7], rgb_hp=m[4], lab_sim=m[5],
            zncc=m[0], raw_l1=l1, min_blk_hp=max(rim,m[9]))
    rest = np.array([i for i in range(len(jobs)) if i not in exact], np.int32)
    if not rest.size:
        return
    cc, cx, cy, side, rot = align.run_coarse_snap_gpu(
        *inputs, rid[rest], q[rest], (x-ox)[rest], (y-oy)[rest], scale[rest], ang[rest])
    finite = np.isfinite([cc, cx, cy, side, rot]).all(axis=0)
    passed = np.flatnonzero(finite & (side > 0) & ((cc >= .12) | (sc[rest] >= .67)))
    if not passed.size:
        return
    keep = rest[passed]
    alive, transform, warped, valid, metrics = align.run_snap_ecc_warp_gpu(
        *inputs, rid[keep], q[keep], cc[passed], cx[passed], cy[passed], side[passed], rot[passed],
        np.zeros(len(keep), np.int32))
    for k in np.flatnonzero(alive & (valid >= .45) & (valid <= 1)):
        i = keep[k]
        qi, j, _, _ = jobs[i]
        m = metrics[k]
        if not np.isfinite(m).all() or (m[3] < .14 and m[0] < .38):
            continue
        if not np.isfinite(transform[k]).all():
            continue
        try:
            p = np.linalg.solve(transform[k], [63.5, 63.5, 1.])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(p).all() or abs(p[2]) < 1.e-8:
            continue
        center = (float(p[0]/p[2]+.5+ox[i]), float(p[1]/p[2]+.5+oy[i]))
        old = results[qi].get(j)
        if old is None or m[3] > max(old["ecc_hp"],old["direct_hp"]):
            results[qi][j] = dict(center=center, transform=transform[k].copy(), origin=(ox[i],oy[i]), valid_mask=valid[k], w128=warped[k].copy(),
                ecc_hp=m[3], loc_hp=m[6], ctr_hp=m[7], rgb_hp=m[4], lab_sim=m[5],
                zncc=m[0], raw_l1=m[8], min_blk_hp=m[9], direct_valid=False, direct_hp=0.)


def rois(ctx, cache, paths, selected, pool):
    selected = {j: [(q,p) for q,p in rows if np.isfinite(p).all() and 0 < p[3] <= 2*max(cache.dims[j])
                    and 0 <= p[1] < cache.dims[j][0] and 0 <= p[2] < cache.dims[j][1]] for j,rows in selected.items()}
    selected = {j: rows for j, rows in selected.items() if rows}
    if any(len(rows)>96 for rows in selected.values()):
        for start in range(0,max(map(len,selected.values())),96):
            yield from rois(ctx,cache,paths,{j:rows[start:start+96] for j,rows in selected.items() if len(rows)>start},pool)
        return
    ids = sorted(selected)
    end = 0
    while end < len(ids):
        start = end
        count = 0
        while end < min(start+40,len(ids)) and (count==0 or count+len(selected[ids[end]])<=96):
            count += len(selected[ids[end]])
            end += 1
        js = ids[start:end]
        boxes, assignments = [], {}
        for j in js:
            rects = {}
            assignments[j] = []
            for qi, peak in selected[j]:
                _, x, y, scale, _ = peak
                r = int(max(340, scale*.92))
                box = (int(x)-r, int(y)-r, int(x)+r, int(y)+r)
                assignments[j].append((qi,rects.setdefault(box,len(rects)),peak))
            boxes.append(list(rects))
        batches, miss = jpeg.decode_batch_420_gpu_multi_rois_presynced(cache, js, boxes, ctx)
        miss = [i for i in miss if paths[js[i]].suffix.lower() in (".jpg",".jpeg")]
        raw = {}
        if miss:
            read = [js[i] for i in miss if js[i] not in cache.raw]
            raw = dict(zip(read, pool.map(Path.read_bytes, (paths[j] for j in read))))
            data = [cache.raw.get(js[i]) or raw[js[i]] for i in miss]
            batch = jpeg.decode_batch_420_gpu_multi_rois(data, [boxes[i] for i in miss], ctx, cache.headers, [js[i] for i in miss])
            if batch is not None:
                batches.append((miss, batch))
        done = set()
        for used, mb in batches:
            jobs = []
            for local, slices in mb.roi_slices_by_orig.items():
                j = js[used[local]]
                if mb.img_ok_by_orig[local]:
                    done.add(j)
                    jobs.extend((q,j,slices[k],p) for q,k,p in assignments[j])
            if jobs:
                yield mb, jobs
        def fallback(i):
            j = js[i]
            compressed = cache.raw.get(j) or raw.get(j)
            im = decode_rgb(compressed) if compressed else rgb(paths[j])
            return i, [im[max(y,0):b, max(x,0):r].copy() for x,y,r,b in boxes[i]]
        for i, crops in pool.map(fallback, [i for i,j in enumerate(js) if j not in done]):
            j = js[i]
            offsets = jpeg._offsets(np.array([c.size for c in crops], np.int64))
            h,w = np.array([c.shape[:2] for c in crops], np.int32).T
            x,y = np.maximum(0, np.array(boxes[i], np.int32)[:, :2]).T
            up = ctx.arena.upload
            ids_local = list(range(len(crops)))
            mb = jpeg.GpuMultiRoiBatch(up(np.concatenate([c.ravel() for c in crops])), up(offsets), up(w),
                up(h), offsets, x, y, w, h, np.ones(len(crops), bool), {0: True}, {0: ids_local})
            yield mb, [(q,j,k,p) for q,k,p in assignments[j]]


def decode_rgb(raw):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError("invalid gallery image")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def lock_reason(rows, gap, siblings, intra, tail, retry):
    if not rows or len(rows) < siblings:
        return "missing"
    score, _, top = rows[0]
    hp = max(top["ecc_hp"], top["direct_hp"])
    others = [r for _,_,r in rows[1:]]
    other = max((max(r["ecc_hp"],r["direct_hp"]) for r in others), default=0.)
    margin = score - (rows[1][0] if others else -1.)
    l1, block, valid = top["raw_l1"], top["min_blk_hp"], top["valid_mask"]
    dl = min((r["raw_l1"] for r in others), default=999.) - l1
    if intra < .08 and not (hp >= .97 and block >= .80):
        return "repetitive"
    if (retry and siblings > 1 and top["direct_valid"] and top["direct_hp"] >= .999
            and valid == 1. and block >= .99 and l1 <= .15 and margin >= 5.
            and hp > other and gap >= .06 and dl >= .75
            and all(not r["direct_valid"] or r["direct_raw_l1"] > l1+.75 for r in others)):
        return "lock_pixels"
    if hp-other < .025 or (siblings > 1 and margin < 2.8):
        return "ambiguous"
    if valid >= .90 and block >= .88:
        if top["direct_valid"] and hp >= .985 and l1 <= 1.5 and (siblings <= 1 or dl >= 1.5):
            return "lock_exact"
        if hp >= .97 and hp-other >= .08:
            return "lock_structural"
    def dead(n):
        return len(tail)>=n and max(tail[-n:]) < .45
    if siblings <= 1 and gap >= .12 and hp >= .955 and block >= .78 and l1 <= 3. and other < .40 and valid >= .82:
        return "lock_isolated"
    edge = gap >= .18 or (gap >= .06 and dead(4)) or (hp >= .996 and l1 <= .8 and other < .50)
    if edge and hp >= .88 and hp-other >= .12 and block >= .65 and valid >= .80:
        return "lock_single"
    if (gap >= .18 or (gap >= .10 and dead(6))) and hp >= .955 and l1 <= 3.5 and block >= .74 and valid >= .82 and margin >= 2.8 and dl >= 2.:
        return "lock_burst"
    return "edge" if not edge else "photometry"


def load_weights(ctx):
    ctx.bind()
    for key, name in (("enc_b","m_emb"), ("kp","m_kp"),
                      ("lg","m_sp"), ("dense","m_dn")):
        ctx.call("load_"+key, os.fsencode(PTX_DIR / (name+".bin")))


def predictions(queries, info, dims, qi_by_name, ranks, order, peaks):
    kinds = {str(q.get("type","")).strip().lower() for q in queries}
    unique_qids = {q["query_id"] for q in queries}
    split_task_ids = len(unique_qids)==len(queries) and "retrieval" in kinds and "grounding" in kinds
    seen, out = set(), []
    for query in queries:
        qid = query["query_id"]
        if qid in seen:
            continue
        seen.add(qid)
        q = qi_by_name[query["image_patch"]]
        kind = str(query.get("type","")).strip().lower()
        ids = list(dict.fromkeys([j for _,j,_ in ranks[q]]+order[q].tolist()))[:50]
        j = ids[0]
        if not split_task_ids or kind=="retrieval":
            out.append(dict(query_id=qid,type="retrieval",ranking=[info[k]["image_id"] for k in ids]))
        if not split_task_ids or kind!="retrieval":
            score, _, record = ranks[q][0] if ranks[q] else (0.,j,dict(center=peaks[q,j,1:3]))
            x,y = record["center"]
            w,h = dims[j]
            if not np.isfinite([x,y]).all():
                x,y = w/2,h/2
            bbox = [float(np.clip(x-64,0,max(0,w-128))),float(np.clip(y-64,0,max(0,h-128))),128.,128.]
            out.append(dict(query_id=qid,type="grounding",image_id=info[j]["image_id"],category_id=1,
                            score=float(score) if math.isfinite(score) else 0.,bbox=bbox))
    return out


def predict(root):
    assert "torch" not in sys.modules
    cv2.setNumThreads(1)
    started = time.perf_counter()
    times = {}
    def mark(name):
        nonlocal started
        now = time.perf_counter()
        times[name] = round(now-started, 4)
        started = now
        if os.environ.get("AERO_PROFILE") == "1":
            print(name, times[name], flush=True)

    def path(name):
        parent = (root/name).parent
        if parent not in dirs:
            dirs[parent] = parent.resolve()
        p = dirs[parent] / (root/name).name
        if p.is_symlink() or p.name == "..":
            p = p.resolve()
        if not p.is_relative_to(root):
            raise ValueError(name)
        return p

    dirs = {}
    info = json.loads((root/"info.json").read_bytes())
    queries = json.loads((root/"queries.json").read_bytes())
    patches = list(dict.fromkeys(q["image_patch"] for q in queries))
    qi_by_name = {name: i for i, name in enumerate(patches)}
    paths = [path("images/"+im["file_name"]) for im in info]
    dims = [(im["width"], im["height"]) for im in info]
    if any(w <= 0 or h <= 0 for w,h in dims):
        raise ValueError("invalid gallery dimensions")
    if not patches or not paths:
        raise ValueError("empty input")
    if len({im["image_id"] for im in info}) != len(info):
        raise ValueError("duplicate gallery image ID")
    prefer_local_cpus()
    with ExitStack() as stack:
        workers = min(16,len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count() or 4)
        pool = ThreadPoolExecutor(max_workers=workers)
        def prepare(p):
            im = cv2.resize(rgb(p),(128,128),interpolation=cv2.INTER_AREA)
            return im, photo._prep_query_photo(im), align._prep_q_fast_grid(im)
        prepared = pool.map(prepare, map(path,patches))
        chunk = 24
        window = 2*chunk
        first = [pool.submit(Path.read_bytes, p) for p in paths[:window]]
        ctx = stack.enter_context(CudaContext())
        staging = stack.enter_context(closing(CudaStream(ctx)))
        stack.enter_context(pool)
        ctx.load_modules()
        future = pool.submit(load_weights, ctx)
        mark("init")
        ims, photos, grids = zip(*prepared)
        ims = np.stack(ims)
        bank_job = pool.submit(align.prepare_query_bank,photos,grids,pool,staging) if workers>1 else None
        mark("query_prep")
        cache = jpeg.GpuJpegPreSyncCache(ctx.cache_bytes)
        cache.raw = {}
        cache.dims = dims
        small = []
        raw_bytes = 0
        slots = [stack.enter_context(closing(jpeg.ThumbnailSlot(ctx.stream,chunk))) for _ in range(2)]
        def batches(reads):
            previous = None
            for i in range(0, len(paths), chunk):
                js = list(range(i, min(i+chunk,len(paths))))
                data = [job.result() for job in reads[:chunk]]
                del reads[:chunk]
                reads.extend(pool.submit(Path.read_bytes,p) for p in paths[i+window:i+window+chunk])
                slot = slots[(i//chunk)%2]
                jpeg.decode_batch_420_gpu_rgb8(data,ctx,cache.headers,js,slot=slot)
                if previous:
                    yield previous[0],previous[1],previous[2].finish(cache)
                previous = js,data,slot
            yield previous[0],previous[1],previous[2].finish(cache)
        for js,data,batch in batches(first):
            def thumbnail(raw):
                full = decode_rgb(raw)
                h,w = full.shape[:2]
                return (w,h), cv2.resize(full,((w+7)//8,(h+7)//8),interpolation=cv2.INTER_AREA)
            missing = [k for k in range(len(js)) if not batch or k not in batch.orig_idx_to_slot]
            fallback = pool.map(thumbnail, (data[k] for k in missing))
            for local,j in enumerate(js):
                im = batch.get_gpu_hwc(local) if batch else None
                if j not in cache.key_map and raw_bytes+len(data[local]) <= 512 << 20:
                    cache.raw[j] = data[local]
                    raw_bytes += len(data[local])
                if im is None:
                    dims[j], thumb = next(fallback)
                    im = ctx.arena.upload(thumb)
                if im.shape[:2] != tuple((v+7)//8 for v in dims[j][::-1]):
                    raise ValueError(f"dimensions disagree for {paths[j]}")
                small.append(im)
            del batch, data
        del first
        ctx.arena.trim()
        ctx.stream.trim_staging()
        mark("jpeg")
        runner = np.full((len(ims),len(paths),3,5), -np.inf, np.float32)
        peaks = scan(ctx, small, dims, ims, (0,), (384,), runner)
        mark("pass_a")
        bank = align.build_gpu_query_bank(ctx, bank_job.result() if bank_job else align.prepare_query_bank(photos,grids,pool,staging))
        del bank_job
        packed = bank.d_direct
        ctx.stream.synchronize()
        staging.close()
        results = [{} for im in ims]
        ranks = [[] for im in ims]
        mark("bank")
        original = peaks.copy()
        pending = list(range(len(ims)))
        trace = {}
        for phase in range(2):
            if not pending:
                break
            if phase:
                retry = [q for q in pending if peaks[q,:,0].max() < .955]
                changes = {}
                if retry:
                    runners = runner[retry].copy()
                    ext = scan(ctx,small,dims,ims[retry],(0,-7,7,90,180,270),(324,384,444),runners,peaks[retry])
                    changes = dict(zip(retry,ext[:,:,0] > peaks[retry,:,0]))
                    peaks[retry],runner[retry] = ext,runners
                mark("pass_a_retry")
            cal, order, raw = _compute_cal_orders(peaks[:,:,0])
            selected = defaultdict(list)
            gaps, groups = {}, {}
            tails = {}
            reduced = {}
            for q in pending:
                sc = peaks[q,:,0]
                j0 = raw[q,0]
                best = sc[j0]
                close = [j for j in raw[q,:12] if sc[j] >= best-.06]
                groups[q] = close
                if not phase:
                    if best < .72:
                        continue
                    js = close
                else:
                    if best < .56:
                        continue
                    js = close.copy()
                    threshold = max(.45,best-.18)
                    for a,b in zip(order[q,:12],raw[q,:12]):
                        if len(js)<12 and a not in js and (len(js)<4 or sc[a]>=threshold):
                            js.append(a)
                        if b not in js and len(js)<12 and sc[b]>=threshold:
                            js.append(b)
                        if len(js)>=12:
                            break
                tails[q] = js[-6:]
                gaps[q] = best-next((sc[j] for j in raw[q] if j not in js),-1.)
                for k,j in enumerate(js):
                    if j in results[q] and not (phase and q in changes and changes[q][j]):
                        continue
                    if k>=4 and j not in close and sc[j]<.78:
                        if j not in reduced:
                            reduced[j] = small[j].to_numpy()
                        _,x,y,scale,ang = peaks[q,j]
                        threshold = .18 if grids[q][0] else .22
                        if photo._coarse_snap_small(reduced[j],x/8,y/8,scale/8,ang,grids[q],threshold)<threshold:
                            continue
                    selected[j].append((q,peaks[q,j]))
                    if j in close:
                        for alt in runner[q,j]:
                            if alt[0] >= sc[j]-.08 and np.linalg.norm(alt[1:3]-peaks[q,j,1:3]) > 80:
                                selected[j].append((q,alt))
            if os.environ.get("AERO_PROFILE")=="1":
                print("pairs",sum(map(len,selected.values())), "cached",len(cache.key_map),flush=True)
            for mb,jobs in rois(ctx,cache,paths,selected,pool):
                verify_batch(ctx,mb,jobs,bank,packed,results,photos)
            for q in gaps:
                ranks[q] = _score_aligned_group(ims[q],results[q])
                exact = [row for row in ranks[q] if row[2]["direct_valid"]
                         and row[2]["direct_hp"]>=.985 and row[2]["direct_min_blk"]>=.88]
                if exact:
                    hit = min(exact,key=lambda row:row[2]["direct_raw_l1"])
                    if hit[2]["direct_raw_l1"]<=1.5:
                        ranks[q].remove(hit)
                        ranks[q].insert(0,hit)
                gaps[q] = peaks[q,:,0].max()-next((peaks[q,k,0] for k in raw[q] if k not in results[q]),-1.)
            def resolved(q):
                if q not in gaps or not ranks[q]:
                    return False
                j = ranks[q][0][1]
                if not all(k in results[q] for k in groups[q]) and not phase:
                    return False
                siblings = len(groups[q])
                if phase:
                    siblings = sum(k in groups[q] and r["ecc_hp"]>=.65 for _,k,r in ranks[q])
                intra = peaks[q,j,0]-runner[q,j,0,0]
                tail = [max(results[q][k]["ecc_hp"],results[q][k]["direct_hp"]) if k in results[q] else 1. for k in tails[q]]
                reason = lock_reason(ranks[q],gaps[q],siblings,intra,tail,phase)
                accept = reason.startswith("lock_")
                if os.getenv("AERO_REJECTIONS"):
                    print("decision",json.dumps([q,phase,reason,info[j]["image_id"],gaps[q],siblings,
                        float(intra) if np.isfinite(intra) else None,tail,
                        [[s,info[k]["image_id"],r["ecc_hp"],r["direct_hp"],r["raw_l1"],r["min_blk_hp"],r["valid_mask"]] for s,k,r in ranks[q]]],default=float))
                if accept:
                    trace[q] = ("retry" if phase else "pass_b",j,float(gaps[q]),siblings,float(intra) if np.isfinite(intra) else None)
                return accept
            pending = [q for q in pending if not resolved(q)]
            if phase and os.getenv("AERO_REJECTIONS"):
                print("empty",json.dumps([[q,"threshold" if q not in gaps else "no_valid"] for q in pending if q not in gaps or not ranks[q]]),flush=True)
            ctx.arena.trim()
            mark("pass_b_retry" if phase else "pass_b")
        del bank, packed, reduced, grids, results
        photos = {q:photos[q] for q in pending}
        keep = {j for q in pending for j in order[q,:100]}
        cache.select(keep)
        ctx.arena.trim()
        if future:
            try:
                future.result()
            except (RuntimeError, MemoryError, OSError) as error:
                print("Background model load failed", error, file=sys.stderr, flush=True)
                cache.clear()
                ctx.arena.trim()
                future = None
        if pending:
            if not future:
                load_weights(ctx)
            mark("load")
            from refine import refine
            refine(ctx, ims, small, paths, cache, peaks, order, pending, ranks, mark, pool, dims, cal, runner, photos, trace, original)
        assert "torch" not in sys.modules
        out = predictions(queries,info,dims,qi_by_name,ranks,order,peaks)
        if os.environ.get("AERO_PROFILE")=="1":
            for query in queries:
                q = qi_by_name[query["image_patch"]]
                if q in trace:
                    stage,j,*details = trace.pop(q)
                    print("lock",json.dumps([query["query_id"],stage,info[j]["image_id"],*details],default=float))
        mark("fusion")
        if os.environ.get("AERO_PROFILE") == "1":
            print(json.dumps(dict(times=times, pending_b=len(pending))),flush=True)
        return out
