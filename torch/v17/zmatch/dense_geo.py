from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .aligned_verify import AlignedQueryBank, verify_aligned_crop_batch
from .backbone import GPU_IMG_CACHE, DinoBackbone, gpu_free_gib, gpu_total_gib, is_high_vram, maybe_empty_cache
from .eloftr_geo import ELoFTRMatcher
from .geometry import (
    dihedral_views,
    fit_similarity_wls,
    prep_patch_tensor,
    solve_similarity_2pt,
    spatial_grid_coverage,
    unit_grid_pts,
    warp_aligned_crop,
    warp_aligned_crop_np,
)
from .io_utils import is_rgb_cached, prefetch, read_rgb, read_rgb_half
from .local_geo import LocalMatcher, _rgb_to_gray_01
from .roma_geo import RoMaMatcher
from .types import (
    AlignedResult,
    Config,
    Dataset,
    DenseResult,
    LocalGeoResult,
    ScanResult,
    SimilarityTransform,
)

_HYP_PAIR_CACHE: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _io_workers(cfg: Config) -> int:
    if os.name != "nt":
        return max(4, min(64, int(os.cpu_count() or cfg.io_threads)))
    return max(1, min(8, cfg.io_threads))


def _io_ahead(base: int) -> int:
    return max(base, 32) if os.name != "nt" else base


def _take_strided(pool: list[tuple[int, int]], count: int) -> list[tuple[int, int]]:
    n = len(pool)
    if count <= 0 or n == 0:
        return []
    if count >= n:
        return pool
    return [pool[(k * n) // count] for k in range(count)]


def _make_hypothesis_pairs(
    num_corr: int, num_hyp: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (num_corr, num_hyp, device)
    cached = _HYP_PAIR_CACHE.get(key)
    if cached is not None:
        return cached

    if num_corr < 2 or num_hyp <= 0:
        empty = torch.empty((0,), device=device, dtype=torch.long)
        res = (empty, empty)
        _HYP_PAIR_CACHE[key] = res
        return res

    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    top1 = min(16, num_corr)
    tier1 = [(a, b) for b in range(1, top1) for a in range(b)]
    for pair in tier1[:num_hyp]:
        pairs.append(pair)
        seen.add(pair)

    rem = num_hyp - len(pairs)
    if rem > 0 and num_corr > top1:
        top2 = min(32, num_corr)
        tier2 = [
            (a, b)
            for a in range(top2)
            for b in range(max(a + 1, top1), top2)
            if (a, b) not in seen
        ]
        tier3 = [
            (a, b)
            for a in range(num_corr)
            for b in range(max(a + 1, top2), num_corr)
            if (a, b) not in seen
        ]
        if tier3:
            take2 = min(len(tier2), (rem * 2) // 3)
            for pair in _take_strided(tier2, take2):
                pairs.append(pair)
                seen.add(pair)
            rem = num_hyp - len(pairs)
            take3 = min(len(tier3), rem)
            for pair in _take_strided(tier3, take3):
                pairs.append(pair)
                seen.add(pair)
        else:
            for pair in _take_strided(tier2, min(len(tier2), rem)):
                pairs.append(pair)
                seen.add(pair)

    rem = num_hyp - len(pairs)
    if rem > 0:
        leftover = [
            (a, b)
            for a in range(num_corr)
            for b in range(a + 1, num_corr)
            if (a, b) not in seen
        ]
        for pair in _take_strided(leftover, min(len(leftover), rem)):
            pairs.append(pair)
            seen.add(pair)

    i1 = torch.tensor([p[0] for p in pairs], device=device, dtype=torch.long)
    i2 = torch.tensor([p[1] for p in pairs], device=device, dtype=torch.long)
    res = (i1, i2)
    _HYP_PAIR_CACHE[key] = res
    return res


class DenseQueryBank:
    @torch.inference_mode()
    def __init__(
        self,
        backbone: DinoBackbone,
        patch_imgs: Sequence[np.ndarray | None],
        qk: int,
        batch_size: int,
        active_queries: set[int] | None = None,
    ) -> None:
        self.qk = int(qk)
        nq = self.qk * self.qk
        q_res = self.qk * 14
        device = backbone.device
        embed_dim = backbone.embed_dim
        num_patches = len(patch_imgs)

        self.qpos = unit_grid_pts(self.qk, device)

        if num_patches == 0:
            self.tokens = torch.empty((0, 8, nq, embed_dim), device=device, dtype=torch.float16)
            self.clean = torch.empty((0, 8, nq), device=device, dtype=torch.float32)
            return

        view_bs = max(1, int(batch_size))
        patch_step = max(1, view_bs // 8)
        if active_queries is not None and len(active_queries) < num_patches:
            act_ids = sorted(q for q in active_queries if 0 <= q < num_patches)
            self.tokens = torch.zeros((num_patches, 8, nq, embed_dim), device=device, dtype=torch.float16)
            self.clean = torch.zeros((num_patches, 8, nq), device=device, dtype=torch.float32)
            for start in range(0, len(act_ids), patch_step):
                sub_ids = act_ids[start : start + patch_step]
                p = len(sub_ids)
                batch = torch.cat(
                    [prep_patch_tensor(patch_imgs[qi], q_res, device) for qi in sub_ids],
                    dim=0,
                )
                views = dihedral_views(batch)
                if views.shape[0] <= view_bs:
                    tok, cln = backbone.extract_dense(views)
                else:
                    sub_tok: list[torch.Tensor] = []
                    sub_cln: list[torch.Tensor] = []
                    for v0 in range(0, views.shape[0], view_bs):
                        t_sub, c_sub = backbone.extract_dense(views[v0 : v0 + view_bs])
                        sub_tok.append(t_sub)
                        sub_cln.append(c_sub)
                    tok = torch.cat(sub_tok, dim=0)
                    cln = torch.cat(sub_cln, dim=0)
                idx_t = torch.tensor(sub_ids, device=device, dtype=torch.long)
                self.tokens[idx_t] = tok.half().reshape(p, 8, nq, embed_dim)
                self.clean[idx_t] = cln.float().reshape(p, 8, nq)
            return

        tokens_list: list[torch.Tensor] = []
        clean_list: list[torch.Tensor] = []

        for start in range(0, num_patches, patch_step):
            chunk = patch_imgs[start : start + patch_step]
            p = len(chunk)
            batch = torch.cat(
                [prep_patch_tensor(img, q_res, device) for img in chunk],
                dim=0,
            )
            views = dihedral_views(batch)
            if views.shape[0] <= view_bs:
                tok, cln = backbone.extract_dense(views)
            else:
                sub_tok = []
                sub_cln = []
                for v0 in range(0, views.shape[0], view_bs):
                    t_sub, c_sub = backbone.extract_dense(views[v0 : v0 + view_bs])
                    sub_tok.append(t_sub)
                    sub_cln.append(c_sub)
                tok = torch.cat(sub_tok, dim=0)
                cln = torch.cat(sub_cln, dim=0)

            tokens_list.append(tok.half().reshape(p, 8, nq, embed_dim))
            clean_list.append(cln.float().reshape(p, 8, nq))

        self.tokens = torch.cat(tokens_list, dim=0).contiguous()
        self.clean = torch.cat(clean_list, dim=0).contiguous()


@torch.inference_mode()
def verify_dense_batch(
    q_tokens: torch.Tensor,
    q_clean: torch.Tensor,
    r_tokens: torch.Tensor,
    r_clean: torch.Tensor,
    qpos: torch.Tensor,
    rpos_unit: torch.Tensor,
    centers_xy_s: Sequence[tuple[float, float, float]],
    peak_indices: Sequence[int],
    rk: int,
    reg_mult: float,
    tau: float = 0.08,
    max_corr: int = 48,
    num_hyp: int = 192,
) -> list[DenseResult]:
    m = q_tokens.shape[0]
    if m == 0:
        return []

    n_views = q_tokens.shape[1]
    nq = q_tokens.shape[2]
    nr = r_tokens.shape[1]
    device = q_tokens.device

    C = min(int(max_corr), nq)
    if C < 2 or nr == 0 or num_hyp <= 0:
        return [DenseResult.empty(int(p)) for p in peak_indices]

    if r_tokens.dtype != q_tokens.dtype:
        r_tokens = r_tokens.to(dtype=q_tokens.dtype)
    S = torch.bmm(
        q_tokens.reshape(m, n_views * nq, -1), r_tokens.transpose(1, 2)
    ).view(m, n_views, nq, nr).float()

    q_ok = q_clean >= 0.25
    r_ok = r_clean >= 0.25
    pair_ok = q_ok[:, :, :, None] & r_ok[:, None, None, :]
    S.masked_fill_(~pair_ok, -1e4)

    tau_f = float(tau)
    S.div_(tau_f)
    P = F.softmax(S, dim=-1)
    P.mul_(F.softmax(S, dim=-2))
    P.mul_(pair_ok)

    best_r = P.argmax(dim=-1)
    conf = P.gather(-1, best_r.unsqueeze(-1)).squeeze(-1)
    sim_v = S.gather(-1, best_r.unsqueeze(-1)).squeeze(-1).mul_(tau_f)
    del S, P, pair_ok
    rank_score = conf * sim_v.clamp(min=0.0)

    _, top_q_idx = rank_score.topk(C, dim=-1)
    sel_r_idx = best_r.gather(-1, top_q_idx)
    sel_sim = sim_v.gather(-1, top_q_idx)
    sel_conf = conf.gather(-1, top_q_idx)

    corr_w = sel_conf.clamp(min=0.0).sqrt() * sel_sim.clamp(min=0.0)
    corr_w = torch.where((sel_sim >= 0.20) & (sel_conf > 1e-6), corr_w, torch.zeros_like(corr_w))

    s_win = torch.tensor([c[2] for c in centers_xy_s], device=device, dtype=torch.float32)
    reg_span = s_win * float(reg_mult)
    q_pts = qpos[top_q_idx]
    r_pts = rpos_unit[sel_r_idx] * reg_span[:, None, None, None]

    B = m * n_views
    q_b = q_pts.reshape(B, C, 2)
    r_b = r_pts.reshape(B, C, 2)
    w_b = corr_w.reshape(B, C)
    sim_b = sel_sim.reshape(B, C)
    s_b = s_win[:, None].expand(m, n_views).reshape(B)
    span_b = reg_span[:, None].expand(m, n_views).reshape(B)
    tok_px_b = span_b / float(rk)

    i1, i2 = _make_hypothesis_pairs(C, int(num_hyp), device)
    a, b, tx, ty, scale, valid_base = solve_similarity_2pt(
        q_b[:, i1], q_b[:, i2], r_b[:, i1], r_b[:, i2], min_baseline=0.14
    )

    max_angle = math.radians(52.0)
    min_scale_b = (0.35 * s_b).clamp(min=20.0)
    max_scale_b = (2.6 * s_b).clamp(max=1400.0)
    max_shift_b = 0.48 * span_b

    valid_h = (
        valid_base
        & (w_b[:, i1] > 0.0)
        & (w_b[:, i2] > 0.0)
        & (torch.atan2(b, a).abs() <= max_angle)
        & (scale >= min_scale_b[:, None])
        & (scale <= max_scale_b[:, None])
        & (tx.abs() <= max_shift_b[:, None])
        & (ty.abs() <= max_shift_b[:, None])
    )

    pred_x = a[:, :, None] * q_b[:, None, :, 0] - b[:, :, None] * q_b[:, None, :, 1] + tx[:, :, None]
    pred_y = b[:, :, None] * q_b[:, None, :, 0] + a[:, :, None] * q_b[:, None, :, 1] + ty[:, :, None]
    thr = torch.minimum(
        torch.maximum(0.11 * scale, 1.4 * tok_px_b[:, None]),
        0.16 * span_b[:, None],
    ).clamp(min=1e-6)
    err2 = ((pred_x - r_b[:, None, :, 0]) ** 2 + (pred_y - r_b[:, None, :, 1]) ** 2) / (
        thr[:, :, None] ** 2
    )
    msac = (w_b[:, None, :] * (1.0 - err2).clamp(min=0.0)).sum(dim=-1)
    msac = torch.where(valid_h, msac, torch.full_like(msac, -1.0))

    best_msac_v, best_h_v = msac.max(dim=1)
    best_msac_m, best_v_m = best_msac_v.view(m, n_views).max(dim=1)

    m_idx = torch.arange(m, device=device)
    win_b = m_idx * n_views + best_v_m
    win_h = best_h_v[win_b]

    q_win = q_b[win_b]
    r_win = r_b[win_b]
    w_win = w_b[win_b]
    sim_win = sim_b[win_b]

    cur_a = a[win_b, win_h]
    cur_b = b[win_b, win_h]
    cur_tx = tx[win_b, win_h]
    cur_ty = ty[win_b, win_h]

    min_scale_m = (0.35 * s_win).clamp(min=20.0)
    max_scale_m = (2.6 * s_win).clamp(max=1400.0)
    max_shift_m = 0.48 * reg_span
    tok_px_m = reg_span / float(rk)
    has_hyp = best_msac_m > 0.0

    for _ in range(2):
        cur_scale = torch.sqrt((cur_a * cur_a + cur_b * cur_b).clamp(min=1e-12))
        thr_m = torch.minimum(
            torch.maximum(0.11 * cur_scale, 1.4 * tok_px_m),
            0.16 * reg_span,
        ).clamp(min=1e-6)
        px = cur_a[:, None] * q_win[:, :, 0] - cur_b[:, None] * q_win[:, :, 1] + cur_tx[:, None]
        py = cur_b[:, None] * q_win[:, :, 0] + cur_a[:, None] * q_win[:, :, 1] + cur_ty[:, None]
        err2_m = ((px - r_win[:, :, 0]) ** 2 + (py - r_win[:, :, 1]) ** 2) / (thr_m[:, None] ** 2)
        inl_w = w_win * (1.0 - err2_m).clamp(min=0.0)

        a_r, b_r, tx_r, ty_r, valid_r = fit_similarity_wls(q_win, r_win, inl_w)
        scale_r = torch.sqrt((a_r * a_r + b_r * b_r).clamp(min=1e-12))
        accept = (
            has_hyp
            & valid_r
            & (torch.atan2(b_r, a_r).abs() <= max_angle)
            & (scale_r >= min_scale_m)
            & (scale_r <= max_scale_m)
            & (tx_r.abs() <= max_shift_m)
            & (ty_r.abs() <= max_shift_m)
        )
        cur_a = torch.where(accept, a_r, cur_a)
        cur_b = torch.where(accept, b_r, cur_b)
        cur_tx = torch.where(accept, tx_r, cur_tx)
        cur_ty = torch.where(accept, ty_r, cur_ty)

    final_scale = torch.sqrt((cur_a * cur_a + cur_b * cur_b).clamp(min=1e-12))
    thr_f = torch.minimum(
        torch.maximum(0.11 * final_scale, 1.4 * tok_px_m),
        0.16 * reg_span,
    ).clamp(min=1e-6)
    px_f = cur_a[:, None] * q_win[:, :, 0] - cur_b[:, None] * q_win[:, :, 1] + cur_tx[:, None]
    py_f = cur_b[:, None] * q_win[:, :, 0] + cur_a[:, None] * q_win[:, :, 1] + cur_ty[:, None]
    err2_f = ((px_f - r_win[:, :, 0]) ** 2 + (py_f - r_win[:, :, 1]) ** 2) / (thr_f[:, None] ** 2)

    inlier_mask = has_hyp[:, None] & (err2_f < 1.0) & (sim_win > 0.22) & (w_win > 0.0)
    inlier_count = inlier_mask.sum(dim=1)
    coverage = spatial_grid_coverage(q_win, inlier_mask, grid=3)
    final_msac = (w_win * (1.0 - err2_f).clamp(min=0.0)).sum(dim=1)
    valid_final = has_hyp & (inlier_count >= 3)
    final_score = torch.where(
        valid_final,
        final_msac * (0.5 + 0.5 * coverage),
        torch.zeros_like(final_msac),
    )

    packed = torch.stack((final_score, inlier_count, coverage, valid_final, cur_a, cur_b, cur_tx, cur_ty, best_v_m))
    score_list, inl_list, cov_list, valid_list, a_list, b_list, tx_list, ty_list, v_list = packed.cpu().tolist()

    results: list[DenseResult] = []
    for t in range(m):
        cx_crop, cy_crop, _ = centers_xy_s[t]
        if valid_list[t]:
            tf: SimilarityTransform | None = SimilarityTransform(
                cx=float(cx_crop + tx_list[t]),
                cy=float(cy_crop + ty_list[t]),
                a=float(a_list[t]),
                b=float(b_list[t]),
                view_idx=int(v_list[t]),
            )
        else:
            tf = None
        results.append(
            DenseResult(
                score=float(score_list[t]),
                inliers=int(inl_list[t]),
                coverage=float(cov_list[t]),
                transform=tf,
                peak_idx=int(peak_indices[t]),
            )
        )
    return results


def _scale_tf_img(tf: SimilarityTransform, sx: float, sy: float) -> SimilarityTransform:
    if abs(sx - 1.0) < 1e-4 and abs(sy - 1.0) < 1e-4:
        return tf
    sc = 0.5 * (sx + sy)
    return SimilarityTransform(tf.cx * sx, tf.cy * sy, tf.a * sc, tf.b * sc, tf.view_idx)


def _load_opt_half(im: object, use_half: bool) -> tuple[np.ndarray | None, int, int]:
    if use_half and os.environ.get("ZM_HALF_OPT", "1").strip().lower() not in ("0", "false", "no", "off"):
        return read_rgb_half(im.path, im.width, im.height)
    rgb = read_rgb(im.path)
    if rgb is None:
        return None, 0, 0
    return rgb, int(rgb.shape[1]), int(rgb.shape[0])


def _load_opt_half_or_gpu(
    im: object, use_half: bool, device: torch.device
) -> tuple[torch.Tensor | None, np.ndarray | None, int, int]:
    if GPU_IMG_CACHE.enabled(device):
        hit = GPU_IMG_CACHE.get(im.path, use_half, device)
        if hit is not None:
            return hit[0], None, hit[1], hit[2]
    rgb, ow, oh = _load_opt_half(im, use_half)
    return None, rgb, ow, oh


def _vram_ok(device: torch.device, min_free_gib: float = 5.0) -> bool:
    if device.type != "cuda":
        return True
    return gpu_free_gib(device) >= float(min_free_gib)


def _finalize_img_gpu(
    path: str,
    ig_hit: torch.Tensor | None,
    rgb: np.ndarray | None,
    orig_w: int,
    orig_h: int,
    device: torch.device,
    want_upload: bool,
    allow_cache: bool = True,
    rois=None,
) -> tuple[torch.Tensor | None, np.ndarray | None, int, int, bool]:
    if rois:
        return None, None, orig_w, orig_h, False
    if ig_hit is not None:
        ah, aw = int(ig_hit.shape[2]), int(ig_hit.shape[3])
        return ig_hit, None, aw, ah, (aw < orig_w) or (ah < orig_h)
    if rgb is None or rgb.size == 0:
        return None, None, 0, 0, False
    ah, aw = int(rgb.shape[0]), int(rgb.shape[1])
    is_h = (aw < orig_w) or (ah < orig_h)
    want_cache = allow_cache and GPU_IMG_CACHE.enabled(device) and _vram_ok(device, 5.0)
    if want_cache or want_upload:
        ig = (
            torch.from_numpy(rgb if rgb.flags.c_contiguous else np.ascontiguousarray(rgb))
            .to(device=device, non_blocking=True)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        if want_cache:
            GPU_IMG_CACHE.put(path, is_h, ig, orig_w, orig_h)
        return ig, None, aw, ah, is_h
    return None, rgb, aw, ah, is_h


def _merge_img_rois_dg(
    boxes: list[tuple[int, int, int, int]],
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    if not boxes:
        return [], []
    clusters: list[list[int]] = []
    assign: list[int] = []
    for x0, y0, x1, y1 in boxes:
        ba = (x1 - x0) * (y1 - y0)
        best_c = -1
        best_ratio = 1.12
        for ci, c in enumerate(clusters):
            ux0 = x0 if x0 < c[0] else c[0]
            uy0 = y0 if y0 < c[1] else c[1]
            ux1 = x1 if x1 > c[2] else c[2]
            uy1 = y1 if y1 > c[3] else c[3]
            ua = (ux1 - ux0) * (uy1 - uy0)
            ca = (c[2] - c[0]) * (c[3] - c[1])
            ratio = float(ua) / float(max(1, ba + ca))
            if ratio < best_ratio:
                best_ratio = ratio
                best_c = ci
        if best_c >= 0:
            c = clusters[best_c]
            if x0 < c[0]:
                c[0] = x0
            if y0 < c[1]:
                c[1] = y0
            if x1 > c[2]:
                c[2] = x1
            if y1 > c[3]:
                c[3] = y1
            assign.append(best_c)
        else:
            assign.append(len(clusters))
            clusters.append([x0, y0, x1, y1])
    return [(c[0], c[1], c[2], c[3]) for c in clusters], assign


def _tf_roi_box(tf: SimilarityTransform, w_o: int, h_o: int) -> tuple[int, int, int, int] | None:
    sc = tf.scale
    if not (math.isfinite(tf.cx) and math.isfinite(tf.cy) and math.isfinite(sc)):
        return None
    roi_half = max(16, min(4096, int(math.ceil(0.8 * max(sc, 16.0))) + 8))
    x0 = int(math.floor(tf.cx)) - roi_half
    y0 = int(math.floor(tf.cy)) - roi_half
    x1 = x0 + 2 * roi_half
    y1 = y0 + 2 * roi_half
    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(w_o, x1)
    iy1 = min(h_o, y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    return (ix0, iy0, ix1, iy1)


def _get_t0_gjpeg_roi_tools(device: torch.device):
    if (
        device.type != "cuda"
        or os.environ.get("ZM_DG_GPU_ROI", "0").strip().lower() in ("0", "false", "no", "off")
    ):
        return None
    try:
        from .t0_native.gpu_cache import get_jpeg_hdr_cache, get_pin_holder, get_presync_cache
        from .t0_native.gjpeg_rgb_cuda import (
            _read_jpeg_bytes_cached_or_disk,
            decode_batch_420_gpu_multi_rois,
            decode_batch_420_gpu_multi_rois_presynced,
            get_gjpeg_kernels,
        )
        if get_gjpeg_kernels(device) is None:
            return None
        return (decode_batch_420_gpu_multi_rois, decode_batch_420_gpu_multi_rois_presynced,
                _read_jpeg_bytes_cached_or_disk, get_jpeg_hdr_cache(), get_pin_holder(), get_presync_cache())
    except (ImportError, OSError, RuntimeError):
        return None


def _decode_gpu_rois_batched(paths, roi_lists, device, pool, *, cpu=False):
    """Return ordered lists of (box, uint8 NCHW tensor or CPU HWC array). Empty means fallback."""
    out = [[] for _ in paths]
    tools = _get_t0_gjpeg_roi_tools(device)
    if not tools or not paths:
        return out
    decode, presynced, read_raw, hdr, pin, cache = tools
    bs = 48 if is_high_vram(device) else 24
    for start in range(0, len(paths), bs):
        keys, boxes = paths[start:start+bs], roi_lists[start:start+bs]
        try:
            batches, misses = presynced(cache, keys, boxes, device) if cache else ([], list(range(len(keys))))
            misses = [i for i in misses if boxes[i] and keys[i].lower().endswith((".jpg", ".jpeg"))]
            if misses:
                raw_keys = [keys[i] for i in misses]
                mb = decode(list(pool.map(read_raw, raw_keys)), [boxes[i] for i in misses], device,
                            hdr_cache=hdr, cache_keys=raw_keys, pin_holder=pin)
                if mb is not None:
                    batches.append((misses, mb))
            for ids, mb in batches:
                pixels = mb.d_out_rgbs.cpu() if cpu else mb.d_out_rgbs
                for ci, orig in enumerate(ids):
                    rids = mb.roi_slices_by_orig.get(ci, ())
                    if not mb.img_ok_by_orig.get(ci) or len(rids) != len(boxes[orig]):
                        continue
                    for rid in rids:
                        x, y = int(mb.roi_rx0_np[rid]), int(mb.roi_ry0_np[rid])
                        w, h = int(mb.roi_rw_np[rid]), int(mb.roi_rh_np[rid])
                        off = int(mb.roi_rgb_off_np[rid])
                        roi = pixels[off:off+w*h*3].view(h, w, 3)
                        out[start+orig].append(((x, y, x+w, y+h), roi.numpy() if cpu else roi.permute(2, 0, 1)[None]))
        except torch.cuda.OutOfMemoryError:
            # A batch of widely separated large windows can exceed the JPEG workspace.
            out[start:start+len(keys)] = [[] for _ in keys]
    return out


def _roi_images(indices, dataset, device, pool, load, boxes_for, ahead=6):
    bs = 48 if is_high_vram(device) else 24
    enabled = boxes_for is not None and _get_t0_gjpeg_roi_tools(device) is not None
    for start in range(0, len(indices), bs):
        js = indices[start:start+bs]
        paths = [dataset.images[j].path for j in js]
        boxes = []
        for j, p in zip(js, paths):
            if (not enabled or not p.lower().endswith((".jpg", ".jpeg")) or is_rgb_cached(p)
                    or (GPU_IMG_CACHE.enabled(device) and GPU_IMG_CACHE.get(p, False, device) is not None)):
                boxes.append([])
                continue
            im = dataset.images[j]
            rects = list(boxes_for(j, im.width, im.height))
            boxes.append(_merge_img_rois_dg(rects)[0] if rects and None not in rects else [])
        decoded = _decode_gpu_rois_batched(paths, boxes, device, pool) if any(boxes) else [[] for _ in js]
        missing = [j for j, rois in zip(js, decoded) if not rois]
        fallback = iter(prefetch(pool, load, missing, ahead=_io_ahead(ahead)))
        for j, rois in zip(js, decoded):
            im = dataset.images[j]
            yield j, ((None, None, im.width, im.height) if rois else next(fallback)), rois
        del decoded


def _roi_transform(rois, tf, w, h):
    box = _tf_roi_box(tf, w, h)
    if box:
        for (x, y, x1, y1), img in rois:
            if x <= box[0] and y <= box[1] and x1 >= box[2] and y1 >= box[3]:
                return img, SimilarityTransform(tf.cx-x, tf.cy-y, tf.a, tf.b, tf.view_idx)
    return None, tf


def _geo_crop(img, rgb, device, tf, res, rois, w, h):
    if rois:
        img, tf = _roi_transform(rois, tf, w, h)
        assert img is not None
    if img is not None:
        return warp_aligned_crop(img, tf, res, return_mask=False)
    return warp_aligned_crop_np(rgb, device, tf, res, return_mask=False)


def _context_box(tf, matcher, w, h):
    m = matcher.context_mult
    return _tf_roi_box(SimilarityTransform(tf.cx, tf.cy, tf.a*m, tf.b*m, tf.view_idx), w, h)


def _extract_region_crop(
    img_gpu: torch.Tensor,
    cx: float,
    cy: float,
    reg_span: float,
    out_res: int,
) -> tuple[torch.Tensor, float, float, float]:
    _, _, H, W = img_gpu.shape
    span = max(16, int(round(reg_span)))
    x0 = int(round(cx - 0.5 * span))
    y0 = int(round(cy - 0.5 * span))
    x1 = x0 + span
    y1 = y0 + span

    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(W, x1)
    iy1 = min(H, y1)
    if ix1 <= ix0 or iy1 <= iy0:
        crop = torch.zeros((1, 3, out_res, out_res), device=img_gpu.device, dtype=torch.float32)
    else:
        patch = img_gpu[:, :, iy0:iy1, ix0:ix1]
        if patch.dtype != torch.float32:
            patch = patch.float()
        pad_l = ix0 - x0
        pad_r = x1 - ix1
        pad_t = iy0 - y0
        pad_b = y1 - iy1
        if pad_l or pad_r or pad_t or pad_b:
            patch = F.pad(patch, (pad_l, pad_r, pad_t, pad_b))
        crop = F.interpolate(
            patch, (out_res, out_res), mode="bilinear", align_corners=False, antialias=True
        ).clamp_(0.0, 255.0)
    return crop, x0 + 0.5 * span, y0 + 0.5 * span, float(span)


def _extract_region_crop_np(rgb, device, x0, y0, span, out_res):
    h, w = rgb.shape[:2]
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(w, x0 + span), min(h, y0 + span)
    if ix1 <= ix0 or iy1 <= iy0:
        return torch.zeros((1, 3, out_res, out_res), device=device, dtype=torch.float32)
    roi = np.ascontiguousarray(rgb[iy0:iy1, ix0:ix1])
    patch = torch.from_numpy(roi).to(device=device, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
    return _extract_region_crop(patch, x0 - ix0 + 0.5 * span, y0 - iy0 + 0.5 * span, span, out_res)[0]


class GpuVerifyBundle:
    def __init__(
        self,
        aligned_qbank: AlignedQueryBank | None,
        local_matcher: LocalMatcher | None,
        local_qbank: object | None,
        eloftr_matcher: ELoFTRMatcher | None,
        eloftr_qbank: object | None,
        roma_matcher: RoMaMatcher | None,
        roma_qbank: object | None,
        tried_lg_rescue: dict[tuple[int, int, float, float, float, float, int, bool], bool] | None = None,
        tried_el_rescue: dict[tuple[int, int, float, float, float, float, int, bool], bool] | None = None,
    ) -> None:
        self.aligned_qbank = aligned_qbank
        self.local_matcher = local_matcher
        self.local_qbank = local_qbank
        self.eloftr_matcher = eloftr_matcher
        self.eloftr_qbank = eloftr_qbank
        self.roma_matcher = roma_matcher
        self.roma_qbank = roma_qbank
        self.tried_lg_rescue: dict[tuple[int, int, float, float, float, float, int, bool], bool] = (
            tried_lg_rescue if tried_lg_rescue is not None else {}
        )
        self.tried_el_rescue: dict[tuple[int, int, float, float, float, float, int, bool], bool] = (
            tried_el_rescue if tried_el_rescue is not None else {}
        )

    def close(self) -> None:
        if self.local_matcher is not None:
            if hasattr(self.local_matcher, "_decode_exec"):
                self.local_matcher._decode_exec.shutdown(wait=False)
            if hasattr(self.local_matcher, "_ransac_pool"):
                self.local_matcher._ransac_pool.shutdown(wait=False)
        if self.eloftr_matcher is not None:
            if hasattr(self.eloftr_matcher, "_decode_exec"):
                self.eloftr_matcher._decode_exec.shutdown(wait=False)
            if hasattr(self.eloftr_matcher, "_ransac_pool"):
                self.eloftr_matcher._ransac_pool.shutdown(wait=False)


def _build_pair_tfs(
    i: int,
    j: int,
    rank: int,
    scan: ScanResult,
    dense_out: dict[tuple[int, int], DenseResult],
    cfg: Config,
    force_max_peaks: int | None = None,
) -> list[SimilarityTransform]:
    tfs: list[SimilarityTransform] = []
    dres = dense_out.get((i, j))
    has_dense = (
        dres is not None
        and dres.transform is not None
        and dres.inliers >= 6
        and dres.score >= 0.55
    )
    if has_dense and dres is not None and dres.transform is not None:
        tfs.append(dres.transform)

    if has_dense and force_max_peaks is None and rank >= cfg.geo_extra_peaks_k:
        return tfs

    max_p = force_max_peaks if force_max_peaks is not None else cfg.max_sel_peaks
    peak_list = scan.select_peaks(
        i,
        j,
        rank,
        cfg.dense_top2_k,
        0.16 if force_max_peaks is not None else cfg.dense_top2_margin,
        max_sel=max_p,
    )
    if not peak_list:
        peak_list = [0]

    if force_max_peaks is not None:
        max_total = max(1, force_max_peaks)
    else:
        max_total = 3 if (rank < 4 and max_p >= 3 and cfg.geo_extra_peaks_k > 0) else (
            2 if (rank < max(4, cfg.geo_extra_peaks_k)) else 1
        )
    for p_k in peak_list:
        if len(tfs) >= max_total:
            break
        cxp = float(scan.peaks_xy_s[i, j, p_k, 0])
        cyp = float(scan.peaks_xy_s[i, j, p_k, 1])
        sp = max(float(scan.peaks_xy_s[i, j, p_k, 2]), 32.0)
        pv_k = int(scan.peaks_view[i, j, p_k])
        if any(
            math.hypot(cxp - ex.cx, cyp - ex.cy) <= 0.45 * max(sp, ex.scale, 128.0)
            and ((pv_k >= 4) == (ex.view_idx >= 4))
            for ex in tfs
        ):
            continue
        tfs.append(
            SimilarityTransform(
                cx=cxp,
                cy=cyp,
                a=sp,
                b=0.0,
                view_idx=pv_k,
            )
        )
    return tfs


@torch.inference_mode()
def run_stage15_fast_lock(
    device: torch.device,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    scan: ScanResult,
    order: np.ndarray,
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    pre_local_matcher: LocalMatcher | None = None,
) -> tuple[
    dict[int, list[int]],
    dict[int, list[int]],
    dict[tuple[int, int], LocalGeoResult],
    LocalMatcher | None,
    object,
]:
    NP = dataset.num_patches
    N = dataset.num_images
    if NP == 0 or N == 0 or cfg.local_k <= 0:
        return {}, {}, {}, pre_local_matcher, None

    if pre_local_matcher is not None:
        local_matcher = pre_local_matcher
    else:
        local_matcher = LocalMatcher.try_load(cfg.models, device, search_res=cfg.local_res)
        if local_matcher is None:
            return {}, {}, {}, None, None
        log_fn(f"[stage1.5] local matcher loaded (res={cfg.local_res}, k={cfg.local_k})")
    local_qbank = local_matcher.encode_queries(patch_imgs, batch_size=64)

    fl_k = min(N, int(order.shape[1]), max(4, int(os.environ.get("ZM_FAST_LOCK_K", "10"))))
    fl_max_k = min(N, int(order.shape[1]), max(fl_k, int(os.environ.get("ZM_FAST_LOCK_MAX_K", "36"))))
    fl_min_inl = int(os.environ.get("ZM_FAST_LOCK_INL", "38"))
    fl_min_cov = float(os.environ.get("ZM_FAST_LOCK_COV", "0.40"))
    fl_raw_gap = float(os.environ.get("ZM_FAST_LOCK_RGAP", "0.10"))
    fl_sib_gap = float(os.environ.get("ZM_FAST_LOCK_SGAP", "0.10"))

    jobs: dict[int, list[int]] = defaultdict(list)
    for i in range(NP):
        for r in range(fl_k):
            jobs[int(order[i, r])].append(i)

    img_indices = sorted(jobs.keys(), key=lambda idx: (-len(jobs[idx]), idx))
    paths = [dataset.images[j].path for j in img_indices]
    pre_local: dict[tuple[int, int], LocalGeoResult] = {}
    lg_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
    lg_flush = 128 if is_high_vram(device) else 32

    def _flush(views: Sequence[int] = (0,)) -> None:
        if not lg_buf:
            return
        r_gray = torch.cat([x[0] for x in lg_buf], dim=0)
        q_ids = [x[1] for x in lg_buf]
        j_ids = [x[2] for x in lg_buf]
        tfs = [x[3] for x in lg_buf]
        res_list = local_matcher.verify_gray_batch(r_gray, local_qbank, q_ids, tfs, views=views)
        for q_i, j_i, lres in zip(q_ids, j_ids, res_list):
            prev = pre_local.get((q_i, j_i))
            if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                pre_local[(q_i, j_i)] = lres
        lg_buf.clear()

    def _run_lg_jobs(job_dict: dict[int, list[int]]) -> None:
        j_imgs = sorted(job_dict.keys(), key=lambda idx: (-len(job_dict[idx]), idx))
        j_paths = [dataset.images[j].path for j in j_imgs]
        with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
            for j, rgb in zip(j_imgs, prefetch(pool, read_rgb, j_paths, ahead=_io_ahead(8))):
                if time.time() - t_start > cfg.align_deadline_s():
                    break
                if rgb is None or rgb.size == 0:
                    continue
                img_gpu = (
                    torch.from_numpy(np.ascontiguousarray(rgb))
                    .to(device=device, non_blocking=True)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                )
                for i in job_dict[j]:
                    cxp = float(scan.peaks_xy_s[i, j, 0, 0])
                    cyp = float(scan.peaks_xy_s[i, j, 0, 1])
                    sp = max(float(scan.peaks_xy_s[i, j, 0, 2]), 32.0)
                    vw = int(scan.peaks_view[i, j, 0])
                    tf_w = SimilarityTransform(
                        cx=cxp,
                        cy=cyp,
                        a=sp * local_matcher.context_mult,
                        b=0.0,
                        view_idx=vw,
                    )
                    crop, _ = warp_aligned_crop(img_gpu, tf_w, local_matcher.search_res, return_mask=False)
                    lg_buf.append((_rgb_to_gray_01(crop), i, j, tf_w))
                    if len(lg_buf) >= lg_flush:
                        _flush((0,))
        _flush((0,))

    _run_lg_jobs(jobs)

    ext_jobs: dict[int, list[int]] = defaultdict(list)
    q_lim_map: dict[int, int] = {}
    if fl_max_k > fl_k and time.time() - t_start < cfg.align_deadline_s():
        for i in range(NP):
            cand_js = [int(order[i, r]) for r in range(fl_k)]
            best_j = -1
            best_inl = 0
            best_cov = 0.0
            for jj in cand_js:
                lr = pre_local.get((i, jj))
                if lr is not None and (lr.inliers > best_inl or (lr.inliers == best_inl and lr.coverage > best_cov)):
                    best_inl = lr.inliers
                    best_cov = lr.coverage
                    best_j = jj
            if best_j < 0 or best_inl < fl_min_inl or best_cov < fl_min_cov:
                continue
            raw_best = float(scan.raw_score[i, best_j])
            j_edge = int(order[i, fl_k - 1])
            raw_edge = float(scan.raw_score[i, j_edge])
            lr_edge = pre_local.get((i, j_edge))
            if (raw_best - raw_edge) < fl_raw_gap or (lr_edge is not None and lr_edge.inliers >= 12):
                lim_i = fl_max_k
                for r in range(fl_k, fl_max_k):
                    jj = int(order[i, r])
                    ext_jobs[jj].append(i)
                q_lim_map[i] = lim_i
        if ext_jobs:
            _run_lg_jobs(ext_jobs)

    cand_lock_qs: dict[int, tuple[int, float, float, int]] = {}
    sib_rescue: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for i in range(NP):
        q_lim = q_lim_map.get(i, fl_k)
        cand_js = [int(order[i, r]) for r in range(q_lim)]
        best_j = -1
        best_inl = 0
        best_cov = 0.0
        best_sc = 128.0
        for jj in cand_js:
            lr = pre_local.get((i, jj))
            if lr is not None and (lr.inliers > best_inl or (lr.inliers == best_inl and lr.coverage > best_cov)):
                best_inl = lr.inliers
                best_cov = lr.coverage
                best_j = jj
                best_sc = float(lr.scale) if lr.scale > 16.0 else float(scan.peaks_xy_s[i, jj, 0, 2])
        if best_j < 0 or best_inl < fl_min_inl or best_cov < fl_min_cov:
            continue
        raw_best = float(scan.raw_score[i, best_j])
        if N > q_lim:
            j_edge = int(order[i, q_lim - 1])
            raw_edge = float(scan.raw_score[i, j_edge])
            lr_edge = pre_local.get((i, j_edge))
            raw_gap = raw_best - raw_edge
            tail_js = cand_js[max(1, q_lim - 4) : q_lim]
            tail_dead = all(
                (pre_local.get((i, tj)) is not None and pre_local[(i, tj)].inliers <= 6)
                for tj in tail_js
            )
            z_gap = float(scan.z_score[i, best_j] - scan.z_score[i, j_edge])
            edge_ok = (raw_gap >= fl_raw_gap) or (
                q_lim >= fl_max_k
                and tail_dead
                and best_inl >= 48
                and best_cov >= 0.46
                and raw_gap >= 0.05
                and z_gap >= 1.6
            )
            if (not edge_ok) or (lr_edge is not None and lr_edge.inliers >= 12):
                continue
        unmatched_sibs = [
            jj
            for jj in cand_js
            if jj != best_j
            and (pre_local.get((i, jj)) is None or pre_local[(i, jj)].inliers < 12)
            and float(scan.raw_score[i, jj]) >= raw_best - fl_sib_gap
        ]
        if len(unmatched_sibs) > 4:
            continue
        cand_lock_qs[i] = (best_j, raw_best, max(32.0, min(1200.0, best_sc)), q_lim)
        for jj in unmatched_sibs:
            sib_rescue[jj].append((i, cand_lock_qs[i][2]))

    if sib_rescue and time.time() - t_start < cfg.align_deadline_s():
        s_imgs = sorted(sib_rescue.keys(), key=lambda idx: (-len(sib_rescue[idx]), idx))
        s_paths = [dataset.images[j].path for j in s_imgs]
        extra_v = (1, 2, 3, 4, 5, 6, 7)

        def _flush_sib() -> None:
            if not lg_buf:
                return
            r_gray = torch.cat([x[0] for x in lg_buf], dim=0)
            q_ids = [x[1] for x in lg_buf]
            j_ids = [x[2] for x in lg_buf]
            tfs = [x[3] for x in lg_buf]
            res_v0 = local_matcher.verify_gray_batch(r_gray, local_qbank, q_ids, tfs, views=(0,))
            retry_idx: list[int] = []
            for idx_k, (q_i, j_i, lres) in enumerate(zip(q_ids, j_ids, res_v0)):
                prev = pre_local.get((q_i, j_i))
                if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                    pre_local[(q_i, j_i)] = lres
                cur = pre_local.get((q_i, j_i))
                if cur is None or cur.inliers < 12:
                    retry_idx.append(idx_k)
            if retry_idx:
                r_sub = r_gray[retry_idx]
                q_sub = [q_ids[k] for k in retry_idx]
                j_sub = [j_ids[k] for k in retry_idx]
                t_sub = [tfs[k] for k in retry_idx]
                for q_i, j_i, lres in zip(
                    q_sub,
                    j_sub,
                    local_matcher.verify_gray_batch(r_sub, local_qbank, q_sub, t_sub, views=extra_v),
                ):
                    prev = pre_local.get((q_i, j_i))
                    if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                        pre_local[(q_i, j_i)] = lres
            lg_buf.clear()

        with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
            for j, rgb in zip(s_imgs, prefetch(pool, read_rgb, s_paths, ahead=_io_ahead(6))):
                if time.time() - t_start > cfg.align_deadline_s():
                    break
                if rgb is None or rgb.size == 0:
                    continue
                img_gpu = (
                    torch.from_numpy(np.ascontiguousarray(rgb))
                    .to(device=device, non_blocking=True)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                )
                for i, b_scale in sib_rescue[j]:
                    for pk in range(min(2, scan.peaks_xy_s.shape[2])):
                        sp = float(scan.peaks_xy_s[i, j, pk, 2])
                        if sp <= 0.0:
                            continue
                        cxp = float(scan.peaks_xy_s[i, j, pk, 0])
                        cyp = float(scan.peaks_xy_s[i, j, pk, 1])
                        vw = int(scan.peaks_view[i, j, pk])
                        scales_try = [max(sp, 32.0)]
                        if pk == 0 and (b_scale > sp * 1.25 or b_scale < sp * 0.78):
                            scales_try.append(b_scale)
                        for sc_use in scales_try:
                            tf_w = SimilarityTransform(
                                cx=cxp,
                                cy=cyp,
                                a=sc_use * local_matcher.context_mult,
                                b=0.0,
                                view_idx=vw,
                            )
                            crop, _ = warp_aligned_crop(img_gpu, tf_w, local_matcher.search_res, return_mask=False)
                            lg_buf.append((_rgb_to_gray_01(crop), i, j, tf_w))
                            if len(lg_buf) >= lg_flush:
                                _flush_sib()
        _flush_sib()

    singleton_locked: dict[int, list[int]] = {}
    burst_locked: dict[int, list[int]] = {}
    tot_grp = 0
    unmatched_rejects = 0
    for i, (best_j, raw_best, _, q_lim) in cand_lock_qs.items():
        cand_js = [int(order[i, r]) for r in range(q_lim)]
        has_unresolved_sib = False
        for jj in cand_js:
            if jj == best_j:
                continue
            lr = pre_local.get((i, jj))
            if (lr is None or lr.inliers < 12) and float(scan.raw_score[i, jj]) >= raw_best - 0.10:
                has_unresolved_sib = True
                break
        if has_unresolved_sib:
            unmatched_rejects += 1
            continue
        grp = sorted(
            [jj for jj in cand_js if (i, jj) in pre_local and pre_local[(i, jj)].inliers >= 12],
            key=lambda jj: -(pre_local[(i, jj)].inliers),
        )
        if best_j not in grp:
            grp.insert(0, best_j)
        grp = grp[:fl_max_k]
        if len(grp) == 1:
            singleton_locked[i] = grp
        else:
            burst_locked[i] = grp
        tot_grp += len(grp)

    n_locked = len(singleton_locked) + len(burst_locked)
    avg_g = (float(tot_grp) / float(n_locked)) if n_locked else 0.0
    log_fn(
        f"[stage1.5-fastlock] locked {n_locked}/{NP} queries "
        f"(single={len(singleton_locked)}, burst={len(burst_locked)}, avg_grp={avg_g:.2f}, "
        f"ext_q={len(q_lim_map)}, rej={unmatched_rejects}, top-{fl_k}..{fl_max_k}, "
        f"sib_rescue={sum(len(v) for v in sib_rescue.values())}, {time.time() - t_start:.1f}s)"
    )
    return singleton_locked, burst_locked, pre_local, local_matcher, local_qbank


@torch.inference_mode()
def run_tier1_lg_fasttrack(
    device: torch.device,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    scan: ScanResult,
    order: np.ndarray,
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    skip_queries: set[int] | None = None,
    pre_local_matcher: LocalMatcher | None = None,
    burst_cands_out: dict[int, list[int]] | None = None,
    pre_crop_cache_out: dict[tuple[int, int, float, float, float, float, int, bool], torch.Tensor] | None = None,
    pre_sp_cache_out: dict[tuple[int, int, float, float, float, float, int, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[
    dict[int, tuple[int, LocalGeoResult]],
    dict[tuple[int, int], LocalGeoResult],
    LocalMatcher | None,
    object,
]:
    NP = dataset.num_patches
    N = dataset.num_images
    if NP == 0 or N == 0 or cfg.local_k <= 0:
        return {}, {}, pre_local_matcher, None
    skip_s = skip_queries or set()
    active_qs = [i for i in range(NP) if i not in skip_s]
    if not active_qs:
        return {}, {}, pre_local_matcher, None

    if pre_local_matcher is not None:
        local_matcher = pre_local_matcher
    else:
        local_matcher = LocalMatcher.try_load(cfg.models, device, search_res=cfg.local_res)
        if local_matcher is None:
            return {}, {}, None, None
        log_fn(f"[tier1-lgfast] local matcher loaded (res={cfg.local_res})")
    local_qbank = local_matcher.encode_queries(patch_imgs, batch_size=64)

    k_fast = min(N, max(4, int(os.environ.get("ZM_T1_LGFAST_K", "10"))), int(order.shape[1]))
    raw_extra = max(0, int(os.environ.get("ZM_T1_LGFAST_RAW_EXTRA", "2")))
    jobs: dict[int, list[int]] = defaultdict(list)
    q_cands: dict[int, list[int]] = {}
    for i in active_qs:
        js_i = [int(order[i, r]) for r in range(k_fast)]
        if raw_extra > 0 and N > k_fast:
            raw_row_i = scan.raw_score[i]
            raw_top_i = max((float(raw_row_i[jj]) for jj in js_i), default=-1e9)
            seen_i = set(js_i)
            cand_raw = [
                (float(raw_row_i[jj]), jj)
                for jj in range(N)
                if (jj not in seen_i) and float(raw_row_i[jj]) >= raw_top_i - 0.12
            ]
            if cand_raw:
                cand_raw.sort(key=lambda x: -x[0])
                for _, jj in cand_raw[:raw_extra]:
                    js_i.append(jj)
        q_cands[i] = js_i
        for j in js_i:
            jobs[j].append(i)

    img_indices = sorted(jobs.keys(), key=lambda idx: (-len(jobs[idx]), idx))
    lg_flush = 128 if is_high_vram(device) else 64
    pre_local: dict[tuple[int, int], LocalGeoResult] = {}
    buf: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
    buf_keys: list[tuple[int, int, float, float, float, float, int, bool] | None] = []
    high_vram_f = is_high_vram(device)
    sp_cap_f = int(os.environ.get("ZM_P1_SP_CAP", "1024")) if high_vram_f else 0
    crop_cap_f = int(os.environ.get("ZM_P1_CROP_CAP", "1024")) if high_vram_f else 0
    async_ransac = os.environ.get("ZM_ASYNC_RANSAC", "1").strip().lower() not in ("0", "false", "no", "off")
    pending_f: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()

    def _drain_f(max_keep: int = 0) -> None:
        first_err: BaseException | None = None
        while len(pending_f) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_f.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for qi, ji, lr in zip(q_ids_p, j_ids_p, res_p):
                prev = pre_local.get((qi, ji))
                if prev is None or (lr.score, lr.inliers) > (prev.score, prev.inliers):
                    pre_local[(qi, ji)] = lr
        if first_err is not None:
            raise first_err

    def _flush() -> None:
        if not buf:
            return
        r_gray = torch.cat([x[0] for x in buf], dim=0)
        q_ids = [x[1] for x in buf]
        j_ids = [x[2] for x in buf]
        tfs = [x[3] for x in buf]
        keys_f = list(buf_keys) if len(buf_keys) == len(buf) else None
        buf.clear()
        buf_keys.clear()
        if (
            pre_sp_cache_out is not None
            and keys_f is not None
            and sp_cap_f > 0
            and len(pre_sp_cache_out) < sp_cap_f
            and _vram_ok(device, 5.0)
        ):
            gal = local_matcher.encode_gallery(r_gray)
            for idx_g, k_g in enumerate(keys_f):
                if k_g is not None and len(pre_sp_cache_out) < sp_cap_f and k_g not in pre_sp_cache_out:
                    pre_sp_cache_out[k_g] = (gal[0][idx_g].clone(), gal[1][idx_g].clone(), gal[2][idx_g].clone())
            if async_ransac:
                _drain_f(1)
                fut = local_matcher.verify_gallery_batch_async(gal, local_qbank, q_ids, tfs, views=(0,))
                pending_f.append((q_ids, j_ids, fut))
                return
            for qi, ji, lr in zip(
                q_ids, j_ids, local_matcher.verify_gallery_batch_async(gal, local_qbank, q_ids, tfs, views=(0,)).result()
            ):
                prev = pre_local.get((qi, ji))
                if prev is None or (lr.score, lr.inliers) > (prev.score, prev.inliers):
                    pre_local[(qi, ji)] = lr
            return
        if async_ransac:
            _drain_f(1)
            fut = local_matcher.verify_gray_batch_async(r_gray, local_qbank, q_ids, tfs, views=(0,))
            pending_f.append((q_ids, j_ids, fut))
        else:
            for qi, ji, lr in zip(q_ids, j_ids, local_matcher.verify_gray_batch(r_gray, local_qbank, q_ids, tfs, views=(0,))):
                prev = pre_local.get((qi, ji))
                if prev is None or (lr.score, lr.inliers) > (prev.score, prev.inliers):
                    pre_local[(qi, ji)] = lr

    def _load_f(j_idx: int) -> tuple[torch.Tensor | None, np.ndarray | None, int, int]:
        min_sw = min((float(scan.peaks_xy_s[i, j_idx, 0, 2]) for i in jobs[j_idx]), default=0.0)
        return _load_opt_half_or_gpu(dataset.images[j_idx], min_sw >= 320.0, device)

    def _push_lgf_crop(g_c_f: torch.Tensor, i: int, j: int, tf_w: SimilarityTransform, is_half_f: bool) -> None:
        ck_f: tuple[int, int, float, float, float, float, int, bool] | None = None
        if pre_crop_cache_out is not None or pre_sp_cache_out is not None:
            ck_f = (
                i,
                j,
                round(float(tf_w.cx), 2),
                round(float(tf_w.cy), 2),
                round(float(tf_w.a), 2),
                round(float(tf_w.b), 2),
                int(tf_w.view_idx),
                is_half_f,
            )
            if (
                pre_crop_cache_out is not None
                and crop_cap_f > 0
                and len(pre_crop_cache_out) < crop_cap_f
                and ck_f not in pre_crop_cache_out
                and _vram_ok(device, 5.0)
            ):
                pre_crop_cache_out[ck_f] = g_c_f.half()
        buf.append((g_c_f, i, j, tf_w))
        buf_keys.append(ck_f)
        if len(buf) >= lg_flush:
            _flush()

    gj_tools_f = _get_t0_gjpeg_roi_tools(device)
    cpu_img_indices_f: list[int] = []
    try:
        if gj_tools_f is not None:
            gpu_jpg_js_f: list[int] = []
            for j in img_indices:
                im_fj = dataset.images[j]
                p_fj = im_fj.path
                min_sw_j = min((float(scan.peaks_xy_s[i, j, 0, 2]) for i in jobs[j]), default=0.0)
                if (
                    (GPU_IMG_CACHE.enabled(device) and GPU_IMG_CACHE.get(p_fj, min_sw_j >= 320.0, device) is not None)
                    or is_rgb_cached(p_fj)
                    or (not p_fj.lower().endswith((".jpg", ".jpeg")))
                ):
                    cpu_img_indices_f.append(j)
                else:
                    gpu_jpg_js_f.append(j)
            if gpu_jpg_js_f:
                gj_bs = 48 if high_vram_f else 24
                with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
                    for g0 in range(0, len(gpu_jpg_js_f), gj_bs):
                        if time.time() - t_start > cfg.align_deadline_s():
                            break
                        c_js = gpu_jpg_js_f[g0 : g0 + gj_bs]
                        c_paths = [dataset.images[jj].path for jj in c_js]
                        roi_lists_f: list[list[tuple[int, int, int, int]]] = []
                        specs_f: list[tuple[int, int, int, int, SimilarityTransform]] = []
                        for ci, jj in enumerate(c_js):
                            im_m = dataset.images[jj]
                            w_o, h_o = int(im_m.width), int(im_m.height)
                            boxes_j: list[tuple[int, int, int, int]] = []
                            tfs_j: list[tuple[int, SimilarityTransform]] = []
                            for qi in jobs[jj]:
                                cx0 = float(scan.peaks_xy_s[qi, jj, 0, 0])
                                cy0 = float(scan.peaks_xy_s[qi, jj, 0, 1])
                                s0 = max(float(scan.peaks_xy_s[qi, jj, 0, 2]), 32.0)
                                vw0 = int(scan.peaks_view[qi, jj, 0])
                                tf_w = SimilarityTransform(cx0, cy0, s0 * local_matcher.context_mult, 0.0, vw0)
                                bx = _tf_roi_box(tf_w, w_o, h_o)
                                if bx is None:
                                    continue
                                boxes_j.append(bx)
                                tfs_j.append((qi, tf_w))
                            m_boxes, m_assign = _merge_img_rois_dg(boxes_j)
                            roi_lists_f.append(m_boxes)
                            for (qi, tf_w), l_rid in zip(tfs_j, m_assign):
                                specs_f.append((ci, l_rid, jj, qi, tf_w))
                        decoded = _decode_gpu_rois_batched(c_paths, roi_lists_f, device, pool)
                        cpu_img_indices_f.extend(j for j, rois in zip(c_js, decoded) if not rois)
                        for ci, l_rid, jj, qi, tf_w in specs_f:
                            if not decoded[ci]:
                                continue
                            (x, y, _, _), roi = decoded[ci][l_rid]
                            tf_loc = SimilarityTransform(tf_w.cx-x, tf_w.cy-y, tf_w.a, tf_w.b, tf_w.view_idx)
                            crop, _ = warp_aligned_crop(roi, tf_loc, local_matcher.search_res, return_mask=False)
                            _push_lgf_crop(_rgb_to_gray_01(crop), qi, jj, tf_w, False)
                        del decoded
        else:
            cpu_img_indices_f = list(img_indices)

        if cpu_img_indices_f:
            with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
                for j, (ig_hit, rgb, orig_w, orig_h) in zip(
                    cpu_img_indices_f, prefetch(pool, _load_f, cpu_img_indices_f, ahead=_io_ahead(6))
                ):
                    if time.time() - t_start > cfg.align_deadline_s():
                        break
                    img_gpu, rgb, aw, ah, is_half_f = _finalize_img_gpu(
                        dataset.images[j].path, ig_hit, rgb, orig_w, orig_h, device, len(jobs[j]) > 6
                    )
                    if img_gpu is None and (rgb is None or rgb.size == 0):
                        continue
                    sx = float(aw) / float(max(1, orig_w))
                    sy = float(ah) / float(max(1, orig_h))
                    for i in jobs[j]:
                        cx0 = float(scan.peaks_xy_s[i, j, 0, 0])
                        cy0 = float(scan.peaks_xy_s[i, j, 0, 1])
                        s0 = max(float(scan.peaks_xy_s[i, j, 0, 2]), 32.0)
                        vw0 = int(scan.peaks_view[i, j, 0])
                        tf_w = SimilarityTransform(cx0, cy0, s0 * local_matcher.context_mult, 0.0, vw0)
                        tf_s = _scale_tf_img(tf_w, sx, sy)
                        crop, _ = (
                            warp_aligned_crop(img_gpu, tf_s, local_matcher.search_res, return_mask=False)
                            if img_gpu is not None
                            else warp_aligned_crop_np(rgb, device, tf_s, local_matcher.search_res, return_mask=False)
                        )
                        _push_lgf_crop(_rgb_to_gray_01(crop), i, j, tf_w, is_half_f)
        _flush()
    finally:
        _drain_f(0)

    min_inl = int(os.environ.get("ZM_T1_LGFAST_INL", "28"))
    fast_cands: dict[int, tuple[int, LocalGeoResult]] = {}
    for i in active_qs:
        scored: list[tuple[int, float, int, LocalGeoResult]] = []
        for j in q_cands[i]:
            lr = pre_local.get((i, j))
            if lr is not None and lr.inliers > 0:
                scored.append((lr.inliers, lr.coverage, j, lr))
        if not scored:
            continue
        scored.sort(key=lambda x: (-x[0], -x[1]))
        inl0, cov0, j0, lr0 = scored[0]
        inl1 = scored[1][0] if len(scored) >= 2 else 0
        if inl0 >= min_inl and cov0 >= 0.45 and inl1 <= 6 and j0 in q_cands[i][:6] and lr0.center is not None:
            fast_cands[i] = (j0, lr0)
        elif (
            burst_cands_out is not None
            and inl0 >= min_inl
            and cov0 >= 0.45
            and j0 in q_cands[i][:6]
            and lr0.center is not None
        ):
            grp_b = [jj for inl_b, cov_b, jj, lr_b in scored if inl_b >= 20 and cov_b >= 0.35 and lr_b.center is not None]
            rem_max_inl = max((inl_b for inl_b, _, jj, _ in scored if jj not in grp_b), default=0)
            if 2 <= len(grp_b) <= 6 and rem_max_inl <= 6:
                raw_row = scan.raw_score[i]
                raw_best = max(float(raw_row[jj]) for jj in grp_b)
                tested_set = set(q_cands[i])
                grp_set = set(grp_b)
                # Ensure no untested image outside top-k_fast has close raw_score (burst-sibling safety).
                has_untested_sib = any(
                    (jj not in grp_set)
                    and (jj not in tested_set)
                    and float(raw_row[jj]) >= raw_best - 0.12
                    for jj in range(N)
                )
                if not has_untested_sib:
                    burst_cands_out[i] = grp_b

    log_fn(
        f"[tier1-lgfast] scanned {len(active_qs)}q x top-{k_fast} ({len(img_indices)} imgs, "
        f"cands={len(fast_cands)}, burst={len(burst_cands_out) if burst_cands_out is not None else 0}, "
        f"{time.time() - t_start:.1f}s)"
    )
    return fast_cands, pre_local, local_matcher, local_qbank


@torch.inference_mode()
def run_stage2a_semantic(
    backbone: DinoBackbone,
    backbone2: DinoBackbone | None,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    scan: ScanResult,
    order: np.ndarray,
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    skip_queries: set[int] | None = None,
    qbank2: AlignedQueryBank | None = None,
    s2a_b2_k_override: int | None = None,
    pre_aligned_qbank: AlignedQueryBank | None = None,
    region_tok_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[
    dict[tuple[int, int], DenseResult],
    dict[tuple[int, int], AlignedResult],
    AlignedQueryBank | None,
]:
    NP = dataset.num_patches
    N = dataset.num_images
    K_eff = min(cfg.top_k, N, int(order.shape[1])) if order.ndim == 2 else 0
    if NP == 0 or K_eff == 0:
        return {}, {}, pre_aligned_qbank

    device = backbone.device
    aligned_qbank = (
        pre_aligned_qbank
        if pre_aligned_qbank is not None
        else (AlignedQueryBank(backbone, patch_imgs, cfg.align_res, cfg.batch_size) if cfg.align_k > 0 else None)
    )
    skip_set = skip_queries or set()
    jobs: dict[int, list[tuple[int, int, list[int]]]] = defaultdict(list)
    for i in range(NP):
        if i in skip_set:
            continue
        for r in range(K_eff):
            j = int(order[i, r])
            peak_list = scan.select_peaks(
                i, j, r, cfg.dense_top2_k, cfg.dense_top2_margin, max_sel=cfg.max_sel_peaks
            )
            if peak_list:
                jobs[j].append((i, r, peak_list))

    if not jobs:
        log_fn(
            f"[stage2a] verified 0/0 images: dense=0, aligned=0 "
            f"(dual_align={backbone2 is not None}, {time.time() - t_start:.1f}s)"
        )
        return {}, {}, aligned_qbank

    active_s2a_qs = {i for lst_j in jobs.values() for i, _, _ in lst_j}
    dense_qbank = DenseQueryBank(backbone, patch_imgs, cfg.dense_qk, cfg.batch_size, active_queries=active_s2a_qs)
    own_qbank2 = qbank2 is None and backbone2 is not None and cfg.align_k > 0
    aligned_qbank2 = (
        qbank2
        if (qbank2 is not None and backbone2 is not None and cfg.align_k > 0)
        else (
            AlignedQueryBank(backbone2, patch_imgs, cfg.align_res, min(cfg.batch_size, 128))
            if own_qbank2
            else None
        )
    )

    rk = cfg.dense_rk
    r_res = rk * 14
    rpos_unit = unit_grid_pts(rk, device)

    img_indices = sorted(
        jobs.keys(),
        key=lambda idx: (min(r for _, r, _ in jobs[idx]), -len(jobs[idx]), idx),
    )
    paths = [dataset.images[j].path for j in img_indices]

    dense_out: dict[tuple[int, int], DenseResult] = {}
    aligned_out: dict[tuple[int, int], AlignedResult] = {}
    high_vram_s2a = is_high_vram(device)
    dense_batch = 128 if high_vram_s2a else 64
    align_flush = 128 if high_vram_s2a else 96
    ring_max = 48 if high_vram_s2a else 16
    s2a_b2_k = (
        max(4, int(s2a_b2_k_override))
        if s2a_b2_k_override is not None
        else max(8, int(os.environ.get("ZM_S2A_B2_K", "20")))
    )
    align_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform, float, bool, int]] = []
    dense_crops: list[torch.Tensor] = []
    dense_crop_keys: list[tuple] = []
    dense_key_to_uid: dict[tuple, int] = {}
    dense_meta: list[tuple[int, int, int, float, float, float, int, int, int]] = []
    cached_dense_items: list[tuple[tuple[int, int, int, float, float, float, int, int], torch.Tensor, torch.Tensor]] = []
    img_ring = []
    bb_id = id(backbone)
    region_cache_cap = int(os.environ.get("ZM_REG_CACHE_CAP", "1024" if high_vram_s2a else "256"))

    def _flush_align() -> None:
        if not align_buf or aligned_qbank is None:
            return
        batch = torch.cat([item[0] for item in align_buf], dim=0)
        q_ids = [item[1] for item in align_buf]
        j_ids = [item[2] for item in align_buf]
        tfs = [item[3] for item in align_buf]
        mratios = [item[4] for item in align_buf]
        b2_flags = [item[5] for item in align_buf]
        res_list = verify_aligned_crop_batch(
            backbone,
            aligned_qbank,
            batch,
            q_ids,
            tfs,
            mratios,
            backbone2=backbone2,
            qbank2=aligned_qbank2,
            use_b2_mask=b2_flags if backbone2 is not None else None,
            ranks=[item[6] for item in align_buf],
        )
        for q_i, j_i, ares in zip(q_ids, j_ids, res_list):
            prev = aligned_out.get((q_i, j_i))
            if prev is None or ares.composite_score() > prev.composite_score():
                aligned_out[(q_i, j_i)] = ares
        align_buf.clear()

    def _run_dense_verify_sub(sub_m: Sequence[tuple], r_tokens: torch.Tensor, r_clean: torch.Tensor) -> None:
        geom_arr = torch.tensor(
            [(m[3], m[4], m[5], float(m[7]), float(m[6])) for m in sub_m],
            device=device,
            dtype=torch.float32,
        )
        span_arr = geom_arr[:, 2] * float(cfg.dense_reg)
        tok_gx = geom_arr[:, 0:1] + rpos_unit[None, :, 0] * span_arr[:, None]
        tok_gy = geom_arr[:, 1:2] + rpos_unit[None, :, 1] * span_arr[:, None]
        in_img = (
            (tok_gx >= 0.0) & (tok_gx <= geom_arr[:, 3:4]) & (tok_gy >= 0.0) & (tok_gy <= geom_arr[:, 4:5])
        )
        r_clean_m = r_clean * in_img.float()
        q_idx_t = torch.tensor([m[0] for m in sub_m], device=device, dtype=torch.long)
        batch_res = verify_dense_batch(
            dense_qbank.tokens[q_idx_t],
            dense_qbank.clean[q_idx_t],
            r_tokens,
            r_clean_m,
            dense_qbank.qpos,
            rpos_unit,
            [(m[3], m[4], m[5]) for m in sub_m],
            [m[2] for m in sub_m],
            rk=rk,
            reg_mult=cfg.dense_reg,
        )
        for m_item, res in zip(sub_m, batch_res):
            qi_m, ji_m = m_item[0], m_item[1]
            prev = dense_out.get((qi_m, ji_m))
            if prev is None or (res.score, res.inliers) > (prev.score, prev.inliers):
                dense_out[(qi_m, ji_m)] = res

    def _flush_dense_ring() -> None:
        if cached_dense_items:
            n_cd = len(cached_dense_items)
            for c0 in range(0, n_cd, dense_batch):
                sub_cd = cached_dense_items[c0 : min(n_cd, c0 + dense_batch)]
                rt_c = torch.stack([it[1] for it in sub_cd], dim=0)
                rc_c = torch.stack([it[2] for it in sub_cd], dim=0)
                _run_dense_verify_sub([it[0] for it in sub_cd], rt_c, rc_c)
            cached_dense_items.clear()
        if dense_crops:
            n_uniq = len(dense_crops)
            n_meta = len(dense_meta)
            has_dups = n_uniq < n_meta
            can_store_reg = (
                region_tok_cache is not None
                and len(region_tok_cache) < region_cache_cap
                and _vram_ok(device, 5.0)
            )
            if has_dups:
                u_toks: list[torch.Tensor] = []
                u_clns: list[torch.Tensor] = []
                for u0 in range(0, n_uniq, dense_batch):
                    u1 = min(n_uniq, u0 + dense_batch)
                    rt_u, rc_u = backbone.extract_dense(torch.cat(dense_crops[u0:u1], dim=0))
                    if can_store_reg and region_tok_cache is not None:
                        for loc_k, dk_k in enumerate(dense_crop_keys[u0:u1]):
                            if len(region_tok_cache) >= region_cache_cap:
                                break
                            if dk_k not in region_tok_cache:
                                region_tok_cache[dk_k] = (rt_u[loc_k].clone(), rc_u[loc_k].clone())
                    u_toks.append(rt_u)
                    u_clns.append(rc_u)
                all_rt = torch.cat(u_toks, dim=0) if len(u_toks) > 1 else u_toks[0]
                all_rc = torch.cat(u_clns, dim=0) if len(u_clns) > 1 else u_clns[0]
                for d0 in range(0, n_meta, dense_batch):
                    d1 = min(n_meta, d0 + dense_batch)
                    sub_m = dense_meta[d0:d1]
                    uid_t = torch.tensor([m[8] for m in sub_m], device=device, dtype=torch.long)
                    _run_dense_verify_sub(sub_m, all_rt.index_select(0, uid_t), all_rc.index_select(0, uid_t))
                del all_rt, all_rc, u_toks, u_clns
            else:
                for d0 in range(0, n_uniq, dense_batch):
                    d1 = min(n_uniq, d0 + dense_batch)
                    r_batch = torch.cat(dense_crops[d0:d1], dim=0)
                    sub_m = dense_meta[d0:d1]
                    r_tokens, r_clean = backbone.extract_dense(r_batch)
                    if can_store_reg and region_tok_cache is not None:
                        for loc_k, dk_k in enumerate(dense_crop_keys[d0:d1]):
                            if len(region_tok_cache) >= region_cache_cap:
                                break
                            if dk_k not in region_tok_cache:
                                region_tok_cache[dk_k] = (r_tokens[loc_k].clone(), r_clean[loc_k].clone())
                    _run_dense_verify_sub(sub_m, r_tokens, r_clean)
            dense_crops.clear()
            dense_crop_keys.clear()
            dense_key_to_uid.clear()
            dense_meta.clear()
        if aligned_qbank is not None and img_ring and time.time() - t_start < cfg.align_deadline_s():
            missed = {}
            for j_r, img_g_r, rgb_r, sx_r, sy_r, job_list_r, rois_r in img_ring:
                for i, r, _ in job_list_r:
                    if r >= cfg.align_k:
                        continue
                    dres = dense_out.get((i, j_r))
                    if (
                        dres is not None
                        and dres.transform is not None
                        and dres.inliers >= 6
                        and dres.score >= 0.55
                    ):
                        tf = dres.transform
                    else:
                        cx0 = float(scan.peaks_xy_s[i, j_r, 0, 0])
                        cy0 = float(scan.peaks_xy_s[i, j_r, 0, 1])
                        s0 = max(float(scan.peaks_xy_s[i, j_r, 0, 2]), 32.0)
                        tf = SimilarityTransform(
                            cx=cx0,
                            cy=cy0,
                            a=s0,
                            b=0.0,
                            view_idx=int(scan.peaks_view[i, j_r, 0]),
                        )
                    tf_crop = _scale_tf_img(tf, sx_r, sy_r)
                    src = img_g_r
                    if rois_r:
                        im = dataset.images[j_r]
                        src, tf_crop = _roi_transform(rois_r, tf, im.width, im.height)
                        if src is None:
                            missed.setdefault(j_r, []).append((i, r, tf, dres))
                            continue
                    if src is not None:
                        crop_a, mratio = warp_aligned_crop(src, tf_crop, aligned_qbank.align_res)
                    else:
                        assert rgb_r is not None
                        crop_a, mratio = warp_aligned_crop_np(rgb_r, device, tf_crop, aligned_qbank.align_res)
                    use_b2 = (r < s2a_b2_k) or (dres is not None and dres.inliers >= 10)
                    align_buf.append((crop_a, i, j_r, tf, mratio, use_b2, r))
                    if len(align_buf) >= align_flush:
                        _flush_align()
            # Rare outlying refinements use the same parallel loader as the dense pass.
            for j_r, (img, rgb, ow, oh) in zip(missed, pool.map(_load_s2a_img, missed)):
                if img is None and rgb is None:
                    continue
                h, w = img.shape[-2:] if img is not None else rgb.shape[:2]
                for i, r, tf, dres in missed[j_r]:
                    adj = _scale_tf_img(tf, w / ow, h / oh)
                    crop, ratio = (warp_aligned_crop(img, adj, aligned_qbank.align_res) if img is not None
                                   else warp_aligned_crop_np(rgb, device, adj, aligned_qbank.align_res))
                    align_buf.append((crop, i, j_r, tf, ratio, r < s2a_b2_k or (dres is not None and dres.inliers >= 10), r))
                    if len(align_buf) >= align_flush:
                        _flush_align()
        img_ring.clear()

    s2a_half_min_sw = float(os.environ.get("ZM_S2A_HALF_MIN_SW", "256.0"))

    from .t0_native.gpu_cache import get_presync_cache
    cache = get_presync_cache()
    half_enabled = os.environ.get("ZM_HALF_OPT", "1").lower() not in ("0", "false", "no", "off")
    want_half = {j: half_enabled and min(
        (float(scan.peaks_xy_s[i, j, p, 2]) for i, _, pl in jobs[j] for p in pl), default=0.0
    ) >= s2a_half_min_sw for j in img_indices}

    def _load_s2a_img(j):
        return _load_opt_half_or_gpu(dataset.images[j], want_half[j], device)

    def _dense_boxes(j, w, h):
        synced = cache is not None and dataset.images[j].path in cache.key_map
        if not synced and want_half[j]:
            return []
        boxes = []
        for i, rank, peaks in jobs[j]:
            for p in peaks:
                x, y, scale = map(float, scan.peaks_xy_s[i, j, p, :3])
                scale = max(scale, 32)
                radius = math.ceil(scale * cfg.dense_reg / 2) + 2
                if aligned_qbank is not None and rank < cfg.align_k:
                    radius += math.ceil(0.8 * scale) + 8
                boxes.append((max(0, int(x)-radius), max(0, int(y)-radius),
                              min(w, math.ceil(x)+radius), min(h, math.ceil(y)+radius)))
        if not synced and sum((r-l)*(b-t) for l,t,r,b in boxes) >= 0.4*w*h:
            return []
        return boxes

    images_done = 0
    with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
        for j, (ig_hit, rgb, orig_w, orig_h), rois in _roi_images(img_indices, dataset, device, pool, _load_s2a_img, _dense_boxes, 16):
            elapsed = time.time() - t_start
            if elapsed > cfg.dense_deadline_s():
                log_fn(
                    f"[stage2a] budget guard hit at {elapsed:.1f}s "
                    f"({images_done}/{len(img_indices)} images); stopping early"
                )
                break
            job_list = jobs[j]
            need_align_img = aligned_qbank is not None and any(r < cfg.align_k for _, r, _ in job_list)
            want_up_s2a = need_align_img and (
                len(job_list) > 8
                or (rgb is not None and ((int(rgb.shape[1]) < orig_w) or (int(rgb.shape[0]) < orig_h)) and len(job_list) >= 4)
            )
            img_gpu, rgb, aw, ah, _ = _finalize_img_gpu(
                dataset.images[j].path, ig_hit, rgb, orig_w, orig_h, device, want_up_s2a, rois=rois
            )
            if not rois and img_gpu is None and (rgb is None or rgb.size == 0):
                continue

            sx = float(aw) / float(max(1, orig_w))
            sy = float(ah) / float(max(1, orig_h))
            sc_iso = 0.5 * (sx + sy)
            im_id_j = dataset.images[j].image_id

            for i, _, peak_list in job_list:
                for p in peak_list:
                    cx = float(scan.peaks_xy_s[i, j, p, 0])
                    cy = float(scan.peaks_xy_s[i, j, p, 1])
                    s_win = max(float(scan.peaks_xy_s[i, j, p, 2]), 32.0)
                    cx_s = cx * sx
                    cy_s = cy * sy
                    reg_span_s = s_win * cfg.dense_reg * sc_iso
                    span_i = max(16, int(round(reg_span_s)))
                    x0_i = int(round(cx_s - 0.5 * span_i))
                    y0_i = int(round(cy_s - 0.5 * span_i))
                    cx_cs = x0_i + 0.5 * span_i
                    cy_cs = y0_i + 0.5 * span_i
                    span_cs = float(span_i)
                    dkey = (im_id_j, ah, aw, x0_i, y0_i, span_i, r_res, bb_id)
                    cached_reg = region_tok_cache.get(dkey) if region_tok_cache is not None else None
                    if cached_reg is not None:
                        cached_dense_items.append(
                            (
                                (i, j, p, cx_cs / sx, cy_cs / sy, (span_cs / sc_iso) / cfg.dense_reg, orig_h, orig_w),
                                cached_reg[0],
                                cached_reg[1],
                            )
                        )
                        continue
                    uid = dense_key_to_uid.get(dkey)
                    if uid is None:
                        if rois:
                            for (x, y, x1, y1), src in rois:
                                if x <= max(x0_i, 0) and y <= max(y0_i, 0) and x1 >= min(aw, x0_i+span_i) and y1 >= min(ah, y0_i+span_i):
                                    crop = _extract_region_crop(src, cx_cs-x, cy_cs-y, span_i, r_res)[0]
                                    break
                            else:
                                if rgb is None:
                                    rgb = read_rgb(dataset.images[j].path)
                                if rgb is None:
                                    continue
                                crop = _extract_region_crop_np(rgb, device, x0_i, y0_i, span_i, r_res)
                        elif img_gpu is not None:
                            crop, cx_cs, cy_cs, span_cs = _extract_region_crop(
                                img_gpu, cx_s, cy_s, reg_span_s, r_res
                            )
                        else:
                            crop = _extract_region_crop_np(rgb, device, x0_i, y0_i, span_i, r_res)
                        uid = len(dense_crops)
                        dense_crops.append(crop)
                        dense_crop_keys.append(dkey)
                        dense_key_to_uid[dkey] = uid
                    dense_meta.append(
                        (i, j, p, cx_cs / sx, cy_cs / sy, (span_cs / sc_iso) / cfg.dense_reg, orig_h, orig_w, uid)
                    )
            if need_align_img:
                img_ring.append((j, img_gpu, None if img_gpu is not None else rgb, sx, sy, job_list, rois))
            if (len(dense_crops) + len(cached_dense_items)) >= dense_batch or len(img_ring) >= ring_max:
                _flush_dense_ring()

            images_done += 1

        _flush_dense_ring()
    _flush_align()
    if own_qbank2 and aligned_qbank2 is not None:
        del aligned_qbank2
    log_fn(
        f"[stage2a] verified {images_done}/{len(img_indices)} images: "
        f"dense={len(dense_out)}, aligned={len(aligned_out)} "
        f"(dual_align={backbone2 is not None}, {time.time() - t_start:.1f}s)"
    )
    return dense_out, aligned_out, aligned_qbank


@torch.inference_mode()
def run_stage2b_geometric(
    device: torch.device,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    scan: ScanResult,
    local_jobs: dict[int, list[tuple[int, int]]],
    eloftr_jobs: dict[int, list[tuple[int, int]]],
    roma_jobs: dict[int, list[tuple[int, int]]],
    dense_out: dict[tuple[int, int], DenseResult],
    aligned_map: dict[tuple[int, int], AlignedResult],
    aligned_qbank: AlignedQueryBank | None,
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    pre_local_matcher: LocalMatcher | None = None,
    pre_local_qbank: object = None,
    pre_local_map: dict[tuple[int, int], LocalGeoResult] | None = None,
    force_load_eloftr: bool = False,
    allow_flips: bool = True,
    pre_eloftr_matcher: ELoFTRMatcher | None = None,
    pre_crop_cache: dict[tuple[int, int, float, float, float, float, int, bool], torch.Tensor] | None = None,
    pre_sp_cache: dict[tuple[int, int, float, float, float, float, int, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[
    dict[tuple[int, int], LocalGeoResult],
    dict[tuple[int, int], LocalGeoResult],
    dict[tuple[int, int], LocalGeoResult],
    GpuVerifyBundle,
]:
    if pre_local_matcher is not None:
        local_matcher = pre_local_matcher
        local_qbank = (
            pre_local_qbank
            if pre_local_qbank is not None
            else local_matcher.encode_queries(patch_imgs, batch_size=64)
        )
    else:
        local_matcher = (
            LocalMatcher.try_load(cfg.models, device, search_res=cfg.local_res)
            if (cfg.local_k > 0 and (local_jobs or force_load_eloftr))
            else None
        )
        local_qbank = (
            local_matcher.encode_queries(patch_imgs, batch_size=64)
            if local_matcher is not None
            else None
        )
        if local_matcher is not None:
            log_fn(f"[stage2b] local matcher loaded (res={cfg.local_res}, k={cfg.local_k})")

    local_out: dict[tuple[int, int], LocalGeoResult] = dict(pre_local_map) if pre_local_map else {}
    pre_lg_keys: set[tuple[int, int]] = set(pre_local_map.keys()) if pre_local_map else set()
    eloftr_out: dict[tuple[int, int], LocalGeoResult] = {}
    roma_out: dict[tuple[int, int], LocalGeoResult] = {}
    eloftr_matcher: ELoFTRMatcher | None = None
    eloftr_qbank = None

    pre_lg_exact_keys: set[tuple[int, int, float, float, float, float, int]] = set()
    if pre_local_map:
        if pre_sp_cache:
            for k_sp in pre_sp_cache:
                pre_lg_exact_keys.add(k_sp[:7])
        if pre_crop_cache:
            for k_cr in pre_crop_cache:
                pre_lg_exact_keys.add(k_cr[:7])

    def _is_pre_lg_dup(q_i: int, j_i: int, tf: SimilarityTransform) -> bool:
        if (q_i, j_i) not in pre_lg_keys:
            return False
        if local_matcher is not None and pre_lg_exact_keys:
            ek = (
                q_i,
                j_i,
                round(float(tf.cx), 2),
                round(float(tf.cy), 2),
                round(float(tf.a * local_matcher.context_mult), 2),
                round(float(tf.b * local_matcher.context_mult), 2),
                int(tf.view_idx),
            )
            if ek in pre_lg_exact_keys:
                return True
        p0_cx = float(scan.peaks_xy_s[q_i, j_i, 0, 0])
        p0_cy = float(scan.peaks_xy_s[q_i, j_i, 0, 1])
        p0_s = max(float(scan.peaks_xy_s[q_i, j_i, 0, 2]), 32.0)
        p0_vw = int(scan.peaks_view[q_i, j_i, 0])
        if tf.view_idx != p0_vw:
            return False
        sc_ratio = tf.scale / p0_s
        if sc_ratio < 0.85 or sc_ratio > 1.18:
            return False
        return math.hypot(tf.cx - p0_cx, tf.cy - p0_cy) <= 0.15 * max(p0_s, 64.0)

    lg_flush, el_flush = (128, 64) if is_high_vram(device) else (64, 32)
    lg_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
    lg_buf_keys: list[tuple[int, int, float, float, float, float, int, bool] | None] = []
    el_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
    el_buf_keys: list[tuple[int, int, float, float, float, float, int, bool] | None] = []
    pass1_crop_cache: dict[tuple[int, int, float, float, float, float, int, bool], torch.Tensor] = (
        dict(pre_crop_cache) if pre_crop_cache else {}
    )
    pass1_sp_cache: dict[tuple[int, int, float, float, float, float, int, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
        dict(pre_sp_cache) if pre_sp_cache else {}
    )
    pass1_el_cache: dict[tuple[int, int, float, float, float, float, int, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    high_vram_2b = is_high_vram(device)
    crop_cache_cap = int(os.environ.get("ZM_P1_CROP_CAP", "1024" if high_vram_2b else "512"))
    sp_cache_cap = int(os.environ.get("ZM_P1_SP_CAP", "1024" if high_vram_2b else "512"))
    el_cache_cap = int(
        os.environ.get(
            "ZM_P1_EL_CAP",
            "160"
            if high_vram_2b
            else ("96" if is_high_vram(device, 12.0) else "32"),
        )
    )
    el_defer_gpu_cap = int(os.environ.get("ZM_EL_DEFER_GPU_CAP", "1024" if high_vram_2b else "512"))
    tried_lg_rescue: dict[tuple[int, int, float, float, float, float, int, bool], bool] = {}
    tried_el_rescue: dict[tuple[int, int, float, float, float, float, int, bool], bool] = {}

    def _tf_cache_key(qi_k: int, ji_k: int, tf_k: SimilarityTransform, half_k: bool) -> tuple[int, int, float, float, float, float, int, bool]:
        return (
            qi_k,
            ji_k,
            round(float(tf_k.cx), 2),
            round(float(tf_k.cy), 2),
            round(float(tf_k.a), 2),
            round(float(tf_k.b), 2),
            int(tf_k.view_idx),
            bool(half_k),
        )

    def _cache_get_any_res(tbl: dict, ck: tuple[int, int, float, float, float, float, int, bool]):
        v = tbl.get(ck)
        if v is not None:
            return v
        return tbl.get((ck[0], ck[1], ck[2], ck[3], ck[4], ck[5], ck[6], not ck[7]))

    async_ransac = os.environ.get("ZM_ASYNC_RANSAC", "1").strip().lower() not in ("0", "false", "no", "off")
    pending_lg: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()
    pending_el: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()
    adapt_views = os.environ.get("ZM_ADAPT_VIEWS", "1").strip().lower() not in ("0", "false", "no", "off")
    pass1_lg_views: tuple[int, ...] | None = (0,) if adapt_views else None
    pass1_el_views: tuple[int, ...] | None = (0,) if adapt_views else None

    def _drain_lg(max_keep: int = 0) -> None:
        first_err: BaseException | None = None
        while len(pending_lg) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_lg.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, lres in zip(q_ids_p, j_ids_p, res_p):
                prev = local_out.get((q_i, j_i))
                if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                    local_out[(q_i, j_i)] = lres
        if first_err is not None:
            raise first_err

    def _drain_el(max_keep: int = 0) -> None:
        first_err: BaseException | None = None
        while len(pending_el) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_el.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, eres in zip(q_ids_p, j_ids_p, res_p):
                prev = eloftr_out.get((q_i, j_i))
                if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                    eloftr_out[(q_i, j_i)] = eres
        if first_err is not None:
            raise first_err

    def _flush_lg(views: Sequence[int] | None = None, min_rot_inl: int = 0, cache_sp: bool = False) -> None:
        if not lg_buf or local_matcher is None or local_qbank is None:
            return
        r_gray = torch.cat([x[0] for x in lg_buf], dim=0)
        q_ids = [x[1] for x in lg_buf]
        j_ids = [x[2] for x in lg_buf]
        tfs = [x[3] for x in lg_buf]
        keys_snap = list(lg_buf_keys) if (cache_sp and len(lg_buf_keys) == len(lg_buf)) else None
        lg_buf.clear()
        lg_buf_keys.clear()
        if cache_sp and keys_snap is not None and device.type == "cuda" and len(pass1_sp_cache) < sp_cache_cap and _vram_ok(device, 5.0):
            gal = local_matcher.encode_gallery(r_gray)
            for idx_g, k_g in enumerate(keys_snap):
                if k_g is not None and len(pass1_sp_cache) < sp_cache_cap and k_g not in pass1_sp_cache:
                    pass1_sp_cache[k_g] = (gal[0][idx_g].clone(), gal[1][idx_g].clone(), gal[2][idx_g].clone())
            if async_ransac:
                _drain_lg(1)
                fut = local_matcher.verify_gallery_batch_async(
                    gal, local_qbank, q_ids, tfs, views=views, min_rot_inl=min_rot_inl, rescue=min_rot_inl > 0
                )
                pending_lg.append((q_ids, j_ids, fut))
                return
            _drain_lg(0)
            res_list = local_matcher.verify_gallery_batch_async(
                gal, local_qbank, q_ids, tfs, views=views, min_rot_inl=min_rot_inl, rescue=min_rot_inl > 0
            ).result()
            for q_i, j_i, lres in zip(q_ids, j_ids, res_list):
                prev = local_out.get((q_i, j_i))
                if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                    local_out[(q_i, j_i)] = lres
            return
        if async_ransac:
            _drain_lg(1)
            fut = local_matcher.verify_gray_batch_async(
                r_gray, local_qbank, q_ids, tfs, views=views, min_rot_inl=min_rot_inl, rescue=min_rot_inl > 0
            )
            pending_lg.append((q_ids, j_ids, fut))
            return
        _drain_lg(0)
        res_list = local_matcher.verify_gray_batch(
            r_gray, local_qbank, q_ids, tfs, views=views, min_rot_inl=min_rot_inl, rescue=min_rot_inl > 0
        )
        for q_i, j_i, lres in zip(q_ids, j_ids, res_list):
            prev = local_out.get((q_i, j_i))
            if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                local_out[(q_i, j_i)] = lres

    def _flush_el(views: Sequence[int] | None = None, min_rot_inl: int = 0, cache_el: bool = False) -> None:
        if not el_buf or eloftr_matcher is None or eloftr_qbank is None:
            return
        r_gray = torch.cat([x[0] for x in el_buf], dim=0)
        q_ids = [x[1] for x in el_buf]
        j_ids = [x[2] for x in el_buf]
        tfs = [x[3] for x in el_buf]
        keys_snap = list(el_buf_keys) if (cache_el and len(el_buf_keys) == len(el_buf)) else None
        el_buf.clear()
        el_buf_keys.clear()
        if cache_el and keys_snap is not None and device.type == "cuda" and len(pass1_el_cache) < el_cache_cap and _vram_ok(device, 5.0):
            gal = eloftr_matcher.encode_gallery_pre_s0(r_gray, eloftr_qbank)
            for idx_g, k_g in enumerate(keys_snap):
                if k_g is not None and len(pass1_el_cache) < el_cache_cap and k_g not in pass1_el_cache:
                    pass1_el_cache[k_g] = (gal[0][idx_g].clone(), gal[1][idx_g].clone(), gal[2][idx_g].clone())
            if async_ransac:
                _drain_el(1)
                fut = eloftr_matcher.verify_gallery_batch_async(
                    gal, eloftr_qbank, q_ids, tfs, views=views, min_rot_inl=min_rot_inl, pre_s0_gallery=True
                )
                pending_el.append((q_ids, j_ids, fut))
                return
            _drain_el(0)
            res_list = eloftr_matcher.verify_gallery_batch_async(
                gal, eloftr_qbank, q_ids, tfs, views=views, min_rot_inl=min_rot_inl, pre_s0_gallery=True
            ).result()
            for q_i, j_i, eres in zip(q_ids, j_ids, res_list):
                prev = eloftr_out.get((q_i, j_i))
                if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                    eloftr_out[(q_i, j_i)] = eres
            return
        if async_ransac:
            _drain_el(1)
            fut = eloftr_matcher.verify_gray_batch_async(
                r_gray, eloftr_qbank, q_ids, tfs, views=views, min_rot_inl=min_rot_inl
            )
            pending_el.append((q_ids, j_ids, fut))
            return
        _drain_el(0)
        res_list = eloftr_matcher.verify_gray_batch(
            r_gray, eloftr_qbank, q_ids, tfs, views=views, min_rot_inl=min_rot_inl
        )
        for q_i, j_i, eres in zip(q_ids, j_ids, res_list):
            prev = eloftr_out.get((q_i, j_i))
            if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                eloftr_out[(q_i, j_i)] = eres

    use_lg_first = (
        cfg.eloftr_early_inl > 0
        and local_matcher is not None
        and cfg.eloftr_k > 0
        and bool(eloftr_jobs)
    )

    rescue_local_jobs: dict[int, list[tuple[int, int]]] = local_jobs
    all_solved_early = (not local_jobs) and (not eloftr_jobs) and (not roma_jobs)
    if use_lg_first:
        lg_done = 0
        lg_dedup = 0
        lg_filtered_tfs: dict[int, list[tuple[int, SimilarityTransform]]] = {}
        for j_k, items_k in local_jobs.items():
            kept_tfs: list[tuple[int, SimilarityTransform]] = []
            for i_k, r_k in items_k:
                for tf_k in _build_pair_tfs(i_k, j_k, r_k, scan, dense_out, cfg):
                    if _is_pre_lg_dup(i_k, j_k, tf_k):
                        lg_dedup += 1
                    else:
                        kept_tfs.append((i_k, tf_k))
            if kept_tfs:
                lg_filtered_tfs[j_k] = kept_tfs
        lg_imgs = sorted(
            lg_filtered_tfs.keys(),
            key=lambda idx: (min(r for _, r in local_jobs[idx]), -len(lg_filtered_tfs[idx]), idx),
        )

        def _load_lg_img(j_idx: int) -> tuple[torch.Tensor | None, np.ndarray | None, int, int]:
            min_sw = 9999.0
            for i, _ in local_jobs[j_idx]:
                sw_i = float(scan.peaks_xy_s[i, j_idx, 0, 2])
                if sw_i < min_sw:
                    min_sw = sw_i
                dr_i = dense_out.get((i, j_idx))
                if dr_i is not None and dr_i.transform is not None and dr_i.transform.scale < min_sw:
                    min_sw = float(dr_i.transform.scale)
            return _load_opt_half_or_gpu(dataset.images[j_idx], 320.0 <= min_sw < 9999.0, device)

        try:
            if lg_imgs:
                with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
                    def _lg_boxes(j, w, h):
                        return (_context_box(tf, local_matcher, w, h) for _, tf in lg_filtered_tfs[j])

                    for j, (ig_hit, rgb, orig_w, orig_h), rois in _roi_images(lg_imgs, dataset, device, pool, _load_lg_img, _lg_boxes):
                        if time.time() - t_start > cfg.align_deadline_s():
                            log_fn(
                                f"[stage2b-lg] budget guard hit at {time.time() - t_start:.1f}s "
                                f"({lg_done}/{len(lg_imgs)} images); stopping early"
                            )
                            break
                        img_gpu, rgb, aw, ah, is_half_j = _finalize_img_gpu(
                            dataset.images[j].path, ig_hit, rgb, orig_w, orig_h, device, len(lg_filtered_tfs[j]) > 6, rois=rois
                        )
                        if not rois and img_gpu is None and (rgb is None or rgb.size == 0):
                            continue
                        sx = float(aw) / float(max(1, orig_w))
                        sy = float(ah) / float(max(1, orig_h))
                        for i, tf in lg_filtered_tfs[j]:
                            tf_w = SimilarityTransform(
                                tf.cx,
                                tf.cy,
                                tf.a * local_matcher.context_mult,
                                tf.b * local_matcher.context_mult,
                                tf.view_idx,
                            )
                            tf_s = _scale_tf_img(tf_w, sx, sy)
                            crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, local_matcher.search_res, rois, orig_w, orig_h)
                            g_c_p1 = _rgb_to_gray_01(crop)
                            ck_p1 = _tf_cache_key(i, j, tf_w, is_half_j)
                            if (
                                adapt_views
                                and device.type == "cuda"
                                and len(pass1_crop_cache) < crop_cache_cap
                                and _vram_ok(device, 5.0)
                            ):
                                pass1_crop_cache[ck_p1] = g_c_p1.half()
                            lg_buf.append((g_c_p1, i, j, tf_w))
                            lg_buf_keys.append(ck_p1 if adapt_views else None)
                            if len(lg_buf) >= lg_flush:
                                _flush_lg(pass1_lg_views, cache_sp=adapt_views)
                        lg_done += 1
            _flush_lg(pass1_lg_views, cache_sp=adapt_views)
        finally:
            _drain_lg(0)

        al_top_j: dict[int, tuple[float, int]] = {}
        for (q_i, j_i), ares in aligned_map.items():
            ac = ares.composite_score()
            prev_a = al_top_j.get(q_i)
            if prev_a is None or ac > prev_a[0]:
                al_top_j[q_i] = (ac, j_i)

        lg_by_q: dict[int, list[tuple[int, float, int]]] = defaultdict(list)
        for (q_i, j_i), lres in local_out.items():
            if lres.inliers > 0:
                lg_by_q[q_i].append((lres.inliers, lres.coverage, j_i))

        solved_qs: set[int] = set()
        clear_lg = set()
        filler_skips = 0
        for q_i, lst in lg_by_q.items():
            lst.sort(key=lambda x: (-x[0], -x[1]))
            inl0, cov0, j0 = lst[0]
            inl1 = lst[1][0] if len(lst) > 1 else 0
            a_top = al_top_j.get(q_i)
            if inl0 >= 28 and cov0 >= 0.45 and inl1 <= 8:
                clear_lg.add(q_i)
            if (
                inl0 >= cfg.eloftr_early_inl
                and cov0 >= 0.42
                and inl1 <= 8
                and (a_top is None or a_top[1] == j0)
            ):
                solved_qs.add(q_i)

        pair_el_skip = os.environ.get("ZM_S2B_PAIR_EL_SKIP", "1").strip().lower() not in ("0", "false", "no", "off")
        skip_inl = int(os.environ.get("ZM_S2B_PAIR_EL_SKIP_INL", "20"))
        skip_cov = float(os.environ.get("ZM_S2B_PAIR_EL_SKIP_COV", "0.40"))
        filtered_el_jobs: dict[int, list[tuple[int, int]]] = {}
        for j, items_j in eloftr_jobs.items():
            kept = []
            for i, r in items_j:
                if i in solved_qs:
                    continue
                if pair_el_skip:
                    l_ij = local_out.get((i, j))
                    if l_ij is not None and l_ij.inliers >= skip_inl and l_ij.coverage >= skip_cov:
                        continue
                    # Burst-locked queries bypass these jobs. Preserve both leaders and unknown scores.
                    if i in clear_lg and r >= 2 and l_ij is not None and l_ij.inliers == 0:
                        aligned = aligned_map.get((i, j))
                        dense = dense_out.get((i, j))
                        if (aligned is not None and aligned.composite_score() < 0.45
                                and dense is not None and dense.score < 0.45):
                            filler_skips += 1
                            continue
                kept.append((i, r))
            if kept:
                filtered_el_jobs[j] = kept
        active_lg_qs = {i for lst in local_jobs.values() for i, _ in lst}
        rescue_local_jobs = {
            j: [(i, r) for i, r in items_j if i not in solved_qs]
            for j, items_j in local_jobs.items()
        }
        rescue_local_jobs = {j: lst for j, lst in rescue_local_jobs.items() if lst}
        all_solved_early = (not filtered_el_jobs) and (not rescue_local_jobs) and bool(active_lg_qs) and (active_lg_qs <= solved_qs)
        log_fn(
            f"[stage2b] lg done ({lg_done} imgs, local={len(local_out)}, dedup={lg_dedup}, {time.time() - t_start:.1f}s); "
            f"early-exit skipped ELoFTR on {len(solved_qs)}/{dataset.num_patches} queries, fillers={filler_skips}"
        )
        eloftr_jobs = filtered_el_jobs
        local_jobs = {}
        if device.type == "cuda":
            maybe_empty_cache(device)

    within_al = time.time() - t_start < cfg.align_deadline_s()
    within_p2 = time.time() - t_start < cfg.dense_deadline_s()
    need_el_load = (
        cfg.eloftr_k > 0
        and (
            (bool(eloftr_jobs) and within_al)
            or (force_load_eloftr and within_p2)
            or (cfg.pass2_k > 0 and within_p2 and not all_solved_early)
        )
    )
    if pre_eloftr_matcher is not None and need_el_load:
        eloftr_matcher = pre_eloftr_matcher
    else:
        eloftr_matcher = (
            ELoFTRMatcher.try_load(cfg.models, device, search_res=cfg.eloftr_res)
            if need_el_load
            else None
        )
    active_el_qs: set[int] | None = (
        {i for lst in eloftr_jobs.values() for i, _ in lst} if (eloftr_jobs and not force_load_eloftr) else None
    )
    eloftr_qbank = (
        eloftr_matcher.encode_queries(patch_imgs, batch_size=32, active_qs=active_el_qs)
        if eloftr_matcher is not None
        else None
    )
    if eloftr_matcher is not None:
        log_fn(f"[stage2b] eloftr matcher loaded (res={cfg.eloftr_res}, k={cfg.eloftr_k})")

    roma_matcher = (
        RoMaMatcher.try_load(cfg.models, device, q_res=cfg.roma_q_res, search_res=cfg.roma_res)
        if (cfg.roma_k > 0 and roma_jobs and within_al)
        else None
    )
    roma_qbank = (
        roma_matcher.encode_queries(patch_imgs, batch_size=32)
        if roma_matcher is not None
        else None
    )
    if roma_matcher is not None:
        log_fn(f"[stage2b] roma matcher loaded (q={cfg.roma_q_res}, res={cfg.roma_res}, k={cfg.roma_k})")

    all_imgs: set[int] = set()
    if local_matcher is not None and local_jobs:
        all_imgs.update(local_jobs.keys())
    if eloftr_matcher is not None and eloftr_jobs:
        all_imgs.update(eloftr_jobs.keys())
    if roma_matcher is not None and roma_jobs:
        all_imgs.update(roma_jobs.keys())

    img_indices = sorted(
        all_imgs,
        key=lambda idx: (
            min(
                [r for _, r in local_jobs.get(idx, ())]
                + [r for _, r in eloftr_jobs.get(idx, ())]
                + [r for _, r in roma_jobs.get(idx, ())]
                + [999]
            ),
            -(len(local_jobs.get(idx, ())) + len(eloftr_jobs.get(idx, ()))),
            idx,
        ),
    )
    paths = [dataset.images[j].path for j in img_indices]

    shared_geo_res = (
        local_matcher is not None
        and eloftr_matcher is not None
        and (bool(local_jobs) or bool(rescue_local_jobs))
        and local_matcher.search_res == eloftr_matcher.search_res
        and abs(local_matcher.context_mult - eloftr_matcher.context_mult) < 1e-6
    )

    def _s2b_main_wants_half(j_idx: int) -> bool:
        if roma_matcher is not None and j_idx in roma_jobs:
            return False
        im_m = dataset.images[j_idx]
        if not (im_m.width >= 1024 and im_m.height >= 1024):
            return False
        if os.environ.get("ZM_HALF_OPT", "1").strip().lower() in ("0", "false", "no", "off"):
            return False
        qs_j = [i for i, _ in local_jobs.get(j_idx, ())] + [i for i, _ in eloftr_jobs.get(j_idx, ())]
        min_sw = 9999.0
        for i in qs_j:
            sw_i = float(scan.peaks_xy_s[i, j_idx, 0, 2])
            if sw_i < min_sw:
                min_sw = sw_i
            dr_i = dense_out.get((i, j_idx))
            if dr_i is not None and dr_i.transform is not None and dr_i.transform.scale < min_sw:
                min_sw = float(dr_i.transform.scale)
        return 320.0 <= min_sw < 9999.0

    def _main_tfs(i, j, rank, el_only):
        if el_only and (i, j) not in dense_out:
            lr = local_out.get((i, j))
            if lr is not None and lr.inliers >= 12 and lr.center is not None and 16 <= math.hypot(lr.a, lr.b) <= 1800:
                return [SimilarityTransform(*lr.center, lr.a, lr.b, lr.view_idx)]
        return _build_pair_tfs(i, j, rank, scan, dense_out, cfg)

    def _geo_boxes(j, w, h, rescue=False):
        lg = dict((rescue_lg_jobs if rescue else local_jobs).get(j, ()))
        el = dict((rescue_el_jobs if rescue else eloftr_jobs).get(j, ()))
        for i in lg.keys() | el.keys():
            rank = min(lg.get(i, 999), el.get(i, 999))
            for tf in _main_tfs(i, j, rank, not rescue and i not in lg):
                if i in lg and local_matcher is not None:
                    yield _context_box(tf, local_matcher, w, h)
                if i in el and eloftr_matcher is not None:
                    yield _context_box(tf, eloftr_matcher, w, h)

    def _load_s2b_main(j_idx: int) -> tuple[torch.Tensor | None, np.ndarray | None, int, int]:
        return _load_opt_half_or_gpu(dataset.images[j_idx], _s2b_main_wants_half(j_idx), device)

    images_done = 0
    try:
        if img_indices and time.time() - t_start < cfg.align_deadline_s():
            # Skip disk read & GPU warp for images whose Pass-1 ELoFTR crops are already cached from Pass-1 LG!
            main_imgs_cached: list[int] = []
            main_imgs_io: list[int] = []
            main_img_half: dict[int, bool] = {}
            can_reuse_p1_crops = (
                bool(pass1_crop_cache)
                and (not local_jobs)
                and (not roma_jobs)
                and eloftr_matcher is not None
                and shared_geo_res
            )
            for j_m in img_indices:
                wh_m = _s2b_main_wants_half(j_m)
                main_img_half[j_m] = wh_m
                all_c_m = False
                if can_reuse_p1_crops and j_m in eloftr_jobs:
                    all_c_m = True
                    for i_m, r_m in eloftr_jobs[j_m]:
                        tfs_m = _main_tfs(i_m, j_m, r_m, True)
                        for tf_m in tfs_m:
                            tf_wm = SimilarityTransform(
                                tf_m.cx, tf_m.cy, tf_m.a * eloftr_matcher.context_mult, tf_m.b * eloftr_matcher.context_mult, tf_m.view_idx
                            )
                            if _cache_get_any_res(pass1_crop_cache, _tf_cache_key(i_m, j_m, tf_wm, wh_m)) is None:
                                all_c_m = False
                                break
                        if not all_c_m:
                            break
                if all_c_m:
                    main_imgs_cached.append(j_m)
                else:
                    main_imgs_io.append(j_m)

            for j in main_imgs_cached:
                if time.time() - t_start > cfg.align_deadline_s():
                    break
                wh_j = main_img_half[j]
                el_map_j = {i: r for i, r in eloftr_jobs.get(j, ())}
                for i in sorted(el_map_j.keys()):
                    best_r = el_map_j[i]
                    tfs = _main_tfs(i, j, best_r, True)
                    for tf in tfs:
                        assert eloftr_matcher is not None
                        tf_w = SimilarityTransform(
                            tf.cx, tf.cy, tf.a * eloftr_matcher.context_mult, tf.b * eloftr_matcher.context_mult, tf.view_idx
                        )
                        ck_e = _tf_cache_key(i, j, tf_w, wh_j)
                        c_hit = _cache_get_any_res(pass1_crop_cache, ck_e)
                        el_buf.append((c_hit, i, j, tf_w))
                        el_buf_keys.append(ck_e if adapt_views else None)
                        if len(el_buf) >= el_flush:
                            _flush_el(pass1_el_views, cache_el=adapt_views)
                images_done += 1

            if main_imgs_io:
                with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
                    for j, (ig_hit, rgb, orig_w, orig_h), rois in _roi_images(
                        main_imgs_io, dataset, device, pool, _load_s2b_main, None if roma_jobs else _geo_boxes
                    ):
                        if time.time() - t_start > cfg.align_deadline_s():
                            log_fn(
                                f"[stage2b] budget guard hit at {time.time() - t_start:.1f}s "
                                f"({images_done}/{len(img_indices)} images); stopping early"
                            )
                            break
                        lg_map_j = {i: r for i, r in local_jobs.get(j, ())} if local_matcher is not None else {}
                        el_map_j = {i: r for i, r in eloftr_jobs.get(j, ())} if eloftr_matcher is not None else {}
                        pair_qs = sorted(set(lg_map_j.keys()) | set(el_map_j.keys()))
                        need_full_gpu = (roma_matcher is not None and roma_qbank is not None and j in roma_jobs) or len(pair_qs) > 6
                        img_gpu, rgb, aw, ah, is_half_m = _finalize_img_gpu(
                            dataset.images[j].path, ig_hit, rgb, orig_w, orig_h, device, need_full_gpu, rois=rois
                        )
                        if not rois and img_gpu is None and (rgb is None or rgb.size == 0):
                            continue
                        sx = float(aw) / float(max(1, orig_w))
                        sy = float(ah) / float(max(1, orig_h))

                        for i in pair_qs:
                            in_lg = i in lg_map_j
                            in_el = i in el_map_j
                            best_r = min(lg_map_j.get(i, 999), el_map_j.get(i, 999))
                            tfs = _main_tfs(i, j, best_r, in_el and not in_lg)
                            for tf in tfs:
                                run_lg_tf = in_lg and (not _is_pre_lg_dup(i, j, tf))
                                if shared_geo_res and run_lg_tf and in_el and local_matcher is not None:
                                    tf_w = SimilarityTransform(
                                        tf.cx,
                                        tf.cy,
                                        tf.a * local_matcher.context_mult,
                                        tf.b * local_matcher.context_mult,
                                        tf.view_idx,
                                    )
                                    tf_s = _scale_tf_img(tf_w, sx, sy)
                                    crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, local_matcher.search_res, rois, orig_w, orig_h)
                                    g_crop = _rgb_to_gray_01(crop)
                                    ck_m = _tf_cache_key(i, j, tf_w, is_half_m)
                                    lg_buf.append((g_crop, i, j, tf_w))
                                    lg_buf_keys.append(ck_m if adapt_views else None)
                                    el_buf.append((g_crop, i, j, tf_w))
                                    el_buf_keys.append(ck_m if adapt_views else None)
                                else:
                                    if run_lg_tf and local_matcher is not None:
                                        tf_w = SimilarityTransform(
                                            tf.cx,
                                            tf.cy,
                                            tf.a * local_matcher.context_mult,
                                            tf.b * local_matcher.context_mult,
                                            tf.view_idx,
                                        )
                                        tf_s = _scale_tf_img(tf_w, sx, sy)
                                        crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, local_matcher.search_res, rois, orig_w, orig_h)
                                        ck_l = _tf_cache_key(i, j, tf_w, is_half_m)
                                        lg_buf.append((_rgb_to_gray_01(crop), i, j, tf_w))
                                        lg_buf_keys.append(ck_l if adapt_views else None)
                                    if in_el and eloftr_matcher is not None:
                                        tf_w = SimilarityTransform(
                                            tf.cx,
                                            tf.cy,
                                            tf.a * eloftr_matcher.context_mult,
                                            tf.b * eloftr_matcher.context_mult,
                                            tf.view_idx,
                                        )
                                        ck_e = _tf_cache_key(i, j, tf_w, is_half_m)
                                        c_hit = _cache_get_any_res(pass1_crop_cache, ck_e) if shared_geo_res else None
                                        if c_hit is not None:
                                            g_ce = c_hit
                                        else:
                                            tf_s = _scale_tf_img(tf_w, sx, sy)
                                            crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, eloftr_matcher.search_res, rois, orig_w, orig_h)
                                            g_ce = _rgb_to_gray_01(crop)
                                        el_buf.append((g_ce, i, j, tf_w))
                                        el_buf_keys.append(ck_e if adapt_views else None)
                                if len(lg_buf) >= lg_flush:
                                    _flush_lg(pass1_lg_views, cache_sp=adapt_views)
                                if len(el_buf) >= el_flush:
                                    _flush_el(pass1_el_views, cache_el=adapt_views)

                        if roma_matcher is not None and roma_qbank is not None and j in roma_jobs:
                            r_items: list[tuple[int, SimilarityTransform]] = []
                            for i, r in roma_jobs[j]:
                                for tf in _build_pair_tfs(i, j, r, scan, dense_out, cfg):
                                    r_items.append((i, tf))
                            if r_items:
                                rmap = roma_matcher.verify_for_image(
                                    img_gpu, roma_qbank, r_items, batch_size=8, try_rotations=True, allow_flips=allow_flips
                                )
                                for i, rres in rmap.items():
                                    prev = roma_out.get((i, j))
                                    if prev is None or (rres.score, rres.inliers) > (prev.score, prev.inliers):
                                        roma_out[(i, j)] = rres

                        images_done += 1

        _flush_lg(pass1_lg_views, cache_sp=adapt_views)
        _flush_el(pass1_el_views, cache_el=adapt_views)
    finally:
        try:
            _drain_lg(0)
        finally:
            _drain_el(0)

    if adapt_views and time.time() - t_start < cfg.align_deadline_s() and (
        (local_matcher is not None and rescue_local_jobs) or (eloftr_matcher is not None and eloftr_jobs)
    ):
        al_top_q: dict[int, tuple[float, int]] = {}
        for (q_i, j_i), ares in aligned_map.items():
            ac = ares.composite_score()
            prev_a = al_top_q.get(q_i)
            if prev_a is None or ac > prev_a[0]:
                al_top_q[q_i] = (ac, j_i)
        best_lg_q: dict[int, tuple[int, int]] = {}
        for (q_i, j_i), lres in local_out.items():
            prev_l = best_lg_q.get(q_i)
            if prev_l is None or lres.inliers > prev_l[0]:
                best_lg_q[q_i] = (lres.inliers, j_i)
        best_el_q: dict[int, tuple[int, int]] = {}
        for (q_i, j_i), eres in eloftr_out.items():
            prev_e = best_el_q.get(q_i)
            if prev_e is None or eres.inliers > prev_e[0]:
                best_el_q[q_i] = (eres.inliers, j_i)

        rescue_lg_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
        rescue_el_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
        all_qs = {i for lst in rescue_local_jobs.values() for i, _ in lst} | {i for lst in eloftr_jobs.values() for i, _ in lst}
        weak_qs: set[int] = set()
        disagree_qs: set[int] = set()
        strong_agree_qs: set[int] = set()
        strict_raw = os.environ.get("ZM_S2B_STRICT_RESCUE", "0").strip().lower()
        strict_mode = 0 if strict_raw in ("0", "false", "no", "off", "") else (2 if strict_raw in ("2", "safe", "high") else 1)
        strong_lg_thr = 40 if strict_mode == 2 else 28
        strong_el_thr = 75 if strict_mode == 2 else 55
        for q_i in all_qs:
            bl_n, bl_j = best_lg_q.get(q_i, (0, -1))
            be_n, be_j = best_el_q.get(q_i, (0, -1))
            if bl_n < 16 and be_n < 32:
                weak_qs.add(q_i)
            else:
                al_top = al_top_q.get(q_i)
                geo_j = bl_j if bl_n >= 16 else be_j
                if al_top is not None and al_top[1] != geo_j and bl_n < 28 and be_n < 55:
                    disagree_qs.add(q_i)
                elif (bl_n >= strong_lg_thr or be_n >= strong_el_thr) and (al_top is None or al_top[1] == geo_j):
                    strong_agree_qs.add(q_i)

        def _need_pair_rescue(q_i: int, j_i: int, rank: int, is_lg: bool) -> bool:
            if strict_mode != 1 and q_i in strong_agree_qs:
                return False
            if is_lg:
                lr = local_out.get((q_i, j_i))
                if lr is not None and lr.inliers >= 20:
                    return False
            else:
                er = eloftr_out.get((q_i, j_i))
                if er is not None and er.inliers >= 45:
                    return False
            if q_i in weak_qs:
                return True if (strict_mode >= 1 or allow_flips or rank < 12) else False
            if q_i in disagree_qs and rank < 12:
                return True
            if rank < 12:
                al_top = al_top_q.get(q_i)
                al_cur = aligned_map.get((q_i, j_i))
                if (
                    al_top is not None
                    and al_cur is not None
                    and al_cur.composite_score() >= max(0.50, al_top[0] - 0.30)
                ):
                    return True
            return False

        for j, lst in rescue_local_jobs.items():
            for i, r in lst:
                if _need_pair_rescue(i, j, r, True):
                    rescue_lg_jobs[j].append((i, r))
        for j, lst in eloftr_jobs.items():
            for i, r in lst:
                if _need_pair_rescue(i, j, r, False):
                    rescue_el_jobs[j].append((i, r))

        r_imgs = sorted(
            set(rescue_lg_jobs.keys()) | set(rescue_el_jobs.keys()),
            key=lambda idx: -(len(rescue_lg_jobs.get(idx, ())) + len(rescue_el_jobs.get(idx, ()))),
        )
        n_rlg = sum(len(v) for v in rescue_lg_jobs.values())
        n_rel = sum(len(v) for v in rescue_el_jobs.values())
        if r_imgs:
            smart_flips = allow_flips and os.environ.get("ZM_SMART_FLIPS", "0").strip().lower() not in ("0", "false", "no", "off")
            flip_hint_qs: set[int] = set()
            if smart_flips:
                flip_hint_qs.update(weak_qs)
            lg_extra_full = (1, 2, 3, 4, 5, 6, 7)
            lg_extra_rot = (2, 3, 4)
            el_extra_full = (4, 1, 2, 3, 5, 6, 7)
            el_extra_rot = (1, 2, 3)
            lg_extra = lg_extra_full if allow_flips else lg_extra_rot
            el_extra = el_extra_full if allow_flips else el_extra_rot
            lg_buf_flip: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
            lg_gal_buf: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], int, int, SimilarityTransform]] = []
            lg_gal_buf_flip: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], int, int, SimilarityTransform]] = []

            def _flush_lg_gal(
                gbuf: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], int, int, SimilarityTransform]],
                views_g: Sequence[int] | None,
            ) -> None:
                if not gbuf or local_matcher is None or local_qbank is None:
                    return
                rk_s = torch.stack([x[0][0] for x in gbuf], dim=0)
                rd_s = torch.stack([x[0][1] for x in gbuf], dim=0)
                rv_s = torch.stack([x[0][2] for x in gbuf], dim=0)
                q_ids = [x[1] for x in gbuf]
                j_ids = [x[2] for x in gbuf]
                tfs = [x[3] for x in gbuf]
                gbuf.clear()
                if async_ransac:
                    _drain_lg(1)
                    fut = local_matcher.verify_gallery_batch_async(
                        (rk_s, rd_s, rv_s), local_qbank, q_ids, tfs, views=views_g, min_rot_inl=8, rescue=True
                    )
                    pending_lg.append((q_ids, j_ids, fut))
                    return
                _drain_lg(0)
                for q_i, j_i, lres in zip(
                    q_ids,
                    j_ids,
                    local_matcher.verify_gallery_batch_async(
                        (rk_s, rd_s, rv_s), local_qbank, q_ids, tfs, views=views_g, min_rot_inl=8, rescue=True
                    ).result(),
                ):
                    prev = local_out.get((q_i, j_i))
                    if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                        local_out[(q_i, j_i)] = lres

            def _flush_lg_flip() -> None:
                if not lg_buf_flip or local_matcher is None or local_qbank is None:
                    return
                r_gray = torch.cat([x[0] for x in lg_buf_flip], dim=0)
                q_ids = [x[1] for x in lg_buf_flip]
                j_ids = [x[2] for x in lg_buf_flip]
                tfs = [x[3] for x in lg_buf_flip]
                lg_buf_flip.clear()
                if async_ransac:
                    _drain_lg(1)
                    fut = local_matcher.verify_gray_batch_async(
                        r_gray, local_qbank, q_ids, tfs, views=lg_extra_full, min_rot_inl=8, rescue=True
                    )
                    pending_lg.append((q_ids, j_ids, fut))
                    return
                _drain_lg(0)
                for q_i, j_i, lres in zip(
                    q_ids,
                    j_ids,
                    local_matcher.verify_gray_batch(
                        r_gray, local_qbank, q_ids, tfs, views=lg_extra_full, min_rot_inl=8, rescue=True
                    ),
                ):
                    prev = local_out.get((q_i, j_i))
                    if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                        local_out[(q_i, j_i)] = lres

            def _r_img_wants_half(j_idx: int) -> bool:
                im_r = dataset.images[j_idx]
                if not (im_r.width >= 1024 and im_r.height >= 1024):
                    return False
                if os.environ.get("ZM_HALF_OPT", "1").strip().lower() in ("0", "false", "no", "off"):
                    return False
                qs_j = [i for i, _ in rescue_lg_jobs.get(j_idx, ())] + [i for i, _ in rescue_el_jobs.get(j_idx, ())]
                min_sw = 9999.0
                for i in qs_j:
                    sw_i = float(scan.peaks_xy_s[i, j_idx, 0, 2])
                    if sw_i < min_sw:
                        min_sw = sw_i
                    dr_i = dense_out.get((i, j_idx))
                    if dr_i is not None and dr_i.transform is not None and dr_i.transform.scale < min_sw:
                        min_sw = float(dr_i.transform.scale)
                return 320.0 <= min_sw < 9999.0

            def _load_r_img(j_idx: int) -> tuple[torch.Tensor | None, np.ndarray | None, int, int]:
                return _load_opt_half_or_gpu(dataset.images[j_idx], _r_img_wants_half(j_idx), device)

            # Partition rescue images: skip disk I/O completely for images whose crops/SP feats are already cached!
            r_imgs_cached: list[int] = []
            r_imgs_io: list[int] = []
            r_img_half: dict[int, bool] = {}
            for j_c in r_imgs:
                want_h = _r_img_wants_half(j_c)
                r_img_half[j_c] = want_h
                rlg_m_c = {i: r for i, r in rescue_lg_jobs.get(j_c, ())}
                rel_m_c = {i: r for i, r in rescue_el_jobs.get(j_c, ())}
                r_qs_c = sorted(set(rlg_m_c.keys()) | set(rel_m_c.keys()))
                all_hit = bool(r_qs_c) and (bool(pass1_crop_cache) or bool(pass1_sp_cache) or bool(pass1_el_cache))
                if all_hit:
                    for i_c in r_qs_c:
                        in_lg_c = i_c in rlg_m_c and local_matcher is not None
                        in_el_c = i_c in rel_m_c and eloftr_matcher is not None
                        best_r_c = min(rlg_m_c.get(i_c, 999), rel_m_c.get(i_c, 999))
                        for tf_c in _build_pair_tfs(i_c, j_c, best_r_c, scan, dense_out, cfg):
                            if in_lg_c and local_matcher is not None:
                                tf_wl = SimilarityTransform(
                                    tf_c.cx, tf_c.cy, tf_c.a * local_matcher.context_mult, tf_c.b * local_matcher.context_mult, tf_c.view_idx
                                )
                                ck_l = _tf_cache_key(i_c, j_c, tf_wl, want_h)
                                if _cache_get_any_res(pass1_sp_cache, ck_l) is None and _cache_get_any_res(pass1_crop_cache, ck_l) is None:
                                    all_hit = False
                                    break
                            if in_el_c and eloftr_matcher is not None:
                                tf_we = SimilarityTransform(
                                    tf_c.cx, tf_c.cy, tf_c.a * eloftr_matcher.context_mult, tf_c.b * eloftr_matcher.context_mult, tf_c.view_idx
                                )
                                ck_ec = _tf_cache_key(i_c, j_c, tf_we, want_h)
                                if _cache_get_any_res(pass1_el_cache, ck_ec) is None and _cache_get_any_res(pass1_crop_cache, ck_ec) is None:
                                    all_hit = False
                                    break
                        if not all_hit:
                            break
                if all_hit:
                    r_imgs_cached.append(j_c)
                else:
                    r_imgs_io.append(j_c)

            el_defer_r: dict[int, list[tuple[torch.Tensor | None, int, int, SimilarityTransform, bool, bool]]] = defaultdict(list)
            el_defer_gpu_cnt = 0

            def _stash_el_crop(g_t: torch.Tensor) -> torch.Tensor:
                nonlocal el_defer_gpu_cnt
                if device.type == "cuda" and el_defer_gpu_cnt < el_defer_gpu_cap and _vram_ok(device, 5.0):
                    el_defer_gpu_cnt += 1
                    return g_t.half()
                return g_t.cpu()

            def _record_tried(
                tbl: dict[tuple[int, int, float, float, float, float, int, bool], bool],
                k_tr: tuple[int, int, float, float, float, float, int, bool],
                is_full: bool,
            ) -> None:
                prev_f = tbl.get(k_tr)
                if prev_f is None or (is_full and not prev_f):
                    tbl[k_tr] = is_full

            # Process cache-hit rescue images immediately with ZERO image read/warp/SP re-extraction!
            for j in r_imgs_cached:
                if time.time() - t_start > cfg.align_deadline_s():
                    break
                want_h = r_img_half[j]
                rlg_m = {i: r for i, r in rescue_lg_jobs.get(j, ())}
                rel_m = {i: r for i, r in rescue_el_jobs.get(j, ())}
                r_qs = sorted(set(rlg_m.keys()) | set(rel_m.keys()))
                for i in r_qs:
                    in_lg = i in rlg_m and local_matcher is not None
                    in_el = i in rel_m and eloftr_matcher is not None
                    best_r = min(rlg_m.get(i, 999), rel_m.get(i, 999))
                    use_fl_i = smart_flips and (i in flip_hint_qs)
                    ran_full_lg = use_fl_i or ((not smart_flips) and allow_flips)
                    for tf in _build_pair_tfs(i, j, best_r, scan, dense_out, cfg):
                        if in_lg and local_matcher is not None:
                            tf_w = SimilarityTransform(
                                tf.cx, tf.cy, tf.a * local_matcher.context_mult, tf.b * local_matcher.context_mult, tf.view_idx
                            )
                            ck = _tf_cache_key(i, j, tf_w, want_h)
                            _record_tried(tried_lg_rescue, ck, ran_full_lg)
                            sp_cached = _cache_get_any_res(pass1_sp_cache, ck)
                            if sp_cached is not None:
                                if use_fl_i:
                                    lg_gal_buf_flip.append((sp_cached, i, j, tf_w))
                                else:
                                    lg_gal_buf.append((sp_cached, i, j, tf_w))
                            else:
                                g_c = _cache_get_any_res(pass1_crop_cache, ck)
                                if use_fl_i:
                                    lg_buf_flip.append((g_c, i, j, tf_w))
                                else:
                                    lg_buf.append((g_c, i, j, tf_w))
                        if in_el and eloftr_matcher is not None:
                            tf_we = SimilarityTransform(
                                tf.cx, tf.cy, tf.a * eloftr_matcher.context_mult, tf.b * eloftr_matcher.context_mult, tf.view_idx
                            )
                            ck_e = _tf_cache_key(i, j, tf_we, want_h)
                            if _cache_get_any_res(pass1_el_cache, ck_e) is not None:
                                el_defer_r[i].append((None, i, j, tf_we, want_h, ran_full_lg))
                            else:
                                el_defer_r[i].append((_stash_el_crop(_cache_get_any_res(pass1_crop_cache, ck_e)), i, j, tf_we, want_h, ran_full_lg))
                        if len(lg_gal_buf) >= lg_flush:
                            _flush_lg_gal(lg_gal_buf, lg_extra_rot if smart_flips else lg_extra)
                        if len(lg_gal_buf_flip) >= lg_flush:
                            _flush_lg_gal(lg_gal_buf_flip, lg_extra_full)
                        if len(lg_buf) >= lg_flush:
                            _flush_lg(lg_extra_rot if smart_flips else lg_extra, min_rot_inl=8)
                        if len(lg_buf_flip) >= lg_flush:
                            _flush_lg_flip()

            if r_imgs_io:
                with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
                    for j, (ig_hit, rgb, orig_w, orig_h), rois in _roi_images(
                        r_imgs_io, dataset, device, pool, _load_r_img, lambda j, w, h: _geo_boxes(j, w, h, True)
                    ):
                        if time.time() - t_start > cfg.align_deadline_s():
                            break
                        rlg_m = {i: r for i, r in rescue_lg_jobs.get(j, ())}
                        rel_m = {i: r for i, r in rescue_el_jobs.get(j, ())}
                        r_qs = sorted(set(rlg_m.keys()) | set(rel_m.keys()))
                        img_gpu, rgb, aw, ah, is_half_r = _finalize_img_gpu(
                            dataset.images[j].path, ig_hit, rgb, orig_w, orig_h, device, len(r_qs) > 6, rois=rois
                        )
                        if not rois and img_gpu is None and (rgb is None or rgb.size == 0):
                            continue
                        sx = float(aw) / float(max(1, orig_w))
                        sy = float(ah) / float(max(1, orig_h))
                        for i in r_qs:
                            in_lg = i in rlg_m and local_matcher is not None
                            in_el = i in rel_m and eloftr_matcher is not None
                            best_r = min(rlg_m.get(i, 999), rel_m.get(i, 999))
                            use_fl_i = smart_flips and (i in flip_hint_qs)
                            ran_full_lg = use_fl_i or ((not smart_flips) and allow_flips)
                            for tf in _build_pair_tfs(i, j, best_r, scan, dense_out, cfg):
                                if shared_geo_res and in_lg and in_el and local_matcher is not None:
                                    tf_w = SimilarityTransform(
                                        tf.cx, tf.cy, tf.a * local_matcher.context_mult, tf.b * local_matcher.context_mult, tf.view_idx
                                    )
                                    ck = _tf_cache_key(i, j, tf_w, is_half_r)
                                    _record_tried(tried_lg_rescue, ck, ran_full_lg)
                                    sp_cached = _cache_get_any_res(pass1_sp_cache, ck)
                                    crop_cached = _cache_get_any_res(pass1_crop_cache, ck)
                                    if crop_cached is not None:
                                        g_crop = crop_cached
                                    else:
                                        tf_s = _scale_tf_img(tf_w, sx, sy)
                                        crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, local_matcher.search_res, rois, orig_w, orig_h)
                                        g_crop = _rgb_to_gray_01(crop)
                                    if sp_cached is not None:
                                        if use_fl_i:
                                            lg_gal_buf_flip.append((sp_cached, i, j, tf_w))
                                        else:
                                            lg_gal_buf.append((sp_cached, i, j, tf_w))
                                    else:
                                        if use_fl_i:
                                            lg_buf_flip.append((g_crop, i, j, tf_w))
                                        else:
                                            lg_buf.append((g_crop, i, j, tf_w))
                                    if _cache_get_any_res(pass1_el_cache, ck) is not None:
                                        el_defer_r[i].append((None, i, j, tf_w, is_half_r, ran_full_lg))
                                    else:
                                        el_defer_r[i].append((_stash_el_crop(g_crop), i, j, tf_w, is_half_r, ran_full_lg))
                                else:
                                    if in_lg and local_matcher is not None:
                                        tf_w = SimilarityTransform(
                                            tf.cx, tf.cy, tf.a * local_matcher.context_mult, tf.b * local_matcher.context_mult, tf.view_idx
                                        )
                                        ck = _tf_cache_key(i, j, tf_w, is_half_r)
                                        _record_tried(tried_lg_rescue, ck, ran_full_lg)
                                        sp_cached = _cache_get_any_res(pass1_sp_cache, ck)
                                        if sp_cached is not None:
                                            if use_fl_i:
                                                lg_gal_buf_flip.append((sp_cached, i, j, tf_w))
                                            else:
                                                lg_gal_buf.append((sp_cached, i, j, tf_w))
                                        else:
                                            crop_cached = _cache_get_any_res(pass1_crop_cache, ck)
                                            if crop_cached is not None:
                                                g_c = crop_cached
                                            else:
                                                tf_s = _scale_tf_img(tf_w, sx, sy)
                                                crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, local_matcher.search_res, rois, orig_w, orig_h)
                                                g_c = _rgb_to_gray_01(crop)
                                            if use_fl_i:
                                                lg_buf_flip.append((g_c, i, j, tf_w))
                                            else:
                                                lg_buf.append((g_c, i, j, tf_w))
                                    if in_el and eloftr_matcher is not None:
                                        tf_w = SimilarityTransform(
                                            tf.cx, tf.cy, tf.a * eloftr_matcher.context_mult, tf.b * eloftr_matcher.context_mult, tf.view_idx
                                        )
                                        ck_e = _tf_cache_key(i, j, tf_w, is_half_r)
                                        crop_cached = _cache_get_any_res(pass1_crop_cache, ck_e)
                                        if crop_cached is not None:
                                            g_ce = crop_cached
                                        else:
                                            tf_s = _scale_tf_img(tf_w, sx, sy)
                                            crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, eloftr_matcher.search_res, rois, orig_w, orig_h)
                                            g_ce = _rgb_to_gray_01(crop)
                                        el_defer_r[i].append((_stash_el_crop(g_ce), i, j, tf_w, is_half_r, ran_full_lg))
                                if len(lg_gal_buf) >= lg_flush:
                                    _flush_lg_gal(lg_gal_buf, lg_extra_rot if smart_flips else lg_extra)
                                if len(lg_gal_buf_flip) >= lg_flush:
                                    _flush_lg_gal(lg_gal_buf_flip, lg_extra_full)
                                if len(lg_buf) >= lg_flush:
                                    _flush_lg(lg_extra_rot if smart_flips else lg_extra, min_rot_inl=8)
                                if len(lg_buf_flip) >= lg_flush:
                                    _flush_lg_flip()
            _flush_lg_gal(lg_gal_buf, lg_extra_rot if smart_flips else lg_extra)
            _flush_lg_gal(lg_gal_buf_flip, lg_extra_full)
            _flush_lg(lg_extra_rot if smart_flips else lg_extra, min_rot_inl=8)
            _flush_lg_flip()
            pass1_crop_cache.clear()
            pass1_sp_cache.clear()
            _drain_lg(0)
            lg_post_q: dict[int, list[tuple[int, float, int]]] = defaultdict(list)
            for (q_i, j_i), lres in local_out.items():
                if lres.inliers > 0:
                    lg_post_q[q_i].append((lres.inliers, lres.coverage, j_i))
            el_pre_q: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for (q_i, j_i), eres in eloftr_out.items():
                if eres.inliers > 0:
                    el_pre_q[q_i].append((eres.inliers, j_i))
            al_by_q: dict[int, list[tuple[float, int]]] = defaultdict(list)
            for (q_i, j_i), ares in aligned_map.items():
                al_by_q[q_i].append((ares.composite_score(), j_i))
            el_skip_r: set[int] = set()
            min_inl_skip = int(os.environ.get("ZM_S2B_EL_SKIP_INL", str(max(36, int(cfg.eloftr_early_inl)))))
            for q_i in el_defer_r:
                lst_q = lg_post_q.get(q_i)
                if not lst_q:
                    continue
                lst_q.sort(key=lambda x: (-x[0], -x[1]))
                inl0, cov0, j0 = lst_q[0]
                inl1 = lst_q[1][0] if len(lst_q) > 1 else 0
                el_sec = max((in_e for in_e, j_e in el_pre_q.get(q_i, ()) if j_e != j0), default=0)
                al_lst = sorted(al_by_q.get(q_i, ()), key=lambda x: -x[0])
                al_clean = (
                    (not al_lst)
                    or (
                        al_lst[0][1] == j0
                        and (len(al_lst) < 2 or al_lst[0][0] - al_lst[1][0] >= 0.12)
                    )
                )
                if inl0 >= min_inl_skip and cov0 >= 0.45 and inl1 <= 8 and el_sec <= 12 and al_clean:
                    el_skip_r.add(q_i)
            el_buf_flip: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
            el_gal_buf: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], int, int, SimilarityTransform]] = []
            el_gal_buf_flip: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], int, int, SimilarityTransform]] = []

            def _flush_el_gal(
                gbuf: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], int, int, SimilarityTransform]],
                views_e: Sequence[int] | None,
            ) -> None:
                if not gbuf or eloftr_matcher is None or eloftr_qbank is None:
                    return
                rfc_s = torch.stack([x[0][0] for x in gbuf], dim=0)
                rx2_s = torch.stack([x[0][1] for x in gbuf], dim=0)
                rx1_s = torch.stack([x[0][2] for x in gbuf], dim=0)
                q_ids = [x[1] for x in gbuf]
                j_ids = [x[2] for x in gbuf]
                tfs = [x[3] for x in gbuf]
                gbuf.clear()
                if async_ransac:
                    _drain_el(1)
                    fut = eloftr_matcher.verify_gallery_batch_async(
                        (rfc_s, rx2_s, rx1_s), eloftr_qbank, q_ids, tfs, views=views_e, min_rot_inl=12, pre_s0_gallery=True
                    )
                    del rfc_s, rx2_s, rx1_s
                    pending_el.append((q_ids, j_ids, fut))
                    return
                _drain_el(0)
                res_el_g = eloftr_matcher.verify_gallery_batch_async(
                    (rfc_s, rx2_s, rx1_s), eloftr_qbank, q_ids, tfs, views=views_e, min_rot_inl=12, pre_s0_gallery=True
                ).result()
                del rfc_s, rx2_s, rx1_s
                for q_i, j_i, eres in zip(q_ids, j_ids, res_el_g):
                    prev = eloftr_out.get((q_i, j_i))
                    if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                        eloftr_out[(q_i, j_i)] = eres

            for q_i, items_q in el_defer_r.items():
                if q_i in el_skip_r or time.time() - t_start > cfg.align_deadline_s():
                    continue
                use_fl_el = smart_flips and (q_i in flip_hint_qs)
                for g_st, qi_d, ji_d, tf_d, half_d, full_d in items_q:
                    ck_d = _tf_cache_key(qi_d, ji_d, tf_d, half_d)
                    _record_tried(tried_el_rescue, ck_d, full_d)
                    el_cached = _cache_get_any_res(pass1_el_cache, ck_d)
                    if el_cached is not None:
                        if use_fl_el:
                            el_gal_buf_flip.append((el_cached, qi_d, ji_d, tf_d))
                            if len(el_gal_buf_flip) >= el_flush:
                                _flush_el_gal(el_gal_buf_flip, el_extra_full)
                        else:
                            el_gal_buf.append((el_cached, qi_d, ji_d, tf_d))
                            if len(el_gal_buf) >= el_flush:
                                _flush_el_gal(el_gal_buf, el_extra_rot if smart_flips else el_extra)
                        continue
                    assert g_st is not None
                    g_dev = g_st if g_st.device == device else g_st.to(device=device, non_blocking=True)
                    if use_fl_el:
                        el_buf_flip.append((g_dev, qi_d, ji_d, tf_d))
                        if len(el_buf_flip) >= el_flush:
                            el_buf.extend(el_buf_flip)
                            el_buf_flip.clear()
                            _flush_el(el_extra_full, min_rot_inl=12)
                    else:
                        el_buf.append((g_dev, qi_d, ji_d, tf_d))
                        if len(el_buf) >= el_flush:
                            _flush_el(el_extra_rot if smart_flips else el_extra, min_rot_inl=12)
            _flush_el_gal(el_gal_buf, el_extra_rot if smart_flips else el_extra)
            _flush_el_gal(el_gal_buf_flip, el_extra_full)
            _flush_el(el_extra_rot if smart_flips else el_extra, min_rot_inl=12)
            if el_buf_flip:
                el_buf.extend(el_buf_flip)
                el_buf_flip.clear()
                _flush_el(el_extra_full, min_rot_inl=12)
            pass1_el_cache.clear()
            _drain_el(0)
            if device.type == "cuda":
                maybe_empty_cache(device)
            log_fn(
                f"[stage2b-rescue] weak={len(weak_qs)} disagree={len(disagree_qs)} "
                f"pairs(lg={n_rlg}, el={n_rel}) across {len(r_imgs)} imgs ({time.time() - t_start:.1f}s)"
            )
    pass1_crop_cache.clear()
    pass1_sp_cache.clear()
    pass1_el_cache.clear()

    log_fn(
        f"[stage2b] verified {images_done}/{len(img_indices)} images: "
        f"local={len(local_out)}, eloftr={len(eloftr_out)}, roma={len(roma_out)} "
        f"({time.time() - t_start:.1f}s)"
    )
    bundle = GpuVerifyBundle(
        aligned_qbank=aligned_qbank,
        local_matcher=local_matcher,
        local_qbank=local_qbank,
        eloftr_matcher=eloftr_matcher,
        eloftr_qbank=eloftr_qbank,
        roma_matcher=roma_matcher,
        roma_qbank=roma_qbank,
        tried_lg_rescue=tried_lg_rescue,
        tried_el_rescue=tried_el_rescue,
    )
    return local_out, eloftr_out, roma_out, bundle


@torch.inference_mode()
def run_pass2_zoom_verify(
    backbone: DinoBackbone,
    dataset: Dataset,
    top_pairs: dict[int, list[tuple[int, SimilarityTransform, bool]]],
    bundle: GpuVerifyBundle,
    aligned_map: dict[tuple[int, int], AlignedResult],
    local_map: dict[tuple[int, int], LocalGeoResult],
    eloftr_map: dict[tuple[int, int], LocalGeoResult],
    roma_map: dict[tuple[int, int], LocalGeoResult],
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    allow_flips: bool = True,
    burst_qs: set[int] | None = None,
) -> None:
    if not top_pairs:
        return
    device = backbone.device
    img_indices = sorted(top_pairs.keys(), key=lambda idx: (-len(top_pairs[idx]), idx))
    paths = [dataset.images[j].path for j in img_indices]

    zoom_ctx = 1.60
    orig_ctx_l = bundle.local_matcher.context_mult if bundle.local_matcher is not None else 2.4
    orig_ctx_e = bundle.eloftr_matcher.context_mult if bundle.eloftr_matcher is not None else 2.4
    orig_ctx_r = bundle.roma_matcher.context_mult if bundle.roma_matcher is not None else 2.4
    if bundle.local_matcher is not None:
        bundle.local_matcher.context_mult = zoom_ctx
    if bundle.eloftr_matcher is not None:
        bundle.eloftr_matcher.context_mult = zoom_ctx
    if bundle.roma_matcher is not None:
        bundle.roma_matcher.context_mult = zoom_ctx

    upgraded = 0
    v0_retried = 0
    burst_q_set = burst_qs or set()
    skip_burst_align = os.environ.get("ZM_P2_SKIP_BURST_ALIGN", "1") == "1"
    skip_inl = int(os.environ.get("ZM_P2_EL_SKIP_INL", "18"))
    skip_cov = float(os.environ.get("ZM_P2_EL_SKIP_COV", "0.38"))
    p2_defer_el_all = (
        bundle.local_matcher is not None
        and bundle.local_qbank is not None
        and os.environ.get("ZM_P2_DEFER_EL", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    p2_high_vram = is_high_vram(device)
    el_defer_by_q: dict[int, list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]]] = defaultdict(list)
    al_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform, float]] = []
    lg_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]] = []
    el_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]] = []
    smart_flips_p2 = allow_flips and os.environ.get("ZM_SMART_FLIPS", "0").strip().lower() not in ("0", "false", "no", "off")
    flip_qs_p2: set[int] = set()
    if smart_flips_p2:
        max_lg_p2: dict[int, int] = {}
        max_el_p2: dict[int, int] = {}
        for (q_i, _), lres in local_map.items():
            if lres.inliers > max_lg_p2.get(q_i, 0):
                max_lg_p2[q_i] = lres.inliers
        for (q_i, _), eres in eloftr_map.items():
            if eres.inliers > max_el_p2.get(q_i, 0):
                max_el_p2[q_i] = eres.inliers
        for lst_p in top_pairs.values():
            for q_i, tf_p, _ in lst_p:
                if max_lg_p2.get(q_i, 0) < 16 and max_el_p2.get(q_i, 0) < 32:
                    flip_qs_p2.add(q_i)
    extra_views_rot = (2, 3, 4)
    extra_views_fl = (1, 2, 3, 4, 5, 6, 7)
    el_extra_views_rot = (1, 2, 3)
    el_extra_views_fl = (4, 1, 2, 3, 5, 6, 7)
    reuse_gallery = os.environ.get("ZM_PASS2_REUSE_GALLERY", "1").strip().lower() not in ("0", "false", "no", "off")
    lg_full_views: tuple[int, ...] | None = None if allow_flips else (0, 2, 3, 4)
    el_full_views: tuple[int, ...] | None = None if allow_flips else (0, 1, 2, 3)
    lg_flush, el_flush = (128, 64) if is_high_vram(device) else (64, 32)

    def _flush_al() -> None:
        nonlocal upgraded
        if not al_buf or bundle.aligned_qbank is None:
            return
        batch = torch.cat([x[0] for x in al_buf], dim=0)
        q_ids = [x[1] for x in al_buf]
        j_ids = [x[2] for x in al_buf]
        tfs = [x[3] for x in al_buf]
        mratios = [x[4] for x in al_buf]
        for q_i, j_i, ares in zip(
            q_ids,
            j_ids,
            verify_aligned_crop_batch(backbone, bundle.aligned_qbank, batch, q_ids, tfs, mratios),
        ):
            prev = aligned_map.get((q_i, j_i))
            if prev is None or ares.composite_score() > prev.composite_score():
                aligned_map[(q_i, j_i)] = ares
                upgraded += 1
        al_buf.clear()

    async_p2 = os.environ.get("ZM_ASYNC_RANSAC", "1").strip().lower() not in ("0", "false", "no", "off")
    pending_lg_p2: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()
    pending_el_p2: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()

    def _drain_lg_p2(max_keep: int = 0) -> None:
        nonlocal upgraded
        first_err: BaseException | None = None
        while len(pending_lg_p2) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_lg_p2.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, lres in zip(q_ids_p, j_ids_p, res_p):
                prev = local_map.get((q_i, j_i))
                if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                    local_map[(q_i, j_i)] = lres
                    upgraded += 1
        if first_err is not None:
            raise first_err

    def _drain_el_p2(max_keep: int = 0) -> None:
        nonlocal upgraded
        first_err: BaseException | None = None
        while len(pending_el_p2) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_el_p2.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, eres in zip(q_ids_p, j_ids_p, res_p):
                prev = eloftr_map.get((q_i, j_i))
                if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                    eloftr_map[(q_i, j_i)] = eres
                    upgraded += 1
        if first_err is not None:
            raise first_err

    def _zoom_retries(items: list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]], *, use_eloftr: bool) -> None:
        nonlocal upgraded, v0_retried
        if not items:
            return
        if use_eloftr:
            matcher, bank = bundle.eloftr_matcher, bundle.eloftr_qbank
            results, pending, drain = eloftr_map, pending_el_p2, _drain_el_p2
            rotations, flips, min_inliers = el_extra_views_rot, el_extra_views_fl, 20
        else:
            matcher, bank = bundle.local_matcher, bundle.local_qbank
            results, pending, drain = local_map, pending_lg_p2, _drain_lg_p2
            rotations, flips, min_inliers = extra_views_rot, extra_views_fl, 12
        assert matcher is not None and bank is not None
        drain(0)
        gray = torch.cat([x[0] for x in items], dim=0)
        q_ids = [x[1] for x in items]
        tfs = [x[3] for x in items]
        encoded = matcher.encode_gallery(gray) if reuse_gallery else None
        if encoded is None:
            first = matcher.verify_gray_batch(gray, bank, q_ids, tfs, views=(0,))
        else:
            first = matcher.verify_gallery_batch_async(encoded, bank, q_ids, tfs, views=(0,)).result()
        del gray
        retry = []
        for row, result in enumerate(first):
            key = (items[row][1], items[row][2])
            previous = results.get(key)
            prior_inliers = previous.inliers if previous is not None else 0
            if previous is None or (result.score, result.inliers) > (previous.score, previous.inliers):
                results[key] = result
                upgraded += 1
            if result.inliers < max(min_inliers, int(prior_inliers * 0.70)):
                retry.append(row)
        if not retry:
            return
        v0_retried += len(retry)
        if smart_flips_p2:
            groups = (
                ([row for row in retry if q_ids[row] not in flip_qs_p2], rotations),
                ([row for row in retry if q_ids[row] in flip_qs_p2], flips),
            )
        else:
            groups = ((retry, flips if allow_flips else rotations),)
        for rows, views in groups:
            if not rows:
                continue
            qs = [q_ids[row] for row in rows]
            js = [items[row][2] for row in rows]
            transforms = [tfs[row] for row in rows]
            if async_p2:
                drain(1)
            if encoded is None:
                crops = torch.cat([items[row][0] for row in rows], dim=0)
                future = matcher.verify_gray_batch_async(crops, bank, qs, transforms, views=views)
            else:
                subset = encoded
                if len(rows) != len(items):
                    indices = torch.tensor(rows, device=encoded[0].device, dtype=torch.long)
                    subset = tuple(feature.index_select(0, indices) for feature in encoded)
                future = matcher.verify_gallery_batch_async(subset, bank, qs, transforms, views=views)
                del subset
            pending.append((qs, js, future))
            if not async_p2:
                drain(0)

    def _flush_lg() -> None:
        nonlocal upgraded
        if not lg_buf or bundle.local_matcher is None or bundle.local_qbank is None:
            return
        v0_items = [x for x in lg_buf if x[4]]
        v8_items = [x for x in lg_buf if not x[4]]
        _zoom_retries(v0_items, use_eloftr=False)
        if v8_items:
            v8_groups = (
                [
                    ([x for x in v8_items if x[1] not in flip_qs_p2], (0, 2, 3, 4)),
                    ([x for x in v8_items if x[1] in flip_qs_p2], None),
                ]
                if smart_flips_p2
                else [(v8_items, lg_full_views)]
            )
            for grp_8, vw_8 in v8_groups:
                if not grp_8:
                    continue
                r_gray = torch.cat([x[0] for x in grp_8], dim=0)
                q_ids = [x[1] for x in grp_8]
                j_ids = [x[2] for x in grp_8]
                tfs = [x[3] for x in grp_8]
                if async_p2:
                    _drain_lg_p2(1)
                    fut = bundle.local_matcher.verify_gray_batch_async(
                        r_gray, bundle.local_qbank, q_ids, tfs, views=vw_8, min_rot_inl=8
                    )
                    pending_lg_p2.append((q_ids, j_ids, fut))
                else:
                    for q_i, j_i, lres in zip(
                        q_ids,
                        j_ids,
                        bundle.local_matcher.verify_gray_batch(
                            r_gray, bundle.local_qbank, q_ids, tfs, views=vw_8, min_rot_inl=8
                        ),
                    ):
                        prev = local_map.get((q_i, j_i))
                        if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                            local_map[(q_i, j_i)] = lres
                            upgraded += 1
        lg_buf.clear()

    def _flush_el() -> None:
        nonlocal upgraded
        if not el_buf or bundle.eloftr_matcher is None or bundle.eloftr_qbank is None:
            return
        v0_items = [x for x in el_buf if x[4]]
        v8_items = [x for x in el_buf if not x[4]]
        _zoom_retries(v0_items, use_eloftr=True)
        if v8_items:
            v8_groups_e = (
                [
                    ([x for x in v8_items if x[1] not in flip_qs_p2], (0, 1, 2, 3)),
                    ([x for x in v8_items if x[1] in flip_qs_p2], None),
                ]
                if smart_flips_p2
                else [(v8_items, el_full_views)]
            )
            for grp_8e, vw_8e in v8_groups_e:
                if not grp_8e:
                    continue
                r_gray = torch.cat([x[0] for x in grp_8e], dim=0)
                q_ids = [x[1] for x in grp_8e]
                j_ids = [x[2] for x in grp_8e]
                tfs = [x[3] for x in grp_8e]
                if async_p2:
                    _drain_el_p2(1)
                    fut = bundle.eloftr_matcher.verify_gray_batch_async(
                        r_gray, bundle.eloftr_qbank, q_ids, tfs, views=vw_8e, min_rot_inl=12
                    )
                    pending_el_p2.append((q_ids, j_ids, fut))
                else:
                    for q_i, j_i, eres in zip(
                        q_ids,
                        j_ids,
                        bundle.eloftr_matcher.verify_gray_batch(
                            r_gray, bundle.eloftr_qbank, q_ids, tfs, views=vw_8e, min_rot_inl=12
                        ),
                    ):
                        prev = eloftr_map.get((q_i, j_i))
                        if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                            eloftr_map[(q_i, j_i)] = eres
                            upgraded += 1
        el_buf.clear()

    shared_geo_res = (
        bundle.local_matcher is not None
        and bundle.local_qbank is not None
        and bundle.eloftr_matcher is not None
        and bundle.eloftr_qbank is not None
        and bundle.local_matcher.search_res == bundle.eloftr_matcher.search_res
    )

    def _load_p2_img(j_idx: int) -> tuple[torch.Tensor | None, np.ndarray | None, int, int]:
        im_p2 = dataset.images[j_idx]
        if GPU_IMG_CACHE.enabled(device):
            hit = GPU_IMG_CACHE.get(im_p2.path, False, device)
            if hit is not None:
                return hit[0], None, hit[1], hit[2]
        rgb_p = read_rgb(im_p2.path)
        if rgb_p is None:
            return None, None, 0, 0
        return None, rgb_p, int(rgb_p.shape[1]), int(rgb_p.shape[0])

    def _process_p2_item(
        j: int,
        i: int,
        tf: SimilarityTransform,
        aligned_ok: bool,
        img_gpu: torch.Tensor | None,
        rgb: np.ndarray | None,
        ox: float = 0.0,
        oy: float = 0.0,
    ) -> None:
        tf_loc = (
            SimilarityTransform(tf.cx - ox, tf.cy - oy, tf.a, tf.b, tf.view_idx)
            if (ox != 0.0 or oy != 0.0)
            else tf
        )
        if bundle.aligned_qbank is not None and not (skip_burst_align and i in burst_q_set):
            crop_a, mratio = (
                warp_aligned_crop(img_gpu, tf_loc, bundle.aligned_qbank.align_res)
                if img_gpu is not None
                else warp_aligned_crop_np(rgb, device, tf, bundle.aligned_qbank.align_res)
            )
            al_buf.append((crop_a, i, j, tf, mratio))
            if len(al_buf) >= 48:
                _flush_al()
        if shared_geo_res and bundle.local_matcher is not None:
            tf_w = SimilarityTransform(tf.cx, tf.cy, tf.a * zoom_ctx, tf.b * zoom_ctx, tf.view_idx)
            tf_wl = (
                SimilarityTransform(tf_w.cx - ox, tf_w.cy - oy, tf_w.a, tf_w.b, tf_w.view_idx)
                if (ox != 0.0 or oy != 0.0)
                else tf_w
            )
            crop_g, _ = (
                warp_aligned_crop(img_gpu, tf_wl, bundle.local_matcher.search_res, return_mask=False)
                if img_gpu is not None
                else warp_aligned_crop_np(rgb, device, tf_w, bundle.local_matcher.search_res, return_mask=False)
            )
            g_crop = _rgb_to_gray_01(crop_g)
            lg_buf.append((g_crop, i, j, tf_w, aligned_ok))
            if p2_defer_el_all or (i in burst_q_set):
                g_store = (
                    g_crop.half()
                    if (device.type == "cuda" and (p2_high_vram or i in burst_q_set))
                    else g_crop.half().cpu()
                )
                el_defer_by_q[i].append((g_store, i, j, tf_w, aligned_ok))
            else:
                el_buf.append((g_crop, i, j, tf_w, aligned_ok))
        else:
            if bundle.local_matcher is not None and bundle.local_qbank is not None:
                tf_w = SimilarityTransform(tf.cx, tf.cy, tf.a * zoom_ctx, tf.b * zoom_ctx, tf.view_idx)
                tf_wl = (
                    SimilarityTransform(tf_w.cx - ox, tf_w.cy - oy, tf_w.a, tf_w.b, tf_w.view_idx)
                    if (ox != 0.0 or oy != 0.0)
                    else tf_w
                )
                crop_g, _ = (
                    warp_aligned_crop(img_gpu, tf_wl, bundle.local_matcher.search_res, return_mask=False)
                    if img_gpu is not None
                    else warp_aligned_crop_np(rgb, device, tf_w, bundle.local_matcher.search_res, return_mask=False)
                )
                lg_buf.append((_rgb_to_gray_01(crop_g), i, j, tf_w, aligned_ok))
            if bundle.eloftr_matcher is not None and bundle.eloftr_qbank is not None:
                tf_w = SimilarityTransform(tf.cx, tf.cy, tf.a * zoom_ctx, tf.b * zoom_ctx, tf.view_idx)
                tf_wl = (
                    SimilarityTransform(tf_w.cx - ox, tf_w.cy - oy, tf_w.a, tf_w.b, tf_w.view_idx)
                    if (ox != 0.0 or oy != 0.0)
                    else tf_w
                )
                crop_g, _ = (
                    warp_aligned_crop(img_gpu, tf_wl, bundle.eloftr_matcher.search_res, return_mask=False)
                    if img_gpu is not None
                    else warp_aligned_crop_np(rgb, device, tf_w, bundle.eloftr_matcher.search_res, return_mask=False)
                )
                g_e = _rgb_to_gray_01(crop_g)
                if (p2_defer_el_all or i in burst_q_set) and bundle.local_matcher is not None:
                    g_store = (
                        g_e.half()
                        if (device.type == "cuda" and (p2_high_vram or i in burst_q_set))
                        else g_e.half().cpu()
                    )
                    el_defer_by_q[i].append((g_store, i, j, tf_w, aligned_ok))
                else:
                    el_buf.append((g_e, i, j, tf_w, aligned_ok))
        if len(lg_buf) >= lg_flush:
            _flush_lg()
        if len(el_buf) >= el_flush:
            _flush_el()

    gj_tools_p2 = (
        _get_t0_gjpeg_roi_tools(device)
        if not (bundle.roma_matcher is not None and bundle.roma_qbank is not None)
        else None
    )
    cpu_p2_imgs: list[int] = []
    try:
        if gj_tools_p2 is not None:
            gpu_p2_imgs: list[int] = []
            for j in img_indices:
                p_j = dataset.images[j].path
                if (
                    (GPU_IMG_CACHE.enabled(device) and GPU_IMG_CACHE.get(p_j, False, device) is not None)
                    or is_rgb_cached(p_j)
                    or (not p_j.lower().endswith((".jpg", ".jpeg")))
                ):
                    cpu_p2_imgs.append(j)
                else:
                    gpu_p2_imgs.append(j)
            if gpu_p2_imgs:
                p2_bs = 48 if is_high_vram(device) else 24
                with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
                    for g0 in range(0, len(gpu_p2_imgs), p2_bs):
                        if time.time() - t_start > cfg.dense_deadline_s():
                            break
                        c_js = gpu_p2_imgs[g0 : g0 + p2_bs]
                        c_paths = [dataset.images[jj].path for jj in c_js]
                        roi_lists_p2: list[list[tuple[int, int, int, int]]] = []
                        specs_p2: list[tuple[int, int, int, int, SimilarityTransform, bool]] = []
                        for ci, jj in enumerate(c_js):
                            im_m = dataset.images[jj]
                            w_o, h_o = int(im_m.width), int(im_m.height)
                            boxes_j: list[tuple[int, int, int, int]] = []
                            it_j: list[tuple[int, SimilarityTransform, bool]] = []
                            for qi, tf, aligned_ok in top_pairs[jj]:
                                tf_big = SimilarityTransform(
                                    tf.cx, tf.cy, tf.a * max(1.0, zoom_ctx), tf.b * max(1.0, zoom_ctx), tf.view_idx
                                )
                                bx = _tf_roi_box(tf_big, w_o, h_o)
                                if bx is None:
                                    continue
                                boxes_j.append(bx)
                                it_j.append((qi, tf, aligned_ok))
                            m_boxes, m_assign = _merge_img_rois_dg(boxes_j)
                            roi_lists_p2.append(m_boxes)
                            for (qi, tf, aligned_ok), l_rid in zip(it_j, m_assign):
                                specs_p2.append((ci, l_rid, jj, qi, tf, aligned_ok))
                        decoded = _decode_gpu_rois_batched(c_paths, roi_lists_p2, device, pool)
                        cpu_p2_imgs.extend(j for j, rois in zip(c_js, decoded) if not rois)
                        for ci, l_rid, jj, qi, tf, aligned_ok in specs_p2:
                            if decoded[ci]:
                                (x, y, _, _), roi = decoded[ci][l_rid]
                                _process_p2_item(jj, qi, tf, aligned_ok, roi, None, x, y)
                        del decoded
        else:
            cpu_p2_imgs = list(img_indices)

        if cpu_p2_imgs:
            with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
                for j, (ig_hit, rgb, orig_w, orig_h) in zip(
                    cpu_p2_imgs, prefetch(pool, _load_p2_img, cpu_p2_imgs, ahead=_io_ahead(6))
                ):
                    if time.time() - t_start > cfg.dense_deadline_s():
                        break
                    items = top_pairs[j]
                    need_full_p2 = (bundle.roma_matcher is not None and bundle.roma_qbank is not None) or len(items) > 6
                    skip_full_cache_p2 = (
                        ig_hit is None
                        and not need_full_p2
                        and len(items) == 1
                        and rgb is not None
                        and rgb.size >= 24_000_000
                    )
                    img_gpu, rgb, _, _, _ = _finalize_img_gpu(
                        dataset.images[j].path,
                        ig_hit,
                        rgb,
                        orig_w,
                        orig_h,
                        device,
                        need_full_p2,
                        allow_cache=not skip_full_cache_p2,
                    )
                    if img_gpu is None and (rgb is None or rgb.size == 0):
                        continue
                    for i, tf, aligned_ok in items:
                        _process_p2_item(j, i, tf, aligned_ok, img_gpu, rgb)
                    if bundle.roma_matcher is not None and bundle.roma_qbank is not None:
                        r_pairs = [(i, tf) for i, tf, _ in items]
                        rmap = bundle.roma_matcher.verify_for_image(
                            img_gpu, bundle.roma_qbank, r_pairs, batch_size=8, try_rotations=False, allow_flips=allow_flips
                        )
                        for i, rres in rmap.items():
                            prev = roma_map.get((i, j))
                            if prev is None or (rres.score, rres.inliers) > (prev.score, prev.inliers):
                                roma_map[(i, j)] = rres
                                upgraded += 1
        _flush_al()
        _flush_lg()
        _drain_lg_p2(0)
        if el_defer_by_q:
            for qi_d, items_d in el_defer_by_q.items():
                strong_sibling = qi_d in burst_q_set and any(
                    (lg := local_map.get((qi_d, it[2]))) is not None and lg.inliers >= 24 and lg.coverage >= 0.40
                    for it in items_d
                )
                for g_st, q_it, j_it, tf_it, ok_it in items_d:
                    l_it = local_map.get((q_it, j_it))
                    if l_it is not None and l_it.inliers >= skip_inl and l_it.coverage >= skip_cov:
                        continue
                    if strong_sibling and (l_it is None or l_it.inliers < 6):
                        continue
                    g_dev = g_st.float() if g_st.device == device else g_st.to(device=device, non_blocking=True).float()
                    el_buf.append((g_dev, q_it, j_it, tf_it, ok_it))
                    if len(el_buf) >= el_flush:
                        _flush_el()
            el_defer_by_q.clear()
        _flush_el()
        _drain_el_p2(0)
    finally:
        _drain_lg_p2(0)
        _drain_el_p2(0)
        if bundle.local_matcher is not None:
            bundle.local_matcher.context_mult = orig_ctx_l
        if bundle.eloftr_matcher is not None:
            bundle.eloftr_matcher.context_mult = orig_ctx_e
        if bundle.roma_matcher is not None:
            bundle.roma_matcher.context_mult = orig_ctx_r

    log_fn(
        f"[pass2_zoom] refined {sum(len(v) for v in top_pairs.values())} top pairs "
        f"across {len(img_indices)} images (upgrades={upgraded}, retry={v0_retried}, {time.time() - t_start:.1f}s)"
    )


@torch.inference_mode()
def run_selective_roma(
    device: torch.device,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    scan: ScanResult,
    roma_jobs: dict[int, list[tuple[int, int]]],
    dense_out: dict[tuple[int, int], DenseResult],
    roma_out: dict[tuple[int, int], LocalGeoResult],
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    allow_flips: bool = True,
    burst_qs: set[int] | None = None,
) -> None:
    if not roma_jobs or time.time() - t_start >= cfg.roma_deadline_s():
        return
    roma_matcher = RoMaMatcher.try_load(
        cfg.models, device, q_res=cfg.roma_q_res, search_res=cfg.roma_res
    )
    if roma_matcher is None:
        return
    need_qs = sorted({i for lst in roma_jobs.values() for i, _ in lst})
    q_to_local = {q_i: idx for idx, q_i in enumerate(need_qs)}
    sub_patches = [patch_imgs[q_i] for q_i in need_qs]
    roma_qbank = roma_matcher.encode_queries(sub_patches, batch_size=32)

    img_indices = sorted(
        roma_jobs.keys(),
        key=lambda idx: (min(r for _, r in roma_jobs[idx]), -len(roma_jobs[idx]), idx),
    )
    paths = [dataset.images[j].path for j in img_indices]
    done = 0
    hits = 0
    with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
        for j, rgb in zip(img_indices, prefetch(pool, read_rgb, paths, ahead=_io_ahead(4))):
            if time.time() - t_start > cfg.roma_deadline_s():
                log_fn(f"[stage2b-roma] budget guard hit ({done}/{len(img_indices)} imgs)")
                break
            if rgb is None or rgb.size == 0:
                continue
            img_gpu = (
                torch.from_numpy(np.ascontiguousarray(rgb))
                .to(device=device, non_blocking=True)
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            r_items: list[tuple[int, SimilarityTransform]] = []
            tight_zoom = os.environ.get("ZM_ROMA_TIGHT", "1").strip().lower() not in ("0", "false", "no", "off")
            for i, r in roma_jobs[j]:
                loc_i = q_to_local[i]
                tfs_i = _build_pair_tfs(i, j, r, scan, dense_out, cfg, force_max_peaks=3)
                for tf in tfs_i:
                    r_items.append((loc_i, tf))
                if tight_zoom:
                    px0, py0, ps0 = map(float, scan.peaks_xy_s[i, j, 0])
                    if 0.0 < ps0 <= 150.0:
                        r_items.append(
                            (
                                loc_i,
                                SimilarityTransform(
                                    cx=px0,
                                    cy=py0,
                                    a=ps0 * 0.50,
                                    b=0.0,
                                    view_idx=int(scan.peaks_view[i, j, 0]),
                                ),
                            )
                        )
            if r_items:
                rmap = roma_matcher.verify_for_image(
                    img_gpu, roma_qbank, r_items, batch_size=8, try_rotations=True, allow_flips=allow_flips
                )
                for loc_i, rres in rmap.items():
                    orig_i = need_qs[loc_i]
                    if rres.inliers > 0:
                        hits += 1
                    prev = roma_out.get((orig_i, j))
                    if prev is None or (rres.score, rres.inliers) > (prev.score, prev.inliers):
                        roma_out[(orig_i, j)] = rres
            done += 1

    del roma_qbank, roma_matcher
    if device.type == "cuda":
        maybe_empty_cache(device)
    log_fn(
        f"[stage2b-roma] cascade verified {len(need_qs)} queries across {done}/{len(img_indices)} images "
        f"(hits={hits}, {time.time() - t_start:.1f}s)"
    )


@torch.inference_mode()
def run_stage2b_tail_rescue(
    device: torch.device,
    dataset: Dataset,
    scan: ScanResult,
    tail_jobs: dict[int, list[tuple[int, int]]],
    dense_out: dict[tuple[int, int], DenseResult],
    bundle: GpuVerifyBundle,
    local_out: dict[tuple[int, int], LocalGeoResult],
    eloftr_out: dict[tuple[int, int], LocalGeoResult],
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    deadline_s: float | None = None,
) -> None:
    limit = cfg.align_deadline_s() if deadline_s is None else deadline_s
    if not tail_jobs or time.time() - t_start >= limit:
        return
    if bundle.local_matcher is None and bundle.eloftr_matcher is None:
        return
    img_indices = sorted(
        tail_jobs.keys(),
        key=lambda idx: (min(r for _, r in tail_jobs[idx]), -len(tail_jobs[idx]), idx),
    )
    paths = [dataset.images[j].path for j in img_indices]
    lg_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
    el_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]] = []
    v0_first_s = os.environ.get("ZM_SEM_V0_FIRST", "1").strip().lower() not in ("0", "false", "no", "off")
    lg_flush, el_flush = (128, 64) if is_high_vram(device) else (64, 32)
    n_lg_add = 0
    n_el_add = 0
    async_t = os.environ.get("ZM_ASYNC_RANSAC", "1").strip().lower() not in ("0", "false", "no", "off")
    pending_lg_t: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()
    pending_el_t: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()

    def _drain_lg_t(max_keep: int = 0) -> None:
        nonlocal n_lg_add
        first_err: BaseException | None = None
        while len(pending_lg_t) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_lg_t.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, lres in zip(q_ids_p, j_ids_p, res_p):
                prev = local_out.get((q_i, j_i))
                if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                    local_out[(q_i, j_i)] = lres
                    if lres.inliers >= 10:
                        n_lg_add += 1
        if first_err is not None:
            raise first_err

    def _drain_el_t(max_keep: int = 0) -> None:
        nonlocal n_el_add
        first_err: BaseException | None = None
        while len(pending_el_t) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_el_t.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, eres in zip(q_ids_p, j_ids_p, res_p):
                prev = eloftr_out.get((q_i, j_i))
                if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                    eloftr_out[(q_i, j_i)] = eres
                    if eres.inliers >= 18:
                        n_el_add += 1
        if first_err is not None:
            raise first_err

    def _flush_lg() -> None:
        nonlocal n_lg_add
        if not lg_buf or bundle.local_matcher is None or bundle.local_qbank is None:
            return
        r_gray = torch.cat([x[0] for x in lg_buf], dim=0)
        q_ids = [x[1] for x in lg_buf]
        j_ids = [x[2] for x in lg_buf]
        tfs = [x[3] for x in lg_buf]
        lg_buf.clear()
        if async_t:
            _drain_lg_t(1)
            fut = bundle.local_matcher.verify_gray_batch_async(
                r_gray, bundle.local_qbank, q_ids, tfs, min_rot_inl=8
            )
            pending_lg_t.append((q_ids, j_ids, fut))
            return
        for q_i, j_i, lres in zip(
            q_ids,
            j_ids,
            bundle.local_matcher.verify_gray_batch(
                r_gray, bundle.local_qbank, q_ids, tfs, min_rot_inl=8
            ),
        ):
            prev = local_out.get((q_i, j_i))
            if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                local_out[(q_i, j_i)] = lres
                if lres.inliers >= 10:
                    n_lg_add += 1

    def _flush_el() -> None:
        nonlocal n_el_add
        if not el_buf or bundle.eloftr_matcher is None or bundle.eloftr_qbank is None:
            return
        r_gray = torch.cat([x[0] for x in el_buf], dim=0)
        q_ids = [x[1] for x in el_buf]
        j_ids = [x[2] for x in el_buf]
        tfs = [x[3] for x in el_buf]
        el_buf.clear()
        if async_t:
            _drain_el_t(1)
            fut = bundle.eloftr_matcher.verify_gray_batch_async(
                r_gray, bundle.eloftr_qbank, q_ids, tfs, min_rot_inl=12
            )
            pending_el_t.append((q_ids, j_ids, fut))
            return
        for q_i, j_i, eres in zip(
            q_ids,
            j_ids,
            bundle.eloftr_matcher.verify_gray_batch(
                r_gray, bundle.eloftr_qbank, q_ids, tfs, min_rot_inl=12
            ),
        ):
            prev = eloftr_out.get((q_i, j_i))
            if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                eloftr_out[(q_i, j_i)] = eres
                if eres.inliers >= 18:
                    n_el_add += 1

    shared_geo_res = (
        bundle.local_matcher is not None
        and bundle.eloftr_matcher is not None
        and bundle.local_matcher.search_res == bundle.eloftr_matcher.search_res
        and abs(bundle.local_matcher.context_mult - bundle.eloftr_matcher.context_mult) < 1e-6
    )
    def _load_tail_img(j_idx: int):
        min_sw = 9999.0
        for i, _ in tail_jobs[j_idx]:
            sw_i = float(scan.peaks_xy_s[i, j_idx, 0, 2])
            if sw_i < min_sw:
                min_sw = sw_i
            dr_i = dense_out.get((i, j_idx))
            if dr_i is not None and dr_i.transform is not None and dr_i.transform.scale < min_sw:
                min_sw = float(dr_i.transform.scale)
        return _load_opt_half_or_gpu(dataset.images[j_idx], 320.0 <= min_sw < 9999.0, device)

    def _tail_boxes(j, w, h):
        for i, r in tail_jobs[j]:
            for tf in _build_pair_tfs(i, j, r, scan, dense_out, cfg, force_max_peaks=1):
                for matcher in (bundle.local_matcher, bundle.eloftr_matcher):
                    if matcher is not None:
                        yield _context_box(tf, matcher, w, h)

    done = 0
    try:
        with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
            for j, (ig_hit, rgb, orig_w, orig_h), rois in _roi_images(img_indices, dataset, device, pool, _load_tail_img, _tail_boxes):
                if time.time() - t_start > limit:
                    break
                img_gpu, rgb, aw, ah, _ = _finalize_img_gpu(
                    dataset.images[j].path, ig_hit, rgb, orig_w, orig_h, device, len(tail_jobs[j]) > 6, rois=rois
                )
                if not aw:
                    continue
                sx, sy = aw / orig_w, ah / orig_h
                for i, r in tail_jobs[j]:
                    need_lg = bundle.local_matcher is not None and (i, j) not in local_out
                    need_el = bundle.eloftr_matcher is not None and (i, j) not in eloftr_out and r < 48
                    if not need_lg and not need_el:
                        continue
                    for tf in _build_pair_tfs(i, j, r, scan, dense_out, cfg, force_max_peaks=1):
                        if shared_geo_res and need_lg and need_el and bundle.local_matcher is not None:
                            tf_w = SimilarityTransform(
                                tf.cx, tf.cy, tf.a * bundle.local_matcher.context_mult, tf.b * bundle.local_matcher.context_mult, tf.view_idx
                            )
                            tf_s = _scale_tf_img(tf_w, sx, sy)
                            crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, bundle.local_matcher.search_res, rois, orig_w, orig_h)
                            g_crop = _rgb_to_gray_01(crop)
                            lg_buf.append((g_crop, i, j, tf_w))
                            el_buf.append((g_crop, i, j, tf_w))
                        else:
                            if need_lg and bundle.local_matcher is not None:
                                tf_w = SimilarityTransform(
                                    tf.cx, tf.cy, tf.a * bundle.local_matcher.context_mult, tf.b * bundle.local_matcher.context_mult, tf.view_idx
                                )
                                tf_s = _scale_tf_img(tf_w, sx, sy)
                                crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, bundle.local_matcher.search_res, rois, orig_w, orig_h)
                                lg_buf.append((_rgb_to_gray_01(crop), i, j, tf_w))
                            if need_el and bundle.eloftr_matcher is not None:
                                tf_w = SimilarityTransform(
                                    tf.cx, tf.cy, tf.a * bundle.eloftr_matcher.context_mult, tf.b * bundle.eloftr_matcher.context_mult, tf.view_idx
                                )
                                tf_s = _scale_tf_img(tf_w, sx, sy)
                                crop, _ = _geo_crop(img_gpu, rgb, device, tf_s, bundle.eloftr_matcher.search_res, rois, orig_w, orig_h)
                                el_buf.append((_rgb_to_gray_01(crop), i, j, tf_w))
                        if len(lg_buf) >= lg_flush:
                            _flush_lg()
                        if len(el_buf) >= el_flush:
                            _flush_el()
                done += 1
        _flush_lg()
        _flush_el()
    finally:
        _drain_lg_t(0)
        _drain_el_t(0)
    log_fn(
        f"[stage2b-tail] rescued {sum(len(v) for v in tail_jobs.values())} tail pairs across {done}/{len(img_indices)} imgs "
        f"(lg_hits={n_lg_add}, el_hits={n_el_add}, {time.time() - t_start:.1f}s)"
    )


@torch.inference_mode()
def run_stage2b_semantic_rescue(
    device: torch.device,
    dataset: Dataset,
    scan: ScanResult,
    sem_jobs: dict[int, list[tuple[int, int]]],
    dense_out: dict[tuple[int, int], DenseResult],
    bundle: GpuVerifyBundle,
    local_map: dict[tuple[int, int], LocalGeoResult],
    eloftr_map: dict[tuple[int, int], LocalGeoResult],
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    allow_flips: bool = True,
    burst_qs: set[int] | None = None,
) -> None:
    if not sem_jobs or time.time() - t_start >= cfg.align_deadline_s():
        return
    if bundle.local_matcher is None and bundle.eloftr_matcher is None:
        return
    smart_flips_sem = allow_flips and os.environ.get("ZM_SMART_FLIPS", "0").strip().lower() not in ("0", "false", "no", "off")
    flip_qs_sem: set[int] = set()
    if smart_flips_sem:
        max_lg_s: dict[int, int] = {}
        max_el_s: dict[int, int] = {}
        for (q_i, _), lres in local_map.items():
            if lres.inliers > max_lg_s.get(q_i, 0):
                max_lg_s[q_i] = lres.inliers
        for (q_i, _), eres in eloftr_map.items():
            if eres.inliers > max_el_s.get(q_i, 0):
                max_el_s[q_i] = eres.inliers
        for lst_s in sem_jobs.values():
            for q_i, _ in lst_s:
                if max_lg_s.get(q_i, 0) < 16 and max_el_s.get(q_i, 0) < 32:
                    flip_qs_sem.add(q_i)
    lg_sem_views: tuple[int, ...] | None = None if allow_flips else (0, 2, 3, 4)
    el_sem_views: tuple[int, ...] | None = None if allow_flips else (0, 1, 2, 3)
    img_indices = sorted(
        sem_jobs.keys(),
        key=lambda idx: (min(r for _, r in sem_jobs[idx]), -len(sem_jobs[idx]), idx),
    )
    paths = [dataset.images[j].path for j in img_indices]
    lg_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
    el_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]] = []
    v0_first_s = os.environ.get("ZM_SEM_V0_FIRST", "1").strip().lower() not in ("0", "false", "no", "off")
    lg_flush, el_flush = (128, 64) if is_high_vram(device) else (64, 32)
    hits = 0
    async_s = os.environ.get("ZM_ASYNC_RANSAC", "1").strip().lower() not in ("0", "false", "no", "off")
    pending_lg_s: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()
    pending_el_s: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()

    def _drain_lg_s(max_keep: int = 0) -> None:
        nonlocal hits
        first_err: BaseException | None = None
        while len(pending_lg_s) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_lg_s.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, lres in zip(q_ids_p, j_ids_p, res_p):
                prev = local_map.get((q_i, j_i))
                if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                    if lres.inliers >= 12 and (prev is None or prev.inliers < 12):
                        hits += 1
                    local_map[(q_i, j_i)] = lres
        if first_err is not None:
            raise first_err

    def _drain_el_s(max_keep: int = 0) -> None:
        nonlocal hits
        first_err: BaseException | None = None
        while len(pending_el_s) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_el_s.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, eres in zip(q_ids_p, j_ids_p, res_p):
                prev = eloftr_map.get((q_i, j_i))
                if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                    if eres.inliers >= 20 and (prev is None or prev.inliers < 20):
                        hits += 1
                    eloftr_map[(q_i, j_i)] = eres
        if first_err is not None:
            raise first_err

    def _flush_lg() -> None:
        nonlocal hits
        if not lg_buf or bundle.local_matcher is None or bundle.local_qbank is None:
            return
        grps_l = (
            [([x for x in lg_buf if x[1] not in flip_qs_sem], (0, 2, 3, 4)), ([x for x in lg_buf if x[1] in flip_qs_sem], None)]
            if smart_flips_sem
            else [(lg_buf, lg_sem_views)]
        )
        for grp_l, vw_l in grps_l:
            if not grp_l:
                continue
            r_gray = torch.cat([x[0] for x in grp_l], dim=0)
            q_ids = [x[1] for x in grp_l]
            j_ids = [x[2] for x in grp_l]
            tfs = [x[3] for x in grp_l]
            if async_s:
                _drain_lg_s(1)
                fut = bundle.local_matcher.verify_gray_batch_async(
                    r_gray, bundle.local_qbank, q_ids, tfs, views=vw_l, min_rot_inl=8, rescue=True
                )
                pending_lg_s.append((q_ids, j_ids, fut))
            else:
                for q_i, j_i, lres in zip(
                    q_ids,
                    j_ids,
                    bundle.local_matcher.verify_gray_batch(
                        r_gray, bundle.local_qbank, q_ids, tfs, views=vw_l, min_rot_inl=8, rescue=True
                    ),
                ):
                    prev = local_map.get((q_i, j_i))
                    if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                        if lres.inliers >= 12 and (prev is None or prev.inliers < 12):
                            hits += 1
                        local_map[(q_i, j_i)] = lres
        lg_buf.clear()

    def _flush_el() -> None:
        nonlocal hits
        if not el_buf or bundle.eloftr_matcher is None or bundle.eloftr_qbank is None:
            return
        if v0_first_s:
            el_full = [x for x in el_buf if not x[4]]
            el_v0 = [x for x in el_buf if x[4]]
        else:
            el_full = el_buf
            el_v0 = []
        grps_e: list[tuple[list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]], tuple[int, ...] | None]] = (
            [([x for x in el_full if x[1] not in flip_qs_sem], (0, 1, 2, 3)), ([x for x in el_full if x[1] in flip_qs_sem], None)]
            if smart_flips_sem
            else [(el_full, el_sem_views)]
        )
        if el_v0:
            grps_e.append((el_v0, (0,)))
        for grp_e, vw_e in grps_e:
            if not grp_e:
                continue
            r_gray = torch.cat([x[0] for x in grp_e], dim=0)
            q_ids = [x[1] for x in grp_e]
            j_ids = [x[2] for x in grp_e]
            tfs = [x[3] for x in grp_e]
            if async_s:
                _drain_el_s(1)
                fut = bundle.eloftr_matcher.verify_gray_batch_async(
                    r_gray, bundle.eloftr_qbank, q_ids, tfs, views=vw_e, min_rot_inl=12
                )
                pending_el_s.append((q_ids, j_ids, fut))
            else:
                for q_i, j_i, eres in zip(
                    q_ids,
                    j_ids,
                    bundle.eloftr_matcher.verify_gray_batch(
                        r_gray, bundle.eloftr_qbank, q_ids, tfs, views=vw_e, min_rot_inl=12
                    ),
                ):
                    prev = eloftr_map.get((q_i, j_i))
                    if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                        if eres.inliers >= 20 and (prev is None or prev.inliers < 20):
                            hits += 1
                        eloftr_map[(q_i, j_i)] = eres
        el_buf.clear()

    shared_geo_res = (
        bundle.local_matcher is not None
        and bundle.eloftr_matcher is not None
        and bundle.local_matcher.search_res == bundle.eloftr_matcher.search_res
        and abs(bundle.local_matcher.context_mult - bundle.eloftr_matcher.context_mult) < 1e-6
    )

    def _load_sem_img(j_idx: int) -> tuple[torch.Tensor | None, np.ndarray | None, int, int]:
        qs_j = [i for i, _ in sem_jobs.get(j_idx, ())]
        min_sw = 9999.0
        for i in qs_j:
            sw_i = float(scan.peaks_xy_s[i, j_idx, 0, 2])
            if sw_i < min_sw:
                min_sw = sw_i
            dr_i = dense_out.get((i, j_idx))
            if dr_i is not None and dr_i.transform is not None and dr_i.transform.scale < min_sw:
                min_sw = float(dr_i.transform.scale)
        return _load_opt_half_or_gpu(dataset.images[j_idx], 320.0 <= min_sw < 9999.0, device)

    done = 0
    try:
        with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
            for j, (ig_hit, rgb, orig_w, orig_h) in zip(img_indices, prefetch(pool, _load_sem_img, img_indices, ahead=_io_ahead(6))):
                if time.time() - t_start > cfg.align_deadline_s():
                    break
                img_gpu, rgb, aw, ah, is_half_sem = _finalize_img_gpu(
                    dataset.images[j].path, ig_hit, rgb, orig_w, orig_h, device, len(sem_jobs[j]) > 4
                )
                if img_gpu is None and (rgb is None or rgb.size == 0):
                    continue
                sx = float(aw) / float(max(1, orig_w))
                sy = float(ah) / float(max(1, orig_h))
                for i, r in sem_jobs[j]:
                    need_full_i = (i in flip_qs_sem) if smart_flips_sem else allow_flips
                    base_tfs = _build_pair_tfs(i, j, r, scan, dense_out, cfg, force_max_peaks=3)
                    cand_tfs: list[SimilarityTransform] = list(base_tfs)
                    if base_tfs:
                        tf0 = base_tfs[0]
                        s0 = max(64.0, tf0.scale)
                        for sm in (0.55, 1.85):
                            s_new = max(96.0, min(1500.0, s0 * sm))
                            if abs(s_new - s0) >= 0.25 * s0:
                                rat = s_new / s0
                                cand_tfs.append(
                                    SimilarityTransform(tf0.cx, tf0.cy, tf0.a * rat, tf0.b * rat, tf0.view_idx)
                                )
                    for tf_idx, tf in enumerate(cand_tfs):
                        el_v0_only = bool(v0_first_s and tf_idx > 0)
                        if shared_geo_res and bundle.local_matcher is not None:
                            tf_w = SimilarityTransform(
                                tf.cx,
                                tf.cy,
                                tf.a * bundle.local_matcher.context_mult,
                                tf.b * bundle.local_matcher.context_mult,
                                tf.view_idx,
                            )
                            ck_s = (
                                i, j, round(float(tf_w.cx), 2), round(float(tf_w.cy), 2),
                                round(float(tf_w.a), 2), round(float(tf_w.b), 2), int(tf_w.view_idx), is_half_sem,
                            )
                            prev_lg_f = bundle.tried_lg_rescue.get(ck_s)
                            prev_el_f = bundle.tried_el_rescue.get(ck_s)
                            skip_lg = prev_lg_f is not None and (prev_lg_f or not need_full_i)
                            skip_el = prev_el_f is not None and (prev_el_f or not need_full_i)
                            if skip_lg and skip_el:
                                continue
                            tf_s = _scale_tf_img(tf_w, sx, sy)
                            crop, _ = (
                                warp_aligned_crop(img_gpu, tf_s, bundle.local_matcher.search_res, return_mask=False)
                                if img_gpu is not None
                                else warp_aligned_crop_np(rgb, device, tf_s, bundle.local_matcher.search_res, return_mask=False)
                            )
                            g_crop = _rgb_to_gray_01(crop)
                            if not skip_lg:
                                prev_f = bundle.tried_lg_rescue.get(ck_s)
                                if prev_f is None or (need_full_i and not prev_f):
                                    bundle.tried_lg_rescue[ck_s] = need_full_i
                                lg_buf.append((g_crop, i, j, tf_w))
                            if not skip_el:
                                if not el_v0_only:
                                    prev_f = bundle.tried_el_rescue.get(ck_s)
                                    if prev_f is None or (need_full_i and not prev_f):
                                        bundle.tried_el_rescue[ck_s] = need_full_i
                                el_buf.append((g_crop, i, j, tf_w, el_v0_only))
                        else:
                            if bundle.local_matcher is not None and bundle.local_qbank is not None:
                                tf_w = SimilarityTransform(
                                    tf.cx,
                                    tf.cy,
                                    tf.a * bundle.local_matcher.context_mult,
                                    tf.b * bundle.local_matcher.context_mult,
                                    tf.view_idx,
                                )
                                ck_sl = (
                                    i, j, round(float(tf_w.cx), 2), round(float(tf_w.cy), 2),
                                    round(float(tf_w.a), 2), round(float(tf_w.b), 2), int(tf_w.view_idx), is_half_sem,
                                )
                                prev_lg_f = bundle.tried_lg_rescue.get(ck_sl)
                                if prev_lg_f is None or (need_full_i and not prev_lg_f):
                                    bundle.tried_lg_rescue[ck_sl] = need_full_i
                                    tf_s = _scale_tf_img(tf_w, sx, sy)
                                    crop, _ = (
                                        warp_aligned_crop(img_gpu, tf_s, bundle.local_matcher.search_res, return_mask=False)
                                        if img_gpu is not None
                                        else warp_aligned_crop_np(rgb, device, tf_s, bundle.local_matcher.search_res, return_mask=False)
                                    )
                                    lg_buf.append((_rgb_to_gray_01(crop), i, j, tf_w))
                            if bundle.eloftr_matcher is not None and bundle.eloftr_qbank is not None:
                                tf_w = SimilarityTransform(
                                    tf.cx,
                                    tf.cy,
                                    tf.a * bundle.eloftr_matcher.context_mult,
                                    tf.b * bundle.eloftr_matcher.context_mult,
                                    tf.view_idx,
                                )
                                ck_se = (
                                    i, j, round(float(tf_w.cx), 2), round(float(tf_w.cy), 2),
                                    round(float(tf_w.a), 2), round(float(tf_w.b), 2), int(tf_w.view_idx), is_half_sem,
                                )
                                prev_el_f = bundle.tried_el_rescue.get(ck_se)
                                if prev_el_f is None or (need_full_i and not prev_el_f):
                                    if not el_v0_only:
                                        bundle.tried_el_rescue[ck_se] = need_full_i
                                    tf_s = _scale_tf_img(tf_w, sx, sy)
                                    crop, _ = (
                                        warp_aligned_crop(img_gpu, tf_s, bundle.eloftr_matcher.search_res, return_mask=False)
                                        if img_gpu is not None
                                        else warp_aligned_crop_np(rgb, device, tf_s, bundle.eloftr_matcher.search_res, return_mask=False)
                                    )
                                    el_buf.append((_rgb_to_gray_01(crop), i, j, tf_w, el_v0_only))
                        if len(lg_buf) >= lg_flush:
                            _flush_lg()
                        if len(el_buf) >= el_flush:
                            _flush_el()
                done += 1
        _flush_lg()
        _flush_el()
    finally:
        _drain_lg_s(0)
        _drain_el_s(0)
    log_fn(
        f"[stage2b-sem] rescued {sum(len(v) for v in sem_jobs.values())} scale/peak pairs "
        f"across {done}/{len(img_indices)} images (hits={hits}, {time.time() - t_start:.1f}s)"
    )


def _global_tile_grid(img_w: int, img_h: int, nx: int = 4, ny: int = 3, overlap: float = 0.22) -> list[tuple[float, float, float]]:
    tw = float(img_w) / max(1.0, float(nx) - float(nx - 1) * overlap)
    th = float(img_h) / max(1.0, float(ny) - float(ny - 1) * overlap)
    ts = max(256.0, tw, th)
    xs = np.linspace(ts * 0.5, max(ts * 0.5, float(img_w) - ts * 0.5), nx)
    ys = np.linspace(ts * 0.5, max(ts * 0.5, float(img_h) - ts * 0.5), ny)
    return [(float(cx), float(cy), float(ts)) for cy in ys for cx in xs]


def _dihedral_kernels_from_grid(q_grid: torch.Tensor, ks: int) -> torch.Tensor:
    qk = F.adaptive_avg_pool2d(q_grid.unsqueeze(0), (ks, ks))[0]
    qk = F.normalize(qk, dim=0)
    views = []
    for base in (qk, qk.flip(-1)):
        for k in range(4):
            views.append(torch.rot90(base, k, (-2, -1)))
    return torch.stack(views, dim=0) / float(ks * ks)


def _tile_resolution():
    return max(196, round(int(os.environ.get("ZM_RESCUE_TILE_RES", "252")) / 14) * 14)


def _rescue_images(indices, dataset, device, pool, load, selected=None):
    from .t0_native.gjpeg_rgb_cuda import decode_paths_420_gpu_rgb4
    from .t0_native.gpu_cache import get_rgb4_gpu

    tools = _get_t0_gjpeg_roi_tools(device) if _tile_resolution() <= 280 else None
    if not tools:
        yield from zip(indices, prefetch(pool, load, indices, ahead=_io_ahead(4)))
        return
    bs = 48 if is_high_vram(device) else 24
    for start in range(0, len(indices), bs):
        js = indices[start:start+bs]
        # Cached anomaly peaks already tell us whether verification needs a larger crop.
        larger = {j: pool.submit(load, j) for j in js if selected and j in selected
                  and any(tf.scale < 320 for _, tfs in selected[j] for tf in tfs)}
        ready = {j: get_rgb4_gpu(dataset.images[j].path) for j in js if j not in larger}
        missing = [j for j, img in ready.items() if img is None]
        paths = [dataset.images[j].path for j in missing]
        try:
            batch = decode_paths_420_gpu_rgb4(paths, device, pool=pool, return_gpu=True) if paths else None
        except torch.cuda.OutOfMemoryError:
            batch = None
        for k, j in enumerate(missing):
            ready[j] = batch.get_gpu_hwc(k) if batch is not None else None
            if ready[j] is None:
                larger[j] = pool.submit(load, j)
        for j in js:
            im = dataset.images[j]
            yield j, larger[j].result() if j in larger else (ready[j], im.width, im.height)
        del ready, larger
        del batch


def _rescue_tiles(backbone, dataset, images, tile_tok_cache, store):
    device = backbone.device
    tile_res = _tile_resolution()
    grid_n = tile_res // 14
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    high = is_high_vram(device)
    tile_cap = int(os.environ.get("ZM_TILE_CACHE_CAP", "512" if high else "128"))
    gpu_cap = int(os.environ.get("ZM_TILE_GPU_CAP", "160" if high else "0"))
    # Each gallery image contributes twelve tiles. Batch misses, then yield in input order.
    while group := list(islice(images, 8 if high else 4)):
        crops, pending, results = [], [], {}
        for j, (rgb, w, h) in group:
            if rgb is None or not rgb.shape[0]:
                continue
            im = dataset.images[j]
            cached = tile_tok_cache.get(im.image_id) if tile_tok_cache is not None else None
            full = rgb.shape[:2] == (h, w)
            hit = GPU_IMG_CACHE.get(im.path, False, device) if full and GPU_IMG_CACHE.enabled(device) else None
            img = hit[0] if hit is not None else None
            if cached is not None:
                tiles, tok = cached
                results[j] = tiles, tok.to(device=device, dtype=dtype, non_blocking=True), img
                continue
            if img is None:
                src = rgb if torch.is_tensor(rgb) else torch.from_numpy(np.ascontiguousarray(rgb))
                img = src.to(device=device, non_blocking=True).permute(2, 0, 1)[None]
                if full and GPU_IMG_CACHE.enabled(device):
                    GPU_IMG_CACHE.put(im.path, False, img, w, h)
            sx, sy = rgb.shape[1] / w, rgb.shape[0] / h
            tiles = _global_tile_grid(w, h)
            pending.append((j, tiles, img))
            for cx, cy, ts in tiles:
                tf = _scale_tf_img(SimilarityTransform(cx, cy, ts, 0.0, 0), sx, sy)
                crops.append(warp_aligned_crop(img, tf, tile_res, return_mask=False)[0])
        if crops:
            tok, _ = backbone.extract_dense(torch.cat(crops))
            maps = tok.to(dtype=dtype).reshape(len(pending), -1, grid_n, grid_n, tok.shape[-1])
            maps = maps.permute(0, 1, 4, 2, 3).contiguous()
            for (j, tiles, img), tokens in zip(pending, maps):
                results[j] = tiles, tokens, img
                if store and tile_tok_cache is not None and len(tile_tok_cache) < tile_cap:
                    on_gpu = high and len(tile_tok_cache) < gpu_cap and _vram_ok(device, 5.0)
                    tile_tok_cache[dataset.images[j].image_id] = (tiles, tokens.half().clone() if on_gpu else tokens.half().cpu())
        for j, data in group:
            if j in results:
                yield j, data, results[j]


def _decode_rescue_maps(
    entries: Sequence[tuple[int, tuple[int, int, int], int, int]],
    s_flat: np.ndarray,
    v_flat: np.ndarray,
    tiles: Sequence[tuple[float, float, float]],
    grid_n: int,
    W_img: int,
    H_img: int,
) -> list[tuple[float, float, float, float, int]]:
    cands: list[tuple[float, float, float, float, int]] = []
    for ks, shape, off, cnt in entries:
        s_np = s_flat[off : off + cnt].reshape(shape)
        v_np = v_flat[off : off + cnt].reshape(shape)
        gw = shape[2]
        for ti, (cx, cy, ts) in enumerate(tiles):
            flat = s_np[ti].ravel()
            k_take = min(3, len(flat))
            top_i = np.argpartition(-flat, k_take - 1)[:k_take] if k_take < len(flat) else np.arange(len(flat))
            for fi in top_i:
                gy, gx = divmod(int(fi), gw)
                u = (gx + 0.5 * ks) / float(grid_n) - 0.5
                v = (gy + 0.5 * ks) / float(grid_n) - 0.5
                px = cx + u * ts
                py = cy + v * ts
                if 0.0 <= px <= float(W_img) and 0.0 <= py <= float(H_img):
                    s_est = max(96.0, min(960.0, ts * (float(ks) / float(grid_n))))
                    cands.append((float(flat[fi]), px, py, s_est, int(v_np[ti, gy, gx])))
    cands.sort(key=lambda x: -x[0])
    return cands


def _rescue_peaks(tok_map, tiles, kernels, W_img, H_img):
    return _rescue_peaks_multi(tok_map, tiles, [0], {0: kernels}, W_img, H_img)[0]


def _rescue_peaks_multi(
    tok_map: torch.Tensor,
    tiles: Sequence[tuple[float, float, float]],
    q_list: Sequence[int],
    q_kernels: dict[int, dict[int, torch.Tensor]],
    W_img: int,
    H_img: int,
) -> list[list[tuple[float, float, float, float, int]]]:
    if not q_list:
        return []
    n_t, c_dim, grid_n, _ = tok_map.shape
    n_q = len(q_list)
    ks_order = tuple(q_kernels[q_list[0]].keys())
    use_gemm = tok_map.is_cuda and tok_map.dtype == torch.float16
    s_parts: list[torch.Tensor] = []
    v_parts: list[torch.Tensor] = []
    per_q: list[list[tuple[int, tuple[int, int, int], int, int]]] = [[] for _ in range(n_q)]
    off = 0
    if use_gemm:
        from .fast_cascade import _tile_columns
        for ks in ks_order:
            oh = grid_n - ks + 1
            if oh <= 0:
                continue
            cols_2d = _tile_columns(tok_map, ks)
            k_mat = torch.cat(
                [q_kernels[qi][ks].to(dtype=tok_map.dtype).reshape(8, -1) for qi in q_list], dim=0
            )
            sim = (k_mat @ cols_2d).view(n_q, 8, n_t, oh, oh)
            max_s, max_v = sim.max(dim=1)
            shape = (n_t, oh, oh)
            cnt = n_t * oh * oh
            for idx_q in range(n_q):
                s_parts.append(max_s[idx_q].float().reshape(-1))
                v_parts.append(max_v[idx_q].to(torch.uint8).reshape(-1))
                per_q[idx_q].append((ks, shape, off, cnt))
                off += cnt
    else:
        tm_f = tok_map.float()
        for idx_q, qi in enumerate(q_list):
            for ks, ker in q_kernels[qi].items():
                sim_v = F.conv2d(tm_f, ker.float())
                max_s, max_v = sim_v.max(dim=1)
                shape = (int(max_s.shape[0]), int(max_s.shape[1]), int(max_s.shape[2]))
                cnt = int(max_s.numel())
                s_parts.append(max_s.reshape(-1))
                v_parts.append(max_v.to(torch.uint8).reshape(-1))
                per_q[idx_q].append((ks, shape, off, cnt))
                off += cnt
    if not s_parts:
        return [[] for _ in q_list]
    s_flat = torch.cat(s_parts, dim=0).cpu().numpy()
    v_flat = torch.cat(v_parts, dim=0).cpu().numpy()
    return [_decode_rescue_maps(entries, s_flat, v_flat, tiles, grid_n, W_img, H_img) for entries in per_q]


@torch.inference_mode()
def run_stage2b_global_peak_rescue(
    backbone: DinoBackbone,
    aligned_qbank: AlignedQueryBank | None,
    dataset: Dataset,
    scan: ScanResult,
    global_jobs: dict[int, list[int]],
    bundle: GpuVerifyBundle,
    local_map: dict[tuple[int, int], LocalGeoResult],
    eloftr_map: dict[tuple[int, int], LocalGeoResult],
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    max_new_peaks: int = 3,
    allow_flips: bool = True,
    tile_tok_cache: dict[int, tuple[list[tuple[float, float, float]], torch.Tensor]] | None = None,
) -> None:
    if not global_jobs or aligned_qbank is None or time.time() - t_start >= cfg.align_deadline_s():
        return
    if bundle.local_matcher is None and bundle.eloftr_matcher is None:
        return
    device = backbone.device
    lg_g_views: tuple[int, ...] | None = None if allow_flips else (0, 2, 3, 4)
    el_g_views: tuple[int, ...] | None = None if allow_flips else (0, 1, 2, 3)
    unique_qs = sorted({qi for qs in global_jobs.values() for qi in qs})
    q_kernels: dict[int, dict[int, torch.Tensor]] = {}
    for qi in unique_qs:
        qg = aligned_qbank.q_tokens[qi].float().permute(2, 0, 1).contiguous()
        q_kernels[qi] = {ks: _dihedral_kernels_from_grid(qg, ks) for ks in (2, 3, 4, 5)}

    img_indices = sorted(global_jobs.keys(), key=lambda idx: (-len(global_jobs[idx]), idx))
    paths = [dataset.images[j].path for j in img_indices]
    lg_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
    el_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]] = []
    v0_first_g = os.environ.get("ZM_ANOM_V0_FIRST", "1").strip().lower() not in ("0", "false", "no", "off")
    lg_flush, el_flush = (128, 64) if is_high_vram(device) else (64, 32)
    hits = 0
    async_g = os.environ.get("ZM_ASYNC_RANSAC", "1").strip().lower() not in ("0", "false", "no", "off")
    pending_lg_g: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()
    pending_el_g: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()

    def _drain_lg_g(max_keep: int = 0) -> None:
        nonlocal hits
        first_err: BaseException | None = None
        while len(pending_lg_g) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_lg_g.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, lres in zip(q_ids_p, j_ids_p, res_p):
                prev = local_map.get((q_i, j_i))
                if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                    if lres.inliers >= 12 and (prev is None or prev.inliers < 12):
                        hits += 1
                    local_map[(q_i, j_i)] = lres
                    if lres.inliers >= 10 and lres.center is not None and scan.peaks_xy_s.shape[2] >= 2:
                        scan.peaks_xy_s[q_i, j_i, -1, 0] = float(lres.center[0])
                        scan.peaks_xy_s[q_i, j_i, -1, 1] = float(lres.center[1])
                        scan.peaks_xy_s[q_i, j_i, -1, 2] = max(96.0, float(lres.scale))
                        scan.peaks_view[q_i, j_i, -1] = int(lres.view_idx)
        if first_err is not None:
            raise first_err

    def _drain_el_g(max_keep: int = 0) -> None:
        nonlocal hits
        first_err: BaseException | None = None
        while len(pending_el_g) > max_keep:
            q_ids_p, j_ids_p, fut_p = pending_el_g.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for q_i, j_i, eres in zip(q_ids_p, j_ids_p, res_p):
                prev = eloftr_map.get((q_i, j_i))
                if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                    if eres.inliers >= 20 and (prev is None or prev.inliers < 20):
                        hits += 1
                    eloftr_map[(q_i, j_i)] = eres
                    if eres.inliers >= 18 and eres.center is not None and scan.peaks_xy_s.shape[2] >= 2:
                        scan.peaks_xy_s[q_i, j_i, -1, 0] = float(eres.center[0])
                        scan.peaks_xy_s[q_i, j_i, -1, 1] = float(eres.center[1])
                        scan.peaks_xy_s[q_i, j_i, -1, 2] = max(96.0, float(eres.scale))
                        scan.peaks_view[q_i, j_i, -1] = int(eres.view_idx)
        if first_err is not None:
            raise first_err

    def _flush_lg() -> None:
        nonlocal hits
        if not lg_buf or bundle.local_matcher is None or bundle.local_qbank is None:
            return
        r_gray = torch.cat([x[0] for x in lg_buf], dim=0)
        q_ids = [x[1] for x in lg_buf]
        j_ids = [x[2] for x in lg_buf]
        tfs = [x[3] for x in lg_buf]
        lg_buf.clear()
        if async_g:
            _drain_lg_g(1)
            fut = bundle.local_matcher.verify_gray_batch_async(
                r_gray, bundle.local_qbank, q_ids, tfs, views=lg_g_views, min_rot_inl=8, rescue=True
            )
            pending_lg_g.append((q_ids, j_ids, fut))
            return
        for q_i, j_i, lres in zip(
            q_ids,
            j_ids,
            bundle.local_matcher.verify_gray_batch(
                r_gray, bundle.local_qbank, q_ids, tfs, views=lg_g_views, min_rot_inl=8, rescue=True
            ),
        ):
            prev = local_map.get((q_i, j_i))
            if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                if lres.inliers >= 12 and (prev is None or prev.inliers < 12):
                    hits += 1
                local_map[(q_i, j_i)] = lres
                if lres.inliers >= 10 and lres.center is not None and scan.peaks_xy_s.shape[2] >= 2:
                    scan.peaks_xy_s[q_i, j_i, -1, 0] = float(lres.center[0])
                    scan.peaks_xy_s[q_i, j_i, -1, 1] = float(lres.center[1])
                    scan.peaks_xy_s[q_i, j_i, -1, 2] = max(96.0, float(lres.scale))
                    scan.peaks_view[q_i, j_i, -1] = int(lres.view_idx)

    def _flush_el() -> None:
        nonlocal hits
        if not el_buf or bundle.eloftr_matcher is None or bundle.eloftr_qbank is None:
            return
        sub_groups = (
            [([x for x in el_buf if not x[4]], (0,)), ([x for x in el_buf if x[4]], el_g_views)]
            if v0_first_g
            else [(el_buf, el_g_views)]
        )
        for grp_e, vw_e in sub_groups:
            if not grp_e:
                continue
            r_gray = torch.cat([x[0] for x in grp_e], dim=0)
            q_ids = [x[1] for x in grp_e]
            j_ids = [x[2] for x in grp_e]
            tfs = [x[3] for x in grp_e]
            if async_g:
                _drain_el_g(1)
                fut = bundle.eloftr_matcher.verify_gray_batch_async(
                    r_gray, bundle.eloftr_qbank, q_ids, tfs, views=vw_e, min_rot_inl=12
                )
                pending_el_g.append((q_ids, j_ids, fut))
            else:
                for q_i, j_i, eres in zip(
                    q_ids,
                    j_ids,
                    bundle.eloftr_matcher.verify_gray_batch(
                        r_gray, bundle.eloftr_qbank, q_ids, tfs, views=vw_e, min_rot_inl=12
                    ),
                ):
                    prev = eloftr_map.get((q_i, j_i))
                    if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                        if eres.inliers >= 20 and (prev is None or prev.inliers < 20):
                            hits += 1
                        eloftr_map[(q_i, j_i)] = eres
                        if eres.inliers >= 18 and eres.center is not None and scan.peaks_xy_s.shape[2] >= 2:
                            scan.peaks_xy_s[q_i, j_i, -1, 0] = float(eres.center[0])
                            scan.peaks_xy_s[q_i, j_i, -1, 1] = float(eres.center[1])
                            scan.peaks_xy_s[q_i, j_i, -1, 2] = max(96.0, float(eres.scale))
                            scan.peaks_view[q_i, j_i, -1] = int(eres.view_idx)
        el_buf.clear()

    shared_geo_res = (
        bundle.local_matcher is not None
        and bundle.eloftr_matcher is not None
        and bundle.local_matcher.search_res == bundle.eloftr_matcher.search_res
        and abs(bundle.local_matcher.context_mult - bundle.eloftr_matcher.context_mult) < 1e-6
    )

    def _load_glob_img(j_idx: int) -> tuple[np.ndarray | None, int, int]:
        return _load_opt_half(dataset.images[j_idx], True)

    use_dedup_g = os.environ.get("ZM_RESCUE_DEDUP", "1").strip().lower() not in ("0", "false", "no", "off")
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
            images = _rescue_images(img_indices, dataset, device, pool, _load_glob_img)
            for j, (rgb, orig_w, orig_h), tile_result in _rescue_tiles(backbone, dataset, images, tile_tok_cache, True):
                if time.time() - t_start > cfg.align_deadline_s():
                    break
                ah, aw = rgb.shape[:2]
                H_img, W_img = int(orig_h), int(orig_w)
                sx = float(aw) / float(max(1, W_img))
                sy = float(ah) / float(max(1, H_img))
                is_half_g = (aw < W_img) or (ah < H_img)
                tiles, tok_map, img_gpu = tile_result

                gj_qs = global_jobs[j]
                all_cands_g = _rescue_peaks_multi(tok_map, tiles, gj_qs, q_kernels, W_img, H_img)
                for qi, cands in zip(gj_qs, all_cands_g):
                    p0x = float(scan.peaks_xy_s[qi, j, 0, 0])
                    p0y = float(scan.peaks_xy_s[qi, j, 0, 1])
                    p0s = max(96.0, float(scan.peaks_xy_s[qi, j, 0, 2]))
                    new_tfs: list[SimilarityTransform] = []
                    for _, px, py, s_est, v_idx in cands:
                        if math.hypot(px - p0x, py - p0y) <= 0.50 * max(p0s, s_est):
                            continue
                        if all(math.hypot(px - tf.cx, py - tf.cy) > 150.0 for tf in new_tfs):
                            new_tfs.append(SimilarityTransform(px, py, s_est, 0.0, v_idx))
                            if len(new_tfs) >= max_new_peaks:
                                break
                    if torch.is_tensor(rgb):
                        img_gpu = rgb.permute(2, 0, 1)[None]
                        if any(tf.scale < 320 for tf in new_tfs):
                            rgb, _, _ = _load_glob_img(j)
                            if rgb is None:
                                break
                            sx, sy = rgb.shape[1] / W_img, rgb.shape[0] / H_img
                            is_half_g = sx < 1 or sy < 1
                            img_gpu = None
                    for pk_idx_g, tf in enumerate(new_tfs):
                        is_full_el = pk_idx_g == 0
                        el_runs_all = (not v0_first_g) or is_full_el
                        if shared_geo_res and bundle.local_matcher is not None:
                            tf_w = SimilarityTransform(
                                tf.cx,
                                tf.cy,
                                tf.a * bundle.local_matcher.context_mult,
                                tf.b * bundle.local_matcher.context_mult,
                                tf.view_idx,
                            )
                            ck_g = (
                                qi, j, round(float(tf_w.cx), 2), round(float(tf_w.cy), 2),
                                round(float(tf_w.a), 2), round(float(tf_w.b), 2), int(tf_w.view_idx), is_half_g,
                            )
                            ck_g_full = ck_g[:-1] + (False,)
                            prev_lg = bundle.tried_lg_rescue.get(ck_g)
                            if prev_lg is None and is_half_g:
                                prev_lg = bundle.tried_lg_rescue.get(ck_g_full)
                            prev_el = bundle.tried_el_rescue.get(ck_g)
                            if prev_el is None and is_half_g:
                                prev_el = bundle.tried_el_rescue.get(ck_g_full)
                            skip_lg = use_dedup_g and prev_lg is not None and (prev_lg or not allow_flips)
                            skip_el = use_dedup_g and prev_el is not None and (prev_el or not allow_flips)
                            if skip_lg and skip_el:
                                continue
                            tf_s = _scale_tf_img(tf_w, sx, sy)
                            crop, _ = (
                                warp_aligned_crop(img_gpu, tf_s, bundle.local_matcher.search_res, return_mask=False)
                                if img_gpu is not None
                                else warp_aligned_crop_np(rgb, device, tf_s, bundle.local_matcher.search_res, return_mask=False)
                            )
                            g_crop = _rgb_to_gray_01(crop)
                            if not skip_lg:
                                pf_l = bundle.tried_lg_rescue.get(ck_g)
                                if pf_l is None or (allow_flips and not pf_l):
                                    bundle.tried_lg_rescue[ck_g] = allow_flips
                                lg_buf.append((g_crop, qi, j, tf_w))
                            if not skip_el:
                                if el_runs_all:
                                    pf_e = bundle.tried_el_rescue.get(ck_g)
                                    if pf_e is None or (allow_flips and not pf_e):
                                        bundle.tried_el_rescue[ck_g] = allow_flips
                                el_buf.append((g_crop, qi, j, tf_w, is_full_el))
                        else:
                            if bundle.local_matcher is not None and bundle.local_qbank is not None:
                                tf_w = SimilarityTransform(
                                    tf.cx,
                                    tf.cy,
                                    tf.a * bundle.local_matcher.context_mult,
                                    tf.b * bundle.local_matcher.context_mult,
                                    tf.view_idx,
                                )
                                ck_gl = (
                                    qi, j, round(float(tf_w.cx), 2), round(float(tf_w.cy), 2),
                                    round(float(tf_w.a), 2), round(float(tf_w.b), 2), int(tf_w.view_idx), is_half_g,
                                )
                                prev_lg = bundle.tried_lg_rescue.get(ck_gl)
                                if prev_lg is None and is_half_g:
                                    prev_lg = bundle.tried_lg_rescue.get(ck_gl[:-1] + (False,))
                                if not (use_dedup_g and prev_lg is not None and (prev_lg or not allow_flips)):
                                    pf_l = bundle.tried_lg_rescue.get(ck_gl)
                                    if pf_l is None or (allow_flips and not pf_l):
                                        bundle.tried_lg_rescue[ck_gl] = allow_flips
                                    tf_s = _scale_tf_img(tf_w, sx, sy)
                                    crop, _ = (
                                        warp_aligned_crop(img_gpu, tf_s, bundle.local_matcher.search_res, return_mask=False)
                                        if img_gpu is not None
                                        else warp_aligned_crop_np(rgb, device, tf_s, bundle.local_matcher.search_res, return_mask=False)
                                    )
                                    lg_buf.append((_rgb_to_gray_01(crop), qi, j, tf_w))
                            if bundle.eloftr_matcher is not None and bundle.eloftr_qbank is not None:
                                tf_w = SimilarityTransform(
                                    tf.cx,
                                    tf.cy,
                                    tf.a * bundle.eloftr_matcher.context_mult,
                                    tf.b * bundle.eloftr_matcher.context_mult,
                                    tf.view_idx,
                                )
                                ck_ge = (
                                    qi, j, round(float(tf_w.cx), 2), round(float(tf_w.cy), 2),
                                    round(float(tf_w.a), 2), round(float(tf_w.b), 2), int(tf_w.view_idx), is_half_g,
                                )
                                prev_el = bundle.tried_el_rescue.get(ck_ge)
                                if prev_el is None and is_half_g:
                                    prev_el = bundle.tried_el_rescue.get(ck_ge[:-1] + (False,))
                                if not (use_dedup_g and prev_el is not None and (prev_el or not allow_flips)):
                                    if el_runs_all:
                                        pf_e = bundle.tried_el_rescue.get(ck_ge)
                                        if pf_e is None or (allow_flips and not pf_e):
                                            bundle.tried_el_rescue[ck_ge] = allow_flips
                                    tf_s = _scale_tf_img(tf_w, sx, sy)
                                    crop, _ = (
                                        warp_aligned_crop(img_gpu, tf_s, bundle.eloftr_matcher.search_res, return_mask=False)
                                        if img_gpu is not None
                                        else warp_aligned_crop_np(rgb, device, tf_s, bundle.eloftr_matcher.search_res, return_mask=False)
                                    )
                                    el_buf.append((_rgb_to_gray_01(crop), qi, j, tf_w, is_full_el))
                        if len(lg_buf) >= lg_flush:
                            _flush_lg()
                        if len(el_buf) >= el_flush:
                            _flush_el()
                done += 1
        _flush_lg()
        _flush_el()
    finally:
        _drain_lg_g(0)
        _drain_el_g(0)
    log_fn(
        f"[stage2b-global] rescued {sum(len(v) for v in global_jobs.values())} global-peak pairs "
        f"across {done}/{len(img_indices)} images (hits={hits}, {time.time() - t_start:.1f}s)"
    )


@torch.inference_mode()
def run_stage2c_anomaly_peak_rescue(
    backbone: DinoBackbone,
    aligned_qbank: AlignedQueryBank | None,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    scan: ScanResult,
    anom_jobs: dict[int, list[tuple[int, tuple[float, float] | None, float]]],
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    max_new_peaks: int = 3,
    allow_flips: bool = True,
    pre_bundle: GpuVerifyBundle | None = None,
    flip_qs: set[int] | None = None,
    tile_tok_cache: dict[object, tuple[list[tuple[float, float, float]], torch.Tensor]] | None = None,
    store_tile_cache: bool = False,
) -> tuple[dict[tuple[int, int], LocalGeoResult], dict[tuple[int, int], LocalGeoResult]]:
    cand_local: dict[tuple[int, int], LocalGeoResult] = {}
    cand_eloftr: dict[tuple[int, int], LocalGeoResult] = {}
    if not anom_jobs or aligned_qbank is None or time.time() - t_start >= cfg.dense_deadline_s():
        return cand_local, cand_eloftr
    device = backbone.device
    smart_flips_an = allow_flips and os.environ.get("ZM_SMART_FLIPS", "0").strip().lower() not in ("0", "false", "no", "off")
    if smart_flips_an:
        nogeo_an_qs = set(flip_qs) if flip_qs is not None else {
            qi for lst_a in anom_jobs.values() for qi, old_c, _ in lst_a if old_c is None
        }
    else:
        nogeo_an_qs = set()
    lg_an_views: tuple[int, ...] | None = None if allow_flips else (0, 2, 3, 4)
    el_an_views: tuple[int, ...] | None = None if allow_flips else (0, 1, 2, 3)
    unique_qs = sorted({qi for lst in anom_jobs.values() for qi, _, _ in lst})
    if not unique_qs:
        return cand_local, cand_eloftr

    q_to_loc = {qi: idx for idx, qi in enumerate(unique_qs)}
    sub_patches = [patch_imgs[qi] for qi in unique_qs]
    q_kernels: dict[int, dict[int, torch.Tensor]] = {}
    for qi in unique_qs:
        qg = aligned_qbank.q_tokens[qi].float().permute(2, 0, 1).contiguous()
        q_kernels[qi] = {ks: _dihedral_kernels_from_grid(qg, ks) for ks in (2, 3, 4, 5)}

    own_lg = True
    if pre_bundle is not None and pre_bundle.local_matcher is not None and pre_bundle.local_qbank is not None:
        local_matcher = pre_bundle.local_matcher
        local_qbank = pre_bundle.local_qbank
        own_lg = False
    else:
        local_matcher = LocalMatcher.try_load(cfg.models, device, search_res=cfg.local_res) if cfg.local_k > 0 else None
        local_qbank = local_matcher.encode_queries(sub_patches, batch_size=32) if local_matcher is not None else None
    own_el = True
    if pre_bundle is not None and pre_bundle.eloftr_matcher is not None and pre_bundle.eloftr_qbank is not None:
        eloftr_matcher = pre_bundle.eloftr_matcher
        eloftr_qbank = pre_bundle.eloftr_qbank
        own_el = False
    else:
        eloftr_matcher = ELoFTRMatcher.try_load(cfg.models, device, search_res=cfg.eloftr_res) if cfg.eloftr_k > 0 else None
        eloftr_qbank = eloftr_matcher.encode_queries(sub_patches, batch_size=32) if eloftr_matcher is not None else None
    if local_matcher is None and eloftr_matcher is None:
        return cand_local, cand_eloftr

    img_indices = sorted(anom_jobs.keys(), key=lambda idx: (-len(anom_jobs[idx]), idx))
    paths = [dataset.images[j].path for j in img_indices]
    lg_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform]] = []
    el_buf: list[tuple[torch.Tensor, int, int, SimilarityTransform, bool]] = []
    anom_skip_el = os.environ.get("ZM_ANOM_LG_SKIP_EL", "1") == "1"
    lg_skipped = 0
    v0_first_a = os.environ.get("ZM_ANOM_V0_FIRST", "1").strip().lower() not in ("0", "false", "no", "off")
    lg_flush, el_flush = (128, 64) if is_high_vram(device) else (64, 32)

    async_a = os.environ.get("ZM_ASYNC_RANSAC", "1").strip().lower() not in ("0", "false", "no", "off")
    pending_lg_a: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()
    pending_el_a: deque[tuple[list[int], list[int], Future[list[LocalGeoResult]]]] = deque()

    def _drain_lg_a(max_keep: int = 0) -> None:
        first_err: BaseException | None = None
        while len(pending_lg_a) > max_keep:
            loc_ids_p, j_ids_p, fut_p = pending_lg_a.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for loc_i, j_i, lres in zip(loc_ids_p, j_ids_p, res_p):
                orig_qi = unique_qs[loc_i]
                prev = cand_local.get((orig_qi, j_i))
                if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                    cand_local[(orig_qi, j_i)] = lres
        if first_err is not None:
            raise first_err

    def _drain_el_a(max_keep: int = 0) -> None:
        first_err: BaseException | None = None
        while len(pending_el_a) > max_keep:
            loc_ids_p, j_ids_p, fut_p = pending_el_a.popleft()
            if first_err is not None:
                fut_p.cancel()
                try:
                    fut_p.result()
                except Exception:
                    pass
                continue
            try:
                res_p = fut_p.result()
            except BaseException as exc:
                first_err = exc
                max_keep = 0
                continue
            for loc_i, j_i, eres in zip(loc_ids_p, j_ids_p, res_p):
                orig_qi = unique_qs[loc_i]
                prev = cand_eloftr.get((orig_qi, j_i))
                if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                    cand_eloftr[(orig_qi, j_i)] = eres
        if first_err is not None:
            raise first_err

    def _flush_lg() -> None:
        if not lg_buf or local_matcher is None or local_qbank is None:
            return
        grps_al = (
            [
                ([x for x in lg_buf if unique_qs[x[1]] not in nogeo_an_qs], (0, 2, 3, 4)),
                ([x for x in lg_buf if unique_qs[x[1]] in nogeo_an_qs], None),
            ]
            if smart_flips_an
            else [(lg_buf, lg_an_views)]
        )
        for grp_al, vw_al in grps_al:
            if not grp_al:
                continue
            r_gray = torch.cat([x[0] for x in grp_al], dim=0)
            loc_ids = [x[1] for x in grp_al]
            j_ids = [x[2] for x in grp_al]
            tfs = [x[3] for x in grp_al]
            q_call = loc_ids if own_lg else [unique_qs[li] for li in loc_ids]
            if async_a:
                _drain_lg_a(1)
                fut = local_matcher.verify_gray_batch_async(
                    r_gray, local_qbank, q_call, tfs, views=vw_al, min_rot_inl=8, rescue=True
                )
                pending_lg_a.append((loc_ids, j_ids, fut))
            else:
                for loc_i, j_i, lres in zip(
                    loc_ids,
                    j_ids,
                    local_matcher.verify_gray_batch(
                        r_gray, local_qbank, q_call, tfs, views=vw_al, min_rot_inl=8, rescue=True
                    ),
                ):
                    orig_qi = unique_qs[loc_i]
                    prev = cand_local.get((orig_qi, j_i))
                    if prev is None or (lres.score, lres.inliers) > (prev.score, prev.inliers):
                        cand_local[(orig_qi, j_i)] = lres
        lg_buf.clear()

    def _flush_el() -> None:
        nonlocal lg_skipped
        if not el_buf or eloftr_matcher is None or eloftr_qbank is None:
            return
        if anom_skip_el:
            _flush_lg()
            before = len(el_buf)
            _drain_lg_a()
            el_buf[:] = [item for item in el_buf
                         if (lg := cand_local.get((unique_qs[item[1]], item[2]))) is None
                         or lg.inliers < 20 or lg.coverage < 0.40]
            lg_skipped += before - len(el_buf)
            if not el_buf:
                return
        if smart_flips_an:
            if v0_first_a:
                sub_groups = [
                    ([x for x in el_buf if not x[4]], (0,)),
                    ([x for x in el_buf if x[4] and unique_qs[x[1]] not in nogeo_an_qs], (0, 1, 2, 3)),
                    ([x for x in el_buf if x[4] and unique_qs[x[1]] in nogeo_an_qs], None),
                ]
            else:
                sub_groups = [
                    ([x for x in el_buf if unique_qs[x[1]] not in nogeo_an_qs], (0, 1, 2, 3)),
                    ([x for x in el_buf if unique_qs[x[1]] in nogeo_an_qs], None),
                ]
        else:
            sub_groups = (
                [([x for x in el_buf if not x[4]], (0,)), ([x for x in el_buf if x[4]], el_an_views)]
                if v0_first_a
                else [(el_buf, el_an_views)]
            )
        for grp_e, vw_e in sub_groups:
            if not grp_e:
                continue
            r_gray = torch.cat([x[0] for x in grp_e], dim=0)
            loc_ids = [x[1] for x in grp_e]
            j_ids = [x[2] for x in grp_e]
            tfs = [x[3] for x in grp_e]
            q_call = loc_ids if own_el else [unique_qs[li] for li in loc_ids]
            if async_a:
                _drain_el_a(1)
                fut = eloftr_matcher.verify_gray_batch_async(
                    r_gray, eloftr_qbank, q_call, tfs, views=vw_e, min_rot_inl=12
                )
                pending_el_a.append((loc_ids, j_ids, fut))
            else:
                for loc_i, j_i, eres in zip(
                    loc_ids,
                    j_ids,
                    eloftr_matcher.verify_gray_batch(r_gray, eloftr_qbank, q_call, tfs, views=vw_e, min_rot_inl=12),
                ):
                    orig_qi = unique_qs[loc_i]
                    prev = cand_eloftr.get((orig_qi, j_i))
                    if prev is None or (eres.score, eres.inliers) > (prev.score, prev.inliers):
                        cand_eloftr[(orig_qi, j_i)] = eres
        el_buf.clear()

    shared_geo_res = (
        local_matcher is not None
        and eloftr_matcher is not None
        and local_matcher.search_res == eloftr_matcher.search_res
        and abs(local_matcher.context_mult - eloftr_matcher.context_mult) < 1e-6
    )

    def _load_anom_img(j_idx: int) -> tuple[np.ndarray | None, int, int]:
        return _load_opt_half(dataset.images[j_idx], True)

    use_dedup_a = os.environ.get("ZM_RESCUE_DEDUP", "1").strip().lower() not in ("0", "false", "no", "off")
    can_dedup_lg = use_dedup_a and (not own_lg) and (pre_bundle is not None)
    can_dedup_el = use_dedup_a and (not own_el) and (pre_bundle is not None)
    tried_lg_a = pre_bundle.tried_lg_rescue if can_dedup_lg and pre_bundle is not None else {}
    tried_el_a = pre_bundle.tried_el_rescue if can_dedup_el and pre_bundle is not None else {}
    half_opt_on = os.environ.get("ZM_HALF_OPT", "1").strip().lower() not in ("0", "false", "no", "off")

    def _is_already_tried(
        tbl: dict[tuple[int, int, float, float, float, float, int, bool], bool],
        qi_t: int,
        j_t: int,
        tf_w_t: SimilarityTransform,
        is_half_t: bool,
        need_full_t: bool,
    ) -> bool:
        if not tbl:
            return False
        ck = (
            qi_t, j_t, round(float(tf_w_t.cx), 2), round(float(tf_w_t.cy), 2),
            round(float(tf_w_t.a), 2), round(float(tf_w_t.b), 2), int(tf_w_t.view_idx), is_half_t,
        )
        prev = tbl.get(ck)
        if prev is None and is_half_t:
            prev = tbl.get(ck[:-1] + (False,))
        return prev is not None and (prev or not need_full_t)

    def _select_anom_tfs(
        j_s: int,
        aj_items_s: list[tuple[int, tuple[float, float] | None, float]],
        all_cands_s: list[list[tuple[float, float, float, float, int]]],
    ) -> list[tuple[int, list[SimilarityTransform]]]:
        out_tfs: list[tuple[int, list[SimilarityTransform]]] = []
        for (qi_s, old_c_s, old_s_s), cands_s in zip(aj_items_s, all_cands_s):
            p0x = float(scan.peaks_xy_s[qi_s, j_s, 0, 0])
            p0y = float(scan.peaks_xy_s[qi_s, j_s, 0, 1])
            p0s = max(96.0, float(scan.peaks_xy_s[qi_s, j_s, 0, 2]))
            has_old = old_c_s is not None and float(old_s_s) > 0.0
            ex_x = float(old_c_s[0]) if has_old and old_c_s is not None else -1e9
            ex_y = float(old_c_s[1]) if has_old and old_c_s is not None else -1e9
            ex_r = 0.55 * max(128.0, float(old_s_s)) if has_old else 0.0
            new_tfs_s: list[SimilarityTransform] = []
            for _, px, py, s_est, v_idx in cands_s:
                if has_old and math.hypot(px - ex_x, py - ex_y) <= max(ex_r, 0.50 * s_est):
                    continue
                if has_old and math.hypot(px - p0x, py - p0y) <= 0.40 * max(p0s, s_est):
                    continue
                if all(math.hypot(px - tf.cx, py - tf.cy) > 150.0 for tf in new_tfs_s):
                    new_tfs_s.append(SimilarityTransform(px, py, s_est, 0.0, v_idx))
                    if len(new_tfs_s) >= max_new_peaks:
                        break
            out_tfs.append((qi_s, new_tfs_s))
        return out_tfs

    # Pre-check images already in tile_tok_cache so images whose peaks were already evaluated skip disk I/O!
    precomputed_tfs: dict[int, list[tuple[int, list[SimilarityTransform]]]] = {}
    io_img_indices: list[int] = []
    skipped_dedup_imgs = 0
    want_dtype_a = torch.float16 if device.type == "cuda" else torch.float32
    for j_p in img_indices:
        im_p = dataset.images[j_p]
        cached_p = tile_tok_cache.get(im_p.image_id) if tile_tok_cache is not None else None
        if cached_p is not None and (can_dedup_lg or can_dedup_el):
            tiles_p, tok_cpu_p = cached_p
            tok_map_p = tok_cpu_p.to(device=device, dtype=want_dtype_a, non_blocking=True)
            aj_p = anom_jobs[j_p]
            cands_p = _rescue_peaks_multi(tok_map_p, tiles_p, [item[0] for item in aj_p], q_kernels, im_p.width, im_p.height)
            del tok_map_p
            sel_p = _select_anom_tfs(j_p, aj_p, cands_p)
            pred_half = (
                half_opt_on
                and (not is_rgb_cached(im_p.path))
                and im_p.path.lower().endswith((".jpg", ".jpeg"))
                and im_p.width >= 1024
                and im_p.height >= 1024
            )
            any_untried = False
            for qi_p, tfs_p in sel_p:
                need_full_p = (qi_p in nogeo_an_qs) if smart_flips_an else allow_flips
                for tf_p in tfs_p:
                    if local_matcher is not None and local_qbank is not None:
                        tf_wl = SimilarityTransform(
                            tf_p.cx, tf_p.cy, tf_p.a * local_matcher.context_mult, tf_p.b * local_matcher.context_mult, tf_p.view_idx
                        )
                        if not (can_dedup_lg and _is_already_tried(tried_lg_a, qi_p, j_p, tf_wl, pred_half, need_full_p)):
                            any_untried = True
                            break
                    if eloftr_matcher is not None and eloftr_qbank is not None:
                        tf_we = SimilarityTransform(
                            tf_p.cx, tf_p.cy, tf_p.a * eloftr_matcher.context_mult, tf_p.b * eloftr_matcher.context_mult, tf_p.view_idx
                        )
                        if not (can_dedup_el and _is_already_tried(tried_el_a, qi_p, j_p, tf_we, pred_half, need_full_p)):
                            any_untried = True
                            break
                if any_untried:
                    break
            if not any_untried:
                skipped_dedup_imgs += 1
                continue
            precomputed_tfs[j_p] = sel_p
        io_img_indices.append(j_p)

    done = skipped_dedup_imgs
    try:
        if io_img_indices:
            with ThreadPoolExecutor(max_workers=_io_workers(cfg)) as pool:
                images = _rescue_images(io_img_indices, dataset, device, pool, _load_anom_img, precomputed_tfs)
                for j, (rgb, orig_w, orig_h), tile_result in _rescue_tiles(
                    backbone, dataset, images, tile_tok_cache, store_tile_cache
                ):
                    if time.time() - t_start > cfg.dense_deadline_s():
                        break
                    ah, aw = rgb.shape[:2]
                    H_img, W_img = int(orig_h), int(orig_w)
                    sx = float(aw) / float(max(1, W_img))
                    sy = float(ah) / float(max(1, H_img))
                    is_half_a = (aw < W_img) or (ah < H_img)
                    sel_tfs = precomputed_tfs.get(j)
                    if sel_tfs is None:
                        tiles, tok_map, img_gpu = tile_result
                        aj_items = anom_jobs[j]
                        all_cands_a = _rescue_peaks_multi(
                            tok_map, tiles, [item[0] for item in aj_items], q_kernels, W_img, H_img
                        )
                        sel_tfs = _select_anom_tfs(j, aj_items, all_cands_a)
                    else:
                        img_gpu = None
                    if torch.is_tensor(rgb):
                        img_gpu = rgb.permute(2, 0, 1)[None]
                        if any(tf.scale < 320 for _, tfs in sel_tfs for tf in tfs):
                            rgb, _, _ = _load_anom_img(j)
                            if rgb is None:
                                continue
                            sx, sy = rgb.shape[1] / W_img, rgb.shape[0] / H_img
                            is_half_a = sx < 1 or sy < 1
                            img_gpu = None
                    for qi, new_tfs in sel_tfs:
                        loc_i = q_to_loc[qi]
                        need_full_a = (qi in nogeo_an_qs) if smart_flips_an else allow_flips
                        for pk_idx_a, tf in enumerate(new_tfs):
                            is_full_el = pk_idx_a == 0
                            if shared_geo_res and local_matcher is not None:
                                tf_w = SimilarityTransform(
                                    tf.cx,
                                    tf.cy,
                                    tf.a * local_matcher.context_mult,
                                    tf.b * local_matcher.context_mult,
                                    tf.view_idx,
                                )
                                skip_lg_a = can_dedup_lg and _is_already_tried(tried_lg_a, qi, j, tf_w, is_half_a, need_full_a)
                                skip_el_a = can_dedup_el and _is_already_tried(tried_el_a, qi, j, tf_w, is_half_a, need_full_a)
                                if skip_lg_a and skip_el_a:
                                    continue
                                tf_s = _scale_tf_img(tf_w, sx, sy)
                                crop, _ = (
                                    warp_aligned_crop(img_gpu, tf_s, local_matcher.search_res, return_mask=False)
                                    if img_gpu is not None
                                    else warp_aligned_crop_np(rgb, device, tf_s, local_matcher.search_res, return_mask=False)
                                )
                                g_crop = _rgb_to_gray_01(crop)
                                if not skip_lg_a:
                                    lg_buf.append((g_crop, loc_i, j, tf_w))
                                if not skip_el_a:
                                    el_buf.append((g_crop, loc_i, j, tf_w, is_full_el))
                            else:
                                if local_matcher is not None and local_qbank is not None:
                                    tf_w = SimilarityTransform(
                                        tf.cx,
                                        tf.cy,
                                        tf.a * local_matcher.context_mult,
                                        tf.b * local_matcher.context_mult,
                                        tf.view_idx,
                                    )
                                    if not (can_dedup_lg and _is_already_tried(tried_lg_a, qi, j, tf_w, is_half_a, need_full_a)):
                                        tf_s = _scale_tf_img(tf_w, sx, sy)
                                        crop, _ = (
                                            warp_aligned_crop(img_gpu, tf_s, local_matcher.search_res, return_mask=False)
                                            if img_gpu is not None
                                            else warp_aligned_crop_np(rgb, device, tf_s, local_matcher.search_res, return_mask=False)
                                        )
                                        lg_buf.append((_rgb_to_gray_01(crop), loc_i, j, tf_w))
                                if eloftr_matcher is not None and eloftr_qbank is not None:
                                    tf_w = SimilarityTransform(
                                        tf.cx,
                                        tf.cy,
                                        tf.a * eloftr_matcher.context_mult,
                                        tf.b * eloftr_matcher.context_mult,
                                        tf.view_idx,
                                    )
                                    if not (can_dedup_el and _is_already_tried(tried_el_a, qi, j, tf_w, is_half_a, need_full_a)):
                                        tf_s = _scale_tf_img(tf_w, sx, sy)
                                        crop, _ = (
                                            warp_aligned_crop(img_gpu, tf_s, eloftr_matcher.search_res, return_mask=False)
                                            if img_gpu is not None
                                            else warp_aligned_crop_np(rgb, device, tf_s, eloftr_matcher.search_res, return_mask=False)
                                        )
                                        el_buf.append((_rgb_to_gray_01(crop), loc_i, j, tf_w, is_full_el))
                            if len(lg_buf) >= lg_flush:
                                _flush_lg()
                            if len(el_buf) >= el_flush:
                                _flush_el()
                    done += 1
        _flush_lg()
        _flush_el()
    finally:
        _drain_lg_a(0)
        _drain_el_a(0)
        if own_lg:
            if local_matcher is not None:
                if hasattr(local_matcher, "_decode_exec"):
                    local_matcher._decode_exec.shutdown(wait=False)
                if hasattr(local_matcher, "_ransac_pool"):
                    local_matcher._ransac_pool.shutdown(wait=False)
            del local_qbank, local_matcher
        if own_el:
            if eloftr_matcher is not None:
                if hasattr(eloftr_matcher, "_decode_exec"):
                    eloftr_matcher._decode_exec.shutdown(wait=False)
                if hasattr(eloftr_matcher, "_ransac_pool"):
                    eloftr_matcher._ransac_pool.shutdown(wait=False)
            del eloftr_qbank, eloftr_matcher
        if (own_lg or own_el) and device.type == "cuda":
            maybe_empty_cache(device)

    log_fn(
        f"[stage2c-anom] searched {len(unique_qs)} anomalous top-1 queries across {done}/{len(img_indices)} images "
        f"(lg={len(cand_local)}, el={len(cand_eloftr)}, lg_skipped={lg_skipped}, "
        f"{time.time() - t_start:.1f}s)"
    )
    return cand_local, cand_eloftr


_CUBLAS_DFT_CACHE: dict[
    tuple[int, int, torch.device, bool],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def _choose_fft_pair(n: int, must_even: bool = False) -> tuple[int, int]:
    best: tuple[int, int, int] | None = None
    for n1 in (16, 20, 24, 28, 32, 36, 40, 48, 56, 64):
        n2 = max(16, (n + n1 - 1) // n1)
        if must_even and (n1 * n2) % 2 != 0:
            n2 += 1
        if n2 <= 64:
            prod = n1 * n2
            if best is None or prod < best[0]:
                best = (prod, n1, n2)
    if best is not None:
        return best[1], best[2]
    n1 = 32
    n2 = (n + n1 - 1) // n1
    if must_even and (n1 * n2) % 2 != 0:
        n2 += 1
    return n1, n2


def _get_dft_mats(
    n1: int, n2: int, device: torch.device, inverse: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (n1, n2, device, inverse)
    cached = _CUBLAS_DFT_CACHE.get(key)
    if cached is not None:
        return cached
    sign = 1.0 if inverse else -1.0
    s1 = 1.0 / math.sqrt(float(n1))
    s2 = 1.0 / math.sqrt(float(n2))
    k1 = torch.arange(n1, device=device, dtype=torch.float32)
    ang1 = (sign * 2.0 * math.pi / float(n1)) * (k1[:, None] * k1[None, :])
    w1r = (torch.cos(ang1) * s1).T.half().contiguous()
    w1i = (torch.sin(ang1) * s1).T.half().contiguous()
    k2 = torch.arange(n2, device=device, dtype=torch.float32)
    ang2 = (sign * 2.0 * math.pi / float(n2)) * (k2[:, None] * k2[None, :])
    w2r = (torch.cos(ang2) * s2).T.half().contiguous()
    w2i = (torch.sin(ang2) * s2).T.half().contiguous()
    ang_tw = (sign * 2.0 * math.pi / float(n1 * n2)) * (k1[:, None] * k2[None, :])
    twr = torch.cos(ang_tw).T.half().contiguous()
    twi = torch.sin(ang_tw).T.half().contiguous()
    mats = (w1r, w1i, w2r, w2i, twr, twi)
    _CUBLAS_DFT_CACHE[key] = mats
    return mats


def _cfft1d_last(
    xr: torch.Tensor,
    xi: torch.Tensor | None,
    mats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    n1: int,
    n2: int,
    real_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    w1r, w1i, w2r, w2i, twr, twi = mats
    orig = xr.shape[:-1]
    xrt = xr.reshape(-1, n1, n2).transpose(1, 2)
    if xi is None:
        yr = xrt @ w1r
        yi = xrt @ w1i
    else:
        xit = xi.reshape(-1, n1, n2).transpose(1, 2)
        yr = xrt @ w1r - xit @ w1i
        yi = xrt @ w1i + xit @ w1r
    zr = yr * twr - yi * twi
    zi = yr * twi + yi * twr
    zrt = zr.transpose(1, 2)
    zit = zi.transpose(1, 2)
    if real_only:
        return (zrt @ w2r - zit @ w2i).transpose(1, 2).reshape(*orig, n1 * n2), None
    fr = (zrt @ w2r - zit @ w2i).transpose(1, 2).reshape(*orig, n1 * n2)
    fi = (zrt @ w2i + zit @ w2r).transpose(1, 2).reshape(*orig, n1 * n2)
    return fr, fi


class _CublasFFT2D:
    """Zero-libcufft FP16 unitary Hermitian 2D FFT via factored cuBLAS matmuls (PyTorch 2.6+ safe)."""

    def __init__(self, min_h: int, min_w: int, device: torch.device) -> None:
        self.h1, self.h2 = _choose_fft_pair(min_h, must_even=False)
        self.w1, self.w2 = _choose_fft_pair(min_w, must_even=True)
        self.hp = self.h1 * self.h2
        self.wp = self.w1 * self.w2
        self.wh = self.wp // 2 + 1
        self.sqrt_hw = math.sqrt(float(self.hp * self.wp))
        self.device = device
        self.mh_f = _get_dft_mats(self.h1, self.h2, device, False)
        self.mw_f = _get_dft_mats(self.w1, self.w2, device, False)
        self.mh_i = _get_dft_mats(self.h1, self.h2, device, True)
        self.mw_i = _get_dft_mats(self.w1, self.w2, device, True)
        self.max_b = 24 if (self.hp * self.wp) > 600_000 else 48

    @torch.inference_mode()
    def rfft2d(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, h, w = x.shape
        if x.dtype != torch.float16:
            x = x.half()
        if h < self.hp or w < self.wp:
            x = F.pad(x, (0, self.wp - w, 0, self.hp - h))
        if b <= self.max_b:
            ar, ai = _cfft1d_last(x, None, self.mw_f, self.w1, self.w2)
            assert ai is not None
            br, bi = _cfft1d_last(
                ar[..., : self.wh].transpose(-1, -2).contiguous(),
                ai[..., : self.wh].transpose(-1, -2).contiguous(),
                self.mh_f,
                self.h1,
                self.h2,
            )
            assert bi is not None
            return br.transpose(-1, -2).contiguous(), bi.transpose(-1, -2).contiguous()
        rs, is_ = [], []
        for s in range(0, b, self.max_b):
            r_c, i_c = self.rfft2d(x[s : s + self.max_b])
            rs.append(r_c)
            is_.append(i_c)
        return torch.cat(rs, dim=0), torch.cat(is_, dim=0)

    @torch.inference_mode()
    def irfft2d(self, gr: torch.Tensor, gi: torch.Tensor) -> torch.Tensor:
        b = gr.shape[0]
        if b <= self.max_b:
            ar, ai = _cfft1d_last(
                gr.transpose(-1, -2).contiguous(),
                gi.transpose(-1, -2).contiguous(),
                self.mh_i,
                self.h1,
                self.h2,
            )
            assert ai is not None
            ar = ar.transpose(-1, -2)
            ai = ai.transpose(-1, -2)
            fr = torch.cat((ar, ar[..., 1:-1].flip(-1)), dim=-1)
            fi = torch.cat((ai, -ai[..., 1:-1].flip(-1)), dim=-1)
            out, _ = _cfft1d_last(fr, fi, self.mw_i, self.w1, self.w2, real_only=True)
            return out
        outs = []
        for s in range(0, b, self.max_b):
            outs.append(self.irfft2d(gr[s : s + self.max_b], gi[s : s + self.max_b]))
        return torch.cat(outs, dim=0)


@torch.inference_mode()
def verify_no_repeat_cublas_fft(
    img_path: str,
    orig_w: int,
    orig_h: int,
    queries_info: list[tuple[int, np.ndarray, tuple[float, float], float]],
    device: torch.device,
) -> dict[int, bool]:
    """Zero-libcufft exact repeat-texture check matching fast_cascade.verify_single_img_no_repeat_fft."""
    import cv2

    out: dict[int, bool] = {}
    if not queries_info or device.type != "cuda":
        return out
    rgb_h, ow, oh = read_rgb_half(img_path, orig_w, orig_h)
    if rgb_h is None or rgb_h.size == 0:
        return out
    H_img, W_img = int(oh), int(ow)
    H3, W3 = H_img // 3, W_img // 3
    if H3 < 130 or W3 < 130:
        return out
    if rgb_h.shape[0] == H_img and rgb_h.shape[1] == W_img:
        g3 = cv2.resize(rgb_h[: H3 * 3, : W3 * 3], (W3, H3), interpolation=cv2.INTER_AREA)
    else:
        g3 = cv2.resize(rgb_h, (W3, H3), interpolation=cv2.INTER_AREA)
    g3_gray = cv2.cvtColor(g3, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g3_hp = g3_gray - cv2.GaussianBlur(g3_gray, (15, 15), 3.0)

    img_t = torch.from_numpy(np.ascontiguousarray(g3_hp)).to(device=device, dtype=torch.float32)
    img_c = img_t - img_t.mean()
    im_std_f = float(img_c.std().clamp(min=1e-4).item())
    img_u = img_c / im_std_f
    gh, gw = int(img_t.shape[0]), int(img_t.shape[1])
    fft = _CublasFFT2D(gh, gw, device)
    gr, gi = fft.rfft2d(img_u.unsqueeze(0))
    s1 = F.pad(img_u, (1, 0, 1, 0)).cumsum(0).cumsum(1)
    s2 = F.pad(img_u * img_u, (1, 0, 1, 0)).cumsum(0).cumsum(1)
    inv_var_scale = 1.0 / max(im_std_f * im_std_f, 1e-8)

    var_cache: dict[int, tuple[torch.Tensor, torch.Tensor, int, int]] = {}

    def _get_var(ts: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        vc = var_cache.get(ts)
        if vc is not None:
            return vc
        oh_m, ow_m = gh - ts + 1, gw - ts + 1
        w_s1 = s1[ts:, ts:] - s1[:oh_m, ts:] - s1[ts:, :ow_m] + s1[:oh_m, :ow_m]
        w_s2 = s2[ts:, ts:] - s2[:oh_m, ts:] - s2[ts:, :ow_m] + s2[:oh_m, :ow_m]
        var_w = w_s2 - (w_s1 * w_s1) / float(ts * ts)
        min_var_u = (0.25 * 0.25 * float(ts * ts)) * inv_var_scale
        ok_w = var_w >= min_var_u
        inv_std = torch.rsqrt(var_w.clamp(min=max(min_var_u, 1e-6)))
        vc = (inv_std, ok_w, oh_m, ow_m)
        var_cache[ts] = vc
        return vc

    for qi, q_rgb128, c_xy, est_sc in queries_info:
        if est_sc < 280.0 or est_sc > 500.0:
            out[qi] = False
            continue
        qg = cv2.cvtColor(q_rgb128, cv2.COLOR_RGB2GRAY).astype(np.float32)
        q_hp = qg - cv2.GaussianBlur(qg, (15, 15), 3.0)
        tpl0 = np.ascontiguousarray(q_hp[2:-2, 2:-2])
        t_pads: list[torch.Tensor] = []
        t_sizes: list[int] = []
        for rot_k in (0, 1, 2, 3):
            tpl_r = tpl0 if rot_k == 0 else np.ascontiguousarray(np.rot90(tpl0, rot_k))
            for sf in (1.0, 0.88, 1.14):
                ts = 124 if sf == 1.0 else max(48, int(round(124.0 * sf)))
                if gh < ts or gw < ts:
                    continue
                tpl_s = (
                    tpl_r
                    if sf == 1.0
                    else cv2.resize(tpl_r, (ts, ts), interpolation=cv2.INTER_AREA if sf < 1.0 else cv2.INTER_CUBIC)
                )
                t_t = torch.from_numpy(np.ascontiguousarray(tpl_s)).to(device=device, dtype=torch.float32)
                t_zm = t_t - t_t.mean()
                tn = float(torch.sqrt((t_zm * t_zm).sum()).item())
                if tn <= 0.25 * math.sqrt(float(ts * ts)):
                    continue
                t_u = (t_zm * (float(ts) / tn)).half()
                t_pads.append(F.pad(t_u, (0, fft.wp - ts, 0, fft.hp - ts)))
                t_sizes.append(ts)
        if not t_pads:
            out[qi] = False
            continue
        tr, ti = fft.rfft2d(torch.stack(t_pads, dim=0))
        cc_all = fft.irfft2d(gr * tr + gi * ti, gi * tr - gr * ti)
        near_vals = []
        far_vals = []
        for k_t, ts in enumerate(t_sizes):
            inv_std, ok_w, oh_m, ow_m = _get_var(ts)
            cc_sc = fft.sqrt_hw / float(ts)
            raw_cc = (cc_all[k_t, :oh_m, :ow_m].float() * (inv_std * cc_sc)).clamp_(-1.0, 1.0)
            cc_map = torch.where(ok_w, raw_cc, torch.full_like(raw_cc, -1.0))
            rx = int(round(c_xy[0] / 3.0 - 0.5 * float(ts)))
            ry = int(round(c_xy[1] / 3.0 - 0.5 * float(ts)))
            rad = 16
            y0_i, y1_i = max(0, ry - rad), min(oh_m, ry + rad + 1)
            x0_i, x1_i = max(0, rx - rad), min(ow_m, rx + rad + 1)
            if y1_i > y0_i and x1_i > x0_i:
                near_vals.append(cc_map[y0_i:y1_i, x0_i:x1_i].max())
                cc_map[y0_i:y1_i, x0_i:x1_i] = -1.0
            else:
                near_vals.append(torch.tensor(-1.0, device=device))
            far_vals.append(cc_map.max())
        best_near = float(torch.stack(near_vals).max().item())
        best_far = float(torch.stack(far_vals).max().item())
        out[qi] = bool(best_near >= 0.52 and best_far <= best_near - 0.12 and best_far < 0.48)
    return out


@torch.inference_mode()
def run_stage2c_template_peak_rescue_gpu(
    backbone: DinoBackbone,
    backbone2: DinoBackbone | None,
    aligned_qbank: AlignedQueryBank | None,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    tpl_jobs: dict[int, list[tuple[int, int, tuple[float, float] | None, float, float]]],
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    zncc_thr: float = 0.64,
    pre_thr: float = 0.58,
    qbank2: AlignedQueryBank | None = None,
    nogeo_qs: set[int] | None = None,
    allow_flips: bool = True,
) -> dict[tuple[int, int], object]:
    """Zero-libcufft batched cuBLAS-FFT GPU template peak rescue (exact match to warp_verify)."""
    import threading
    import cv2
    from .io_utils import sanitize_rgb
    from .types import WarpVerifyResult
    from .warp_verify import (
        _align_and_score_pair,
        _orient_patch_and_corners,
        _prep_query_photo,
        _refine_sim2_ecc,
        _score_warped_patch,
        _warm_ecc_cache,
        _warp_roi_perspective,
    )

    if not tpl_jobs or dataset.num_patches == 0:
        return {}
    device = backbone.device
    if device.type != "cuda":
        from .warp_verify import run_stage2c_template_peak_rescue

        return run_stage2c_template_peak_rescue(
            backbone, backbone2, aligned_qbank, dataset, patch_imgs, tpl_jobs, cfg, t_start, log_fn,
            zncc_thr=zncc_thr, pre_thr=pre_thr, qbank2=qbank2, nogeo_qs=nogeo_qs, allow_flips=allow_flips,
        )

    align_res = aligned_qbank.align_res if aligned_qbank is not None else cfg.align_res
    qbank1 = aligned_qbank if aligned_qbank is not None else AlignedQueryBank(backbone, patch_imgs, align_res, cfg.batch_size)
    own_qbank2 = qbank2 is None
    if qbank2 is not None and backbone2 is not None:
        qbank2_use: AlignedQueryBank | None = qbank2
    elif backbone2 is not None:
        qbank2_use = AlignedQueryBank(backbone2, patch_imgs, align_res, min(cfg.batch_size, 64))
    else:
        qbank2_use = None
    nogeo_set = nogeo_qs if nogeo_qs is not None else set()
    rot_view_ids = (1, 2, 3, 4, 5, 6, 7) if allow_flips else (1, 2, 3)

    unique_qs = sorted({item[0] for lst in tpl_jobs.values() for item in lst})
    q_photo_map: dict[int, tuple] = {}
    q_tpl_views: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    q_blur_info: dict[int, tuple[bool, list[tuple[np.ndarray, np.ndarray | None, int, float, float]]]] = {}
    for qi in unique_qs:
        arr = sanitize_rgb(patch_imgs[qi], fallback_size=128)
        if arr.shape[0] != 128 or arr.shape[1] != 128:
            arr = cv2.resize(
                arr,
                (128, 128),
                interpolation=cv2.INTER_AREA if max(arr.shape[0], arr.shape[1]) > 128 else cv2.INTER_CUBIC,
            )
        q_pc = _prep_query_photo(arr)
        _warm_ecc_cache(q_pc)
        q_photo_map[qi] = q_pc
        q_hp = q_pc[1]
        views_qi: list[tuple[np.ndarray, np.ndarray]] = []
        for v_idx in range(8):
            ori_hp, corners_v = _orient_patch_and_corners(q_hp, v_idx)
            views_qi.append((np.ascontiguousarray(ori_hp[2:-2, 2:-2]), corners_v))
        q_tpl_views[qi] = views_qi
        if qi in nogeo_set:
            qg_64 = cv2.resize(q_pc[0], (64, 64), interpolation=cv2.INTER_AREA)
            qhp_64 = qg_64 - cv2.GaussianBlur(qg_64, (9, 9), 2.0)
            is_q_blur = float(q_pc[1][6:-6, 6:-6].std()) < 4.5
            b_tpls: list[tuple[np.ndarray, np.ndarray | None, int, float, float]] = []
            for ang_d in (-6.0, 0.0, 6.0):
                if abs(ang_d) < 1e-6:
                    r_raw, r_hp = qg_64, qhp_64
                else:
                    rm = cv2.getRotationMatrix2D((31.5, 31.5), ang_d, 1.0)
                    r_raw = cv2.warpAffine(qg_64, rm, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                    r_hp = cv2.warpAffine(qhp_64, rm, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                for sf in (0.84, 0.92, 1.00, 1.06, 1.12, 1.18, 1.24):
                    ts6 = max(24, int(round(56.0 * sf)))
                    t_hp_s = cv2.resize(
                        r_hp[4:-4, 4:-4], (ts6, ts6), interpolation=cv2.INTER_AREA if ts6 < 56 else cv2.INTER_CUBIC
                    )
                    t_raw_s = (
                        cv2.resize(
                            r_raw[4:-4, 4:-4], (ts6, ts6), interpolation=cv2.INTER_AREA if ts6 < 56 else cv2.INTER_CUBIC
                        )
                        if is_q_blur
                        else None
                    )
                    b_tpls.append((np.ascontiguousarray(t_hp_s), np.ascontiguousarray(t_raw_s) if t_raw_s is not None else None, ts6, sf, ang_d))
            q_blur_info[qi] = (is_q_blur, b_tpls)

    fft_pool: dict[tuple[int, int], _CublasFFT2D] = {}

    def _get_fft(h_in: int, w_in: int) -> _CublasFFT2D:
        h1, h2 = _choose_fft_pair(h_in, must_even=False)
        w1, w2 = _choose_fft_pair(w_in, must_even=True)
        key = (h1 * h2, w1 * w2)
        obj = fft_pool.get(key)
        if obj is None:
            obj = _CublasFFT2D(h_in, w_in, device)
            fft_pool[key] = obj
        return obj

    # Cache precomputed template spectra per (qi, hp, wp, mode)
    q_spec_cache: dict[tuple[int, int, int, str], tuple[torch.Tensor, torch.Tensor, list[tuple[int, float, float, float, object]]]] = {}

    def _get_q_g3_specs(qi: int, fft: _CublasFFT2D, mode: str) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, float, float, float, object]]]:
        ck = (qi, fft.hp, fft.wp, mode)
        cached = q_spec_cache.get(ck)
        if cached is not None:
            return cached
        views_qi = q_tpl_views[qi]
        tpl0, corners0 = views_qi[0]
        pads: list[torch.Tensor] = []
        metas: list[tuple[int, float, float, float, object]] = []
        if mode == "scales":
            sf_list = (1.0, 0.88, 1.14, 0.80, 1.25) if qi in nogeo_set else (1.0, 0.88, 1.14)
            for sf in sf_list:
                ts = 124 if sf == 1.0 else max(48, int(round(124.0 * sf)))
                tpl_s = (
                    tpl0
                    if sf == 1.0
                    else cv2.resize(tpl0, (ts, ts), interpolation=cv2.INTER_AREA if sf < 1.0 else cv2.INTER_CUBIC)
                )
                t_t = torch.from_numpy(np.ascontiguousarray(tpl_s)).to(device=device, dtype=torch.float32)
                t_zm = t_t - t_t.mean()
                tn = float(torch.sqrt((t_zm * t_zm).sum()).item())
                if tn > 0.25 * math.sqrt(float(ts * ts)):
                    pads.append(F.pad((t_zm * (float(ts) / tn)).half(), (0, fft.wp - ts, 0, fft.hp - ts)))
                    metas.append((ts, float(ts), sf, float(round(384.0 * sf)), corners0))
        else:
            for v_idx in rot_view_ids:
                tpl_v, corners_v = views_qi[v_idx]
                ts = int(tpl_v.shape[0])
                t_t = torch.from_numpy(np.ascontiguousarray(tpl_v)).to(device=device, dtype=torch.float32)
                t_zm = t_t - t_t.mean()
                tn = float(torch.sqrt((t_zm * t_zm).sum()).item())
                if tn > 0.25 * math.sqrt(float(ts * ts)):
                    pads.append(F.pad((t_zm * (float(ts) / tn)).half(), (0, fft.wp - ts, 0, fft.hp - ts)))
                    metas.append((ts, float(ts), 1.0, 384.0, corners_v))
        if pads:
            tr, ti = fft.rfft2d(torch.stack(pads, dim=0))
        else:
            tr = torch.empty((0, fft.hp, fft.wh), device=device, dtype=torch.float16)
            ti = torch.empty((0, fft.hp, fft.wh), device=device, dtype=torch.float16)
        res = (tr, ti, metas)
        if len(q_spec_cache) < 48:
            q_spec_cache[ck] = res
        return res

    q_g6_cache: dict[tuple[int, int, int], tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, list[tuple[int, float, float, float, float]]]] = {}

    def _get_q_g6_specs(qi: int, fft6: _CublasFFT2D):
        ck = (qi, fft6.hp, fft6.wp)
        cached = q_g6_cache.get(ck)
        if cached is not None:
            return cached
        is_q_blur, b_tpls = q_blur_info[qi]
        hp_pads: list[torch.Tensor] = []
        raw_pads: list[torch.Tensor] = []
        metas: list[tuple[int, float, float, float, float]] = []
        for t_hp_s, t_raw_s, ts6, sf, ang_d in b_tpls:
            th_t = torch.from_numpy(t_hp_s).to(device=device, dtype=torch.float32)
            th_zm = th_t - th_t.mean()
            tn_h = max(float(torch.sqrt((th_zm * th_zm).sum()).item()), 1e-6)
            hp_pads.append(F.pad((th_zm * (float(ts6) / tn_h)).half(), (0, fft6.wp - ts6, 0, fft6.hp - ts6)))
            if is_q_blur and t_raw_s is not None:
                tr_t = torch.from_numpy(t_raw_s).to(device=device, dtype=torch.float32)
                tr_zm = tr_t - tr_t.mean()
                tn_r = max(float(torch.sqrt((tr_zm * tr_zm).sum()).item()), 1e-6)
                raw_pads.append(F.pad((tr_zm * (float(ts6) / tn_r)).half(), (0, fft6.wp - ts6, 0, fft6.hp - ts6)))
            metas.append((ts6, float(ts6), float(ts6), sf, ang_d))
        tr_h, ti_h = fft6.rfft2d(torch.stack(hp_pads, dim=0))
        tr_r, ti_r = fft6.rfft2d(torch.stack(raw_pads, dim=0)) if raw_pads else (None, None)
        res = (is_q_blur, tr_h, ti_h, tr_r, ti_r, metas)
        if len(q_g6_cache) < 24:
            q_g6_cache[ck] = res
        return res

    out: dict[tuple[int, int], WarpVerifyResult] = {}
    dino_buf: list[tuple[np.ndarray, int, int, tuple]] = []
    flush_bs = 48

    def _w_rank(wv: WarpVerifyResult) -> float:
        base_hp = max(wv.ecc_hp, wv.direct_hp if wv.direct_valid else 0.0)
        return 1.5 * base_hp + 1.4 * wv.dino_diag + 0.4 * wv.dino_glob

    def _flush_dino() -> None:
        if not dino_buf:
            return
        crops_np = np.stack([x[0] for x in dino_buf], axis=0)
        batch = (
            torch.from_numpy(crops_np)
            .to(device=device, dtype=torch.float32, non_blocking=True)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        valid_px = (batch.amax(dim=1, keepdim=True) > 0.0).float()
        tok_valid = F.avg_pool2d(valid_px, kernel_size=14, stride=14).reshape(len(dino_buf), -1)
        tok_valid = (tok_valid > 0.25).float()

        q_ids = [x[1] for x in dino_buf]
        j_ids = [x[2] for x in dino_buf]
        metas = [x[3] for x in dino_buf]
        q_idx_t = torch.tensor(q_ids, device=device, dtype=torch.long)

        c_glob, c_tok, c_cln = backbone.extract_global_and_dense(batch)
        q_g = qbank1.q_global[q_idx_t]
        q_t = qbank1.q_tokens[q_idx_t].reshape(len(q_ids), -1, backbone.embed_dim)
        q_c = qbank1.q_clean[q_idx_t].reshape(len(q_ids), -1)
        g_sim = (q_g * c_glob).sum(dim=-1)
        tok_cos = (q_t.float() * c_tok.float()).sum(dim=-1)
        w_tok = q_c * c_cln * tok_valid
        w_sum = w_tok.sum(dim=-1)
        d_sim = torch.where(w_sum > 1e-6, (tok_cos * w_tok).sum(dim=-1) / w_sum.clamp(min=1e-6), tok_cos.mean(dim=-1))

        if backbone2 is not None and qbank2_use is not None:
            c2_glob, c2_tok, c2_cln = backbone2.extract_global_and_dense(batch)
            q2_g = qbank2_use.q_global[q_idx_t]
            q2_t = qbank2_use.q_tokens[q_idx_t].reshape(len(q_ids), -1, backbone2.embed_dim)
            q2_c = qbank2_use.q_clean[q_idx_t].reshape(len(q_ids), -1)
            g2 = (q2_g * c2_glob).sum(dim=-1)
            t2_cos = (q2_t.float() * c2_tok.float()).sum(dim=-1)
            w2 = q2_c * c2_cln * tok_valid
            w2_sum = w2.sum(dim=-1)
            d2 = torch.where(w2_sum > 1e-6, (t2_cos * w2).sum(dim=-1) / w2_sum.clamp(min=1e-6), t2_cos.mean(dim=-1))
            g_sim = 0.55 * g_sim + 0.45 * g2
            d_sim = 0.55 * d_sim + 0.45 * d2

        g_list = g_sim.cpu().tolist()
        d_list = d_sim.cpu().tolist()
        for q_i, j_i, meta, gv, dv in zip(q_ids, j_ids, metas, g_list, d_list):
            (
                n_inl, n_sim, t10, g_sc, med_e, cov, vf, zncc, hp0, grad_cos, psf_hp,
                rgb_hp, lab_sim, loc_hp, ctr_hp, c_use, est_sc, raw_l1, min_blk_hp,
                direct_hp, direct_raw_l1, direct_min_blk, direct_valid,
            ) = meta
            vf_s = 1.0 if vf >= 0.60 else (0.30 + 0.70 * (vf / 0.60))
            cand_res = WarpVerifyResult(
                joint_inl=n_inl, joint_sim_inl=n_sim, tight_1px=t10, gauss_score=g_sc,
                med_err_q=med_e, coverage=cov, valid_mask=vf, zncc=zncc, hp_zncc=hp0,
                grad_cos=grad_cos, ecc_hp=psf_hp, dino_glob=float(gv) * vf_s,
                dino_diag=float(dv) * vf_s, center=c_use, scale=est_sc, rgb_hp=rgb_hp,
                lab_sim=lab_sim, loc_hp=loc_hp, ctr_hp=ctr_hp,
                color_sim=0.45 * lab_sim + 0.55 * rgb_hp, raw_l1=raw_l1, min_blk_hp=min_blk_hp,
                burst_diff=0.0, direct_hp=direct_hp, direct_raw_l1=direct_raw_l1,
                direct_min_blk=direct_min_blk, direct_valid=direct_valid,
            )
            prev_w = out.get((q_i, j_i))
            if prev_w is None or _w_rank(cand_res) > _w_rank(prev_w):
                out[(q_i, j_i)] = cand_res
        dino_buf.clear()

    def _finish_verified_cpu(
        get_full_rgb: Callable[[], np.ndarray | None],
        H_img: int,
        W_img: int,
        j: int,
        job_item: tuple[int, int, tuple[float, float] | None, float, float],
        cand_peaks: list[tuple[float, float, float, float, np.ndarray]],
        blur_best: tuple[float, float, float, float, float, bool] | None,
        eff_zncc_thr: float,
    ) -> list[tuple[np.ndarray, int, int, tuple]]:
        qi, j_top, c_old, s_old, ow_ecc = job_item
        q_pc = q_photo_map[qi]
        items: list[tuple[np.ndarray, int, int, tuple]] = []
        rgb_full = get_full_rgb()
        if rgb_full is None:
            return items
        if blur_best is not None:
            _, cxb, cyb, szb, angb, is_q_blur = blur_best
            rad = math.radians(angb)
            ca, sa = math.cos(rad), math.sin(rad)
            inv_s = 128.0 / max(16.0, szb)
            a00, a01, a10, a11 = ca * inv_s, -sa * inv_s, sa * inv_s, ca * inv_s
            tx = 63.5 - a00 * (cxb - 0.5) - a01 * (cyb - 0.5)
            ty = 63.5 - a10 * (cxb - 0.5) - a11 * (cyb - 0.5)
            h_b = np.array([[a00, a01, tx], [a10, a11, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
            h_b_ref = _refine_sim2_ecc(rgb_full, h_b, q_pc, ecc_blur_sig=1.5 if is_q_blur else 0.8, coarse=False)
            if h_b_ref is not None:
                h_b = h_b_ref
            w144_b, v128_b = _warp_roi_perspective(rgb_full, h_b, 128, pad_px=8)
            if v128_b >= 0.50:
                mb = _score_warped_patch(q_pc, w144_b, v128_b)
                if mb[3] >= 0.48:
                    w224_b, v224_b = _warp_roi_perspective(rgb_full, h_b, align_res)
                    vf_b = min(v128_b, v224_b)
                    if vf_b >= 0.50:
                        try:
                            cpb = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), np.linalg.inv(h_b))[0, 0]
                            cb_use = (float(cpb[0]) + 0.5, float(cpb[1]) + 0.5)
                        except np.linalg.LinAlgError:
                            cb_use = (cxb, cyb)
                        ec_b = min(1.0, max(0.0, float(mb[3])))
                        n_inl_b = max(20, int(round(36.0 * ec_b)))
                        items.append((
                            w224_b, qi, j,
                            (
                                n_inl_b, n_inl_b, max(12, int(round(28.0 * ec_b))), max(14.0, 32.0 * ec_b),
                                max(0.20, 1.2 * max(0.0, 1.0 - ec_b)), min(0.95, vf_b), vf_b,
                                float(mb[0]), float(mb[1]), float(mb[2]), float(mb[3]),
                                float(mb[4]), float(mb[5]), float(mb[6]), float(mb[7]),
                                cb_use, szb, float(mb[8]), float(mb[9]), 0.0, 999.0, 0.0, False,
                            ),
                        ))
        for _, cx_p, cy_p, sz_p, corners_v in cand_peaks:
            half_p = 0.5 * sz_p
            x0 = max(0.0, min(float(W_img) - sz_p, cx_p - half_p))
            y0 = max(0.0, min(float(H_img) - sz_p, cy_p - half_p))
            cx = x0 + half_p
            cy = y0 + half_p
            is_new = (
                (j != j_top)
                or (c_old is None)
                or (math.hypot(cx - c_old[0], cy - c_old[1]) > 0.35 * max(128.0, s_old))
                or (ow_ecc < 0.85)
            )
            if not is_new:
                continue
            gal_4 = np.float32([
                [x0 + 1.0, y0 + 1.0],
                [x0 + sz_p - 2.0, y0 + 1.0],
                [x0 + sz_p - 2.0, y0 + sz_p - 2.0],
                [x0 + 1.0, y0 + sz_p - 2.0],
            ])
            H_tpl = cv2.getPerspectiveTransform(gal_4, corners_v).astype(np.float64)
            (
                H_use, v128, zncc, hp0, grad_cos, psf_hp, rgb_hp, lab_sim, loc_hp, ctr_hp,
                c_use, raw_l1, min_blk_hp, _, direct_hp, direct_raw_l1, direct_min_blk, direct_valid,
            ) = _align_and_score_pair(rgb_full, H_img, W_img, q_pc, H_tpl, (cx, cy), n_inl=32, H_sim=H_tpl)
            eff_hp = max(psf_hp, direct_hp if direct_valid else 0.0)
            if v128 < 0.50 or eff_hp < eff_zncc_thr:
                continue
            w224, v224 = _warp_roi_perspective(rgb_full, H_use, align_res)
            vf = min(v128, v224)
            if vf < 0.50:
                continue
            eff_clamped = min(1.0, max(0.0, eff_hp))
            items.append((
                w224, qi, j,
                (
                    max(24, int(round(40.0 * eff_clamped))), max(24, int(round(40.0 * eff_clamped))),
                    max(16, int(round(32.0 * eff_clamped))), max(18.0, 35.0 * eff_clamped),
                    max(0.15, 1.2 * max(0.0, 1.0 - eff_clamped)), min(0.95, vf), vf,
                    zncc, hp0, grad_cos, psf_hp, rgb_hp, lab_sim, loc_hp, ctr_hp,
                    c_use, sz_p, raw_l1, min_blk_hp, direct_hp, direct_raw_l1, direct_min_blk, direct_valid,
                ),
            ))
        return items

    img_indices = sorted(tpl_jobs.keys(), key=lambda idx: (-len(tpl_jobs[idx]), idx))

    def _load_tpl13_img(j_idx: int) -> tuple[np.ndarray | None, int, int, np.ndarray | None, np.ndarray | None]:
        im_j = dataset.images[j_idx]
        rgb_h, orig_w, orig_h = read_rgb_half(im_j.path, im_j.width, im_j.height)
        if rgb_h is None or rgb_h.size == 0:
            return None, 0, 0, None, None
        h_i, w_i = int(orig_h), int(orig_w)
        h3, w3 = h_i // 3, w_i // 3
        if h3 < 130 or w3 < 130:
            return rgb_h, w_i, h_i, None, None
        if rgb_h.shape[0] == h_i and rgb_h.shape[1] == w_i:
            g3 = cv2.resize(rgb_h[: h3 * 3, : w3 * 3], (w3, h3), interpolation=cv2.INTER_AREA)
        else:
            g3 = cv2.resize(rgb_h, (w3, h3), interpolation=cv2.INTER_AREA)
        g3_gray = cv2.cvtColor(g3, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g3_hp = g3_gray - cv2.GaussianBlur(g3_gray, (15, 15), 3.0)
        return rgb_h, w_i, h_i, g3_gray, g3_hp

    done_imgs = 0
    n_cpus_tpl = int(os.cpu_count() or cfg.io_threads)
    cpu_w_tpl = max(4, min(32 if os.name != "nt" else 8, n_cpus_tpl))
    io_w_tpl = max(2, min(32 if os.name != "nt" else 8, n_cpus_tpl))
    ahead_tpl = 32 if os.name != "nt" else 8
    cpu_pool = ThreadPoolExecutor(max_workers=cpu_w_tpl)
    pending_futs: list = []

    def _drain_tpl(limit_keep: int = 0) -> None:
        while len(pending_futs) > limit_keep:
            fut_p = pending_futs.pop(0)
            for item in fut_p.result():
                dino_buf.append(item)
                if len(dino_buf) >= flush_bs:
                    _flush_dino()

    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        with ThreadPoolExecutor(max_workers=io_w_tpl) as pool:
            for j, (rgb_h, orig_w, orig_h, g3_gray, g3_hp) in zip(
                img_indices, prefetch(pool, _load_tpl13_img, img_indices, ahead=ahead_tpl)
            ):
                if time.time() - t_start > cfg.dense_deadline_s():
                    break
                if rgb_h is None or g3_gray is None or g3_hp is None:
                    continue
                H_img, W_img = int(orig_h), int(orig_w)
                gh, gw = int(g3_hp.shape[0]), int(g3_hp.shape[1])
                fft3 = _get_fft(gh, gw)
                img_t = torch.from_numpy(np.ascontiguousarray(g3_hp)).to(device=device, dtype=torch.float32)
                img_c = img_t - img_t.mean()
                im3_std = float(img_c.std().clamp(min=1e-4).item())
                img_u = img_c / im3_std
                gr3, gi3 = fft3.rfft2d(img_u.unsqueeze(0))
                s1_3 = F.pad(img_u, (1, 0, 1, 0)).cumsum(0).cumsum(1)
                s2_3 = F.pad(img_u * img_u, (1, 0, 1, 0)).cumsum(0).cumsum(1)
                inv3_var_sc = 1.0 / max(im3_std * im3_std, 1e-8)
                var3_cache: dict[int, tuple[torch.Tensor, torch.Tensor, int, int]] = {}

                def _get_var3(ts: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
                    vc = var3_cache.get(ts)
                    if vc is not None:
                        return vc
                    oh_m, ow_m = gh - ts + 1, gw - ts + 1
                    w_s1 = s1_3[ts:, ts:] - s1_3[:oh_m, ts:] - s1_3[ts:, :ow_m] + s1_3[:oh_m, :ow_m]
                    w_s2 = s2_3[ts:, ts:] - s2_3[:oh_m, ts:] - s2_3[ts:, :ow_m] + s2_3[:oh_m, :ow_m]
                    var_w = w_s2 - (w_s1 * w_s1) / float(ts * ts)
                    min_var_u = (0.25 * 0.25 * float(ts * ts)) * inv3_var_sc
                    vc = (torch.rsqrt(var_w.clamp(min=max(min_var_u, 1e-6))) * (fft3.sqrt_hw / float(ts)), var_w >= min_var_u, oh_m, ow_m)
                    var3_cache[ts] = vc
                    return vc

                full_cache: list[np.ndarray | None] = [
                    rgb_h if (rgb_h.shape[0] == H_img and rgb_h.shape[1] == W_img) else None
                ]
                full_loaded = [full_cache[0] is not None]
                full_lock = threading.Lock()
                img_path_j = dataset.images[j].path

                def _get_full_rgb(
                    _p: str = img_path_j,
                    _c: list[np.ndarray | None] = full_cache,
                    _f: list[bool] = full_loaded,
                    _lk: threading.Lock = full_lock,
                ) -> np.ndarray | None:
                    with _lk:
                        if not _f[0]:
                            _c[0] = read_rgb(_p)
                            _f[0] = True
                        return _c[0]

                g6_ctx_cache: dict[bool, tuple] = {}

                def _get_g6_ctx(is_blur_q: bool):
                    gc = g6_ctx_cache.get(is_blur_q)
                    if gc is not None:
                        return gc
                    g6_w = max(64, g3_gray.shape[1] // 2)
                    g6_h = max(64, g3_gray.shape[0] // 2)
                    g6 = cv2.resize(g3_gray, (g6_w, g6_h), interpolation=cv2.INTER_AREA)
                    g6_ref = cv2.GaussianBlur(g6, (0, 0), 1.0) if is_blur_q else g6
                    g6_hp = g6_ref - cv2.GaussianBlur(g6_ref, (9, 9), 2.0)
                    fft6 = _get_fft(g6_h, g6_w)

                    def _prep6(arr6: np.ndarray):
                        t6 = torch.from_numpy(np.ascontiguousarray(arr6)).to(device=device, dtype=torch.float32)
                        c6 = t6 - t6.mean()
                        std6 = float(c6.std().clamp(min=1e-4).item())
                        u6 = c6 / std6
                        r6, i6 = fft6.rfft2d(u6.unsqueeze(0))
                        s1_6 = F.pad(u6, (1, 0, 1, 0)).cumsum(0).cumsum(1)
                        s2_6 = F.pad(u6 * u6, (1, 0, 1, 0)).cumsum(0).cumsum(1)
                        return r6, i6, s1_6, s2_6

                    hp_p = _prep6(g6_hp)
                    ref_p = _prep6(g6_ref) if is_blur_q else None
                    gc = (fft6, g6_h, g6_w, hp_p, ref_p, {})
                    g6_ctx_cache[is_blur_q] = gc
                    return gc

                for jb in tpl_jobs[j]:
                    qi, j_top, _, _, _ = jb
                    is_nogeo = qi in nogeo_set
                    eff_pre_thr = 0.45 if is_nogeo else pre_thr
                    eff_zncc_thr = 0.50 if is_nogeo else zncc_thr
                    cand_peaks: list[tuple[float, float, float, float, np.ndarray]] = []
                    tr_s, ti_s, metas_s = _get_q_g3_specs(qi, fft3, "scales")
                    if tr_s.shape[0] > 0:
                        cc_s = fft3.irfft2d(gr3 * tr_s + gi3 * ti_s, gi3 * tr_s - gr3 * ti_s)
                        best_s0 = (-1.0, 0.0, 0.0, 384.0, q_tpl_views[qi][0][1])
                        mvs_list = []
                        locs_list = []
                        sec_info: tuple[float, int, int, int] | None = None
                        for k_s, (ts, tn, sf, sz_full, corners0) in enumerate(metas_s):
                            if gh < ts or gw < ts:
                                continue
                            inv_std, ok_w, oh_m, ow_m = _get_var3(ts)
                            raw_cc = (cc_s[k_s, :oh_m, :ow_m].float() * inv_std).clamp_(-1.0, 1.0)
                            cc_map = torch.where(ok_w, raw_cc, torch.full_like(raw_cc, -1.0))
                            mv_t, idx_t = cc_map.reshape(-1).max(dim=0)
                            mvs_list.append((k_s, ts, sf, sz_full, corners0, ow_m, mv_t, idx_t, cc_map if (sf == 1.0 and j == j_top) else None))
                        if mvs_list:
                            mv_vals = torch.stack([x[6] for x in mvs_list]).cpu().tolist()
                            idx_vals = torch.stack([x[7] for x in mvs_list]).cpu().tolist()
                            for item_s, mvs, idx0 in zip(mvs_list, mv_vals, idx_vals):
                                _, ts, sf, sz_full, corners0, ow_m, _, _, cc_ref = item_s
                                if math.isfinite(mvs):
                                    lx0, ly0 = int(idx0) % ow_m, int(idx0) // ow_m
                                    cx_s = 3.0 * (float(lx0) + 0.5 * float(ts))
                                    cy_s = 3.0 * (float(ly0) + 0.5 * float(ts))
                                    if float(mvs) > best_s0[0]:
                                        best_s0 = (float(mvs), cx_s, cy_s, sz_full, corners0)
                                    if cc_ref is not None and float(mvs) >= eff_pre_thr:
                                        oh_m = cc_ref.shape[0]
                                        cc_ref[max(0, ly0 - 32) : min(oh_m, ly0 + 33), max(0, lx0 - 32) : min(ow_m, lx0 + 33)] = -1.0
                                        mv1_t, idx1_t = cc_ref.reshape(-1).max(dim=0)
                                        mv1, idx1 = float(mv1_t.item()), int(idx1_t.item())
                                        if math.isfinite(mv1) and mv1 >= eff_pre_thr:
                                            cx_1 = 3.0 * (float(idx1 % ow_m) + 0.5 * float(ts))
                                            cy_1 = 3.0 * (float(idx1 // ow_m) + 0.5 * float(ts))
                                            cand_peaks.append((mv1, cx_1, cy_1, 384.0, corners0))
                                    if sf == 1.0 and float(mvs) >= 0.84:
                                        break
                        if best_s0[0] >= eff_pre_thr:
                            cand_peaks.insert(0, best_s0)

                    if not cand_peaks:
                        tr_r, ti_r, metas_r = _get_q_g3_specs(qi, fft3, "rots")
                        if tr_r.shape[0] > 0:
                            cc_r = fft3.irfft2d(gr3 * tr_r + gi3 * ti_r, gi3 * tr_r - gr3 * ti_r)
                            ts0 = metas_r[0][0]
                            if gh >= ts0 and gw >= ts0:
                                inv_std, ok_w, oh_m, ow_m = _get_var3(ts0)
                                raw_r = (cc_r[:, :oh_m, :ow_m].float() * inv_std.unsqueeze(0)).clamp_(-1.0, 1.0)
                                raw_r = torch.where(ok_w.unsqueeze(0), raw_r, torch.full_like(raw_r, -1.0))
                                mv_r, idx_r = raw_r.reshape(tr_r.shape[0], -1).max(dim=1)
                                mv_rl = mv_r.cpu().tolist()
                                idx_rl = idx_r.cpu().tolist()
                                best_v = (-1.0, 0.0, 0.0, 384.0, q_tpl_views[qi][0][1])
                                for m_meta, mv_v, idx_v in zip(metas_r, mv_rl, idx_rl):
                                    if math.isfinite(mv_v) and float(mv_v) > best_v[0]:
                                        cx_v = 3.0 * (float(int(idx_v) % ow_m) + 62.0)
                                        cy_v = 3.0 * (float(int(idx_v) // ow_m) + 62.0)
                                        best_v = (float(mv_v), cx_v, cy_v, 384.0, m_meta[4])
                                if best_v[0] >= eff_pre_thr:
                                    cand_peaks.append(best_v)

                    blur_best: tuple[float, float, float, float, float, bool] | None = None
                    if not cand_peaks and is_nogeo:
                        is_q_blur = q_blur_info[qi][0]
                        fft6, g6_h, g6_w, hp_p, ref_p, v6_cache = _get_g6_ctx(is_q_blur)
                        _, tr_h, ti_h, tr_r6, ti_r6, metas6 = _get_q_g6_specs(qi, fft6)
                        gr6_h, gi6_h, s1_6h, s2_6h = hp_p
                        cc6_h = fft6.irfft2d(gr6_h * tr_h + gi6_h * ti_h, gi6_h * tr_h - gr6_h * ti_h)
                        if is_q_blur and ref_p is not None and tr_r6 is not None and ti_r6 is not None:
                            gr6_r, gi6_r, s1_6r, s2_6r = ref_p
                            cc6_r = fft6.irfft2d(gr6_r * tr_r6 + gi6_r * ti_r6, gi6_r * tr_r6 - gr6_r * ti_r6)
                        else:
                            cc6_r = None
                            s1_6r = s2_6r = None
                        mv6_ts = []
                        idx6_ts = []
                        valid6_meta = []
                        for k6, (ts6, tn_h, tn_r, sf6, ang6) in enumerate(metas6):
                            if g6_h < ts6 + 2 or g6_w < ts6 + 2:
                                continue
                            oh6, ow6 = g6_h - ts6 + 1, g6_w - ts6 + 1
                            vk = (ts6, False)
                            if vk not in v6_cache:
                                ws1 = s1_6h[ts6:, ts6:] - s1_6h[:oh6, ts6:] - s1_6h[ts6:, :ow6] + s1_6h[:oh6, :ow6]
                                ws2 = s2_6h[ts6:, ts6:] - s2_6h[:oh6, ts6:] - s2_6h[ts6:, :ow6] + s2_6h[:oh6, :ow6]
                                vw = (ws2 - (ws1 * ws1) / float(ts6 * ts6)).clamp(min=1e-6)
                                v6_cache[vk] = torch.rsqrt(vw) * (fft6.sqrt_hw / float(ts6))
                            r_h6 = (cc6_h[k6, :oh6, :ow6].float() * v6_cache[vk]).clamp_(-1.0, 1.0)
                            if cc6_r is not None and s1_6r is not None and s2_6r is not None:
                                vkr = (ts6, True)
                                if vkr not in v6_cache:
                                    ws1r = s1_6r[ts6:, ts6:] - s1_6r[:oh6, ts6:] - s1_6r[ts6:, :ow6] + s1_6r[:oh6, :ow6]
                                    ws2r = s2_6r[ts6:, ts6:] - s2_6r[:oh6, ts6:] - s2_6r[ts6:, :ow6] + s2_6r[:oh6, :ow6]
                                    vwr = (ws2r - (ws1r * ws1r) / float(ts6 * ts6)).clamp(min=1e-6)
                                    v6_cache[vkr] = torch.rsqrt(vwr) * (fft6.sqrt_hw / float(ts6))
                                r_r6 = (cc6_r[k6, :oh6, :ow6].float() * v6_cache[vkr]).clamp_(-1.0, 1.0)
                                r_6 = 0.55 * r_h6 + 0.45 * r_r6
                            else:
                                r_6 = r_h6
                            mv6_t, idx6_t = r_6.reshape(-1).max(dim=0)
                            mv6_ts.append(mv6_t)
                            idx6_ts.append(idx6_t)
                            valid6_meta.append((ts6, sf6, ang6, ow6))
                        if mv6_ts:
                            mv6_l = torch.stack(mv6_ts).cpu().tolist()
                            idx6_l = torch.stack(idx6_ts).cpu().tolist()
                            sx6 = float(W_img) / float(g6_w)
                            sy6 = float(H_img) / float(g6_h)
                            best_b = (-1.0, 0.0, 0.0, 384.0, 0.0, is_q_blur)
                            for (ts6, sf6, ang6, ow6), mv6, idx6 in zip(valid6_meta, mv6_l, idx6_l):
                                if math.isfinite(mv6) and float(mv6) > best_b[0]:
                                    cx6 = (float(int(idx6) % ow6) + 0.5 * float(ts6)) * sx6
                                    cy6 = (float(int(idx6) // ow6) + 0.5 * float(ts6)) * sy6
                                    best_b = (float(mv6), cx6, cy6, float(round(384.0 * sf6)), float(ang6), is_q_blur)
                            if best_b[0] >= 0.40:
                                blur_best = best_b

                    if cand_peaks or blur_best is not None:
                        pending_futs.append(
                            cpu_pool.submit(
                                _finish_verified_cpu, _get_full_rgb, H_img, W_img, j, jb, cand_peaks, blur_best, eff_zncc_thr
                            )
                        )
                _drain_tpl(min(16, cpu_w_tpl))
                done_imgs += 1
        _drain_tpl(0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        for fut_rem in pending_futs:
            fut_rem.cancel()
        cpu_pool.shutdown(wait=True)
        q_spec_cache.clear()
        q_g6_cache.clear()
        fft_pool.clear()

    _flush_dino()
    if own_qbank2 and qbank2_use is not None:
        del qbank2_use
    log_fn(
        f"[stage2c-tpl13] searched {len(unique_qs)} flagged queries across {done_imgs}/{len(img_indices)} images "
        f"(hits={len(out)}, {time.time() - t_start:.1f}s)"
    )
    return out
