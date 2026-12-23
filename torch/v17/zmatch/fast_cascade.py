from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass
import math
import os
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .aligned_verify import AlignedQueryBank
from .backbone import DinoBackbone
from .io_utils import _detect_avail_mb, is_rgb_cached, prefetch, read_rgb, read_rgb_half, sanitize_rgb
from .t0_native.gpu_cache import (
    ensure_vram_headroom,
    get_jpeg_hdr_cache,
    get_pin_holder,
    get_smalls8_gpu,
    is_high_vram,
    maybe_empty_cache,
    register_presync_cache,
    register_tier0_caches,
    should_persist_tier0_caches,
)
from .t0_native.zncc_cuda import (
    fused_amax_pool5x5_topk4_2d,
    fused_unfold_norm_fp16_2d,
    get_zncc_kernels,
    warmup_zncc_kernels_async,
)
from .t0_native.gjpeg_rgb_cuda import (
    GpuJpegPreSyncCache,
    GpuMultiRoiBatch,
    GpuRgb4Batch,
    build_gpu_multi_roi_from_rgbs,
    decode_batch_420_gpu_multi_rois,
    decode_batch_420_gpu_multi_rois_presynced,
    decode_batch_420_gpu_rgb8,
    decode_batch_420_gpu_rois,
    get_gjpeg_kernels,
    merge_gpu_multi_roi_batches,
    parse_jpeg_420,
    warmup_gjpeg_kernels_async,
)
from .t0_native.tier0b_gpu import (
    GpuTier0bQueryBank,
    build_gpu_query_bank,
    get_tier0b_kernels,
    run_coarse_snap_gpu,
    run_coarse_snap_small_gpu,
    run_snap_ecc_warp_gpu,
    warmup_tier0b_kernels_async,
)
from .scanner import _apply_csls, _extract_top_peaks_gpu, encode_queries
from .types import Config, Dataset, FinalDecision, ScanResult, WarpVerifyResult, compute_robust_z
from .cpu_verify import (
    _build_ecc_lvl,
    _coarse_snap_small,
    _compute_burst_consensus_diff,
    _empty_ver,
    _prep_one_fork_query,
    _prep_query_photo,
    _read_reduced_4_fast,
    _refine_affine_ecc_from_h,
    _refine_sim2_ecc,
    _score_warped_patch,
    _v36_exact_ecc,
    _verify_direct_2dof_core,
    _verify_pair_tier0b,
    _warp_roi_perspective,
    refine_affine_img_worker,
    verify_img_tier0b_worker,
)


@dataclass
class Tier0Result:
    locked_decisions: dict[str, FinalDecision]
    unlocked_indices: list[int]
    s0_scores: np.ndarray | None
    s0_cal: np.ndarray | None
    s0_peaks_xy_s: np.ndarray | None
    s0_peaks_sc: np.ndarray | None
    aborted: bool
    unlocked_ver_res: dict[tuple[int, int], dict[str, object]] | None = None
    unlocked_meta: dict[int, dict[str, object]] | None = None
    smalls8: list[np.ndarray | None] | None = None


def _read_reduced(path: str, denom: int = 8) -> np.ndarray | None:
    flag = {
        2: cv2.IMREAD_REDUCED_COLOR_2,
        4: cv2.IMREAD_REDUCED_COLOR_4,
        8: cv2.IMREAD_REDUCED_COLOR_8,
    }.get(denom, cv2.IMREAD_COLOR)
    is_jpg = path.lower().endswith((".jpg", ".jpeg"))
    if os.name != "nt" and path.isascii():
        if is_jpg:
            try:
                img = cv2.imread(path, flag)
            except (cv2.error, MemoryError):
                img = None
            if img is not None and img.size > 0:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=img)
        try:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
        except (cv2.error, MemoryError):
            img = None
        if img is not None and img.size > 0:
            h, w = img.shape[:2]
            nw = max(16, w // max(1, denom))
            nh = max(16, h // max(1, denom))
            sm = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(sm, cv2.COLOR_BGR2RGB, dst=sm)
    try:
        buf = np.fromfile(path, np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    if is_jpg:
        try:
            img = cv2.imdecode(buf, flag)
        except (cv2.error, MemoryError):
            img = None
        if img is not None and img.size > 0:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=img)
    try:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except (cv2.error, MemoryError):
        return None
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    nw = max(16, w // max(1, denom))
    nh = max(16, h // max(1, denom))
    sm = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(sm, cv2.COLOR_BGR2RGB, dst=sm)


def _read_reduced_via_cache(path: str, denom: int = 8) -> np.ndarray | None:
    """Decode non-JPEG via read_rgb() once (caching full-res in io_utils._RGB_CACHE) and resize bit-exact."""
    rgb = read_rgb(path)
    if rgb is None or rgb.size == 0:
        return _read_reduced(path, denom)
    h, w = rgb.shape[:2]
    nw = max(16, w // max(1, denom))
    nh = max(16, h // max(1, denom))
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def _nyquist_dual_4ch(x_rgb: torch.Tensor) -> torch.Tensor:
    xh = 0.25 * (x_rgb[:, :, :, :-2] + x_rgb[:, :, :, 2:]) + 0.5 * x_rgb[:, :, :, 1:-1]
    xs = 0.25 * (xh[:, :, :-2, :] + xh[:, :, 2:, :]) + 0.5 * xh[:, :, 1:-1, :]
    gray = 0.299 * xs[:, 0:1] + 0.587 * xs[:, 1:2] + 0.114 * xs[:, 2:3]
    g_pad = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    hp = gray - F.avg_pool2d(g_pad, kernel_size=3, stride=1)
    return torch.cat((xs, hp), dim=1)


def _build_templates_dual(
    patch_imgs: Sequence[np.ndarray | None],
    q_indices: Sequence[int],
    k: int,
    angles: tuple[float, ...],
    device: torch.device,
    w_raw: float = 0.72,
) -> torch.Tensor:
    v_cnt = len(angles)
    nq = len(q_indices)

    if device.type == "cuda" and k == 16 and nq > 0:
        imgs128: list[np.ndarray] = []
        for qi in q_indices:
            img = sanitize_rgb(patch_imgs[qi], fallback_size=128)
            if img.shape[0] != 128 or img.shape[1] != 128:
                img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
            imgs128.append(img if img.flags.c_contiguous else np.ascontiguousarray(img))
        x0 = torch.from_numpy(np.stack(imgs128, axis=0)).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
        views: list[torch.Tensor] = []
        for ang in angles:
            if abs(ang) < 1e-6:
                rot = x0
            elif abs(ang - 90.0) < 1e-6:
                rot = torch.rot90(x0, -1, (-2, -1))
            elif abs(ang - 180.0) < 1e-6:
                rot = torch.rot90(x0, 2, (-2, -1))
            elif abs(ang - 270.0) < 1e-6:
                rot = torch.rot90(x0, 1, (-2, -1))
            else:
                mat = cv2.getRotationMatrix2D((63.5, 63.5), ang, 1.0)
                rot_np = np.stack(
                    [
                        cv2.warpAffine(
                            im, mat, (128, 128), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                        )
                        for im in imgs128
                    ],
                    axis=0,
                )
                rot = torch.from_numpy(rot_np).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
            # Matches cv2.resize(rot, (16, 16), interpolation=cv2.INTER_AREA) bit-for-bit (IEEE rint -> uint8)
            views.append(F.avg_pool2d(rot, kernel_size=8, stride=8).round())
        x = torch.stack(views, dim=1).reshape(nq * v_cnt, 3, 16, 16)
    else:
        def _prep_one_q(qi: int) -> list[np.ndarray]:
            img = sanitize_rgb(patch_imgs[qi], fallback_size=128)
            if img.shape[0] != 128 or img.shape[1] != 128:
                img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
            out_q: list[np.ndarray] = []
            for ang in angles:
                if abs(ang) < 1e-6:
                    rot = img
                elif abs(ang - 90.0) < 1e-6:
                    rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif abs(ang - 180.0) < 1e-6:
                    rot = cv2.rotate(img, cv2.ROTATE_180)
                elif abs(ang - 270.0) < 1e-6:
                    rot = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                else:
                    mat = cv2.getRotationMatrix2D((63.5, 63.5), ang, 1.0)
                    rot = cv2.warpAffine(
                        img, mat, (128, 128), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                    )
                out_q.append(cv2.resize(rot, (k, k), interpolation=cv2.INTER_AREA))
            return out_q

        arrs: list[np.ndarray] = []
        if nq >= 32:
            n_tw = max(2, min(32 if os.name != "nt" else 8, int(os.cpu_count() or 4), nq))
            with ThreadPoolExecutor(max_workers=n_tw) as t_pool:
                for sub_a in t_pool.map(_prep_one_q, q_indices):
                    arrs.extend(sub_a)
        else:
            for qi in q_indices:
                arrs.extend(_prep_one_q(qi))
        x = torch.from_numpy(np.stack(arrs, axis=0)).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
    x4 = _nyquist_dual_4ch(x)
    n_rows = len(q_indices) * v_cnt
    raw = x4[:, :3].reshape(n_rows, -1)
    raw = F.normalize(raw - raw.mean(dim=1, keepdim=True), dim=1) * float(w_raw)
    hp = x4[:, 3:].reshape(n_rows, -1)
    hp = F.normalize(hp - hp.mean(dim=1, keepdim=True), dim=1) * float(1.0 - w_raw)
    out = torch.cat((raw, hp), dim=1)
    return out.half() if device.type == "cuda" else out


def _scan_zncc_dual_batch(
    batch_imgs: Sequence[np.ndarray],
    batch_js: Sequence[int],
    w_orig: int,
    h_orig: int,
    t_bank: torch.Tensor,
    t_bank_no0: torch.Tensor | None,
    ang_t: torch.Tensor,
    ang_no0: torch.Tensor | None,
    n_q: int,
    n_v: int,
    n_v_no0: int,
    k: int,
    scales_px: tuple[float, ...],
    device: torch.device,
    stride: int,
    n_peaks: int,
    skip_zero_scale: float | None,
    row_chunk: int,
    max_sim_elems: int,
    max_patch_elems: int,
    pk_sc_g: torch.Tensor,
    pk_xy_g: torch.Tensor,
    *,
    img_u8_gpu: torch.Tensor | None = None,
    im4_cache: dict[tuple[int, float], torch.Tensor] | None = None,
    batch_id: int = -1,
    im4_cache_budget: list[int] | None = None,
) -> None:
    kk = k - 2
    n_raw = 3 * kk * kk
    use_half = device.type == "cuda"
    use_fused = (
        use_half
        and os.environ.get("ZM_T0_FUSED_ZNCC", "1").strip().lower() not in ("0", "false", "no", "off")
        and get_zncc_kernels(device) is not None
    )
    b_cnt = len(batch_js)
    img_b: torch.Tensor | None = None

    def _get_img_b() -> torch.Tensor:
        nonlocal img_b
        if img_b is None:
            if img_u8_gpu is not None:
                img_b = img_u8_gpu.permute(0, 3, 1, 2).float()
            else:
                arr_b = np.stack([im if im.flags.c_contiguous else np.ascontiguousarray(im) for im in batch_imgs], axis=0)
                img_b = (
                    torch.from_numpy(arr_b)
                    .to(device=device, non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .float()
                )
        return img_b

    cand_s_list: list[torch.Tensor] = []
    cand_cx_list: list[torch.Tensor] = []
    cand_cy_list: list[torch.Tensor] = []
    cand_sc_list: list[torch.Tensor] = []
    cand_ang_list: list[torch.Tensor] = []

    for sc_px in scales_px:
        sh = max(k, int(round(h_orig * k / sc_px)))
        sw = max(k, int(round(w_orig * k / sc_px)))
        cache_key = (batch_id, float(sc_px))
        cached_im4 = im4_cache.get(cache_key) if (im4_cache is not None and batch_id >= 0) else None
        if cached_im4 is not None:
            im4 = cached_im4
            owns_im4 = False
        else:
            cur_img_b = _get_img_b()
            if sh > cur_img_b.shape[2] or sw > cur_img_b.shape[3]:
                im_s = F.interpolate(cur_img_b, (sh, sw), mode="bilinear", align_corners=False)
            else:
                im_s = F.interpolate(cur_img_b, (sh, sw), mode="area")
            im4 = _nyquist_dual_4ch(im_s)
            del im_s
            owns_im4 = True
            if im4_cache is not None and batch_id >= 0:
                nb = int(im4.numel() * im4.element_size())
                if im4_cache_budget is None or im4_cache_budget[0] >= nb:
                    im4_cache[cache_key] = im4
                    owns_im4 = False
                    if im4_cache_budget is not None:
                        im4_cache_budget[0] -= nb
        sh2, sw2 = im4.shape[2], im4.shape[3]
        gw = (sw2 - kk) // stride + 1
        gh = (sh2 - kk) // stride + 1
        if gw <= 0 or gh <= 0:
            if owns_im4:
                del im4
            continue
        sx_img = float(w_orig) / float(sw)
        sy_img = float(h_orig) / float(sh)
        use_no0 = (
            t_bank_no0 is not None
            and ang_no0 is not None
            and skip_zero_scale is not None
            and abs(sc_px - skip_zero_scale) < 1e-3
        )
        tb_cur = t_bank_no0 if use_no0 else t_bank
        ang_cur = ang_no0 if use_no0 else ang_t
        nv_cur = n_v_no0 if use_no0 else n_v
        eff_patch_elems = max_patch_elems * 2 if use_fused else max_patch_elems
        for gy0 in range(0, gh, row_chunk):
            gy1 = min(gh, gy0 + row_chunk)
            sh_sub = gy1 - gy0
            y_start = gy0 * stride
            y_end = (gy1 - 1) * stride + kk
            sub_im4 = im4[:, :, y_start:y_end, :]
            b_step_sim = max_sim_elems // max(1, n_q * nv_cur * sh_sub * gw)
            b_step_pat = eff_patch_elems // max(1, 4 * kk * kk * sh_sub * gw)
            b_step = max(1, min(b_cnt, b_step_sim, b_step_pat))
            sub_s: list[torch.Tensor] = []
            sub_cx: list[torch.Tensor] = []
            sub_cy: list[torch.Tensor] = []
            sub_sc: list[torch.Tensor] = []
            sub_ang: list[torch.Tensor] = []
            for b0 in range(0, b_cnt, b_step):
                b1 = min(b_cnt, b0 + b_step)
                bs = b1 - b0
                l_cnt = sh_sub * gw
                if l_cnt == 0:
                    continue
                if use_fused:
                    patches_2d = fused_unfold_norm_fp16_2d(sub_im4[b0:b1], kk, stride, sh_sub, gw)
                    if patches_2d is not None:
                        sim_2d = torch.mm(tb_cur, patches_2d)
                        del patches_2d
                        fused_res = fused_amax_pool5x5_topk4_2d(
                            sim_2d, ang_cur, bs, n_q, nv_cur, sh_sub, gw, gy0, stride, kk, sx_img, sy_img
                        )
                        del sim_2d
                        if fused_res is not None:
                            f_v, f_cx, f_cy, f_ang, tk = fused_res
                            sub_s.append(f_v)
                            sub_cx.append(f_cx)
                            sub_cy.append(f_cy)
                            sub_sc.append(torch.full((bs, n_q, tk), sc_px, device=device, dtype=torch.float32))
                            sub_ang.append(f_ang)
                            continue
                patches_b = F.unfold(sub_im4[b0:b1], kernel_size=kk, stride=stride)
                p_raw = patches_b[:, :n_raw, :]
                p_raw.sub_(p_raw.mean(dim=1, keepdim=True))
                p_raw.div_(p_raw.norm(dim=1, keepdim=True).clamp_(min=1e-3))
                p_hp = patches_b[:, n_raw:, :]
                p_hp.sub_(p_hp.mean(dim=1, keepdim=True))
                p_hp.div_(p_hp.norm(dim=1, keepdim=True).clamp_(min=1e-3))
                patches_m = patches_b.half() if use_half else patches_b
                del patches_b
                sim = torch.matmul(tb_cur, patches_m).view(bs, n_q, nv_cur, l_cnt)
                del patches_m
                sv_bq = sim.squeeze(2) if nv_cur == 1 else sim.amax(dim=2)
                bn = bs * n_q
                sv_2d = sv_bq.view(bn, 1, sh_sub, gw)
                if sh_sub >= 3 and gw >= 3:
                    p_vals, p_idx = F.max_pool2d_with_indices(sv_2d, kernel_size=5, stride=4, padding=2)
                    p_vals_f = p_vals.view(bn, -1).float()
                    p_idx_f = p_idx.view(bn, -1)
                    tk = min(4, p_vals_f.shape[1])
                    top_v, top_pos = p_vals_f.topk(tk, dim=1)
                    orig_lb = p_idx_f.gather(1, top_pos).clamp(0, l_cnt - 1)
                else:
                    tk = min(4, l_cnt)
                    top_v, orig_lb = sv_bq.float().view(bn, l_cnt).topk(tk, dim=1)
                if nv_cur == 1:
                    top_angles = ang_cur[0].expand_as(top_v)
                else:
                    selected = sim.view(bn, nv_cur, l_cnt).gather(2, orig_lb[:, None, :].expand(-1, nv_cur, -1))
                    top_angles = ang_cur[selected.argmax(dim=1)]
                del sim, sv_bq, sv_2d
                py_c = (torch.div(orig_lb, gw, rounding_mode="floor") + gy0).float() * stride + 1.0 + 0.5 * kk
                px_c = (orig_lb % gw).float() * stride + 1.0 + 0.5 * kk
                sub_s.append(top_v.view(bs, n_q, tk))
                sub_cx.append((px_c * sx_img).view(bs, n_q, tk))
                sub_cy.append((py_c * sy_img).view(bs, n_q, tk))
                sub_sc.append(torch.full((bs, n_q, tk), sc_px, device=device, dtype=torch.float32))
                sub_ang.append(top_angles.reshape(bs, n_q, tk))
            if sub_s:
                cand_s_list.append(sub_s[0] if len(sub_s) == 1 else torch.cat(sub_s, dim=0))
                cand_cx_list.append(sub_cx[0] if len(sub_cx) == 1 else torch.cat(sub_cx, dim=0))
                cand_cy_list.append(sub_cy[0] if len(sub_cy) == 1 else torch.cat(sub_cy, dim=0))
                cand_sc_list.append(sub_sc[0] if len(sub_sc) == 1 else torch.cat(sub_sc, dim=0))
                cand_ang_list.append(sub_ang[0] if len(sub_ang) == 1 else torch.cat(sub_ang, dim=0))
        if owns_im4:
            del im4

    if cand_s_list:
        bn_all = b_cnt * n_q
        cand_s = torch.cat(cand_s_list, dim=2).reshape(bn_all, -1)
        cand_cx = torch.cat(cand_cx_list, dim=2).reshape(bn_all, -1)
        cand_cy = torch.cat(cand_cy_list, dim=2).reshape(bn_all, -1)
        cand_sc = torch.cat(cand_sc_list, dim=2).reshape(bn_all, -1)
        cand_ang = torch.cat(cand_ang_list, dim=2).reshape(bn_all, -1)
        j_t = torch.tensor(batch_js, device=device, dtype=torch.long)
        for pk in range(n_peaks):
            mv, mi = cand_s.max(dim=1)
            valid_pk = mv > -1e8
            mi_u = mi.unsqueeze(1)
            cx_p = cand_cx.gather(1, mi_u).squeeze(1)
            cy_p = cand_cy.gather(1, mi_u).squeeze(1)
            sc_p = cand_sc.gather(1, mi_u).squeeze(1)
            ang_p = cand_ang.gather(1, mi_u).squeeze(1)
            mv_qb = mv.view(b_cnt, n_q).transpose(0, 1)
            v_qb = valid_pk.view(b_cnt, n_q).transpose(0, 1)
            pk_sc_g[:, j_t, pk] = mv_qb
            coords = torch.stack((cx_p, cy_p, sc_p, ang_p), dim=-1).view(b_cnt, n_q, 4)
            pk_xy_g[:, j_t, pk] = torch.where(v_qb.unsqueeze(-1), coords.transpose(0, 1), pk_xy_g[:, j_t, pk])
            if pk + 1 < n_peaks:
                dist2 = (cand_cx - cx_p.unsqueeze(1)) ** 2 + (cand_cy - cy_p.unsqueeze(1)) ** 2
                rad = 0.55 * torch.maximum(cand_sc, sc_p.unsqueeze(1)).clamp(min=64.0)
                cand_s = torch.where(dist2 <= rad * rad, torch.full_like(cand_s, -1e9), cand_s)
    if img_b is not None:
        del img_b


@torch.inference_mode()
def _scan_peaks(
    smalls: Sequence[np.ndarray | None],
    img_dims: Sequence[tuple[int, int]],
    t_bank: torch.Tensor,
    n_q: int,
    angles: tuple[float, ...],
    k: int,
    scales_px: tuple[float, ...],
    device: torch.device,
    stride: int = 1,
    n_peaks: int = 3,
    skip_zero_scale: float | None = None,
    *,
    gpu_batches: Sequence[tuple[tuple[int, int, int, int], list[int], torch.Tensor]] | None = None,
    im4_cache: dict[tuple[int, float], torch.Tensor] | None = None,
    im4_cache_budget: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ni = len(smalls)
    n_v = len(angles)
    ang_t = torch.tensor(angles, device=device, dtype=torch.float32)
    high_vram = is_high_vram(device)
    row_chunk = 512 if high_vram else 256
    img_bs = 64 if high_vram else 32
    max_sim_elems = 600_000_000 if high_vram else 220_000_000
    max_patch_elems = 250_000_000 if high_vram else 80_000_000
    t_bank_no0: torch.Tensor | None = None
    ang_no0: torch.Tensor | None = None
    n_v_no0 = n_v
    if skip_zero_scale is not None and n_v > 1 and abs(angles[0]) < 1e-6:
        t_bank_no0 = t_bank.view(n_q, n_v, -1)[:, 1:, :].reshape(n_q * (n_v - 1), -1).contiguous()
        ang_no0 = ang_t[1:]
        n_v_no0 = n_v - 1
    pk_sc_g = torch.full((n_q, ni, n_peaks), -1e9, device=device, dtype=torch.float32)
    pk_xy_g = torch.zeros((n_q, ni, n_peaks, 4), device=device, dtype=torch.float32)

    if gpu_batches is not None and len(gpu_batches) > 0:
        for b_idx, (key, batch_js, img_u8_g) in enumerate(gpu_batches):
            _scan_zncc_dual_batch(
                (),
                batch_js,
                key[0],
                key[1],
                t_bank,
                t_bank_no0,
                ang_t,
                ang_no0,
                n_q,
                n_v,
                n_v_no0,
                k,
                scales_px,
                device,
                stride,
                n_peaks,
                skip_zero_scale,
                row_chunk,
                max_sim_elems,
                max_patch_elems,
                pk_sc_g,
                pk_xy_g,
                img_u8_gpu=img_u8_g,
                im4_cache=im4_cache,
                batch_id=b_idx,
                im4_cache_budget=im4_cache_budget,
            )
        return pk_sc_g, pk_xy_g

    shape_groups: dict[tuple[int, int, int, int], list[int]] = defaultdict(list)
    for j, rgb_s in enumerate(smalls):
        if rgb_s is None or rgb_s.size == 0:
            continue
        w_o, h_o = img_dims[j]
        shape_groups[(int(w_o), int(h_o), int(rgb_s.shape[0]), int(rgb_s.shape[1]))].append(j)

    b_idx = 0
    for (w_orig, h_orig, _, _), grp_js in shape_groups.items():
        for g0 in range(0, len(grp_js), img_bs):
            batch_js = grp_js[g0 : g0 + img_bs]
            batch_imgs = [smalls[j] for j in batch_js if smalls[j] is not None]
            _scan_zncc_dual_batch(
                batch_imgs,
                batch_js,
                w_orig,
                h_orig,
                t_bank,
                t_bank_no0,
                ang_t,
                ang_no0,
                n_q,
                n_v,
                n_v_no0,
                k,
                scales_px,
                device,
                stride,
                n_peaks,
                skip_zero_scale,
                row_chunk,
                max_sim_elems,
                max_patch_elems,
                pk_sc_g,
                pk_xy_g,
                im4_cache=im4_cache,
                batch_id=b_idx,
                im4_cache_budget=im4_cache_budget,
            )
            b_idx += 1

    return pk_sc_g, pk_xy_g


def _scan_zncc_dual(*args, **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sc, xy = _scan_peaks(*args, **kwargs)
    scores = sc.cpu().numpy()
    return scores[:, :, 0].copy(), xy.cpu().numpy(), scores


@torch.inference_mode()
def _scan_zncc_dual_stream(
    img_paths: Sequence[str],
    img_dims: Sequence[tuple[int, int]],
    denom: int,
    io_w: int,
    t_bank: torch.Tensor,
    n_q: int,
    angles: tuple[float, ...],
    k: int,
    scales_px: tuple[float, ...],
    device: torch.device,
    stride: int = 1,
    n_peaks: int = 3,
    skip_zero_scale: float | None = None,
    *,
    gpu_batches_out: list[tuple[tuple[int, int, int, int], list[int], torch.Tensor]] | None = None,
    gpu_cache_limit_bytes: int = 1024 * 1024 * 1024,
    use_gpu_s8: bool = False,
    read_raw_fn: Callable[[int], bytes | None] | None = None,
    hdr_cache: dict[int, object] | None = None,
    pin_holder: list[torch.Tensor | None] | None = None,
    presync_cache: GpuJpegPreSyncCache | None = None,
    need_cpu_smalls: bool = True,
    io_pool: ThreadPoolExecutor | None = None,
    on_first_chunk_submitted: Callable[[], None] | None = None,
) -> tuple[list[np.ndarray | None], np.ndarray, np.ndarray, np.ndarray]:
    ni = len(img_paths)
    n_v = len(angles)
    ang_t = torch.tensor(angles, device=device, dtype=torch.float32)
    high_vram = is_high_vram(device)
    row_chunk = 512 if high_vram else 256
    img_bs = 64 if high_vram else 32
    max_sim_elems = 600_000_000 if high_vram else 220_000_000
    max_patch_elems = 250_000_000 if high_vram else 80_000_000
    t_bank_no0: torch.Tensor | None = None
    ang_no0: torch.Tensor | None = None
    n_v_no0 = n_v
    if skip_zero_scale is not None and n_v > 1 and abs(angles[0]) < 1e-6:
        t_bank_no0 = t_bank.view(n_q, n_v, -1)[:, 1:, :].reshape(n_q * (n_v - 1), -1).contiguous()
        ang_no0 = ang_t[1:]
        n_v_no0 = n_v - 1
    pk_sc_g = torch.full((n_q, ni, n_peaks), -1e9, device=device, dtype=torch.float32)
    pk_xy_g = torch.zeros((n_q, ni, n_peaks, 4), device=device, dtype=torch.float32)

    smalls: list[np.ndarray | None] = [None] * ni
    buckets: dict[tuple[int, int, int, int], tuple[list[int], list[np.ndarray]]] = {}
    gpu_buckets: dict[tuple[int, int, int, int], tuple[list[int], list[torch.Tensor]]] = {}
    ahead_n = max(64, min(256, io_w * 2)) if os.name != "nt" else max(16, img_bs * 2)
    keep_gpu = device.type == "cuda" and gpu_batches_out is not None
    gpu_kept_bytes = 0
    gpu_cache_ok = keep_gpu

    def _run_bucket_gpu(key: tuple[int, int, int, int], b_js: list[int], b_ts: list[torch.Tensor]) -> None:
        nonlocal gpu_kept_bytes, gpu_cache_ok
        img_u8_g = torch.stack(b_ts, dim=0)
        if gpu_cache_ok:
            nb = int(img_u8_g.numel() * img_u8_g.element_size())
            if gpu_kept_bytes + nb <= gpu_cache_limit_bytes:
                gpu_batches_out.append((key, list(b_js), img_u8_g))
                gpu_kept_bytes += nb
            else:
                gpu_batches_out.clear()
                gpu_cache_ok = False
        _scan_zncc_dual_batch(
            (),
            b_js,
            key[0],
            key[1],
            t_bank,
            t_bank_no0,
            ang_t,
            ang_no0,
            n_q,
            n_v,
            n_v_no0,
            k,
            scales_px,
            device,
            stride,
            n_peaks,
            skip_zero_scale,
            row_chunk,
            max_sim_elems,
            max_patch_elems,
            pk_sc_g,
            pk_xy_g,
            img_u8_gpu=img_u8_g,
        )

    def _push_rgb_gpu(j: int, rgb_g: torch.Tensor) -> None:
        w_o, h_o = img_dims[j]
        key = (int(w_o), int(h_o), int(rgb_g.shape[0]), int(rgb_g.shape[1]))
        b_js, b_ts = gpu_buckets.setdefault(key, ([], []))
        b_js.append(j)
        b_ts.append(rgb_g)
        if len(b_js) >= img_bs:
            _run_bucket_gpu(key, b_js, b_ts)
            gpu_buckets[key] = ([], [])

    def _run_bucket(key: tuple[int, int, int, int], b_js: list[int], b_ims: list[np.ndarray]) -> None:
        nonlocal gpu_kept_bytes, gpu_cache_ok
        img_u8_g: torch.Tensor | None = None
        if gpu_cache_ok:
            arr_b = np.stack([im if im.flags.c_contiguous else np.ascontiguousarray(im) for im in b_ims], axis=0)
            if gpu_kept_bytes + int(arr_b.nbytes) <= gpu_cache_limit_bytes:
                img_u8_g = torch.from_numpy(arr_b).to(device=device, non_blocking=True)
                gpu_batches_out.append((key, list(b_js), img_u8_g))
                gpu_kept_bytes += int(arr_b.nbytes)
            else:
                gpu_batches_out.clear()
                gpu_cache_ok = False
        _scan_zncc_dual_batch(
            b_ims if img_u8_g is None else (),
            b_js,
            key[0],
            key[1],
            t_bank,
            t_bank_no0,
            ang_t,
            ang_no0,
            n_q,
            n_v,
            n_v_no0,
            k,
            scales_px,
            device,
            stride,
            n_peaks,
            skip_zero_scale,
            row_chunk,
            max_sim_elems,
            max_patch_elems,
            pk_sc_g,
            pk_xy_g,
            img_u8_gpu=img_u8_g,
        )

    def _push_rgb_s(j: int, rgb_s: np.ndarray | None) -> None:
        smalls[j] = rgb_s
        if rgb_s is None or rgb_s.size == 0:
            return
        w_o, h_o = img_dims[j]
        key = (int(w_o), int(h_o), int(rgb_s.shape[0]), int(rgb_s.shape[1]))
        b_js, b_ims = buckets.setdefault(key, ([], []))
        b_js.append(j)
        b_ims.append(rgb_s)
        if len(b_js) >= img_bs:
            _run_bucket(key, b_js, b_ims)
            buckets[key] = ([], [])

    if use_gpu_s8 and denom == 8 and device.type == "cuda" and get_gjpeg_kernels(device) is not None:
        jpg_js = [j for j, p in enumerate(img_paths) if p.lower().endswith((".jpg", ".jpeg"))]
        non_jpg_js = [j for j, p in enumerate(img_paths) if not p.lower().endswith((".jpg", ".jpeg"))]

        def _read_raw_and_hdr(j_idx: int) -> tuple[bytes | None, object]:
            if read_raw_fn is not None:
                raw_b = read_raw_fn(j_idx)
            else:
                try:
                    with open(img_paths[j_idx], "rb") as fh:
                        raw_b = fh.read()
                except OSError:
                    raw_b = None
            if not raw_b:
                return None, None
            if hdr_cache is not None:
                if j_idx in hdr_cache:
                    return raw_b, hdr_cache[j_idx]
                return raw_b, parse_jpeg_420(raw_b)
            return raw_b, None

        g_bs = 64 if high_vram else 32
        with ThreadPoolExecutor(max_workers=io_w) as pool:
            non_jpg_futs = [(j, pool.submit(_read_reduced_via_cache, img_paths[j], denom)) for j in non_jpg_js]
            fb_futs_s8: list[tuple[int, object]] = []
            chunks_js = [jpg_js[i : i + g_bs] for i in range(0, len(jpg_js), g_bs)]
            next_raw_futs = [pool.submit(_read_raw_and_hdr, jj) for jj in chunks_js[0]] if chunks_js else []
            for c_idx, ch_js in enumerate(chunks_js):
                raw_hdr_c = [f.result() for f in next_raw_futs]
                raws_c: list[bytes | None] = []
                for jj_h, (raw_b, hdr_b) in zip(ch_js, raw_hdr_c):
                    raws_c.append(raw_b)
                    if hdr_cache is not None and raw_b is not None and jj_h not in hdr_cache:
                        hdr_cache[jj_h] = hdr_b
                if c_idx + 1 < len(chunks_js):
                    next_raw_futs = [pool.submit(_read_raw_and_hdr, jj) for jj in chunks_js[c_idx + 1]]
                else:
                    next_raw_futs = []
                if c_idx == 0 and on_first_chunk_submitted is not None:
                    on_first_chunk_submitted()
                gpu_b8 = decode_batch_420_gpu_rgb8(
                    raws_c, device, hdr_cache=hdr_cache, cache_keys=ch_js,
                    pin_holder=pin_holder, return_gpu=True, presync_cache=presync_cache,
                )
                if isinstance(gpu_b8, GpuRgb4Batch):
                    cpu_c = gpu_b8.to_cpu_list(len(ch_js)) if need_cpu_smalls else None
                    for li, jj in enumerate(ch_js):
                        t_hwc = gpu_b8.get_gpu_hwc(li)
                        if t_hwc is not None and t_hwc.numel() > 0:
                            if cpu_c is not None:
                                smalls[jj] = cpu_c[li]
                            _push_rgb_gpu(jj, t_hwc)
                        else:
                            fb_futs_s8.append((jj, pool.submit(_read_reduced, img_paths[jj], denom)))
                else:
                    for jj in ch_js:
                        fb_futs_s8.append((jj, pool.submit(_read_reduced, img_paths[jj], denom)))
            if not chunks_js and on_first_chunk_submitted is not None:
                on_first_chunk_submitted()
            for jj, fut in non_jpg_futs:
                _push_rgb_s(jj, fut.result())
            for jj, fut in fb_futs_s8:
                _push_rgb_s(jj, fut.result())
    else:
        with ThreadPoolExecutor(max_workers=io_w) as pool:
            pending_s: dict[object, int] = {}
            next_j = 0
            while next_j < ni or pending_s:
                while next_j < ni and len(pending_s) < ahead_n:
                    fut_s = pool.submit(_read_reduced, img_paths[next_j], denom)
                    pending_s[fut_s] = next_j
                    next_j += 1
                if not pending_s:
                    break
                done_s, _ = wait(pending_s.keys(), return_when=FIRST_COMPLETED)
                for fut_d in done_s:
                    jj_d = pending_s.pop(fut_d)
                    _push_rgb_s(jj_d, fut_d.result())

    for key, (b_js, b_ts) in gpu_buckets.items():
        if b_js:
            _run_bucket_gpu(key, b_js, b_ts)
    for key, (b_js, b_ims) in buckets.items():
        if b_js:
            _run_bucket(key, b_js, b_ims)

    pk_sc_np = pk_sc_g.cpu().numpy()
    pk_xy_np = pk_xy_g.cpu().numpy()
    return smalls, pk_sc_np[:, :, 0].copy(), pk_xy_np, pk_sc_np


@torch.inference_mode()
def _merge_peaks_nms_gpu(
    sc_a: torch.Tensor,
    xy_a: torch.Tensor,
    sc_b: torch.Tensor,
    xy_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_peaks = int(sc_a.shape[-1])
    nq, ni = int(sc_a.shape[0]), int(sc_a.shape[1])
    sc_cat = torch.cat((sc_a, sc_b), dim=-1).reshape(nq * ni, 2 * n_peaks)
    xy_cat = torch.cat((xy_a, xy_b), dim=-2).reshape(nq * ni, 2 * n_peaks, 4)
    out_sc = torch.full((nq * ni, n_peaks), -1e9, device=sc_a.device, dtype=torch.float32)
    out_xy = torch.zeros((nq * ni, n_peaks, 4), device=sc_a.device, dtype=torch.float32)
    for pk in range(n_peaks):
        mv, mi = sc_cat.max(dim=1)
        valid = mv > -1e8
        out_sc[:, pk] = mv
        sel = xy_cat.gather(1, mi.view(-1, 1, 1).expand(-1, 1, 4)).squeeze(1)
        out_xy[:, pk] = torch.where(valid.unsqueeze(1), sel, out_xy[:, pk])
        if pk + 1 < n_peaks:
            dx = xy_cat[:, :, 0] - sel[:, 0:1]
            dy = xy_cat[:, :, 1] - sel[:, 1:2]
            rad = 0.55 * torch.maximum(xy_cat[:, :, 2], sel[:, 2:3]).clamp(min=64.0)
            sup = (dx * dx + dy * dy) <= (rad * rad)
            sc_cat = sc_cat.masked_fill(sup, -1e9)
    return out_sc.view(nq, ni, n_peaks), out_xy.view(nq, ni, n_peaks, 4)


def _merge_peaks_nms(
    sc_a: np.ndarray,
    xy_a: np.ndarray,
    sc_b: np.ndarray,
    xy_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_peaks = sc_a.shape[-1]
    sc_cat = np.concatenate((sc_a, sc_b), axis=-1).copy()
    xy_cat = np.concatenate((xy_a, xy_b), axis=-2)
    ni = sc_cat.shape[0]
    out_sc = np.full((ni, n_peaks), -1e9, dtype=np.float32)
    out_xy = np.zeros((ni, n_peaks, 4), dtype=np.float32)
    rows = np.arange(ni)
    for pk in range(n_peaks):
        idx = np.argmax(sc_cat, axis=1)
        mv = sc_cat[rows, idx]
        valid = mv > -1e8
        out_sc[:, pk] = mv
        sel = xy_cat[rows, idx]
        out_xy[valid, pk] = sel[valid]
        if pk + 1 < n_peaks:
            dx = xy_cat[:, :, 0] - sel[:, 0:1]
            dy = xy_cat[:, :, 1] - sel[:, 1:2]
            rad = 0.55 * np.maximum(np.maximum(xy_cat[:, :, 2], sel[:, 2:3]), 64.0)
            sup = (dx * dx + dy * dy) <= (rad * rad)
            sc_cat = np.where(sup, -1e9, sc_cat)
    return out_sc, out_xy


def _excess_snr(val: float, base: float = 0.60, cap: float = 0.992, max_val: float = 4.2) -> float:
    v = max(0.0, min(cap, float(val)))
    if v <= base:
        return 0.0
    raw = -math.log(max(1e-4, 1.0 - v)) + math.log(1.0 - base)
    return max_val * math.tanh(raw / max_val)


def _score_tier0b_group(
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
        bdiffs = _compute_burst_consensus_diff(q_rgb, [valid_items[j]["w128"] for j in contenders])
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


def _merge_img_rois(
    boxes: list[tuple[int, int, int, int]], w_o: int, h_o: int
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """Greedily merge nearby peak ROIs on the same image while keeping distant ROIs disjoint."""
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
    tot_a = sum((c[2] - c[0]) * (c[3] - c[1]) for c in clusters)
    if tot_a >= int(0.85 * w_o * h_o):
        return [(0, 0, w_o, h_o)], [0] * len(boxes)
    return [(c[0], c[1], c[2], c[3]) for c in clusters], assign


def _run_direct_384_on_crop(
    crop_rgb: np.ndarray, ox: int, oy: int, q_pc: tuple, cx: float, cy: float, ang_deg: float
) -> tuple[float, float, float, bool, tuple[float, float] | None, np.ndarray | None, tuple | None]:
    ch, cw = crop_rgb.shape[:2]
    if ch < 384 or cw < 384:
        return 0.0, 999.0, 0.0, False, None, None, None
    q_hp = q_pc[1]
    k_rot = int(round(ang_deg / 90.0)) % 4
    cx_l, cy_l = cx - ox, cy - oy
    rx0 = max(0, int(round(cx_l - 192.0)) - 36)
    ry0 = max(0, int(round(cy_l - 192.0)) - 36)
    rx1 = min(cw, int(round(cx_l + 192.0)) + 36)
    ry1 = min(ch, int(round(cy_l + 192.0)) + 36)
    rw3 = (rx1 - rx0) // 3
    rh3 = (ry1 - ry0) // 3
    pre_384_cc = -1.0
    cx_s, cy_s = cx_l, cy_l
    if rw3 >= 128 and rh3 >= 128:
        sub3 = cv2.resize(
            crop_rgb[ry0 : ry0 + rh3 * 3, rx0 : rx0 + rw3 * 3],
            (rw3, rh3),
            interpolation=cv2.INTER_AREA,
        )
        if k_rot == 1:
            sub3_r = cv2.rotate(sub3, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif k_rot == 2:
            sub3_r = cv2.rotate(sub3, cv2.ROTATE_180)
        elif k_rot == 3:
            sub3_r = cv2.rotate(sub3, cv2.ROTATE_90_CLOCKWISE)
        else:
            sub3_r = sub3
        g3 = cv2.cvtColor(sub3_r, cv2.COLOR_RGB2GRAY).astype(np.float32)
        ghp3 = g3 - cv2.GaussianBlur(g3, (15, 15), 3.0)
        res3 = cv2.matchTemplate(ghp3, q_hp[2:-2, 2:-2], cv2.TM_CCOEFF_NORMED)
        _, mv3, _, mloc3 = cv2.minMaxLoc(res3)
        pre_384_cc = float(mv3)
        rh_r3, rw_r3 = sub3_r.shape[:2]
        cx_r3 = float(int(mloc3[0]) - 2) + 64.0
        cy_r3 = float(int(mloc3[1]) - 2) + 64.0
        if k_rot == 0:
            cx_s, cy_s = rx0 + 3.0 * cx_r3, ry0 + 3.0 * cy_r3
        elif k_rot == 1:
            cx_s, cy_s = rx0 + 3.0 * (rh_r3 - cy_r3), ry0 + 3.0 * cx_r3
        elif k_rot == 2:
            cx_s, cy_s = rx0 + 3.0 * (rw_r3 - cx_r3), ry0 + 3.0 * (rh_r3 - cy_r3)
        else:
            cx_s, cy_s = rx0 + 3.0 * cy_r3, ry0 + 3.0 * (rw_r3 - cx_r3)
    if pre_384_cc < (0.42 if k_rot == 0 else 0.55):
        return 0.0, 999.0, 0.0, False, None, None, None
    dhp, dl1, dblk, dval, c_dir, w_dir = _verify_direct_2dof_core(
        crop_rgb, q_pc, cx_s, cy_s, 384.0, float(k_rot * 90), False, pre_snapped=(k_rot == 0 and pre_384_cc >= 0.0)
    )
    m_d = None
    if dval and c_dir is not None:
        c_dir = (float(c_dir[0]) + ox, float(c_dir[1]) + oy)
        if dhp >= 0.95 and w_dir is not None:
            m_d = _score_warped_patch(q_pc, w_dir, 1.0, need_grad=False)
    return dhp, dl1, dblk, dval, c_dir, w_dir, m_d


def _score_area384(q_pc, center, patch, hp, l1, rim):
    # Preserve the OpenCV uint8 Lab conversion used by the CPU ranking path.
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)
    lab_diff = np.abs(q_pc[11][2:-2, 2:-2] - lab[2:-2, 2:-2]).mean()
    metrics = _score_warped_patch(q_pc, patch, 1.0, need_grad=False)
    return hp, 0.65*l1 + 0.35*float(lab_diff), rim, True, center, patch, metrics


def _gpu_direct_384(mb, peaks, q_photo, cache, pool):
    from .t0_native.d384_cuda import direct_384

    device = mb.d_out_rgbs.device
    rows, pairs = [], []
    solved, fallback = {}, set()
    for idx, (ci, local, _, qi, _, cx, cy, scale, angle) in enumerate(peaks):
        if not (360 <= scale <= 408 and abs(angle % 90) < 1e-3):
            continue
        rid = mb.roi_slices_by_orig[ci][local]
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
        if "attempts" in cache:
            cache["attempts"][k] += 1
    if not rows:
        return solved, fallback
    if "queries" not in cache:
        bank = torch.empty((len(q_photo), 7, 128, 128), device=device, dtype=torch.float32)
        for start in range(0, len(q_photo), 32):
            chunk = q_photo[start:start+32]
            array = np.stack([np.concatenate((q[1][None], q[2].transpose(2, 0, 1),
                                              q[10].transpose(2, 0, 1))) for q in chunk])
            bank[start:start+len(chunk)].copy_(torch.from_numpy(array), non_blocking=True)
        cache["queries"] = bank
    stats, patches = direct_384(mb.d_out_rgbs, rows, cache["queries"])
    hits = [b for b, s in enumerate(stats) if s[0] >= 0.985]
    fallback.update(pairs[b][0] for b, s in enumerate(stats) if 0.42 <= s[0] < 0.985)
    if hits:
        for b, patch in zip(hits, patches[hits].cpu().numpy()):
            idx, qi, k, ox, oy, w, h = pairs[b]
            hp, x, y, l1, rim = stats[b]
            dx, dy = ((x,y), (w-y,x), (w-x,h-y), (y,h-x))[k]
            solved[idx] = pool.submit(_score_area384, q_photo[qi], (ox+dx, oy+dy), patch, hp, l1, rim)
    return solved, fallback


@torch.inference_mode()
def run_tier0_cascade(
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    cfg: Config,
    device: torch.device,
    t_start: float,
    log_fn: Callable[..., None],
    on_tier0a_done: Callable[[], None] | None = None,
    on_tier0a2_done: Callable[[], None] | None = None,
    cpu_mp_pool: object | None = None,
    pre_q_prep: tuple[list[np.ndarray], list[tuple], list[tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]]] | None = None,
) -> Tier0Result:
    np_cnt = dataset.num_patches
    ni_cnt = dataset.num_images
    if np_cnt == 0 or ni_cnt == 0:
        return Tier0Result({}, list(range(np_cnt)), None, None, None, None, True)

    t0 = time.perf_counter()
    n_cpus_t0 = int(os.cpu_count() or cfg.io_threads)
    io_w = max(2, min(128 if os.name != "nt" else 8, n_cpus_t0))
    img_paths = [im.path for im in dataset.images]
    img_dims = [(im.width, im.height) for im in dataset.images]

    if device.type == "cuda" and os.environ.get("ZM_T0_FUSED_ZNCC", "1").strip().lower() not in ("0", "false", "no", "off"):
        warmup_zncc_kernels_async(device)
    use_gpu_jpeg_flag = (
        device.type == "cuda"
        and os.environ.get("ZM_T0_GPU_JPEG", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    if use_gpu_jpeg_flag:
        warmup_gjpeg_kernels_async(device)
        warmup_tier0b_kernels_async(device)
    raw_bytes_cache: dict[int, bytes] = {}
    raw_bytes_lock = threading.Lock()
    raw_bytes_total = [0]
    avail_mb_t0 = _detect_avail_mb()
    high_vram_t0 = is_high_vram(device)
    persist_t0 = should_persist_tier0_caches(device, avail_mb_t0)
    raw_bytes_limit = max(600 * 1024 * 1024, min(4800 * 1024 * 1024, int(avail_mb_t0 * 0.15) * 1024 * 1024))
    jpeg_hdr_cache: dict[int, object] = {}
    pin_holder: list[torch.Tensor | None] = get_pin_holder() if persist_t0 else [None]
    use_presync_flag = (
        use_gpu_jpeg_flag
        and os.environ.get("ZM_T0_PRESYNC", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    presync_budget = (6 * 1024 * 1024 * 1024) if high_vram_t0 else (1536 * 1024 * 1024)
    t0_presync_cache: GpuJpegPreSyncCache | None = GpuJpegPreSyncCache(presync_budget) if use_presync_flag else None
    default_t0_stream = "1" if os.name != "nt" else "0"
    use_t0_stream = (
        device.type == "cuda"
        and os.environ.get("ZM_T0_CUDA_STREAM", default_t0_stream).strip().lower() not in ("0", "false", "no", "off")
    )
    t0_cuda_stream = torch.cuda.Stream(device=device, priority=-1) if use_t0_stream else None
    t0_stream_ctx = None

    def _read_raw_cached(jj: int) -> bytes | None:
        with raw_bytes_lock:
            hit = raw_bytes_cache.get(jj)
        if hit is not None:
            return hit
        try:
            with open(dataset.images[jj].path, "rb") as fh:
                data = fh.read()
        except OSError:
            return None
        if not data:
            return None
        with raw_bytes_lock:
            if jj not in raw_bytes_cache and raw_bytes_total[0] + len(data) <= raw_bytes_limit:
                raw_bytes_cache[jj] = data
                raw_bytes_total[0] += len(data)
        return data

    use_gpu_s8_flag = (
        use_gpu_jpeg_flag
        and os.environ.get("ZM_T0_GPU_S8", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    keep_smalls8_flag = os.environ.get("ZM_KEEP_SMALLS8", "0").strip().lower() not in ("0", "false", "no", "off")
    s8_gpu_cap = (2 * 1024 * 1024 * 1024) if high_vram_t0 else (1024 * 1024 * 1024)
    est_s8_bytes = sum(((w + 7) // 8) * ((h + 7) // 8) * 3 for w, h in img_dims)
    need_cpu_s8 = (
        (not use_gpu_s8_flag)
        or (est_s8_bytes > int(s8_gpu_cap * 0.90))
        or (keep_smalls8_flag and not persist_t0)
    )
    cpu_w_cap = 24 if use_gpu_jpeg_flag else 96
    cpu_w = max(2, min(cpu_w_cap if os.name != "nt" else 8, int(os.cpu_count() or cfg.io_threads)))
    cpu_pool = ThreadPoolExecutor(max_workers=cpu_w)
    q_prep_futs: list[object] | None = None

    def _submit_q_prep_async() -> None:
        nonlocal q_prep_futs
        if q_prep_futs is None and pre_q_prep is None and np_cnt >= 16:
            q_prep_futs = [cpu_pool.submit(_prep_one_fork_query, p) for p in patch_imgs]

    w_raw = float(os.environ.get("ZM_T0_WRAW", "0.72"))
    t0_s1_ctx = torch.cuda.stream(t0_cuda_stream) if t0_cuda_stream is not None else None
    if t0_s1_ctx is not None:
        t0_s1_ctx.__enter__()
    try:
        t_bank0 = _build_templates_dual(patch_imgs, list(range(np_cnt)), k=16, angles=(0.0,), device=device, w_raw=w_raw)
        t0_stream = os.environ.get("ZM_T0_STREAM", "1").strip().lower() not in ("0", "false", "no", "off")
        gpu_smalls8_batches: list[tuple[tuple[int, int, int, int], list[int], torch.Tensor]] = []
        if t0_stream:
            smalls8, scores, pk_xy_s, pk_sc = _scan_zncc_dual_stream(
                img_paths,
                img_dims,
                8,
                io_w,
                t_bank0,
                np_cnt,
                (0.0,),
                k=16,
                scales_px=(384.0,),
                device=device,
                stride=1,
                gpu_batches_out=gpu_smalls8_batches if device.type == "cuda" else None,
                gpu_cache_limit_bytes=s8_gpu_cap,
                use_gpu_s8=use_gpu_s8_flag,
                read_raw_fn=_read_raw_cached if use_gpu_s8_flag else None,
                hdr_cache=jpeg_hdr_cache if use_gpu_s8_flag else None,
                pin_holder=pin_holder if use_gpu_s8_flag else None,
                presync_cache=t0_presync_cache if use_gpu_s8_flag else None,
                need_cpu_smalls=need_cpu_s8,
                on_first_chunk_submitted=_submit_q_prep_async,
            )
        else:
            with ThreadPoolExecutor(max_workers=io_w) as pool:
                smalls8 = list(pool.map(lambda p: _read_reduced(p, 8), img_paths))
            scores, pk_xy_s, pk_sc = _scan_zncc_dual(
                smalls8, img_dims, t_bank0, np_cnt, (0.0,), k=16, scales_px=(384.0,), device=device, stride=1
            )
        del t_bank0
    except BaseException:
        if q_prep_futs is not None:
            for _qf in q_prep_futs:
                _qf.cancel()
        cpu_pool.shutdown(wait=True)
        raise
    finally:
        if t0_s1_ctx is not None:
            t0_s1_ctx.__exit__(None, None, None)
    top1_p1 = scores.max(axis=1)
    frac_hi_384 = float((top1_p1 >= 0.83).mean())

    def _compute_cal_orders(sc_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cal_m = sc_mat.copy()
        if np_cnt >= 16:
            k_hub = min(32, max(4, np_cnt // 4))
            m_ex = min(4, max(1, np_cnt // 16))
            s_sorted = np.sort(sc_mat, axis=0)
            hub = s_sorted[-(m_ex + k_hub) : -m_ex].mean(axis=0, keepdims=True)
            cal_m = sc_mat - 0.35 * hub
        return cal_m, np.argsort(-cal_m, axis=1, kind="stable"), np.argsort(-sc_mat, axis=1, kind="stable")

    def _ensure_q_prep() -> tuple[list[np.ndarray], list[tuple], list[tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]]]:
        if pre_q_prep is not None:
            return pre_q_prep
        if q_prep_futs is not None:
            res_q = [f.result() for f in q_prep_futs]
        elif np_cnt >= 16:
            n_qw = max(2, min(32 if os.name != "nt" else 8, int(os.cpu_count() or cfg.io_threads), np_cnt))
            with ThreadPoolExecutor(max_workers=n_qw) as q_pool:
                res_q = list(q_pool.map(_prep_one_fork_query, patch_imgs))
        else:
            res_q = [_prep_one_fork_query(p) for p in patch_imgs]
        return [r[0] for r in res_q], [r[1] for r in res_q], [r[2] for r in res_q]

    t_0a1 = time.perf_counter() - t0
    t_0a2 = 0.0
    t_0b1 = 0.0
    t_0b2 = 0.0
    n_p2_qs = 0
    smalls8_keep: list[np.ndarray | None] | None = None
    use_p1_fastlock = os.environ.get("ZM_T0_P1_FASTLOCK", "1").strip().lower() not in ("0", "false", "no", "off")
    use_twophase = (
        use_p1_fastlock
        and frac_hi_384 >= 0.15
        and os.environ.get("ZM_T0_TWOPHASE", "0").strip().lower() not in ("0", "false", "no", "off")
    )
    p1_expand = os.environ.get("ZM_T0_P1_EXPAND", "0").strip().lower() not in ("0", "false", "no", "off")
    p1_k_lim = 4 if p1_expand else 3
    p1_single_fast = os.environ.get("ZM_T0_P1_SINGLE", "1").strip().lower() not in ("0", "false", "no", "off")
    ver_res: dict[int, dict[int, dict[str, object]]] = defaultdict(dict)
    img_par_w = max(2, min(16 if os.name != "nt" else 6, cpu_w))
    burst_ecc_dz = float(os.environ.get("ZM_BURST_ECC_DZ", "0.006"))
    mp_timed_out = False
    n_pairs_ver = 0
    p1_locked_qs: set[int] = set()
    p1_ranked_cache: dict[int, list[tuple[float, int, dict[str, object]]]] = {}
    final_ranked_map: dict[int, list[tuple[float, int, dict[str, object]]]] = {}
    q_edge_gap: dict[int, float] = {}
    patch_128: list[np.ndarray] = []
    q_photo: list[tuple] = []
    q_tpls: list[tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]] = []
    gpu_qbank: GpuTier0bQueryBank | None = None
    ecc_mode_gpu = _v36_exact_ecc()

    def _ensure_gpu_qbank(pool_obj=None) -> GpuTier0bQueryBank:
        nonlocal gpu_qbank
        if gpu_qbank is None:
            gpu_qbank = build_gpu_query_bank(q_photo, q_tpls, _build_ecc_lvl, device, pool=pool_obj)
        return gpu_qbank

    def _shift_ver_result(res: dict[str, object], rx0: int, ry0: int) -> dict[str, object]:
        if (rx0 != 0 or ry0 != 0) and float(res.get("valid_mask", 0.0)) >= 0.45:
            cx_r, cy_r = res["center"]
            res["center"] = (float(cx_r) + rx0, float(cy_r) + ry0)
            h_m = res.get("h_mat")
            if h_m is not None:
                h_full = h_m.copy()
                h_full[:, 2] -= h_full[:, 0] * float(rx0) + h_full[:, 1] * float(ry0)
                res["h_mat"] = h_full
        return res

    d384_cache = {"attempts": [0] * 4}
    d384_hits = [0] * 4
    gpu_d384 = device.type == "cuda" and os.environ.get("ZM_T0_GPU_D384", "0") == "1"

    def _run_ver_pass_gpu_roi(jobs_map: dict[int, list[int]], cpu_pool_obj: ThreadPoolExecutor) -> int:
        nonlocal mp_timed_out
        qbank = _ensure_gpu_qbank(cpu_pool_obj)
        imgs_p = sorted(jobs_map.keys(), key=lambda j: (-len(jobs_map[j]), j))
        jpg_js: list[int] = []
        fallback_js: list[int] = []
        for j in imgs_p:
            p_j = dataset.images[j].path
            if p_j.lower().endswith((".jpg", ".jpeg")):
                jpg_js.append(j)
            else:
                fallback_js.append(j)

        def _fallback_img_cpu(j_fb: int) -> tuple[int, list[tuple[int, dict[str, object]]]]:
            rgb_fb = read_rgb(dataset.images[j_fb].path)
            if rgb_fb is None or rgb_fb.size == 0:
                return j_fb, []
            out_fb: list[tuple[int, dict[str, object]]] = []
            for qi in jobs_map[j_fb]:
                _, res_q = _verify_one_pair(rgb_fb, j_fb, qi)
                out_fb.append((qi, res_q))
            return j_fb, out_fb

        # Decode non-JPEG (PNG) images on CPU immediately so they overlap with GPU JPEG batches,
        # then verify their ROIs ON GPU via build_gpu_multi_roi_from_rgbs!
        png_read_futs = [cpu_pool_obj.submit(read_rgb, dataset.images[jj].path) for jj in fallback_js]
        fb_futs: list[object] = []
        pending_finalizers: list[Callable[[], int]] = []
        n_done_p = 0
        n_pk_dim = int(pk_xy_s.shape[2])
        gpu_bs = 64 if high_vram_t0 else 32

        def _build_chunk_rois(c_js: list[int]) -> tuple[list[list[tuple[int, int, int, int]]], list[tuple[int, int, int, int, int, float, float, float, float]]]:
            r_lists: list[list[tuple[int, int, int, int]]] = []
            c_pks: list[tuple[int, int, int, int, int, float, float, float, float]] = []
            for ci, jj in enumerate(c_js):
                w_o = int(dataset.images[jj].width)
                h_o = int(dataset.images[jj].height)
                img_boxes: list[tuple[int, int, int, int]] = []
                img_pks: list[tuple[int, int, float, float, float, float]] = []
                for qi in jobs_map[jj]:
                    s_p0 = float(pk_sc[qi, jj, 0])
                    pk_thr = max(0.75, s_p0 - 0.06)
                    for pk_idx in range(n_pk_dim):
                        sc_p = float(pk_xy_s[qi, jj, pk_idx, 2])
                        if sc_p <= 0.0:
                            continue
                        if pk_idx > 0 and (s_p0 < 0.78 or float(pk_sc[qi, jj, pk_idx]) < pk_thr):
                            break
                        cx_p = float(pk_xy_s[qi, jj, pk_idx, 0])
                        cy_p = float(pk_xy_s[qi, jj, pk_idx, 1])
                        ang_p = float(pk_xy_s[qi, jj, pk_idx, 3])
                        pad = int(math.ceil(1.15 * max(sc_p, 128.0) + 112.0))
                        x0 = max(0, int(math.floor(cx_p)) - pad)
                        y0 = max(0, int(math.floor(cy_p)) - pad)
                        x1 = min(w_o, int(math.ceil(cx_p)) + pad)
                        y1 = min(h_o, int(math.ceil(cy_p)) + pad)
                        if x1 <= x0 or y1 <= y0:
                            continue
                        img_boxes.append((x0, y0, x1, y1))
                        img_pks.append((qi, pk_idx, cx_p, cy_p, sc_p, ang_p))
                merged_boxes, assign = _merge_img_rois(img_boxes, w_o, h_o)
                r_lists.append(merged_boxes)
                for (qi, pk_idx, cx_p, cy_p, sc_p, ang_p), l_rid in zip(img_pks, assign):
                    c_pks.append((ci, l_rid, jj, qi, pk_idx, cx_p, cy_p, sc_p, ang_p))
            return r_lists, c_pks

        def _process_gpu_roi_batch(
            chunk_js: list[int],
            mb: GpuMultiRoiBatch,
            chunk_peaks: list[tuple[int, int, int, int, int, float, float, float, float]],
        ) -> int:
            nonlocal fb_futs
            ok_cis: set[int] = set()
            for ci, jj in enumerate(chunk_js):
                if mb.img_ok_by_orig.get(ci, False):
                    ok_cis.add(ci)
                else:
                    fb_futs.append(cpu_pool_obj.submit(_fallback_img_cpu, jj))

            valid_peaks = [pk for pk in chunk_peaks if pk[0] in ok_cis]
            if not valid_peaks:
                del mb
                return 0

            d128_pks: list[tuple[int, int, int, int, int, float, float, float, float]] = []
            gpu_pks: list[tuple[int, int, int, int, int, float, float, float, float]] = []
            for pk in valid_peaks:
                _, _, _, _, _, _, _, sc_p, ang_p = pk
                if 110.0 <= sc_p <= 146.0 and abs(ang_p % 90.0) < 1e-3:
                    d128_pks.append(pk)
                else:
                    gpu_pks.append(pk)

            pk_results: dict[tuple[int, int, int], dict[str, object]] = {}

            def _slice_gpu_roi_to_cpu(rid: int, x0_rel: int, y0_rel: int, x1_rel: int, y1_rel: int) -> tuple[np.ndarray, int, int]:
                rw_r = int(mb.roi_rw_np[rid])
                rh_r = int(mb.roi_rh_np[rid])
                o_r = int(mb.roi_rgb_off_np[rid])
                sx0 = max(0, min(rw_r, x0_rel))
                sy0 = max(0, min(rh_r, y0_rel))
                sx1 = max(sx0, min(rw_r, x1_rel))
                sy1 = max(sy0, min(rh_r, y1_rel))
                t_roi = mb.d_out_rgbs[o_r : o_r + rw_r * rh_r * 3].view(rh_r, rw_r, 3)
                crop_np = t_roi[sy0:sy1, sx0:sx1].contiguous().cpu().numpy()
                return crop_np, int(mb.roi_rx0_np[rid]) + sx0, int(mb.roi_ry0_np[rid]) + sy0

            d128_futs: list[tuple[tuple[int, int, int], object]] = []
            if d128_pks:
                d128_flats: list[torch.Tensor] = []
                d128_meta: list[tuple[int, int, int, int, int, int, int, float, float, float, float]] = []
                for ci, l_rid, jj, qi, pk_idx, cx_p, cy_p, sc_p, ang_p in d128_pks:
                    rid = mb.roi_slices_by_orig[ci][l_rid]
                    rw_r = int(mb.roi_rw_np[rid])
                    rh_r = int(mb.roi_rh_np[rid])
                    o_r = int(mb.roi_rgb_off_np[rid])
                    rx0_r, ry0_r = int(mb.roi_rx0_np[rid]), int(mb.roi_ry0_np[rid])
                    cx_r, cy_r = cx_p - rx0_r, cy_p - ry0_r
                    sx0 = max(0, min(rw_r, int(cx_r) - 96))
                    sy0 = max(0, min(rh_r, int(cy_r) - 96))
                    sx1 = max(sx0, min(rw_r, int(cx_r) + 96))
                    sy1 = max(sy0, min(rh_r, int(cy_r) + 96))
                    t_roi = mb.d_out_rgbs[o_r : o_r + rw_r * rh_r * 3].view(rh_r, rw_r, 3)
                    d128_flats.append(t_roi[sy0:sy1, sx0:sx1].reshape(-1))
                    d128_meta.append((jj, qi, pk_idx, sy1 - sy0, sx1 - sx0, rx0_r + sx0, ry0_r + sy0, cx_p, cy_p, sc_p, ang_p))
                big_128 = torch.cat(d128_flats, dim=0).cpu().numpy()
                del d128_flats
                off_128 = 0

                def _run_d128(crop_128, ox_128, oy_128, qi_128, cx_128, cy_128, sc_128, ang_128):
                    return _shift_ver_result(
                        _verify_pair_tier0b(crop_128, q_photo[qi_128], q_tpls[qi_128], cx_128 - ox_128, cy_128 - oy_128, sc_128, ang_128),
                        ox_128,
                        oy_128,
                    )

                for jj, qi, pk_idx, ch_128, cw_128, ox_128, oy_128, cx_p, cy_p, sc_p, ang_p in d128_meta:
                    sz_128 = ch_128 * cw_128 * 3
                    crop_np = big_128[off_128 : off_128 + sz_128].reshape(ch_128, cw_128, 3)
                    off_128 += sz_128
                    d128_futs.append(((jj, qi, pk_idx), cpu_pool_obj.submit(_run_d128, crop_np, ox_128, oy_128, qi, cx_p, cy_p, sc_p, ang_p)))

            if gpu_pks:
                n_gp = len(gpu_pks)
                p_roi = np.empty((n_gp,), dtype=np.int32)
                p_qi = np.empty((n_gp,), dtype=np.int32)
                p_cx_rel = np.empty((n_gp,), dtype=np.float32)
                p_cy_rel = np.empty((n_gp,), dtype=np.float32)
                p_sc = np.empty((n_gp,), dtype=np.float32)
                p_ang = np.empty((n_gp,), dtype=np.float32)
                for idx_p, (ci, l_rid, jj, qi, pk_idx, cx_p, cy_p, sc_p, ang_p) in enumerate(gpu_pks):
                    rid = mb.roi_slices_by_orig[ci][l_rid]
                    p_roi[idx_p] = rid
                    p_qi[idx_p] = qi
                    p_cx_rel[idx_p] = cx_p - float(mb.roi_rx0_np[rid])
                    p_cy_rel[idx_p] = cy_p - float(mb.roi_ry0_np[rid])
                    p_sc[idx_p] = sc_p
                    p_ang[idx_p] = ang_p

                d384_futs, retry = _gpu_direct_384(mb, gpu_pks, q_photo, d384_cache, cpu_pool_obj) if gpu_d384 else ({}, set())
                for idx in d384_futs:
                    d384_hits[round(gpu_pks[idx][8] / 90) % 4] += 1
                pending = np.asarray([ix for ix in range(n_gp) if ix not in d384_futs], dtype=np.int32)
                g_cc, g_cx, g_cy, g_sc, g_ccw = np.zeros((5, n_gp), dtype=np.float32)
                if len(pending):
                    cs_res = run_coarse_snap_gpu(
                        mb.d_out_rgbs,
                        mb.d_roi_rgb_off,
                        mb.d_roi_rw,
                        mb.d_roi_rh,
                        qbank,
                        p_roi[pending],
                        p_qi[pending],
                        p_cx_rel[pending],
                        p_cy_rel[pending],
                        p_sc[pending],
                        p_ang[pending],
                        ecc_mode=ecc_mode_gpu,
                    )
                    assert cs_res is not None
                    for dst, src in zip((g_cc, g_cx, g_cy, g_sc, g_ccw), cs_res):
                        dst[pending] = src

                d384_flats: list[torch.Tensor] = []
                d384_meta: list[tuple[int, int, int, int, int]] = []
                d384_cand_set: set[int] = set()
                surv_indices: list[int] = []
                surv_has_dir: list[int] = []
                for idx_p in pending:
                    qi = int(p_qi[idx_p])
                    sc_p = float(p_sc[idx_p])
                    ang_p = float(p_ang[idx_p])
                    cc_v = float(g_cc[idx_p])
                    min_cc = 0.30 if q_tpls[qi][0] else 0.36
                    is_d384 = (360.0 <= sc_p <= 408.0) and (abs(ang_p % 90.0) < 1e-3)
                    if idx_p in retry or (not gpu_d384 and is_d384 and (cc_v >= 0.18 or float(pk_sc[qi, gpu_pks[idx_p][2], gpu_pks[idx_p][4]]) >= 0.72)):
                        rid = int(p_roi[idx_p])
                        cx_r, cy_r = float(p_cx_rel[idx_p]), float(p_cy_rel[idx_p])
                        rw_r = int(mb.roi_rw_np[rid])
                        rh_r = int(mb.roi_rh_np[rid])
                        o_r = int(mb.roi_rgb_off_np[rid])
                        sx0 = max(0, min(rw_r, int(round(cx_r)) - 248))
                        sy0 = max(0, min(rh_r, int(round(cy_r)) - 248))
                        sx1 = max(sx0, min(rw_r, int(round(cx_r)) + 248))
                        sy1 = max(sy0, min(rh_r, int(round(cy_r)) + 248))
                        t_roi = mb.d_out_rgbs[o_r : o_r + rw_r * rh_r * 3].view(rh_r, rw_r, 3)
                        d384_flats.append(t_roi[sy0:sy1, sx0:sx1].reshape(-1))
                        d384_meta.append((idx_p, sy1 - sy0, sx1 - sx0, int(mb.roi_rx0_np[rid]) + sx0, int(mb.roi_ry0_np[rid]) + sy0))
                        d384_cand_set.add(idx_p)
                    if cc_v >= min_cc:
                        surv_indices.append(idx_p)
                        surv_has_dir.append(1 if idx_p in d384_cand_set else 0)

                if d384_flats:
                    # Single batched D2H transfer + launch CPU d384 BEFORE GPU ECC so they overlap 100%!
                    big_cpu = torch.cat(d384_flats, dim=0).cpu().numpy()
                    del d384_flats
                    off_c = 0
                    for idx_p, ch_c, cw_c, ox_c, oy_c in d384_meta:
                        sz_c = ch_c * cw_c * 3
                        crop_np = big_cpu[off_c : off_c + sz_c].reshape(ch_c, cw_c, 3)
                        off_c += sz_c
                        d384_futs[idx_p] = cpu_pool_obj.submit(
                            _run_direct_384_on_crop,
                            crop_np,
                            ox_c,
                            oy_c,
                            q_photo[int(p_qi[idx_p])],
                            gpu_pks[idx_p][5],
                            gpu_pks[idx_p][6],
                            float(p_ang[idx_p]),
                        )

                use_gpu_score_flag = os.environ.get("ZM_T0_GPU_SCORE", "1").strip().lower() not in (
                    "0",
                    "false",
                    "no",
                    "off",
                )
                surv_arr = np.asarray(surv_indices, dtype=np.int32)
                if surv_arr.size > 0:
                    ecc_out = run_snap_ecc_warp_gpu(
                        mb.d_out_rgbs,
                        mb.d_roi_rgb_off,
                        mb.d_roi_rw,
                        mb.d_roi_rh,
                        qbank,
                        p_roi[surv_arr],
                        p_qi[surv_arr],
                        g_cc[surv_arr],
                        g_cx[surv_arr],
                        g_cy[surv_arr],
                        g_sc[surv_arr],
                        g_ccw[surv_arr],
                        np.asarray(surv_has_dir, dtype=np.int32),
                        ecc_mode=ecc_mode_gpu,
                        score_on_gpu=use_gpu_score_flag,
                    )
                    assert ecc_out is not None
                    alive_np, H_cur_np, w_gpu_np, v128_np, b2_results, gpu_metrics_np = ecc_out
                else:
                    alive_np = np.zeros((0,), dtype=np.int32)
                    H_cur_np = np.zeros((0, 3, 3), dtype=np.float64)
                    w_res = 128 if use_gpu_score_flag else 144
                    w_gpu_np = np.zeros((0, w_res, w_res, 3), dtype=np.uint8)
                    v128_np = np.zeros((0,), dtype=np.float32)
                    b2_results = {}
                    gpu_metrics_np = np.zeros((0, 10), dtype=np.float32) if use_gpu_score_flag else None

                surv_k_by_p = {int(surv_arr[k_i]): k_i for k_i in range(len(surv_arr))}

                # Free GPU ROI VRAM right now — ECC, blur2, GPU scoring & d384 slices are done!
                del mb

                def _finalize_gpu_pks() -> int:
                    for key_128, fut_128 in d128_futs:
                        pk_results[key_128] = fut_128.result()
                    d384_res: dict[int, tuple] = {idx_p: fut.result() for idx_p, fut in d384_futs.items()}

                    scored_map: dict[int, tuple[np.ndarray, np.ndarray, float, tuple]] = {}
                    alive_ks = [k_i for k_i in range(len(surv_arr)) if int(alive_np[k_i]) != 0]
                    if gpu_metrics_np is not None:
                        for k_i in alive_ks:
                            idx_p = int(surv_arr[k_i])
                            dr = d384_res.get(idx_p)
                            if dr is not None and dr[3] and dr[0] >= 0.95 and dr[5] is not None and dr[4] is not None:
                                continue
                            m_row = gpu_metrics_np[k_i]
                            m_tup = (
                                float(m_row[0]),
                                float(m_row[1]),
                                float(m_row[2]),
                                float(m_row[3]),
                                float(m_row[4]),
                                float(m_row[5]),
                                float(m_row[6]),
                                float(m_row[7]),
                                float(m_row[8]),
                                float(m_row[9]),
                            )
                            scored_map[k_i] = (H_cur_np[k_i], w_gpu_np[k_i], float(v128_np[k_i]), m_tup)
                    else:
                        # Fallback CPU scoring of surviving 144x144 patches (ZM_T0_GPU_SCORE=0)
                        def _score_one_surv(k_i: int) -> tuple[int, np.ndarray | None, np.ndarray | None, float, tuple | None]:
                            idx_p = int(surv_arr[k_i])
                            if int(alive_np[k_i]) == 0:
                                return k_i, None, None, 0.0, None
                            dr = d384_res.get(idx_p)
                            if dr is not None and dr[3] and dr[0] >= 0.95 and dr[5] is not None and dr[4] is not None:
                                return k_i, None, None, 0.0, None
                            qi = int(p_qi[idx_p])
                            best_h = H_cur_np[k_i]
                            best_w128 = w_gpu_np[k_i][8:136, 8:136]
                            best_v = float(v128_np[k_i])
                            best_m = _score_warped_patch(q_photo[qi], w_gpu_np[k_i], best_v, need_grad=False)
                            b2_cands = b2_results.get(k_i)
                            if b2_cands and best_v >= 0.50 and float(best_m[3]) < 0.90:
                                for bH, bw144, bv in b2_cands:
                                    m2 = _score_warped_patch(q_photo[qi], bw144, bv, need_grad=False)
                                    if float(m2[3]) > float(best_m[3]) + 1e-4:
                                        best_h, best_w128, best_v, best_m = bH, bw144[8:136, 8:136], bv, m2
                            return k_i, best_h, best_w128, best_v, best_m

                        if alive_ks:
                            for k_i, bh, bw, bv, bm in cpu_pool_obj.map(_score_one_surv, alive_ks):
                                if bm is not None and bh is not None and bw is not None:
                                    scored_map[k_i] = (bh, bw, bv, bm)

                    for idx_p, (ci, l_rid, jj, qi, pk_idx, cx_p, cy_p, sc_p, ang_p) in enumerate(gpu_pks):
                        dr = d384_res.get(idx_p)
                        d_hp, d_l1, d_blk, d_val, c_dir, w_dir, m_d_pre = (
                            dr if dr is not None else (0.0, 999.0, 0.0, False, None, None, None)
                        )
                        if d_val and d_hp >= 0.95 and w_dir is not None and c_dir is not None:
                            m_d = m_d_pre if m_d_pre is not None else _score_warped_patch(q_photo[qi], w_dir, 1.0, need_grad=False)
                            pk_results[(jj, qi, pk_idx)] = {
                                "ecc_hp": max(float(m_d[3]), float(d_hp)),
                                "direct_hp": float(d_hp),
                                "direct_valid": True,
                                "direct_raw_l1": float(d_l1),
                                "direct_min_blk": float(d_blk),
                                "loc_hp": float(m_d[6]),
                                "ctr_hp": float(m_d[7]),
                                "rgb_hp": float(m_d[4]),
                                "lab_sim": float(m_d[5]),
                                "zncc": float(m_d[0]),
                                "raw_l1": min(float(m_d[8]), float(d_l1)),
                                "min_blk_hp": max(float(m_d[9]), float(d_blk)),
                                "valid_mask": 1.0,
                                "center": c_dir,
                                "scale": 384.0,
                                "w128": w_dir,
                            }
                            continue

                        k_i = surv_k_by_p.get(idx_p)
                        sc_entry = scored_map.get(k_i) if k_i is not None else None
                        if sc_entry is None:
                            if d_val and d_hp >= 0.40 and w_dir is not None and c_dir is not None:
                                m_d = m_d_pre if m_d_pre is not None else _score_warped_patch(q_photo[qi], w_dir, 1.0, need_grad=False)
                                pk_results[(jj, qi, pk_idx)] = {
                                    "ecc_hp": float(m_d[3]),
                                    "direct_hp": float(d_hp),
                                    "direct_valid": True,
                                    "direct_raw_l1": float(d_l1),
                                    "direct_min_blk": float(d_blk),
                                    "loc_hp": float(m_d[6]),
                                    "ctr_hp": float(m_d[7]),
                                    "rgb_hp": float(m_d[4]),
                                    "lab_sim": float(m_d[5]),
                                    "zncc": float(m_d[0]),
                                    "raw_l1": float(m_d[8]),
                                    "min_blk_hp": float(m_d[9]),
                                    "valid_mask": 1.0,
                                    "center": c_dir,
                                    "scale": 384.0,
                                    "w128": w_dir,
                                }
                            else:
                                pk_results[(jj, qi, pk_idx)] = _empty_ver()
                            continue

                        h_cur, w128_v, v128, m = sc_entry
                        w128 = w128_v.copy()

                        ox_r = int(round(cx_p - float(p_cx_rel[idx_p])))
                        oy_r = int(round(cy_p - float(p_cy_rel[idx_p])))
                        try:
                            c_pt = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), np.linalg.inv(h_cur))[0, 0]
                            c_use = (float(c_pt[0]) + 0.5 + ox_r, float(c_pt[1]) + 0.5 + oy_r)
                        except np.linalg.LinAlgError:
                            c_use = (float(g_cx[idx_p]) + ox_r, float(g_cy[idx_p]) + oy_r)

                        h_full = h_cur.copy()
                        if ox_r != 0 or oy_r != 0:
                            h_full[:, 2] -= h_full[:, 0] * float(ox_r) + h_full[:, 1] * float(oy_r)

                        ecc_hp = float(m[3])
                        if d_val and d_hp > ecc_hp and c_dir is not None and w_dir is not None:
                            c_use = c_dir
                            w128 = w_dir

                        pk_results[(jj, qi, pk_idx)] = {
                            "ecc_hp": ecc_hp,
                            "direct_hp": float(d_hp),
                            "direct_valid": bool(d_val),
                            "direct_raw_l1": float(d_l1),
                            "direct_min_blk": float(d_blk),
                            "loc_hp": float(m[6]),
                            "ctr_hp": float(m[7]),
                            "rgb_hp": float(m[4]),
                            "lab_sim": float(m[5]),
                            "zncc": float(m[0]),
                            "raw_l1": float(m[8]),
                            "min_blk_hp": float(m[9]),
                            "valid_mask": float(v128),
                            "center": c_use,
                            "scale": float(g_sc[idx_p]),
                            "w128": w128,
                            "h_mat": h_full,
                        }

                    n_loc = 0
                    for ci in ok_cis:
                        jj = chunk_js[ci]
                        for qi in jobs_map[jj]:
                            best_r = pk_results.get((jj, qi, 0), _empty_ver())
                            best_hp = max(
                                float(best_r["ecc_hp"]),
                                float(best_r["direct_hp"]) if bool(best_r["direct_valid"]) else 0.0,
                            )
                            s_p0 = float(pk_sc[qi, jj, 0])
                            if best_hp < 0.82 and s_p0 >= 0.78:
                                pk_thr = max(0.75, s_p0 - 0.06)
                                for pk_idx in (1, 2):
                                    if float(pk_xy_s[qi, jj, pk_idx, 2]) <= 0.0:
                                        continue
                                    if float(pk_sc[qi, jj, pk_idx]) < pk_thr:
                                        break
                                    r2 = pk_results.get((jj, qi, pk_idx))
                                    if r2 is None:
                                        continue
                                    hp2 = max(
                                        float(r2["ecc_hp"]),
                                        float(r2["direct_hp"]) if bool(r2["direct_valid"]) else 0.0,
                                    )
                                    if (hp2, float(r2["zncc"])) > (best_hp, float(best_r["zncc"])):
                                        best_r = r2
                                        best_hp = hp2
                                        if best_hp >= 0.90:
                                            break
                            if float(best_r["valid_mask"]) < 0.45 or (
                                best_hp < 0.20 and float(best_r["zncc"]) < 0.45 and not bool(best_r["direct_valid"])
                            ):
                                best_r = _empty_ver()
                            ver_res[qi][jj] = best_r
                            n_loc += 1
                    return n_loc

                pending_finalizers.append(_finalize_gpu_pks)
                return 0
            else:
                del mb
                for key_128, fut_128 in d128_futs:
                    pk_results[key_128] = fut_128.result()

            n_loc = 0
            for ci in ok_cis:
                jj = chunk_js[ci]
                for qi in jobs_map[jj]:
                    best_r = pk_results.get((jj, qi, 0), _empty_ver())
                    best_hp = max(
                        float(best_r["ecc_hp"]),
                        float(best_r["direct_hp"]) if bool(best_r["direct_valid"]) else 0.0,
                    )
                    s_p0 = float(pk_sc[qi, jj, 0])
                    if best_hp < 0.82 and s_p0 >= 0.78:
                        pk_thr = max(0.75, s_p0 - 0.06)
                        for pk_idx in (1, 2):
                            if float(pk_xy_s[qi, jj, pk_idx, 2]) <= 0.0:
                                continue
                            if float(pk_sc[qi, jj, pk_idx]) < pk_thr:
                                break
                            r2 = pk_results.get((jj, qi, pk_idx))
                            if r2 is None:
                                continue
                            hp2 = max(
                                float(r2["ecc_hp"]),
                                float(r2["direct_hp"]) if bool(r2["direct_valid"]) else 0.0,
                            )
                            if (hp2, float(r2["zncc"])) > (best_hp, float(best_r["zncc"])):
                                best_r = r2
                                best_hp = hp2
                                if best_hp >= 0.90:
                                    break
                    if float(best_r["valid_mask"]) < 0.45 or (
                        best_hp < 0.20 and float(best_r["zncc"]) < 0.45 and not bool(best_r["direct_valid"])
                    ):
                        best_r = _empty_ver()
                    ver_res[qi][jj] = best_r
                    n_loc += 1
            return n_loc

        presync_js: list[int] = []
        uncached_jpg_js: list[int] = []
        if t0_presync_cache is not None and t0_presync_cache.key_map:
            for jj in jpg_js:
                if jj in t0_presync_cache.key_map:
                    presync_js.append(jj)
                else:
                    uncached_jpg_js.append(jj)
        else:
            uncached_jpg_js = jpg_js

        merge_vram_cap = (768 * 1024 * 1024) if high_vram_t0 else (192 * 1024 * 1024)
        pending_batches: list[
            tuple[list[int], GpuMultiRoiBatch, list[tuple[int, int, int, int, int, float, float, float, float]]]
        ] = []
        pending_bytes = 0

        def _flush_pending() -> None:
            nonlocal n_done_p, pending_bytes
            if not pending_batches:
                return
            if len(pending_batches) == 1:
                m_js, m_mb, m_pks = pending_batches[0]
            else:
                m_js, m_mb, m_pks = merge_gpu_multi_roi_batches(pending_batches, device)
            pending_batches.clear()
            pending_bytes = 0
            n_done_p += _process_gpu_roi_batch(m_js, m_mb, m_pks)

        def _enqueue_batch(
            sub_js: list[int],
            mb_sub: GpuMultiRoiBatch,
            sub_pks: list[tuple[int, int, int, int, int, float, float, float, float]],
        ) -> None:
            nonlocal pending_bytes
            nb = int(mb_sub.d_out_rgbs.numel())
            if pending_batches and (pending_bytes + nb) > merge_vram_cap:
                _flush_pending()
            pending_batches.append((sub_js, mb_sub, sub_pks))
            pending_bytes += nb
            if pending_bytes >= merge_vram_cap:
                _flush_pending()

        if presync_js and not mp_timed_out and time.time() - t_start <= cfg.align_deadline_s():
            ps_roi_lists, ps_peaks = _build_chunk_rois(presync_js)
            ps_batches, ps_uncached = decode_batch_420_gpu_multi_rois_presynced(
                t0_presync_cache, presync_js, ps_roi_lists, device
            )
            for u_idx in ps_uncached:
                uncached_jpg_js.append(presync_js[u_idx])
            peaks_by_ci: dict[int, list[tuple[int, int, int, int, int, float, float, float, float]]] = defaultdict(list)
            for pk in ps_peaks:
                peaks_by_ci[pk[0]].append(pk)
            for orig_idxs, mb_ps in ps_batches:
                if time.time() - t_start > cfg.align_deadline_s():
                    mp_timed_out = True
                    del mb_ps
                    pending_batches.clear()
                    pending_bytes = 0
                    break
                sub_js = [presync_js[oi] for oi in orig_idxs]
                sub_peaks: list[tuple[int, int, int, int, int, float, float, float, float]] = []
                for new_ci, oi in enumerate(orig_idxs):
                    for pk in peaks_by_ci.get(oi, ()):
                        sub_peaks.append((new_ci, pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7], pk[8]))
                _enqueue_batch(sub_js, mb_ps, sub_peaks)

        for g0 in range(0, len(uncached_jpg_js), gpu_bs):
            if time.time() - t_start > cfg.align_deadline_s():
                mp_timed_out = True
                pending_batches.clear()
                pending_bytes = 0
                break
            chunk_js = uncached_jpg_js[g0 : g0 + gpu_bs]
            raws = list(cpu_pool_obj.map(_read_raw_cached, chunk_js))
            roi_lists, chunk_peaks = _build_chunk_rois(chunk_js)
            mb = decode_batch_420_gpu_multi_rois(
                raws, roi_lists, device, hdr_cache=jpeg_hdr_cache, cache_keys=chunk_js, pin_holder=pin_holder
            )
            if mb is None:
                for jj in chunk_js:
                    fb_futs.append(cpu_pool_obj.submit(_fallback_img_cpu, jj))
                continue
            _enqueue_batch(chunk_js, mb, chunk_peaks)

        if fallback_js and not mp_timed_out and time.time() - t_start <= cfg.align_deadline_s():
            png_rgbs = [fut.result() for fut in png_read_futs]
            png_roi_lists, png_peaks = _build_chunk_rois(fallback_js)
            mb_png = build_gpu_multi_roi_from_rgbs(png_rgbs, png_roi_lists, device)
            if mb_png is not None:
                _enqueue_batch(fallback_js, mb_png, png_peaks)
            else:
                for jj in fallback_js:
                    fb_futs.append(cpu_pool_obj.submit(_fallback_img_cpu, jj))
        elif fallback_js:
            for fut in png_read_futs:
                fut.cancel()

        if not mp_timed_out and time.time() - t_start <= cfg.align_deadline_s():
            _flush_pending()
        else:
            pending_batches.clear()
            pending_bytes = 0

        for _fin in pending_finalizers:
            n_done_p += _fin()

        for fut in fb_futs:
            j_done, items_j = fut.result()
            n_done_p += len(items_j)
            for qi, res in items_j:
                ver_res[qi][j_done] = res
        return n_done_p

    def _verify_one_pair(rgb: np.ndarray, j: int, qi: int) -> tuple[int, dict[str, object]]:
        cx, cy, sc_p, ang = map(float, pk_xy_s[qi, j, 0])
        best_r = _verify_pair_tier0b(rgb, q_photo[qi], q_tpls[qi], cx, cy, sc_p, ang)
        best_hp = max(
            float(best_r["ecc_hp"]),
            float(best_r["direct_hp"]) if bool(best_r["direct_valid"]) else 0.0,
        )
        s_p0 = float(pk_sc[qi, j, 0])
        if best_hp < 0.82 and s_p0 >= 0.78:
            pk_thr = max(0.75, s_p0 - 0.06)
            for pk_idx in (1, 2):
                if float(pk_xy_s[qi, j, pk_idx, 2]) <= 0.0:
                    continue
                if float(pk_sc[qi, j, pk_idx]) < pk_thr:
                    break
                cx2, cy2, sc2, ang2 = map(float, pk_xy_s[qi, j, pk_idx])
                r2 = _verify_pair_tier0b(rgb, q_photo[qi], q_tpls[qi], cx2, cy2, sc2, ang2)
                hp2 = max(
                    float(r2["ecc_hp"]),
                    float(r2["direct_hp"]) if bool(r2["direct_valid"]) else 0.0,
                )
                if (hp2, float(r2["zncc"])) > (best_hp, float(best_r["zncc"])):
                    best_r = r2
                    best_hp = hp2
                    if best_hp >= 0.90:
                        break
        if float(best_r["valid_mask"]) < 0.45:
            best_r = _empty_ver()
        return qi, best_r

    def _run_ver_pass(jobs_map: dict[int, list[int]], cpu_pool_obj: ThreadPoolExecutor, prefer_cached: bool = False) -> int:
        nonlocal mp_timed_out
        if not jobs_map or mp_timed_out or time.time() - t_start > cfg.align_deadline_s():
            return 0
        if use_gpu_jpeg_flag and get_gjpeg_kernels(device) is not None and get_tier0b_kernels(device) is not None:
            return _run_ver_pass_gpu_roi(jobs_map, cpu_pool_obj)
        if prefer_cached and cpu_mp_pool is None:
            imgs_p = sorted(
                jobs_map.keys(),
                key=lambda j: (0 if is_rgb_cached(dataset.images[j].path) else 1, -len(jobs_map[j]), j),
            )
        else:
            imgs_p = sorted(jobs_map.keys(), key=lambda j: (-len(jobs_map[j]), j))

        if cpu_mp_pool is not None:
            n_pk_dim = int(pk_xy_s.shape[2])
            img_tasks = [
                (
                    j,
                    dataset.images[j].path,
                    [
                        (
                            qi,
                            [
                                (
                                    float(pk_xy_s[qi, j, p_k, 0]),
                                    float(pk_xy_s[qi, j, p_k, 1]),
                                    float(pk_xy_s[qi, j, p_k, 2]),
                                    float(pk_xy_s[qi, j, p_k, 3]),
                                    float(pk_sc[qi, j, p_k]),
                                )
                                for p_k in range(n_pk_dim)
                            ],
                        )
                        for qi in jobs_map[j]
                    ],
                    int(dataset.images[j].width),
                    int(dataset.images[j].height),
                )
                for j in imgs_p
            ]
            n_done_p = 0
            for j_done, items_j in cpu_mp_pool.imap_unordered(verify_img_tier0b_worker, img_tasks, chunksize=1):
                n_done_p += len(items_j)
                for qi, res in items_j:
                    ver_res[qi][j_done] = res
                if time.time() - t_start > cfg.align_deadline_s():
                    mp_timed_out = True
                    break
            return n_done_p

        lazy_full_th = os.environ.get("ZM_T0B_LAZY_FULL", "0").strip().lower() not in ("0", "false", "no", "off")
        half_ecc_th = os.environ.get("ZM_T0B_HALF_ECC", "0").strip().lower() not in ("0", "false", "no", "off")

        def _proc_img(j: int) -> tuple[int, list[tuple[int, dict[str, object]]]]:
            if time.time() - t_start > cfg.align_deadline_s():
                return j, []
            qs_j = jobs_map[j]
            im_j = dataset.images[j]
            out_pre: list[tuple[int, dict[str, object]]] = []
            surv_qs = qs_j
            if (
                half_ecc_th
                and qs_j
                and im_j.width >= 1024
                and im_j.height >= 1024
                and not is_rgb_cached(im_j.path)
                and all(float(pk_xy_s[qi, j, 0, 2]) >= 240.0 and float(pk_sc[qi, j, 0]) < 0.85 for qi in qs_j)
            ):
                rgb_h, _, _ = read_rgb_half(im_j.path, im_j.width, im_j.height)
                if rgb_h is not None and rgb_h.size > 0 and rgb_h.shape[1] < im_j.width:
                    hh, wh = rgb_h.shape[:2]
                    sxh = float(wh) / float(im_j.width)
                    syh = float(hh) / float(im_j.height)
                    sh_avg = 0.5 * (sxh + syh)
                    surv_qs = []
                    for qi in qs_j:
                        thrh = 0.24 if q_tpls[qi][0] else 0.30
                        kept_h = False
                        for kp in range(pk_xy_s.shape[2]):
                            cxp, cyp, scp, angp = map(float, pk_xy_s[qi, j, kp])
                            if scp <= 0.0:
                                continue
                            cch = _coarse_snap_small(rgb_h, cxp * sxh, cyp * syh, scp * sh_avg, angp, q_tpls[qi], thrh)
                            if cch >= thrh:
                                kept_h = True
                                break
                        if kept_h:
                            surv_qs.append(qi)
                        else:
                            out_pre.append((qi, _empty_ver()))
                    if not surv_qs:
                        return j, out_pre
            elif (
                lazy_full_th
                and qs_j
                and im_j.width >= 1024
                and im_j.height >= 1024
                and not is_rgb_cached(im_j.path)
                and all(float(pk_xy_s[qi, j, 0, 2]) >= 240.0 and float(pk_sc[qi, j, 0]) < 0.78 for qi in qs_j)
            ):
                rgb_q4 = _read_reduced_4_fast(im_j.path)
                if rgb_q4 is not None and rgb_q4.size > 0:
                    h4, w4 = rgb_q4.shape[:2]
                    sx4 = float(w4) / float(im_j.width)
                    sy4 = float(h4) / float(im_j.height)
                    s4_avg = 0.5 * (sx4 + sy4)
                    surv_qs = []
                    for qi in qs_j:
                        cx0, cy0, sc0, ang0 = map(float, pk_xy_s[qi, j, 0])
                        thr4 = 0.24 if q_tpls[qi][0] else 0.30
                        cc4 = _coarse_snap_small(rgb_q4, cx0 * sx4, cy0 * sy4, sc0 * s4_avg, ang0, q_tpls[qi], thr4)
                        if cc4 >= thr4:
                            surv_qs.append(qi)
                        else:
                            out_pre.append((qi, _empty_ver()))
                    if not surv_qs:
                        return j, out_pre
            rgb = read_rgb(im_j.path)
            if rgb is None or rgb.size == 0:
                return j, out_pre
            if len(surv_qs) <= 2:
                return j, out_pre + [_verify_one_pair(rgb, j, qi) for qi in surv_qs]
            futs_q = [cpu_pool_obj.submit(_verify_one_pair, rgb, j, qi) for qi in surv_qs]
            return j, out_pre + [f.result() for f in futs_q]

        n_done_p = 0
        with ThreadPoolExecutor(max_workers=img_par_w) as img_pool:
            futs_img = [img_pool.submit(_proc_img, j) for j in imgs_p]
            for fut in as_completed(futs_img):
                j_done, items_j = fut.result()
                n_done_p += len(items_j)
                for qi, res in items_j:
                    ver_res[qi][j_done] = res
        return n_done_p

    try:
        if t0_cuda_stream is not None:
            t0_stream_ctx = torch.cuda.stream(t0_cuda_stream)
            t0_stream_ctx.__enter__()
        if frac_hi_384 < 0.15:
            gpu_smalls8_batches.clear()
            probe_n = min(ni_cnt, max(48, ni_cnt // 4))
            probe_step_j = max(1, ni_cnt // probe_n)
            probe_js = list(range(0, ni_cnt, probe_step_j))[:probe_n]
            probe_qs = list(range(0, np_cnt, max(1, np_cnt // 64)))[:64]
            def _decode_s4_gpu_or_cpu(idx_list: list[int]) -> list[np.ndarray | None]:
                if use_gpu_s8_flag and device.type == "cuda" and idx_list:
                    from .t0_native.gjpeg_rgb_cuda import decode_batch_420_gpu_rgb4
                    out_s4: list[np.ndarray | None] = [None] * len(idx_list)
                    with ThreadPoolExecutor(max_workers=io_w) as _p4:
                        for s_b in range(0, len(idx_list), 32):
                            sub_j = idx_list[s_b : s_b + 32]
                            raw_b: list[bytes | None] = []
                            need_read = [jj for jj in sub_j if jj not in raw_bytes_cache]
                            if need_read:
                                rd = list(_p4.map(_read_raw_cached, need_read))
                                rd_m = dict(zip(need_read, rd))
                            else:
                                rd_m = {}
                            for jj in sub_j:
                                raw_b.append(raw_bytes_cache[jj] if jj in raw_bytes_cache else rd_m.get(jj))
                            dec_b = decode_batch_420_gpu_rgb4(
                                raw_b, device, hdr_cache=jpeg_hdr_cache, cache_keys=sub_j,
                                pin_holder=pin_holder, return_gpu=False,
                            )
                            assert isinstance(dec_b, list)
                            fb_l = [li for li, arr in enumerate(dec_b) if arr is None]
                            if fb_l:
                                fb_imgs = list(_p4.map(lambda li: _read_reduced(img_paths[sub_j[li]], 4), fb_l))
                                for li, arr in zip(fb_l, fb_imgs):
                                    dec_b[li] = arr
                            for li, arr in enumerate(dec_b):
                                out_s4[s_b + li] = arr
                    return out_s4
                with ThreadPoolExecutor(max_workers=io_w) as _p4:
                    return list(_p4.map(lambda jj: _read_reduced(img_paths[jj], 4), idx_list))

            probe_s4 = _decode_s4_gpu_or_cpu(probe_js)
            probe_dims = [img_dims[j] for j in probe_js]
            t_probe = _build_templates_dual(patch_imgs, probe_qs, k=16, angles=(0.0,), device=device, w_raw=w_raw)
            sc_p, _, _ = _scan_zncc_dual(
                probe_s4, probe_dims, t_probe, len(probe_qs), (0.0,), k=16, scales_px=(128.0,), device=device, stride=1
            )
            del probe_s4, t_probe
            frac_hi_128 = float((sc_p.max(axis=1) >= 0.84).mean())
            if frac_hi_128 < 0.10:
                del smalls8
                maybe_empty_cache(device)
                log_fn(
                    f"[tier0] fast-abort (f384={frac_hi_384:.2f}, f128p={frac_hi_128:.2f}) "
                    f"in {time.perf_counter() - t0:.2f}s"
                )
                return Tier0Result({}, list(range(np_cnt)), None, None, None, None, True)
            smalls4 = _decode_s4_gpu_or_cpu(list(range(ni_cnt)))
            t_128 = _build_templates_dual(patch_imgs, list(range(np_cnt)), k=16, angles=(0.0,), device=device, w_raw=w_raw)
            _, xy128, sc128 = _scan_zncc_dual(
                smalls4, img_dims, t_128, np_cnt, (0.0,), k=16, scales_px=(128.0,), device=device, stride=1
            )
            del t_128
            smalls_pf: list[np.ndarray | None] | None = smalls4
            del smalls8
            if device.type == "cuda" and np_cnt > 0:
                m_sc_g, m_xy_g = _merge_peaks_nms_gpu(
                    torch.from_numpy(pk_sc).to(device),
                    torch.from_numpy(pk_xy_s).to(device),
                    torch.from_numpy(sc128).to(device),
                    torch.from_numpy(xy128).to(device),
                )
                pk_sc = m_sc_g.cpu().numpy()
                pk_xy_s = m_xy_g.cpu().numpy()
                scores = pk_sc[:, :, 0].copy()
                del m_sc_g, m_xy_g
            else:
                for qi in range(np_cnt):
                    m_sc, m_xy = _merge_peaks_nms(pk_sc[qi], pk_xy_s[qi], sc128[qi], xy128[qi])
                    pk_sc[qi] = m_sc
                    pk_xy_s[qi] = m_xy
                    scores[qi] = m_sc[:, 0]
            maybe_empty_cache(device)
            if on_tier0a_done is not None:
                on_tier0a_done()
            if on_tier0a2_done is not None:
                on_tier0a2_done()
            t_0a = time.perf_counter() - t0
            patch_128, q_photo, q_tpls = _ensure_q_prep()
        elif use_twophase:
            smalls_pf = smalls8
            if keep_smalls8_flag:
                smalls8_keep = smalls8
            if on_tier0a_done is not None:
                on_tier0a_done()
            patch_128, q_photo, q_tpls = _ensure_q_prep()
            t_0b1_start = time.perf_counter()
            if ni_cnt >= 3:
                top_idx_p1 = np.argpartition(-scores, 2, axis=1)[:, :3]
                top_sc_p1 = np.take_along_axis(scores, top_idx_p1, axis=1)
                ord_top_p1 = np.argsort(-top_sc_p1, axis=1)
                top_js_p1 = np.take_along_axis(top_idx_p1, ord_top_p1, axis=1)
            else:
                top_js_p1 = np.argsort(-scores, axis=1, kind="stable")
            p1_burst_exact = os.environ.get("ZM_T0_P1_BURST_EXACT", "1").strip().lower() not in ("0", "false", "no", "off")
            p1_jobs_e: dict[int, list[int]] = defaultdict(list)
            p1_list_e: dict[int, list[int]] = {}
            for qi in range(np_cnt):
                j0_q = int(top_js_p1[qi, 0])
                s0_q = float(scores[qi, j0_q])
                if s0_q < 0.80:
                    continue
                j1_q = int(top_js_p1[qi, 1]) if ni_cnt >= 2 else j0_q
                s1_q = float(scores[qi, j1_q]) if ni_cnt >= 2 else -1.0
                gap_q = s0_q - s1_q
                intra_q = s0_q - (float(pk_sc[qi, j0_q, 1]) if pk_sc.shape[2] >= 2 else -1e9)
                if p1_single_fast and gap_q >= 0.12 and intra_q >= 0.08:
                    p1_js_q = [j0_q]
                elif p1_burst_exact and s0_q >= 0.80 and intra_q >= 0.08:
                    if gap_q >= 0.015 or j1_q == j0_q:
                        p1_js_q = [j0_q]
                    else:
                        p1_js_q = [j0_q, j1_q]
                elif s0_q >= 0.90 and gap_q >= 0.06 and intra_q >= 0.08:
                    p1_js_q = [j0_q] if j1_q == j0_q else [j0_q, j1_q]
                elif (not p1_single_fast) and gap_q >= 0.12 and intra_q >= 0.08:
                    p1_js_q = [int(x) for x in top_js_p1[qi, : min(ni_cnt, 3)]]
                else:
                    continue
                p1_list_e[qi] = p1_js_q
                for jj_e in p1_js_q:
                    p1_jobs_e[jj_e].append(qi)
            p2_thr = float(os.environ.get("ZM_T0_P2_THR", "0.955"))
            ang_ext = (0.0, -7.0, 7.0, 90.0, 180.0, 270.0)
            p2_stride = max(1, int(os.environ.get("ZM_T0_P2_STRIDE", "1")))
            p2_overlap = os.environ.get("ZM_T0_OVERLAP", "1").strip().lower() not in ("0", "false", "no", "off")
            p2_early_qs = [i for i in range(np_cnt) if i not in p1_list_e and float(top1_p1[i]) < p2_thr] if p2_overlap else []

            def _apply_p2_scan(q_subset: list[int], sc_sub: torch.Tensor, xy_sub: torch.Tensor) -> None:
                rem_arr = np.asarray(q_subset, dtype=np.int64)
                old_pk0_sc = pk_sc[rem_arr, :, 0]
                merged_sc, merged_xy = _merge_peaks_nms_gpu(
                    torch.from_numpy(pk_sc[rem_arr]).to(device),
                    torch.from_numpy(pk_xy_s[rem_arr]).to(device),
                    sc_sub,
                    xy_sub,
                )
                pk_sc[rem_arr] = merged_sc.cpu().numpy()
                pk_xy_s[rem_arr] = merged_xy.cpu().numpy()
                scores[rem_arr] = pk_sc[rem_arr, :, 0]
                for k_i, qi_m in enumerate(q_subset):
                    if qi_m in ver_res:
                        for jj_v in list(ver_res[qi_m].keys()):
                            if float(pk_sc[qi_m, jj_v, 0]) > float(old_pk0_sc[k_i, jj_v]) + 1e-4:
                                del ver_res[qi_m][jj_v]

            early_scan_res: tuple[torch.Tensor, torch.Tensor] | None = None
            p2_im4_cache: dict[tuple[int, float], torch.Tensor] = {}
            p2_im4_budget = [4096 * 1024 * 1024 if high_vram_t0 else 1400 * 1024 * 1024]
            if p2_early_qs and p1_jobs_e:
                if use_gpu_jpeg_flag and get_gjpeg_kernels(device) is not None:
                    # Prefetch raw compressed JPEG bytes of Wave 1 on CPU while GPU runs early Pass 2 scan,
                    # then run GPU-batched ROI decode + ThreadPool verify with zero GPU contention.
                    pref_futs = [cpu_pool.submit(_read_raw_cached, jj) for jj in p1_jobs_e]
                    t_ext_e = _build_templates_dual(patch_imgs, p2_early_qs, k=16, angles=ang_ext, device=device, w_raw=w_raw)
                    early_scan_res = _scan_peaks(
                        smalls8,
                        img_dims,
                        t_ext_e,
                        len(p2_early_qs),
                        ang_ext,
                        k=16,
                        scales_px=(324.0, 384.0, 444.0),
                        device=device,
                        stride=p2_stride,
                        skip_zero_scale=384.0,
                        gpu_batches=gpu_smalls8_batches or None,
                        im4_cache=p2_im4_cache,
                        im4_cache_budget=p2_im4_budget,
                    )
                    del t_ext_e
                    for pf in pref_futs:
                        pf.result()
                    n_pairs_ver += _run_ver_pass(p1_jobs_e, cpu_pool)
                else:
                    p1_box: list[object] = [0, None]

                    def _run_p1_bg() -> None:
                        try:
                            p1_box[0] = _run_ver_pass(p1_jobs_e, cpu_pool)
                        except Exception as exc:
                            p1_box[1] = exc

                    p1_thr = threading.Thread(target=_run_p1_bg, daemon=True)
                    p1_thr.start()
                    try:
                        t_ext_e = _build_templates_dual(patch_imgs, p2_early_qs, k=16, angles=ang_ext, device=device, w_raw=w_raw)
                        early_scan_res = _scan_peaks(
                            smalls8,
                            img_dims,
                            t_ext_e,
                            len(p2_early_qs),
                            ang_ext,
                            k=16,
                            scales_px=(324.0, 384.0, 444.0),
                            device=device,
                            stride=p2_stride,
                            skip_zero_scale=384.0,
                            gpu_batches=gpu_smalls8_batches or None,
                            im4_cache=p2_im4_cache,
                            im4_cache_budget=p2_im4_budget,
                        )
                        del t_ext_e
                        if high_vram_t0 and on_tier0a2_done is not None:
                            on_tier0a2_done()
                    finally:
                        p1_thr.join()
                    if p1_box[1] is not None:
                        raise p1_box[1]
                    n_pairs_ver += int(p1_box[0])
            else:
                if high_vram_t0 and on_tier0a2_done is not None:
                    on_tier0a2_done()
                n_pairs_ver += _run_ver_pass(p1_jobs_e, cpu_pool)
            t_0b1 = time.perf_counter() - t_0b1_start

            for qi, p1_js in p1_list_e.items():
                if qi not in ver_res or not all(jj in ver_res[qi] for jj in p1_js):
                    continue
                ranked_p1 = _score_tier0b_group(patch_128[qi], ver_res[qi], burst_ecc_dz=burst_ecc_dz)
                if not ranked_p1:
                    continue
                _, j0_p1, r0_p1 = ranked_p1[0]
                j_top_raw = int(top_js_p1[qi, 0])
                hp0_p1 = max(float(r0_p1["ecc_hp"]), float(r0_p1["direct_hp"]) if bool(r0_p1["direct_valid"]) else 0.0)
                hp1_p1 = (
                    max(
                        float(ranked_p1[1][2]["ecc_hp"]),
                        float(ranked_p1[1][2]["direct_hp"]) if bool(ranked_p1[1][2]["direct_valid"]) else 0.0,
                    )
                    if len(ranked_p1) >= 2
                    else 0.0
                )
                raw_l1_p1 = float(r0_p1["raw_l1"])
                min_blk_p1 = float(r0_p1["min_blk_hp"])
                l1_second_p1 = float(ranked_p1[1][2]["raw_l1"]) if len(ranked_p1) >= 2 else 999.0
                intra_gap_win = float(scores[qi, j0_p1]) - (float(pk_sc[qi, j0_p1, 1]) if pk_sc.shape[2] >= 2 else -1e9)
                lock_early_exact = (
                    p1_burst_exact
                    and bool(r0_p1["direct_valid"])
                    and intra_gap_win >= 0.08
                    and (
                        (
                            len(ranked_p1) == 1
                            and hp0_p1 >= 0.990
                            and raw_l1_p1 <= 1.2
                            and min_blk_p1 >= 0.90
                            and float(r0_p1["valid_mask"]) >= 0.92
                        )
                        or (
                            len(ranked_p1) >= 2
                            and hp0_p1 >= 0.985
                            and raw_l1_p1 <= 1.5
                            and min_blk_p1 >= 0.88
                            and float(r0_p1["valid_mask"]) >= 0.90
                            and hp1_p1 <= hp0_p1 - 0.025
                            and raw_l1_p1 <= l1_second_p1 - 1.5
                        )
                    )
                )
                if lock_early_exact:
                    p1_locked_qs.add(qi)
                    p1_ranked_cache[qi] = ranked_p1
                    q_edge_gap[qi] = 0.25
                    continue
                if j0_p1 != j_top_raw:
                    continue
                if hp1_p1 >= 0.40:
                    continue
                if float(r0_p1["valid_mask"]) < 0.82:
                    continue
                seen_p1 = set(ver_res[qi].keys())
                s_top_p1 = float(scores[qi, j_top_raw])
                unver_p1 = -1.0
                for j_cand in top_js_p1[qi]:
                    ju = int(j_cand)
                    if ju not in seen_p1:
                        unver_p1 = float(scores[qi, ju])
                        break
                if unver_p1 < -0.5 and ni_cnt > len(seen_p1):
                    ord_qi = np.argsort(-scores[qi], kind="stable")
                    for ju_a in ord_qi:
                        ju = int(ju_a)
                        if ju not in seen_p1:
                            unver_p1 = float(scores[qi, ju])
                            break
                egap_p1 = s_top_p1 - unver_p1
                intra_gap_p1 = s_top_p1 - (float(pk_sc[qi, j_top_raw, 1]) if pk_sc.shape[2] >= 2 else -1e9)
                lock_early = (
                    (hp0_p1 >= 0.996 and raw_l1_p1 <= 0.8 and egap_p1 >= 0.12 and intra_gap_p1 >= 0.05)
                    or (
                        egap_p1 >= 0.12
                        and intra_gap_p1 >= 0.08
                        and hp0_p1 >= 0.955
                        and min_blk_p1 >= 0.78
                        and raw_l1_p1 <= 3.0
                    )
                    or (
                        egap_p1 >= 0.18
                        and intra_gap_p1 >= 0.08
                        and hp0_p1 >= 0.93
                        and min_blk_p1 >= 0.75
                        and raw_l1_p1 <= 3.5
                    )
                )
                if lock_early:
                    p1_locked_qs.add(qi)
                    p1_ranked_cache[qi] = ranked_p1
                    q_edge_gap[qi] = max(egap_p1, 0.18)

            t_0a2_start = time.perf_counter()
            if early_scan_res is not None:
                _apply_p2_scan(p2_early_qs, *early_scan_res)
                early_scan_res = None
                early_set = set(p2_early_qs)
                rem_qs = [i for i in range(np_cnt) if i not in p1_locked_qs and i not in early_set and float(top1_p1[i]) < p2_thr]
                n_p2_qs = len(p2_early_qs) + len(rem_qs)
            else:
                rem_qs = [i for i in range(np_cnt) if i not in p1_locked_qs and float(top1_p1[i]) < p2_thr]
                n_p2_qs = len(rem_qs)
            if rem_qs:
                t_ext = _build_templates_dual(patch_imgs, rem_qs, k=16, angles=ang_ext, device=device, w_raw=w_raw)
                late_scan_res = _scan_peaks(
                    smalls8,
                    img_dims,
                    t_ext,
                    len(rem_qs),
                    ang_ext,
                    k=16,
                    scales_px=(324.0, 384.0, 444.0),
                    device=device,
                    stride=p2_stride,
                    skip_zero_scale=384.0,
                    gpu_batches=gpu_smalls8_batches or None,
                    im4_cache=p2_im4_cache if p2_im4_cache else None,
                    im4_cache_budget=p2_im4_budget,
                )
                del t_ext
                _apply_p2_scan(rem_qs, *late_scan_res)
                del late_scan_res
            p2_im4_cache.clear()
            t_0a2 = time.perf_counter() - t_0a2_start
            t_0a = t_0a1 + t_0a2
            maybe_empty_cache(device)
            if on_tier0a2_done is not None:
                on_tier0a2_done()
        else:
            smalls_pf = smalls8
            if keep_smalls8_flag:
                smalls8_keep = smalls8
            p2_thr = float(os.environ.get("ZM_T0_P2_THR", "0.955"))
            if ni_cnt >= 2:
                part2 = np.partition(scores, -2, axis=1)
                top2_p1 = part2[:, -2]
            else:
                top2_p1 = np.full((np_cnt,), -1.0, dtype=np.float32)
            p2_skip_raw = os.environ.get("ZM_T0_P2_SKIP_GAP", "1").strip().lower()
            p2_skip_mode = 0 if p2_skip_raw in ("0", "false", "no", "off") else (2 if p2_skip_raw in ("2", "intra", "safe") else 1)
            p2_gap_min = float(os.environ.get("ZM_T0_P2_GAP_MIN", "0.925" if p2_skip_mode == 2 else "0.91"))
            best_j_p1 = np.argmax(scores, axis=1)
            rem_qs = []
            for i in range(np_cnt):
                t1_i = float(top1_p1[i])
                if t1_i >= p2_thr:
                    continue
                if p2_skip_mode == 1 and t1_i >= p2_gap_min and (t1_i - float(top2_p1[i])) >= 0.08:
                    continue
                if p2_skip_mode == 2 and t1_i >= p2_gap_min and (t1_i - float(top2_p1[i])) >= 0.08:
                    bj_i = int(best_j_p1[i])
                    intra_pk2 = float(pk_sc[i, bj_i, 1]) if pk_sc.shape[2] >= 2 else -1e9
                    if (t1_i - intra_pk2) >= 0.08:
                        continue
                rem_qs.append(i)
            n_p2_qs = len(rem_qs)
            t_0a2_start = time.perf_counter()
            if rem_qs:
                ang_ext = (0.0, -7.0, 7.0, 90.0, 180.0, 270.0)
                t_ext = _build_templates_dual(patch_imgs, rem_qs, k=16, angles=ang_ext, device=device, w_raw=w_raw)
                p2_stride = max(1, int(os.environ.get("ZM_T0_P2_STRIDE", "1")))
                _, xy2, sc2 = _scan_zncc_dual(
                    smalls8,
                    img_dims,
                    t_ext,
                    len(rem_qs),
                    ang_ext,
                    k=16,
                    scales_px=(324.0, 384.0, 444.0),
                    device=device,
                    stride=p2_stride,
                    skip_zero_scale=384.0,
                    gpu_batches=gpu_smalls8_batches or None,
                )
                del t_ext
                if not persist_t0:
                    gpu_smalls8_batches.clear()
                if device.type == "cuda" and rem_qs:
                    rem_arr = np.asarray(rem_qs, dtype=np.int64)
                    m_sc_g, m_xy_g = _merge_peaks_nms_gpu(
                        torch.from_numpy(pk_sc[rem_arr]).to(device),
                        torch.from_numpy(pk_xy_s[rem_arr]).to(device),
                        torch.from_numpy(sc2).to(device),
                        torch.from_numpy(xy2).to(device),
                    )
                    m_sc_np = m_sc_g.cpu().numpy()
                    m_xy_np = m_xy_g.cpu().numpy()
                    pk_sc[rem_arr] = m_sc_np
                    pk_xy_s[rem_arr] = m_xy_np
                    scores[rem_arr] = m_sc_np[:, :, 0]
                    del m_sc_g, m_xy_g
                else:
                    for k_i, qi in enumerate(rem_qs):
                        m_sc, m_xy = _merge_peaks_nms(pk_sc[qi], pk_xy_s[qi], sc2[k_i], xy2[k_i])
                        pk_sc[qi] = m_sc
                        pk_xy_s[qi] = m_xy
                        scores[qi] = m_sc[:, 0]
            t_0a2 = time.perf_counter() - t_0a2_start
            if not persist_t0:
                gpu_smalls8_batches.clear()
            maybe_empty_cache(device)
            if on_tier0a_done is not None:
                on_tier0a_done()
            if on_tier0a2_done is not None:
                on_tier0a2_done()
            t_0a = time.perf_counter() - t0
            patch_128, q_photo, q_tpls = _ensure_q_prep()

        cal_scores, order_cal, order_raw = _compute_cal_orders(scores)

        t_0b_start = time.perf_counter()
        cand_jobs: dict[int, list[int]] = defaultdict(list)
        q_cand_list: dict[int, list[int]] = {}
        max_cand = int(os.environ.get("ZM_T0_MAX_CAND", "32"))
        cand_band = float(os.environ.get("ZM_T0_BAND", "0.18"))

        for i in range(np_cnt):
            if i in p1_locked_qs:
                continue
            s_top = float(scores[i, int(order_raw[i, 0])])
            if s_top < 0.56:
                continue
            thr = max(0.45, s_top - cand_band)
            js: list[int] = []
            seen_c: set[int] = set()
            for r in range(min(ni_cnt, max_cand)):
                jj = int(order_cal[i, r])
                if jj not in seen_c and (len(js) < 4 or float(scores[i, jj]) >= thr):
                    seen_c.add(jj)
                    js.append(jj)
                jj2 = int(order_raw[i, r])
                if jj2 not in seen_c and len(js) < max_cand and float(scores[i, jj2]) >= thr:
                    seen_c.add(jj2)
                    js.append(jj2)
                if len(js) >= max_cand:
                    break
            unver_max = max(
                (float(scores[i, int(order_raw[i, r])]) for r in range(ni_cnt) if int(order_raw[i, r]) not in seen_c),
                default=-1.0,
            )
            q_edge_gap[i] = s_top - unver_max
            q_cand_list[i] = js
            for jj in js:
                cand_jobs[jj].append(i)

        p1_jobs: dict[int, list[int]] = defaultdict(list)
        p1_list_by_q: dict[int, list[int]] = {}
        p1_single_post: set[int] = set()
        for qi, js_q in q_cand_list.items():
            j0_r = int(order_raw[qi, 0])
            s0_r = float(scores[qi, j0_r])
            s1_r = float(scores[qi, int(order_raw[qi, 1])]) if ni_cnt >= 2 else -1.0
            intra_r = s0_r - (float(pk_sc[qi, j0_r, 1]) if pk_sc.shape[2] >= 2 else -1e9)
            if p1_single_fast and use_twophase and s0_r >= 0.84 and (s0_r - s1_r) >= 0.14 and intra_r >= 0.08:
                p1_js = [j0_r]
                p1_single_post.add(qi)
            else:
                p1_js = []
                seen_p1_b: set[int] = set()
                for jj in (
                    j0_r,
                    int(order_raw[qi, 1]) if ni_cnt >= 2 else j0_r,
                    int(order_cal[qi, 0]),
                ):
                    if jj not in seen_p1_b:
                        seen_p1_b.add(jj)
                        p1_js.append(jj)
                for jj in js_q:
                    if len(p1_js) >= p1_k_lim:
                        break
                    if jj not in seen_p1_b:
                        seen_p1_b.add(jj)
                        p1_js.append(jj)
            p1_list_by_q[qi] = p1_js
            done_q0 = ver_res.get(qi, {})
            for jj in p1_js:
                if jj not in done_q0:
                    p1_jobs[jj].append(qi)

        if not use_p1_fastlock:
            smalls_pf = None
            n_pairs_ver += _run_ver_pass(cand_jobs, cpu_pool)
        else:
            n_pairs_ver += _run_ver_pass(p1_jobs, cpu_pool, prefer_cached=use_twophase)
            for qi, js_q in q_cand_list.items():
                if qi not in ver_res:
                    continue
                p1_js = p1_list_by_q.get(qi, [])
                if not p1_js or not all(jj in ver_res[qi] for jj in p1_js):
                    continue
                ranked_p1 = _score_tier0b_group(patch_128[qi], ver_res[qi], burst_ecc_dz=burst_ecc_dz)
                if not ranked_p1:
                    continue
                _, j0_p1, r0_p1 = ranked_p1[0]
                hp0_p1 = max(float(r0_p1["ecc_hp"]), float(r0_p1["direct_hp"]) if bool(r0_p1["direct_valid"]) else 0.0)
                hp1_p1 = (
                    max(
                        float(ranked_p1[1][2]["ecc_hp"]),
                        float(ranked_p1[1][2]["direct_hp"]) if bool(ranked_p1[1][2]["direct_valid"]) else 0.0,
                    )
                    if len(ranked_p1) >= 2
                    else 0.0
                )
                hp2_p1 = (
                    max(
                        float(ranked_p1[2][2]["ecc_hp"]),
                        float(ranked_p1[2][2]["direct_hp"]) if bool(ranked_p1[2][2]["direct_valid"]) else 0.0,
                    )
                    if len(ranked_p1) >= 3
                    else 0.0
                )
                seen_p1 = set(ver_res[qi].keys())
                s_top_p1 = float(scores[qi, int(order_raw[qi, 0])])
                unver_p1 = -1.0
                for r_u in range(ni_cnt):
                    ju = int(order_raw[qi, r_u])
                    if ju not in seen_p1:
                        unver_p1 = float(scores[qi, ju])
                        break
                egap_p1 = s_top_p1 - unver_p1
                edge_ok_p1 = (
                    (egap_p1 >= 0.18)
                    or (hp0_p1 >= 0.996 and float(r0_p1["raw_l1"]) <= 0.8 and hp1_p1 < 0.50)
                    or (
                        qi in p1_single_post
                        and j0_p1 == int(order_raw[qi, 0])
                        and egap_p1 >= 0.14
                        and hp0_p1 >= 0.955
                        and float(r0_p1["min_blk_hp"]) >= 0.78
                        and float(r0_p1["raw_l1"]) <= 3.5
                    )
                    or (
                        j0_p1 == int(order_raw[qi, 0])
                        and len(p1_js) >= 3
                        and egap_p1 >= 0.12
                        and hp0_p1 >= 0.975
                        and float(r0_p1["min_blk_hp"]) >= 0.82
                        and float(r0_p1["raw_l1"]) <= 2.5
                        and hp1_p1 < 0.40
                        and hp2_p1 < 0.40
                    )
                    or (
                        p1_expand
                        and j0_p1 == int(order_raw[qi, 0])
                        and len(p1_js) >= 4
                        and egap_p1 >= 0.10
                        and hp0_p1 >= 0.955
                        and float(r0_p1["min_blk_hp"]) >= 0.80
                        and float(r0_p1["raw_l1"]) <= 3.5
                        and hp1_p1 < 0.40
                        and hp2_p1 < 0.40
                    )
                )
                l1_second_b = float(ranked_p1[1][2]["raw_l1"]) if len(ranked_p1) >= 2 else 999.0
                p1_be_on = os.environ.get("ZM_T0_P1_BURST_EXACT", "1").strip().lower() not in ("0", "false", "no", "off")
                # Rotated peaks only arrive after the second scan.
                lock_early_exact = (
                    p1_be_on and bool(r0_p1["direct_valid"])
                    and float(pk_xy_s[qi, j0_p1, 0, 3]) in (90., 180., 270.)
                    and float(r0_p1["scale"]) == 384.0
                    and hp0_p1 >= 0.985 and float(r0_p1["raw_l1"]) <= 1.5
                    and float(r0_p1["min_blk_hp"]) >= 0.88 and egap_p1 >= 0.08
                )
                lock_p1_exact = lock_early_exact or p1_be_on and (
                    (
                        bool(r0_p1["direct_valid"])
                        and hp0_p1 >= 0.985
                        and float(r0_p1["raw_l1"]) <= 1.5
                        and float(r0_p1["min_blk_hp"]) >= 0.88
                        and float(r0_p1["valid_mask"]) >= 0.90
                        and hp1_p1 <= hp0_p1 - 0.025
                        and (len(ranked_p1) < 2 or float(r0_p1["raw_l1"]) <= l1_second_b - 1.5)
                    )
                    or (
                        len(ranked_p1) >= 2
                        and hp0_p1 >= 0.970
                        and float(r0_p1["min_blk_hp"]) >= 0.88
                        and float(r0_p1["valid_mask"]) >= 0.90
                        and hp1_p1 <= hp0_p1 - 0.08
                    )
                )
                if lock_p1_exact or (
                    edge_ok_p1
                    and hp0_p1 >= 0.88
                    and float(r0_p1["min_blk_hp"]) >= 0.65
                    and float(r0_p1["valid_mask"]) >= 0.80
                    and hp1_p1 <= hp0_p1 - 0.12
                ):
                    p1_locked_qs.add(qi)
                    p1_ranked_cache[qi] = ranked_p1
                    q_edge_gap[qi] = max(egap_p1, 0.25 if lock_p1_exact else 0.18)
            p2_raw: list[tuple[int, int, int]] = []
            for qi, js_q in q_cand_list.items():
                if qi in p1_locked_qs:
                    continue
                done_q = ver_res.get(qi, {})
                for rk_q, jj in enumerate(js_q):
                    if jj not in done_q:
                        p2_raw.append((qi, jj, rk_q))
            p2_jobs: dict[int, list[int]] = defaultdict(list)
            if not mp_timed_out and time.time() - t_start <= cfg.align_deadline_s():
                pf_raw = os.environ.get("ZM_T0_P2_PREFILTER", "1").strip().lower()
                pf_mode = 0 if pf_raw in ("0", "false", "no", "off", "") else (2 if pf_raw in ("2", "safe") else 1)
                if p2_raw and smalls_pf is not None and pf_mode > 0:
                    gpu_pf_done = False
                    if (
                        device.type == "cuda"
                        and use_gpu_jpeg_flag
                        and gpu_smalls8_batches
                        and smalls_pf is smalls8
                    ):
                        check_pairs: list[tuple[int, int]] = []
                        for qi_f, jj_f, rk_f in p2_raw:
                            if (pf_mode == 2 and rk_f < 4) or float(pk_sc[qi_f, jj_f, 0]) >= 0.78:
                                p2_jobs[jj_f].append(qi_f)
                            else:
                                check_pairs.append((qi_f, jj_f))
                        if check_pairs:
                            qb_pf = _ensure_gpu_qbank(cpu_pool)
                            gpu_s8_map = {
                                jj_b: t_b[li_b]
                                for _, b_js_b, t_b in gpu_smalls8_batches
                                for li_b, jj_b in enumerate(b_js_b)
                            }
                            cc_arr = run_coarse_snap_small_gpu(gpu_s8_map, img_dims, qb_pf, check_pairs, pk_xy_s)
                            if cc_arr is not None:
                                for (qi_f, jj_f), cc_v in zip(check_pairs, cc_arr):
                                    thr_pf = 0.18 if q_tpls[qi_f][0] else 0.22
                                    if float(cc_v) >= thr_pf:
                                        p2_jobs[jj_f].append(qi_f)
                                    else:
                                        ver_res[qi_f][jj_f] = _empty_ver()
                                gpu_pf_done = True
                            else:
                                p2_jobs.clear()
                        else:
                            gpu_pf_done = True
                    if not gpu_pf_done:
                        def _pf_one(pair_ij: tuple[int, int, int]) -> tuple[int, int, bool]:
                            qi_f, jj_f, rk_f = pair_ij
                            if pf_mode == 2 and rk_f < 4:
                                return qi_f, jj_f, True
                            s_p0 = float(pk_sc[qi_f, jj_f, 0])
                            if s_p0 >= 0.78:
                                return qi_f, jj_f, True
                            rgb_s = smalls_pf[jj_f]
                            if rgb_s is None or rgb_s.size == 0:
                                return qi_f, jj_f, True
                            w_o, h_o = img_dims[jj_f]
                            hs, ws = rgb_s.shape[:2]
                            sx_s = float(ws) / float(max(1, w_o))
                            sy_s = float(hs) / float(max(1, h_o))
                            s_avg = 0.5 * (sx_s + sy_s)
                            cx_f, cy_f, sc_f, ang_f = map(float, pk_xy_s[qi_f, jj_f, 0])
                            thr_pf = 0.18 if q_tpls[qi_f][0] else 0.22
                            best_cc = _coarse_snap_small(
                                rgb_s, cx_f * sx_s, cy_f * sy_s, sc_f * s_avg, ang_f, q_tpls[qi_f], thr_pf
                            )
                            return qi_f, jj_f, best_cc >= thr_pf

                        for qi_f, jj_f, keep_f in cpu_pool.map(_pf_one, p2_raw):
                            if keep_f:
                                p2_jobs[jj_f].append(qi_f)
                            else:
                                ver_res[qi_f][jj_f] = _empty_ver()
                else:
                    for qi_f, jj_f, _ in p2_raw:
                        p2_jobs[jj_f].append(qi_f)
                smalls_pf = None
                n_pairs_ver += _run_ver_pass(p2_jobs, cpu_pool, prefer_cached=True)
            else:
                smalls_pf = None
        t_0b2 = time.perf_counter() - t_0b_start
        need_final_score = [i for i in range(np_cnt) if i in ver_res and i not in p1_ranked_cache]
        if need_final_score:
            final_ranked_list = list(
                cpu_pool.map(
                    lambda qi_s: (qi_s, _score_tier0b_group(patch_128[qi_s], ver_res[qi_s], burst_ecc_dz=burst_ecc_dz)),
                    need_final_score,
                )
            )
            for qi_s, rnk_s in final_ranked_list:
                final_ranked_map[qi_s] = rnk_s
        for qi_s, rnk_s in p1_ranked_cache.items():
            final_ranked_map[qi_s] = rnk_s
    finally:
        if t0_cuda_stream is not None:
            t0_cuda_stream.synchronize()
        if t0_stream_ctx is not None:
            t0_stream_ctx.__exit__(None, None, None)
        if t0_presync_cache is not None:
            had_presync = t0_presync_cache.used_bytes > 0
            if persist_t0 and had_presync and os.environ.get("ZM_T0_PERSIST_PRESYNC", "1") == "1":
                register_presync_cache(img_paths, t0_presync_cache)
                t0_presync_cache = None
                had_presync = False
            else:
                t0_presync_cache.clear()
        else:
            had_presync = False
        if gpu_qbank is not None:
            gpu_qbank = None
        if persist_t0 and (gpu_smalls8_batches or raw_bytes_cache):
            register_tier0_caches(
                img_paths,
                gpu_smalls8_batches,
                raw_bytes_cache,
                jpeg_hdr_cache,
                pin_holder,
                device,
            )
            ensure_vram_headroom(device, min_free_gib=3.0)
        else:
            pin_holder[0] = None
        gpu_smalls8_batches.clear()
        raw_bytes_cache.clear()
        jpeg_hdr_cache.clear()
        if had_presync and device.type == "cuda":
            torch.cuda.empty_cache()
        else:
            maybe_empty_cache(device)
        if q_prep_futs is not None:
            for _qf in q_prep_futs:
                _qf.cancel()
        cpu_pool.shutdown(wait=True)

    locked_decisions: dict[str, FinalDecision] = {}
    unlocked_indices: list[int] = []
    unlocked_meta: dict[int, dict[str, object]] = {}
    n_single = 0
    n_burst = 0

    for i in range(np_cnt):
        if i not in ver_res:
            unlocked_indices.append(i)
            continue
        ranked = final_ranked_map.get(i)
        if ranked is None:
            ranked = _score_tier0b_group(patch_128[i], ver_res[i], burst_ecc_dz=burst_ecc_dz)
        if not ranked:
            unlocked_indices.append(i)
            continue
        sc0, j0, r0 = ranked[0]
        hp0 = max(float(r0["ecc_hp"]), float(r0["direct_hp"]) if bool(r0["direct_valid"]) else 0.0)
        sc1 = ranked[1][0] if len(ranked) >= 2 else -1.0
        hp1 = (
            max(
                float(ranked[1][2]["ecc_hp"]),
                float(ranked[1][2]["direct_hp"]) if bool(ranked[1][2]["direct_valid"]) else 0.0,
            )
            if len(ranked) >= 2
            else 0.0
        )
        margin = sc0 - sc1
        if i in p1_locked_qs:
            egap = q_edge_gap.get(i, 0.0)
        else:
            seen_act = set(ver_res[i].keys())
            s_top_act = float(scores[i, int(order_raw[i, 0])])
            unver_act = -1.0
            for r_u in range(ni_cnt):
                ju = int(order_raw[i, r_u])
                if ju not in seen_act:
                    unver_act = float(scores[i, ju])
                    break
            egap = s_top_act - unver_act
        tail_js = q_cand_list.get(i, [])[-6:]
        tail_dead_4 = len(tail_js) >= 4 and all(
            (tj in ver_res[i])
            and max(
                float(ver_res[i][tj]["ecc_hp"]),
                float(ver_res[i][tj]["direct_hp"]) if bool(ver_res[i][tj]["direct_valid"]) else 0.0,
            )
            < 0.45
            for tj in tail_js[-4:]
        )
        tail_dead_6 = len(tail_js) >= 6 and all(
            (tj in ver_res[i])
            and max(
                float(ver_res[i][tj]["ecc_hp"]),
                float(ver_res[i][tj]["direct_hp"]) if bool(ver_res[i][tj]["direct_valid"]) else 0.0,
            )
            < 0.45
            for tj in tail_js
        )
        l1_other_f = float(ranked[1][2]["raw_l1"]) if len(ranked) >= 2 else 999.0
        is_exact_source = (
            os.environ.get("ZM_T0_P1_BURST_EXACT", "1").strip().lower() not in ("0", "false", "no", "off")
            and bool(r0["direct_valid"])
            and hp0 >= 0.985
            and float(r0["raw_l1"]) <= 1.5
            and float(r0["min_blk_hp"]) >= 0.88
            and float(r0["valid_mask"]) >= 0.90
            and hp0 >= hp1 + 0.025
            and (len(ranked) < 2 or float(r0["raw_l1"]) <= l1_other_f - 1.5)
        )
        is_struct_exact = (
            os.environ.get("ZM_T0_P1_BURST_EXACT", "1").strip().lower() not in ("0", "false", "no", "off")
            and hp0 >= 0.970
            and float(r0["min_blk_hp"]) >= 0.88
            and float(r0["valid_mask"]) >= 0.90
            and hp0 >= hp1 + 0.08
        )
        edge_safe_single = (
            (egap >= 0.18)
            or (tail_dead_4 and egap >= 0.06)
            or (hp0 >= 0.996 and float(r0["raw_l1"]) <= 0.8 and hp1 < 0.50)
        )
        edge_safe_burst = (egap >= 0.18) or (tail_dead_6 and egap >= 0.10) or is_exact_source or is_struct_exact
        is_singleton = (
            edge_safe_single
            and hp0 >= 0.88
            and float(r0["min_blk_hp"]) >= 0.65
            and float(r0["valid_mask"]) >= 0.80
            and hp1 <= hp0 - 0.12
        )
        is_clear_burst = (
            edge_safe_burst
            and hp0 >= 0.955
            and float(r0["raw_l1"]) <= 3.5
            and float(r0["min_blk_hp"]) >= 0.74
            and float(r0["valid_mask"]) >= 0.82
            and margin >= 2.8
            and hp0 >= hp1 + 0.025
            and (len(ranked) < 2 or float(r0["raw_l1"]) <= float(ranked[1][2]["raw_l1"]) - 2.0)
        )
        if is_singleton or is_clear_burst or is_exact_source or is_struct_exact:
            if is_singleton:
                n_single += 1
            else:
                n_burst += 1
            cx_p, cy_p = r0["center"]
            im_top = dataset.images[j0]
            cx_c = max(0.0, min(float(max(1, im_top.width)), float(cx_p)))
            cy_c = max(0.0, min(float(max(1, im_top.height)), float(cy_p)))
            ranking: list[int] = []
            seen_ids: set[int] = set()
            for _, jj, _ in ranked:
                iid = dataset.images[jj].image_id
                if iid not in seen_ids:
                    seen_ids.add(iid)
                    ranking.append(iid)
                    if len(ranking) >= cfg.rank_out:
                        break
            if len(ranking) < cfg.rank_out:
                for jj in order_cal[i, : min(ni_cnt, cfg.rank_out + 16)]:
                    iid = dataset.images[int(jj)].image_id
                    if iid not in seen_ids:
                        seen_ids.add(iid)
                        ranking.append(iid)
                        if len(ranking) >= cfg.rank_out:
                            break
            locked_decisions[dataset.patches[i]] = FinalDecision(
                ranking=ranking,
                top_image_id=im_top.image_id,
                score=float(sc0),
                center=(cx_c, cy_c),
            )
        else:
            unlocked_indices.append(i)
            s0_r0_j = int(order_raw[i, 0])
            unlocked_meta[i] = {
                "ranked": ranked,
                "edge_safe_single": bool(edge_safe_single),
                "edge_safe_burst": bool(edge_safe_burst),
                "s0_top": float(scores[i, s0_r0_j]),
                "s0_rank0_j": s0_r0_j,
                "ver_js": set(ver_res[i].keys()),
                "ver_r0_hp": (
                    max(
                        float(ver_res[i][s0_r0_j]["ecc_hp"]),
                        float(ver_res[i][s0_r0_j]["direct_hp"])
                        if bool(ver_res[i][s0_r0_j]["direct_valid"])
                        else 0.0,
                    )
                    if s0_r0_j in ver_res[i]
                    else -1.0
                ),
            }

    t_0b = t_0b1 + t_0b2
    log_fn(
        f"[tier0] locked {len(locked_decisions)}/{np_cnt} queries "
        f"(single={n_single}, burst={n_burst}, p1={len(p1_locked_qs)}, unlocked={len(unlocked_indices)}, "
        f"pairs={n_pairs_ver}/{sum(len(v) for v in cand_jobs.values())}, t0a={t_0a:.2f}s, t0b={t_0b:.2f}s, "
        f"d384_by_rot={d384_hits}/{d384_cache['attempts']}, p2q={n_p2_qs}, t0a1={t_0a1:.2f}s, t0a2={t_0a2:.2f}s, t0b1={t_0b1:.2f}s, t0b2={t_0b2:.2f}s)"
    )
    if np_cnt >= 16 and len(locked_decisions) < max(1, int(0.05 * np_cnt)):
        log_fn(f"[tier0] post-verify abort (locked={len(locked_decisions)}/{np_cnt} < 5%), delegating to full neural Stage-1")
        return Tier0Result({}, list(range(np_cnt)), None, None, None, None, True)
    unlocked_ver_res: dict[tuple[int, int], dict[str, object]] = {}
    for qi_u in unlocked_indices:
        if qi_u not in ver_res:
            continue
        for jj_u, r_u in ver_res[qi_u].items():
            if r_u.get("w128") is None or float(r_u.get("valid_mask", 0.0)) < 0.50:
                continue
            hp_u = max(
                float(r_u.get("ecc_hp", 0.0)),
                float(r_u.get("direct_hp", 0.0)) if bool(r_u.get("direct_valid", False)) else 0.0,
            )
            zn_u = float(r_u.get("zncc", 0.0))
            if hp_u >= 0.35 or (hp_u >= 0.20 and zn_u >= 0.55):
                unlocked_ver_res[(qi_u, jj_u)] = r_u

    return Tier0Result(
        locked_decisions=locked_decisions,
        unlocked_indices=unlocked_indices,
        s0_scores=scores,
        s0_cal=cal_scores,
        s0_peaks_xy_s=pk_xy_s,
        s0_peaks_sc=pk_sc,
        aborted=False,
        unlocked_ver_res=unlocked_ver_res,
        unlocked_meta=unlocked_meta,
        smalls8=smalls8_keep,
    )


@torch.inference_mode()
def score_tier0b_warps_with_dino(
    backbone: DinoBackbone,
    backbone2: DinoBackbone | None,
    aligned_qbank: object | None,
    qbank2: object | None,
    t0_ver_pairs: dict[tuple[int, int], dict[str, object]],
    warp_map: dict[tuple[int, int], WarpVerifyResult],
    min_hp_filter: bool = True,
) -> int:
    if aligned_qbank is None or not t0_ver_pairs:
        return 0
    dev = backbone.device
    align_res = int(aligned_qbank.align_res)
    cands: list[tuple[int, int, dict[str, object], np.ndarray]] = []
    for (loc_i, loc_j), r in t0_ver_pairs.items():
        w128 = r.get("w128")
        if w128 is None or float(r.get("valid_mask", 0.0)) < 0.50:
            continue
        hp_0b = max(
            float(r.get("ecc_hp", 0.0)),
            float(r.get("direct_hp", 0.0)) if bool(r.get("direct_valid", False)) else 0.0,
        )
        zn_0b = float(r.get("zncc", 0.0))
        if min_hp_filter and not (hp_0b >= 0.35 or (hp_0b >= 0.20 and zn_0b >= 0.55)):
            continue
        ow = warp_map.get((loc_i, loc_j))
        if ow is not None:
            ow_best = max(float(ow.ecc_hp), float(ow.direct_hp) if ow.direct_valid else 0.0)
            if ow_best >= hp_0b - 0.04 and ow.joint_inl >= 10:
                continue
        cands.append((loc_i, loc_j, r, w128 if w128.flags.c_contiguous else np.ascontiguousarray(w128)))
    if not cands:
        return 0

    g_list: list[float] = []
    d_list: list[float] = []
    b2_thr = float(os.environ.get("ZM_T0C_B2_THR", "0.35"))
    chunk_bs = 128
    for st in range(0, len(cands), chunk_bs):
        sub_c = cands[st : st + chunk_bs]
        crops_np = np.stack([x[3] for x in sub_c], axis=0)
        batch = (
            torch.from_numpy(crops_np)
            .to(device=dev, non_blocking=True)
            .permute(0, 3, 1, 2)
            .float()
        )
        if batch.shape[2] != align_res or batch.shape[3] != align_res:
            batch = F.interpolate(batch, (align_res, align_res), mode="bicubic", align_corners=False).clamp_(0.0, 255.0)
        batch = batch.contiguous()
        q_ids = [x[0] for x in sub_c]
        q_idx_t = torch.tensor(q_ids, device=dev, dtype=torch.long)
        c_glob, c_tok, c_cln = backbone.extract_global_and_dense(batch)
        q_g = aligned_qbank.q_global[q_idx_t]
        q_t = aligned_qbank.q_tokens[q_idx_t].reshape(len(sub_c), -1, backbone.embed_dim)
        q_c = aligned_qbank.q_clean[q_idx_t].reshape(len(sub_c), -1)
        g_sim = (q_g * c_glob).sum(dim=-1)
        tok_cos = (q_t.float() * c_tok.float()).sum(dim=-1)
        w_tok = q_c * c_cln
        w_sum = w_tok.sum(dim=-1)
        d_sim = torch.where(
            w_sum > 1e-6, (tok_cos * w_tok).sum(dim=-1) / w_sum.clamp(min=1e-6), tok_cos.mean(dim=-1)
        )

        if backbone2 is not None and qbank2 is not None:
            keep = (d_sim >= b2_thr).nonzero().flatten()
            if keep.numel():
                q2_idx = q_idx_t[keep]
                c2_glob, c2_tok, c2_cln = backbone2.extract_global_and_dense(batch[keep])
                q2_g = qbank2.q_global[q2_idx]
                q2_t = qbank2.q_tokens[q2_idx].reshape(len(keep), -1, backbone2.embed_dim)
                q2_c = qbank2.q_clean[q2_idx].reshape(len(keep), -1)
                g2 = (q2_g * c2_glob).sum(dim=-1)
                t2_cos = (q2_t.float() * c2_tok.float()).sum(dim=-1)
                w2 = q2_c * c2_cln
                w2_sum = w2.sum(dim=-1)
                d2 = torch.where(w2_sum > 1e-6, (t2_cos * w2).sum(dim=-1) / w2_sum.clamp(min=1e-6), t2_cos.mean(dim=-1))
                g_sim[keep] = 0.55 * g_sim[keep] + 0.45 * g2
                d_sim[keep] = 0.55 * d_sim[keep] + 0.45 * d2

        global_scores, dense_scores = torch.stack((g_sim, d_sim)).cpu().tolist()
        g_list.extend(global_scores)
        d_list.extend(dense_scores)
        del batch, c_glob, c_tok, c_cln, g_sim, d_sim
    n_acc = 0
    for (loc_i, loc_j, r, _), gv, dv in zip(cands, g_list, d_list):
        hp_0b = max(
            float(r.get("ecc_hp", 0.0)),
            float(r.get("direct_hp", 0.0)) if bool(r.get("direct_valid", False)) else 0.0,
        )
        zn_0b = float(r.get("zncc", 0.0))
        if min_hp_filter and not ((hp_0b >= 0.45 and dv >= 0.40) or (dv >= 0.50 and (hp_0b >= 0.28 or zn_0b >= 0.55))):
            continue
        ow = warp_map.get((loc_i, loc_j))
        if ow is not None:
            ow_best = max(float(ow.ecc_hp), float(ow.direct_hp) if ow.direct_valid else 0.0)
            ok = (hp_0b >= ow_best + 0.08 and dv >= ow.dino_diag - 0.04) or (
                dv >= ow.dino_diag + 0.10 and hp_0b >= ow_best + 0.02
            )
            if not ok:
                continue
        vm_f = float(r.get("valid_mask", 1.0))
        warp_map[(loc_i, loc_j)] = WarpVerifyResult(
            joint_inl=12,
            joint_sim_inl=12,
            tight_1px=8,
            gauss_score=10.0,
            med_err_q=1.5,
            coverage=vm_f,
            valid_mask=vm_f,
            zncc=zn_0b,
            hp_zncc=float(r.get("ecc_hp", 0.0)),
            grad_cos=float(r.get("loc_hp", 0.0)),
            ecc_hp=float(r.get("ecc_hp", 0.0)),
            dino_glob=float(gv),
            dino_diag=float(dv),
            center=r.get("center"),
            scale=float(r.get("scale", 384.0)),
            rgb_hp=float(r.get("rgb_hp", 0.0)),
            lab_sim=float(r.get("lab_sim", 0.0)),
            loc_hp=float(r.get("loc_hp", 0.0)),
            ctr_hp=float(r.get("ctr_hp", 0.0)),
            raw_l1=float(r.get("raw_l1", 999.0)),
            min_blk_hp=float(r.get("min_blk_hp", 0.0)),
            burst_diff=0.0,
            direct_hp=float(r.get("direct_hp", 0.0)),
            direct_raw_l1=float(r.get("direct_raw_l1", 999.0)),
            direct_min_blk=float(r.get("direct_min_blk", 0.0)),
            direct_valid=bool(r.get("direct_valid", False)),
        )
        n_acc += 1
    return n_acc


@torch.inference_mode()
def verify_single_img_no_repeat_fft(
    img_path: str,
    orig_w: int,
    orig_h: int,
    queries_info: list[tuple[int, np.ndarray, tuple[float, float], float]],
    device: torch.device,
) -> dict[int, bool]:
    from .dense_geo import verify_no_repeat_cublas_fft
    return verify_no_repeat_cublas_fft(img_path, orig_w, orig_h, queries_info, device)


@torch.inference_mode()
def run_tier0c_dual_lock(
    backbone: DinoBackbone,
    backbone2: DinoBackbone | None,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    t0_res: Tier0Result,
    cfg: Config,
    log_fn: Callable[..., None],
    cpu_mp_pool: object | None = None,
    on_affine_done: Callable[[], None] | None = None,
    qbanks_out: dict[str, object] | None = None,
) -> tuple[dict[str, FinalDecision], list[int], dict[int, list[int]]]:
    u_qs = list(t0_res.unlocked_indices)
    if (
        not u_qs
        or not t0_res.unlocked_ver_res
        or not t0_res.unlocked_meta
        or t0_res.s0_scores is None
        or t0_res.s0_cal is None
    ):
        return {}, u_qs, {}

    t0 = time.perf_counter()
    sub_patches = [patch_imgs[qi] for qi in u_qs]
    if os.environ.get("ZM_T0C_AFFINE", "1").strip().lower() not in ("0", "false", "no", "off"):
        aff_jobs: dict[int, list[tuple[int, dict[str, object]]]] = defaultdict(list)
        q_patch128: dict[int, np.ndarray] = {}
        q_pc_map: dict[int, tuple] = {}
        for qi in u_qs:
            meta_i = t0_res.unlocked_meta.get(qi)
            if not meta_i or not meta_i["ranked"]:
                continue
            cand_q: list[tuple[int, dict[str, object]]] = []
            for _, jj, rv in meta_i["ranked"][:6]:
                if rv.get("h_mat") is None or float(rv.get("valid_mask", 0.0)) < 0.50:
                    continue
                hp_j = max(float(rv.get("ecc_hp", 0.0)), float(rv.get("direct_hp", 0.0)) if bool(rv.get("direct_valid", False)) else 0.0)
                if 0.36 <= hp_j < 0.990:
                    cand_q.append((jj, rv))
            if cand_q:
                arr_q = sanitize_rgb(patch_imgs[qi], fallback_size=128)
                if arr_q.shape[0] != 128 or arr_q.shape[1] != 128:
                    arr_q = cv2.resize(
                        arr_q,
                        (128, 128),
                        interpolation=cv2.INTER_AREA if max(arr_q.shape[0], arr_q.shape[1]) > 128 else cv2.INTER_CUBIC,
                    )
                q_patch128[qi] = arr_q
                if cpu_mp_pool is None:
                    q_pc_map[qi] = _prep_query_photo(arr_q)
                for jj, rv in cand_q:
                    aff_jobs[jj].append((qi, rv))
        if aff_jobs:
            aff_updates: dict[int, dict[int, dict[str, object]]] = defaultdict(dict)
            if cpu_mp_pool is not None:
                rv_lookup: dict[tuple[int, int], dict[str, object]] = {}
                aff_tasks = []
                for jj, lst_a in aff_jobs.items():
                    sub_jobs = []
                    for qi_a, rv_a in lst_a:
                        h_in = rv_a.get("h_mat")
                        if h_in is None:
                            continue
                        rv_lookup[(qi_a, jj)] = rv_a
                        sub_jobs.append(
                            (
                                qi_a,
                                h_in,
                                float(rv_a.get("ecc_hp", 0.0)),
                                bool(rv_a.get("direct_valid", False)),
                                float(rv_a.get("direct_hp", 0.0)),
                                rv_a["center"],
                            )
                        )
                    if sub_jobs:
                        aff_tasks.append((jj, dataset.images[jj].path, sub_jobs))
                for lst_out in cpu_mp_pool.imap_unordered(refine_affine_img_worker, aff_tasks, chunksize=1):
                    for qi_a, jj_a, upd in lst_out:
                        nr_a = dict(rv_lookup[(qi_a, jj_a)])
                        nr_a.update(upd)
                        aff_updates[qi_a][jj_a] = nr_a
                        t0_res.unlocked_ver_res[(qi_a, jj_a)] = nr_a
            else:
                aff_w = max(2, min(16 if os.name != "nt" else 6, cfg.io_threads))

                def _run_aff_img(jj: int) -> list[tuple[int, int, dict[str, object]]]:
                    rgb_j = read_rgb(dataset.images[jj].path)
                    if rgb_j is None or rgb_j.size == 0:
                        return []
                    outs_j: list[tuple[int, int, dict[str, object]]] = []
                    for qi_a, rv_a in aff_jobs[jj]:
                        h_in = rv_a.get("h_mat")
                        if h_in is None:
                            continue
                        res_a = _refine_affine_ecc_from_h(rgb_j, h_in, q_pc_map[qi_a])
                        if res_a is None:
                            continue
                        H_aff, w128_aff, v_aff, m_aff = res_a
                        if float(m_aff[3]) <= float(rv_a.get("ecc_hp", 0.0)) + 0.005:
                            continue
                        try:
                            c_pt = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), np.linalg.inv(H_aff))[0, 0]
                            c_aff = (float(c_pt[0]) + 0.5, float(c_pt[1]) + 0.5)
                        except np.linalg.LinAlgError:
                            c_aff = rv_a["center"]
                        nr = dict(rv_a)
                        nr["ecc_hp"] = float(m_aff[3])
                        nr["loc_hp"] = float(m_aff[6])
                        nr["ctr_hp"] = float(m_aff[7])
                        nr["rgb_hp"] = float(m_aff[4])
                        nr["lab_sim"] = float(m_aff[5])
                        nr["zncc"] = float(m_aff[0])
                        nr["raw_l1"] = float(m_aff[8])
                        nr["min_blk_hp"] = float(m_aff[9])
                        nr["valid_mask"] = float(v_aff)
                        nr["h_mat"] = H_aff
                        if not (bool(rv_a.get("direct_valid", False)) and float(rv_a.get("direct_hp", 0.0)) > float(m_aff[3])):
                            nr["center"] = c_aff
                            nr["w128"] = w128_aff
                        outs_j.append((qi_a, jj, nr))
                    return outs_j

                with ThreadPoolExecutor(max_workers=aff_w) as aff_pool:
                    for lst_a in aff_pool.map(_run_aff_img, list(aff_jobs.keys())):
                        for qi_a, jj_a, nr_a in lst_a:
                            aff_updates[qi_a][jj_a] = nr_a
                            t0_res.unlocked_ver_res[(qi_a, jj_a)] = nr_a

            burst_ecc_dz = float(os.environ.get("ZM_BURST_ECC_DZ", "0.006"))
            for qi_a, upd_map in aff_updates.items():
                meta_a = t0_res.unlocked_meta.get(qi_a)
                if not meta_a or not meta_a["ranked"]:
                    continue
                res_by_j_a = {jj_r: upd_map.get(jj_r, rv_r) for _, jj_r, rv_r in meta_a["ranked"]}
                meta_a["ranked"] = _score_tier0b_group(q_patch128[qi_a], res_by_j_a, burst_ecc_dz=burst_ecc_dz)
                s0_r0_j = int(meta_a["s0_rank0_j"])
                if s0_r0_j in upd_map:
                    rv0 = upd_map[s0_r0_j]
                    meta_a["ver_r0_hp"] = max(
                        float(rv0["ecc_hp"]),
                        float(rv0["direct_hp"]) if bool(rv0["direct_valid"]) else 0.0,
                    )
    if on_affine_done is not None:
        on_affine_done()
    align_res = cfg.align_res
    qb1 = AlignedQueryBank(backbone, sub_patches, align_res, min(cfg.batch_size, 128))
    qb2 = (
        AlignedQueryBank(backbone2, sub_patches, align_res, min(cfg.batch_size, 128))
        if backbone2 is not None
        else None
    )

    u_to_loc = {qi: loc_i for loc_i, qi in enumerate(u_qs)}
    u_ver_local: dict[tuple[int, int], dict[str, object]] = {}
    for (qi, jj), rv in t0_res.unlocked_ver_res.items():
        loc_i = u_to_loc.get(qi)
        if loc_i is not None:
            u_ver_local[(loc_i, jj)] = rv
    for loc_i, qi in enumerate(u_qs):
        meta_i = t0_res.unlocked_meta.get(qi)
        if not meta_i:
            continue
        for _, jj, rv in meta_i["ranked"]:
            if (loc_i, jj) not in u_ver_local and rv.get("w128") is not None and float(rv.get("valid_mask", 0.0)) >= 0.50:
                u_ver_local[(loc_i, jj)] = rv

    t0c_wmap: dict[tuple[int, int], WarpVerifyResult] = {}
    score_tier0b_warps_with_dino(backbone, backbone2, qb1, qb2, u_ver_local, t0c_wmap, min_hp_filter=False)
    if qbanks_out is not None:
        qbanks_out["u_qs"] = u_qs
        qbanks_out["qb1"] = qb1
        qbanks_out["qb2"] = qb2
    else:
        del qb1, qb2

    extra_locked: dict[str, FinalDecision] = {}
    remaining: list[int] = []
    narrowed: dict[int, list[int]] = {}
    ni_full = dataset.num_images
    n_c_single = 0
    n_c_fft = 0
    n_c_burst = 0
    t0c_ultra = os.environ.get("ZM_T0C_ULTRA", "0").strip().lower() not in ("0", "false", "no", "off")
    t0c_safe = os.environ.get("ZM_T0C_SAFE", "0").strip().lower() not in ("0", "false", "no", "off")
    t0c_s_hp = float(os.environ.get("ZM_T0C_S_HP", "0.93"))
    t0c_s_dd = float(os.environ.get("ZM_T0C_S_DD", "0.91"))
    t0c_s_l1 = float(os.environ.get("ZM_T0C_S_L1", "3.5"))
    t0c_s_mb = float(os.environ.get("ZM_T0C_S_MB", "0.78"))
    t0c_b_hp = float(os.environ.get("ZM_T0C_B_HP", "0.93"))
    t0c_b_dd = float(os.environ.get("ZM_T0C_B_DD", "0.90"))
    t0c_b_l1 = float(os.environ.get("ZM_T0C_B_L1", "4.0"))
    use_fftlock = os.environ.get("ZM_T0C_FFTLOCK", "0").strip().lower() not in ("0", "false", "no", "off")
    fft_hp_min = float(os.environ.get("ZM_T0C_FFT_HP", "0.70"))
    fft_dd_min = float(os.environ.get("ZM_T0C_FFT_DD", "0.78"))
    burst_plus = os.environ.get("ZM_T0C_BURST_PLUS", "0").strip().lower() not in ("0", "false", "no", "off")
    fft_cands_by_j: dict[int, list[tuple[int, np.ndarray, tuple[float, float], float]]] = defaultdict(list)
    fft_cand_meta: dict[int, tuple[float, int, dict[str, object], list[tuple[float, int, dict[str, object]]], int, dict[str, object], float, float, float, float]] = {}

    def _maybe_narrow(
        qi_n: int,
        loc_i_n: int,
        meta_n: dict[str, object],
        ranked_n: list[tuple[float, int, dict[str, object]]],
        hp0_n: float,
        dd0_n: float,
        vm0_n: float,
        mb0_n: float,
    ) -> None:
        if (
            (not t0c_ultra)
            and bool(meta_n["edge_safe_burst"])
            and vm0_n >= 0.80
            and (
                (hp0_n >= 0.88 and mb0_n >= 0.65 and dd0_n >= 0.75)
                or (hp0_n >= 0.93 and mb0_n >= 0.85 and dd0_n >= 0.68)
            )
        ):
            contenders: list[int] = []
            seen_n: set[int] = set()
            for _, jj, rv in ranked_n:
                hp_j = max(float(rv["ecc_hp"]), float(rv["direct_hp"]) if bool(rv["direct_valid"]) else 0.0)
                wj = t0c_wmap.get((loc_i_n, jj))
                dd_j = float(wj.dino_diag) if wj is not None else 0.0
                if hp_j >= max(0.50, hp0_n - 0.30) or dd_j >= max(0.70, dd0_n - 0.12):
                    if jj not in seen_n:
                        seen_n.add(jj)
                        contenders.append(jj)
            minimum = int(os.environ.get("ZM_T0C_NARROW_MIN", "4"))
            pad = max(0, int(os.environ.get("ZM_T0C_NARROW_PAD", "1")))
            target_n = min(ni_full, max(minimum, len(contenders) + pad))
            if len(contenders) < target_n:
                ord_c = np.argsort(-t0_res.s0_cal[qi_n], kind="stable")
                for jj in ord_c[: min(ni_full, target_n + 6)]:
                    ji = int(jj)
                    if ji not in seen_n:
                        seen_n.add(ji)
                        contenders.append(ji)
                        if len(contenders) >= target_n:
                            break
            if contenders:
                narrowed[qi_n] = contenders

    def _emit_t0c_lock(qi_l: int, sc0_l: float, j0_l: int, r0_l: dict[str, object], ranked_l: list[tuple[float, int, dict[str, object]]]) -> None:
        cx_p, cy_p = r0_l["center"]
        im_top = dataset.images[j0_l]
        cx_c = max(0.0, min(float(max(1, im_top.width)), float(cx_p)))
        cy_c = max(0.0, min(float(max(1, im_top.height)), float(cy_p)))
        ranking: list[int] = []
        seen_ids: set[int] = set()
        for _, jj, _ in ranked_l:
            iid = dataset.images[jj].image_id
            if iid not in seen_ids:
                seen_ids.add(iid)
                ranking.append(iid)
                if len(ranking) >= cfg.rank_out:
                    break
        if len(ranking) < cfg.rank_out:
            ord_c = np.argsort(-t0_res.s0_cal[qi_l], kind="stable")
            for jj in ord_c[: min(ni_full, cfg.rank_out + 16)]:
                iid = dataset.images[int(jj)].image_id
                if iid not in seen_ids:
                    seen_ids.add(iid)
                    ranking.append(iid)
                    if len(ranking) >= cfg.rank_out:
                        break
        extra_locked[dataset.patches[qi_l]] = FinalDecision(
            ranking=ranking,
            top_image_id=im_top.image_id,
            score=float(sc0_l),
            center=(cx_c, cy_c),
        )

    for loc_i, qi in enumerate(u_qs):
        meta = t0_res.unlocked_meta.get(qi)
        if not meta:
            remaining.append(qi)
            continue
        ranked = meta["ranked"]
        if not ranked:
            remaining.append(qi)
            continue
        sc0, j0, r0 = ranked[0]
        w0 = t0c_wmap.get((loc_i, j0))
        if w0 is None:
            remaining.append(qi)
            continue

        hp0 = max(float(r0["ecc_hp"]), float(r0["direct_hp"]) if bool(r0["direct_valid"]) else 0.0)
        dd0 = float(w0.dino_diag)
        vm0 = float(r0["valid_mask"])
        mb0 = float(r0["min_blk_hp"])
        l1_0 = float(r0["raw_l1"])
        sc1 = ranked[1][0] if len(ranked) >= 2 else -1.0

        min_l1_other = min((float(rv["raw_l1"]) for _, jj, rv in ranked if jj != j0), default=999.0)
        dd_best_other = max(
            (float(wv.dino_diag) for (li, jj), wv in t0c_wmap.items() if li == loc_i and jj != j0),
            default=0.0,
        )
        hp_best_other = max(
            (
                max(float(rv["ecc_hp"]), float(rv["direct_hp"]) if bool(rv["direct_valid"]) else 0.0)
                for _, jj, rv in ranked
                if jj != j0
            ),
            default=0.0,
        )
        dd_is_top = dd0 >= dd_best_other + 1e-4
        hp_is_top = hp0 >= hp_best_other - 1e-4

        s0_r0_j = int(meta["s0_rank0_j"])
        s0_top = float(meta["s0_top"])
        ver_js = meta["ver_js"]
        ver_r0_hp = float(meta["ver_r0_hp"])
        w_r0 = t0c_wmap.get((loc_i, s0_r0_j))
        if w_r0 is not None:
            dd_r0 = float(w_r0.dino_diag)
        elif s0_r0_j in ver_js and ver_r0_hp < 0.20:
            dd_r0 = 0.0
        else:
            dd_r0 = 1.0
        s0_r0_safe = (
            (j0 == s0_r0_j)
            or (float(t0_res.s0_scores[qi, j0]) >= s0_top - 0.04)
            or (s0_r0_j in ver_js and ver_r0_hp < 0.35 and dd_r0 < 0.72)
        )

        if t0c_ultra:
            is_t0c_single = (
                bool(meta["edge_safe_single"])
                and dd_is_top
                and hp_is_top
                and s0_r0_safe
                and hp0 >= 0.96
                and dd0 >= 0.94
                and vm0 >= 0.85
                and mb0 >= 0.85
                and l1_0 <= 2.5
                and hp_best_other <= hp0 - 0.15
                and (dd_best_other <= 0.0 or dd_best_other <= dd0 - 0.10)
            )
            is_t0c_burst = (
                bool(meta["edge_safe_burst"])
                and dd_is_top
                and hp_is_top
                and vm0 >= 0.85
                and mb0 >= 0.85
                and hp0 >= 0.992
                and l1_0 <= 1.2
                and dd0 >= 0.990
                and hp0 >= hp_best_other + 0.010
                and dd0 >= dd_best_other + 0.008
                and (len(ranked) < 2 or l1_0 <= min_l1_other - 0.8)
            )
        elif t0c_safe:
            t0c_isp_single = (
                os.environ.get("ZM_T0_P1_BURST_EXACT", "1").strip().lower() not in ("0", "false", "no", "off")
                and bool(meta["edge_safe_single"])
                and dd_is_top
                and hp_is_top
                and s0_r0_safe
                and vm0 >= 0.85
                and hp0 >= 0.88
                and dd0 >= 0.88
                and mb0 >= 0.50
                and hp_best_other <= hp0 - 0.18
                and (dd_best_other <= 0.0 or dd_best_other <= dd0 - 0.12)
            )
            is_t0c_single = t0c_isp_single or (
                bool(meta["edge_safe_single"])
                and dd_is_top
                and hp_is_top
                and s0_r0_safe
                and hp0 >= t0c_s_hp
                and dd0 >= t0c_s_dd
                and vm0 >= 0.82
                and mb0 >= t0c_s_mb
                and l1_0 <= t0c_s_l1
                and hp_best_other <= hp0 - 0.15
                and (dd_best_other <= 0.0 or dd_best_other <= dd0 - 0.10)
            )
            t0c_exact_burst = (
                os.environ.get("ZM_T0_P1_BURST_EXACT", "1").strip().lower() not in ("0", "false", "no", "off")
                and dd_is_top
                and hp_is_top
                and vm0 >= 0.88
                and mb0 >= 0.80
                and hp0 >= 0.965
                and dd0 >= 0.965
                and l1_0 <= 2.2
                and hp0 >= hp_best_other + 0.025
                and dd0 >= dd_best_other + 0.015
                and (len(ranked) < 2 or l1_0 <= min_l1_other - 1.2)
            )
            is_t0c_burst = t0c_exact_burst or (
                bool(meta["edge_safe_burst"])
                and dd_is_top
                and hp_is_top
                and vm0 >= 0.82
                and mb0 >= 0.72
                and (
                    (
                        hp0 >= 0.992
                        and l1_0 <= 1.2
                        and dd0 >= 0.990
                        and hp0 >= hp_best_other + 0.010
                        and dd0 >= dd_best_other + 0.008
                        and (len(ranked) < 2 or l1_0 <= min_l1_other - 0.8)
                    )
                    or (
                        hp0 >= 0.995
                        and bool(r0["direct_valid"])
                        and float(r0["direct_hp"]) >= 0.995
                        and l1_0 <= 1.0
                        and dd0 >= 0.990
                        and mb0 >= 0.90
                        and hp0 >= hp_best_other + 0.005
                        and dd0 >= dd_best_other + 0.012
                        and (len(ranked) < 2 or l1_0 <= min_l1_other - 0.5)
                    )
                    or (
                        hp0 >= t0c_b_hp
                        and dd0 >= t0c_b_dd
                        and l1_0 <= t0c_b_l1
                        and (len(ranked) < 2 or l1_0 <= min_l1_other - 0.5)
                        and (sc0 - sc1) >= 3.0
                        and hp0 >= hp_best_other + 0.045
                        and dd0 >= dd_best_other + 0.030
                    )
                )
            )
        else:
            is_t0c_single = (
                bool(meta["edge_safe_single"])
                and dd_is_top
                and hp_is_top
                and s0_r0_safe
                and hp0 >= 0.85
                and dd0 >= 0.86
                and vm0 >= 0.80
                and mb0 >= 0.60
                and hp_best_other <= hp0 - 0.15
                and (dd_best_other <= 0.0 or dd_best_other <= dd0 - 0.10)
            )
            is_t0c_burst = (
                bool(meta["edge_safe_burst"])
                and dd_is_top
                and hp_is_top
                and vm0 >= 0.80
                and mb0 >= 0.65
                and (
                    (
                        hp0 >= 0.992
                        and l1_0 <= 1.2
                        and dd0 >= 0.990
                        and hp0 >= hp_best_other + 0.010
                        and dd0 >= dd_best_other + 0.008
                        and (len(ranked) < 2 or l1_0 <= min_l1_other - 0.8)
                    )
                    or (
                        hp0 >= 0.995
                        and bool(r0["direct_valid"])
                        and float(r0["direct_hp"]) >= 0.995
                        and l1_0 <= 1.0
                        and dd0 >= 0.990
                        and mb0 >= 0.90
                        and hp0 >= hp_best_other + 0.005
                        and dd0 >= dd_best_other + 0.012
                        and (len(ranked) < 2 or l1_0 <= min_l1_other - 0.5)
                    )
                    or (
                        hp0 >= 0.86
                        and dd0 >= 0.88
                        and l1_0 <= 5.5
                        and (len(ranked) < 2 or l1_0 <= min_l1_other + 0.5)
                        and (sc0 - sc1) >= 2.2
                        and hp0 >= hp_best_other + 0.045
                        and dd0 >= dd_best_other + 0.025
                    )
                    or (
                        hp0 >= 0.92
                        and dd0 >= 0.88
                        and (sc0 - sc1) >= 3.5
                        and hp0 >= hp_best_other + 0.048
                        and dd0 >= dd_best_other + 0.035
                    )
                    or (
                        burst_plus
                        and hp0 >= 0.88
                        and dd0 >= 0.86
                        and (sc0 - sc1) >= 2.0
                        and hp0 >= hp_best_other + 0.035
                        and dd0 >= dd_best_other + 0.020
                    )
                )
            )
        if is_t0c_single or is_t0c_burst:
            if is_t0c_single:
                n_c_single += 1
            else:
                n_c_burst += 1
            _emit_t0c_lock(qi, sc0, j0, r0, ranked)
        elif (
            use_fftlock
            and bool(meta["edge_safe_single"])
            and dd_is_top
            and hp_is_top
            and s0_r0_safe
            and hp0 >= fft_hp_min
            and dd0 >= fft_dd_min
            and vm0 >= 0.80
            and mb0 >= 0.45
            and hp_best_other <= hp0 - 0.18
            and (dd_best_other <= 0.0 or dd_best_other <= dd0 - 0.12)
        ):
            arr_f = sanitize_rgb(patch_imgs[qi], fallback_size=128)
            if arr_f.shape[0] != 128 or arr_f.shape[1] != 128:
                arr_f = cv2.resize(
                    arr_f,
                    (128, 128),
                    interpolation=cv2.INTER_AREA if max(arr_f.shape[0], arr_f.shape[1]) > 128 else cv2.INTER_CUBIC,
                )
            fft_cands_by_j[j0].append((qi, arr_f, r0["center"], float(r0.get("scale", 384.0))))
            fft_cand_meta[qi] = (sc0, j0, r0, ranked, loc_i, meta, hp0, dd0, vm0, mb0)
        else:
            remaining.append(qi)
            _maybe_narrow(qi, loc_i, meta, ranked, hp0, dd0, vm0, mb0)

    if fft_cands_by_j:
        for jj_f, q_list_f in fft_cands_by_j.items():
            im_f = dataset.images[jj_f]
            ver_ok = verify_single_img_no_repeat_fft(im_f.path, im_f.width, im_f.height, q_list_f, backbone.device)
            for qi_f, _, _, _ in q_list_f:
                sc0_f, j0_f, r0_f, ranked_f, li_f, meta_f, hp0_f, dd0_f, vm0_f, mb0_f = fft_cand_meta[qi_f]
                if ver_ok.get(qi_f, False):
                    _emit_t0c_lock(qi_f, sc0_f, j0_f, r0_f, ranked_f)
                    n_c_fft += 1
                else:
                    remaining.append(qi_f)
                    _maybe_narrow(qi_f, li_f, meta_f, ranked_f, hp0_f, dd0_f, vm0_f, mb0_f)
        remaining.sort()

    log_fn(
        f"[tier0c] dual-dino locked {len(extra_locked)}/{len(u_qs)} queries "
        f"(single={n_c_single}, fft={n_c_fft}, burst={n_c_burst}, narrowed={len(narrowed)}, rem={len(remaining)}, "
        f"dt={time.perf_counter() - t0:.2f}s)"
    )
    return extra_locked, remaining, narrowed


def build_scan_result_from_tier0(
    s0_scores: np.ndarray,
    s0_cal: np.ndarray,
    s0_peaks_xy_s: np.ndarray,
    s0_peaks_sc: np.ndarray,
    q_indices: Sequence[int],
    img_indices: Sequence[int],
    max_peaks: int,
) -> ScanResult:
    nq = len(q_indices)
    ni = len(img_indices)
    q_arr = np.asarray(q_indices, dtype=np.int64)
    j_arr = np.asarray(img_indices, dtype=np.int64)
    sub_cal = s0_cal[np.ix_(q_arr, j_arr)].astype(np.float32, copy=True)
    sub_raw = s0_scores[np.ix_(q_arr, j_arr)].astype(np.float32, copy=True)
    sub_pk_xy = s0_peaks_xy_s[np.ix_(q_arr, j_arr)]
    sub_pk_sc = s0_peaks_sc[np.ix_(q_arr, j_arr)]
    hub_shift = sub_cal - sub_raw

    peaks_xy_s = np.zeros((nq, ni, max_peaks, 3), dtype=np.float32)
    peaks_score = np.full((nq, ni, max_peaks, 2), -1e9, dtype=np.float32)
    peaks_view = np.zeros((nq, ni, max_peaks), dtype=np.uint8)
    v_lut = np.array([0, 3, 2, 1], dtype=np.uint8)
    p_use = min(max_peaks, int(sub_pk_xy.shape[2]))
    for p in range(p_use):
        valid_p = (sub_pk_sc[:, :, p] > -1e8) & (sub_pk_xy[:, :, p, 2] > 0.0)
        peaks_xy_s[:, :, p, 0] = np.where(valid_p, sub_pk_xy[:, :, p, 0], 0.0)
        peaks_xy_s[:, :, p, 1] = np.where(valid_p, sub_pk_xy[:, :, p, 1], 0.0)
        peaks_xy_s[:, :, p, 2] = np.where(valid_p, np.maximum(sub_pk_xy[:, :, p, 2], 64.0), 0.0)
        raw_p = sub_pk_sc[:, :, p]
        peaks_score[:, :, p, 0] = np.where(valid_p, raw_p + hub_shift, -1e9)
        peaks_score[:, :, p, 1] = np.where(valid_p, raw_p, -1e9)
        k90_arr = np.rint(sub_pk_xy[:, :, p, 3] / 90.0).astype(np.int64) % 4
        peaks_view[:, :, p] = np.where(valid_p, v_lut[k90_arr], 0)
    full_z = compute_robust_z(s0_cal[q_arr])
    z_score = full_z[:, j_arr].astype(np.float32, copy=True)
    med_raw = np.median(s0_scores[q_arr], axis=1, keepdims=True)
    image_snr = np.maximum(0.0, sub_raw - med_raw).astype(np.float32)
    return ScanResult(
        cal_score=sub_cal,
        raw_score=sub_raw,
        peaks_xy_s=peaks_xy_s,
        peaks_score=peaks_score,
        peaks_view=peaks_view,
        image_snr=image_snr,
        z_score=z_score,
    )


def _tile_columns(tiles: torch.Tensor, k: int) -> torch.Tensor:
    windows = tiles.unfold(2, k, 1).unfold(3, k, 1)
    return windows.permute(1, 4, 5, 0, 2, 3).reshape(tiles.size(1) * k * k, -1)


def _tile_groups(slices: list, limit: int):
    start = 0
    while start < len(slices):
        count = slices[start][2] - slices[start][1]
        end = start + 1
        while end < min(start + limit, len(slices)) and slices[end][2] - slices[end][1] == count:
            end += 1
        yield end - start, slices[start][1], slices[end - 1][2]
        start = end


def _dense_peaks(tiles, meta, images, banks, grids, max_peaks, cfg):
    scores, views, centers = [], [], []
    for k, (xx, yy) in grids.items():
        sim = torch.stack([banks[k] @ _tile_columns(tile, k) for tile in tiles.chunk(images)])
        values, indices = sim.view(images, -1, 8, sim.size(-1)).max(dim=2)
        scores.append(values.float())
        views.append(indices.to(torch.uint8))
        del sim
        cx = meta[:, 0:1] + xx * meta[:, 2:3]
        cy = meta[:, 1:2] + yy * meta[:, 3:4]
        sc = float(k) * (0.5 * (meta[:, 2:3] + meta[:, 3:4]))
        centers.append(torch.stack((cx, cy, sc.expand_as(cx)), dim=-1).view(images, -1, 3))
    raw = torch.cat(scores, dim=-1)
    _, q, width = raw.shape
    calibrated = raw if q < 12 or cfg.csls_alpha <= 0 else torch.stack([_apply_csls(row, cfg.csls_alpha) for row in raw])
    result = _extract_top_peaks_gpu(
        calibrated.view(-1, width), raw.view(-1, width),
        torch.cat(views, dim=-1).view(-1, width), torch.cat(centers, dim=1),
        max_peaks, cfg.nms_frac,
    )
    return tuple(t.view(images, q, *t.shape[1:]).transpose(0, 1) for t in result)


@torch.inference_mode()
def scan_gallery_dense_tokens_fast(
    backbone: DinoBackbone,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    cfg: Config,
    log_fn: Callable[..., None],
    smalls8: Sequence[np.ndarray | None] | None = None,
    s0_cal: np.ndarray | None = None,
) -> ScanResult:
    np_cnt = dataset.num_patches
    ni_cnt = dataset.num_images
    max_peaks = max(1, cfg.peaks_per_image)
    if np_cnt == 0 or ni_cnt == 0:
        return ScanResult(
            cal_score=np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32),
            raw_score=np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32),
            peaks_xy_s=np.zeros((np_cnt, ni_cnt, max_peaks, 3), dtype=np.float32),
            peaks_score=np.full((np_cnt, ni_cnt, max_peaks, 2), -1e9, dtype=np.float32),
            peaks_view=np.zeros((np_cnt, ni_cnt, max_peaks), dtype=np.uint8),
            image_snr=np.zeros((np_cnt, ni_cnt), dtype=np.float32),
            z_score=np.zeros((np_cnt, ni_cnt), dtype=np.float32),
        )

    t0 = time.perf_counter()
    dev = backbone.device
    q_res = 224
    q_toks: list[torch.Tensor] = []
    for s in range(0, np_cnt, 64):
        chunk = [sanitize_rgb(patch_imgs[i], fallback_size=q_res) for i in range(s, min(s + 64, np_cnt))]
        arrs = [
            cv2.resize(a, (q_res, q_res), interpolation=cv2.INTER_CUBIC)
            if (a.shape[0] != q_res or a.shape[1] != q_res)
            else a
            for a in chunk
        ]
        x = torch.from_numpy(np.stack(arrs, axis=0)).to(dev, dtype=torch.float32).permute(0, 3, 1, 2)
        tok, _ = backbone.extract_dense(x)
        q_toks.append(tok.reshape(len(chunk), 16, 16, backbone.embed_dim).permute(0, 3, 1, 2).float())
    q_grid = torch.cat(q_toks, dim=0)

    ks_list = (2, 3, 4, 5, 6)
    ker_banks: dict[int, torch.Tensor] = {}
    for ks in ks_list:
        qk = F.adaptive_avg_pool2d(q_grid, (ks, ks))
        qk = F.normalize(qk, dim=1)
        views = []
        for base in (qk, qk.flip(-1)):
            for r in range(4):
                views.append(torch.rot90(base, r, (-2, -1)))
        kv = torch.stack(views, dim=1).reshape(np_cnt * 8, -1) / float(ks * ks)
        ker_banks[ks] = kv.half() if dev.type == "cuda" else kv

    tile_res = 336
    grid_n = tile_res // 14
    cal_score = np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32)
    raw_score = np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32)
    peaks_xy_s = np.zeros((np_cnt, ni_cnt, max_peaks, 3), dtype=np.float32)
    peaks_score = np.full((np_cnt, ni_cnt, max_peaks, 2), -1e9, dtype=np.float32)
    peaks_view = np.zeros((np_cnt, ni_cnt, max_peaks), dtype=np.uint8)
    image_snr = np.zeros((np_cnt, ni_cnt), dtype=np.float32)

    img_paths = [im.path for im in dataset.images]
    high_vram_t2 = is_high_vram(dev)
    ensure_vram_headroom(dev, min_free_gib=3.0)
    img_bs = 48 if high_vram_t2 else 32

    pre_k = int(os.environ.get("ZM_T2_PRESCREEN_K", "0"))
    scan_js: list[int] = list(range(ni_cnt))
    has_s8_cpu = smalls8 is not None and len(smalls8) == ni_cnt
    has_s8_gpu = dev.type == "cuda" and ni_cnt > 0 and any(get_smalls8_gpu(img_paths[j]) is not None for j in range(min(ni_cnt, 8)))
    if (has_s8_cpu or has_s8_gpu) and pre_k > 0 and ni_cnt > pre_k:
        t_pre = time.perf_counter()
        pre_res = 280
        pre_grid = pre_res // 14
        pre_ks = (2, 3, 4)
        pre_scores = np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32)
        pre_bs = 64 if high_vram_t2 else 32
        pre_tiles: list[torch.Tensor] = []
        pre_slices: list[tuple[int, int, int]] = []

        def _flush_pre() -> None:
            if not pre_slices:
                return
            tb = torch.cat(pre_tiles, dim=0)
            tok_p, cln_p = backbone.extract_dense(tb)
            tmap = (
                (F.normalize(tok_p.float(), dim=-1) * cln_p.unsqueeze(-1))
                .reshape(tb.shape[0], pre_grid, pre_grid, backbone.embed_dim)
                .permute(0, 3, 1, 2)
            )
            t_all = tmap.half() if dev.type == "cuda" else tmap
            batch_scores = []
            for bj, st_t, ed_t in pre_slices:
                tm = t_all[st_t:ed_t]
                best_j = torch.full((np_cnt,), -1e9, device=dev, dtype=torch.float32)
                for ks in pre_ks:
                    sim = (ker_banks[ks] @ _tile_columns(tm, ks)).view(np_cnt, 8, -1)
                    best_j = torch.maximum(best_j, sim.amax(dim=(1, 2)).float())
                batch_scores.append(best_j)
            pre_scores[:, [item[0] for item in pre_slices]] = torch.stack(batch_scores, dim=1).cpu().numpy()
            pre_tiles.clear()
            pre_slices.clear()
            del tb, tok_p, cln_p, tmap, t_all

        for j in range(ni_cnt):
            s8_g = get_smalls8_gpu(img_paths[j]) if dev.type == "cuda" else None
            if s8_g is not None and s8_g.numel() > 0:
                hs8, ws8 = int(s8_g.shape[0]), int(s8_g.shape[1])
                ig = s8_g.permute(2, 0, 1).unsqueeze(0).float()
            elif has_s8_cpu and smalls8 is not None:
                im_s8 = smalls8[j]
                if im_s8 is None or im_s8.size == 0:
                    continue
                hs8, ws8 = im_s8.shape[:2]
                ig = (
                    torch.from_numpy(im_s8 if im_s8.flags.c_contiguous else np.ascontiguousarray(im_s8))
                    .to(dev, non_blocking=True)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                )
            else:
                continue
            st_t = len(pre_tiles)
            if hs8 > ws8:
                ts = max(64.0, float(hs8) / 1.75, float(ws8))
                ys = np.linspace(0.0, max(0.0, hs8 - ts), 2)
                for y0 in ys:
                    iy0 = int(round(y0))
                    iy1 = min(hs8, int(round(y0 + ts)))
                    if iy1 <= iy0:
                        continue
                    patch = ig[:, :, iy0:iy1, 0:ws8]
                    pre_tiles.append(F.interpolate(patch, (pre_res, pre_res), mode="bilinear", align_corners=False))
            else:
                ts = max(64.0, float(ws8) / 1.75, float(hs8))
                xs = np.linspace(0.0, max(0.0, ws8 - ts), 2)
                for x0 in xs:
                    ix0 = int(round(x0))
                    ix1 = min(ws8, int(round(x0 + ts)))
                    if ix1 <= ix0:
                        continue
                    patch = ig[:, :, 0:hs8, ix0:ix1]
                    pre_tiles.append(F.interpolate(patch, (pre_res, pre_res), mode="bilinear", align_corners=False))
            del ig
            if len(pre_tiles) > st_t:
                pre_slices.append((j, st_t, len(pre_tiles)))
                if len(pre_slices) >= pre_bs:
                    _flush_pre()
        _flush_pre()
        sel_set: set[int] = set()
        ord_pre = np.argsort(-pre_scores, axis=1, kind="stable")
        k_use = min(ni_cnt, pre_k)
        for i in range(np_cnt):
            sel_set.update(int(x) for x in ord_pre[i, :k_use])
            if s0_cal is not None and i < s0_cal.shape[0] and s0_cal.shape[1] == ni_cnt:
                ord_s0 = np.argsort(-s0_cal[i], kind="stable")
                sel_set.update(int(x) for x in ord_s0[: min(ni_cnt, 48)])
        if sel_set:
            scan_js = sorted(sel_set)
            log_fn(
                f"[tier2-prescreen] {len(scan_js)}/{ni_cnt} imgs selected for {np_cnt} queries "
                f"in {time.perf_counter() - t_pre:.1f}s"
            )

    batch_tiles: list[torch.Tensor] = []
    batch_slices: list[tuple[int, int, int, list[tuple[float, float, float, float]]]] = []
    coord_grids = {}
    for ks in ks_list:
        coords = torch.arange(grid_n - ks + 1, device=dev, dtype=torch.float32) + 0.5 * float(ks)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        coord_grids[ks] = (xx.reshape(1, -1), yy.reshape(1, -1))

    def _flush_dense_batch() -> None:
        if not batch_slices:
            return
        t_batch = torch.cat(batch_tiles, dim=0)
        tok, cln = backbone.extract_dense(t_batch)
        tok_map = (
            (F.normalize(tok.float(), dim=-1) * cln.unsqueeze(-1))
            .reshape(t_batch.shape[0], grid_n, grid_n, backbone.embed_dim)
            .permute(0, 3, 1, 2)
        )
        tok_all = tok_map.half() if dev.type == "cuda" else tok_map
        metas_gpu = torch.tensor([m for item in batch_slices for m in item[3]], device=dev, dtype=torch.float32)
        results = []
        t2_grp_lim = 16 if high_vram_t2 else 4
        for count, st_t, ed_t in _tile_groups(batch_slices, t2_grp_lim):
            results.append(_dense_peaks(
                tok_all[st_t:ed_t], metas_gpu[st_t:ed_t], count, ker_banks, coord_grids, max_peaks, cfg
            ))
        ids = [item[0] for item in batch_slices]
        for dest, group in zip((peaks_xy_s, peaks_score, peaks_view, image_snr), zip(*results)):
            dest[:, ids] = torch.cat(group, dim=1).cpu().numpy()
        cal_score[:, ids] = peaks_score[:, ids, 0, 0]
        raw_score[:, ids] = peaks_score[:, ids, 0, 1]
        batch_tiles.clear()
        batch_slices.clear()
        del t_batch, tok, cln, tok_map, tok_all

    def _append_img_tiles(j: int, img_g: torch.Tensor) -> None:
        h_orig, w_orig = dataset.images[j].height, dataset.images[j].width
        h4, w4 = int(img_g.shape[2]), int(img_g.shape[3])
        sx_orig = float(w_orig) / float(max(1, w4))
        sy_orig = float(h_orig) / float(max(1, h4))
        tiles: list[torch.Tensor] = []
        metas: list[tuple[float, float, float, float]] = []
        for nx, ny, ov in ((3, 2, 0.25), (2, 1, 0.25)):
            tw = float(w4) / max(1.0, nx - (nx - 1) * ov)
            th = float(h4) / max(1.0, ny - (ny - 1) * ov)
            ts = max(64.0, tw, th)
            xs = np.linspace(0.0, max(0.0, w4 - ts), nx)
            ys = np.linspace(0.0, max(0.0, h4 - ts), ny)
            for y0 in ys:
                for x0 in xs:
                    ix0, iy0 = int(round(x0)), int(round(y0))
                    ix1, iy1 = min(w4, int(round(x0 + ts))), min(h4, int(round(y0 + ts)))
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    patch = img_g[:, :, iy0:iy1, ix0:ix1]
                    tiles.append(F.interpolate(patch, (tile_res, tile_res), mode="bilinear", align_corners=False))
                    metas.append(
                        (
                            ix0 * sx_orig,
                            iy0 * sy_orig,
                            float(ix1 - ix0) * sx_orig / float(grid_n),
                            float(iy1 - iy0) * sy_orig / float(grid_n),
                        )
                    )
        if not tiles:
            return
        st_t = len(batch_tiles)
        batch_tiles.extend(tiles)
        batch_slices.append((j, st_t, len(batch_tiles), metas))

    io_w_t2 = max(4, min(64 if os.name != "nt" else 8, int(os.cpu_count() or cfg.io_threads)))
    ahead_t2 = 24 if os.name != "nt" else 8
    raw_t2_s4 = os.environ.get("ZM_T2_GPU_S4")
    if raw_t2_s4 is not None and raw_t2_s4.strip() != "":
        use_gpu_s4 = dev.type == "cuda" and raw_t2_s4.strip().lower() not in ("0", "false", "no", "off")
    else:
        use_gpu_s4 = dev.type == "cuda" and high_vram_t2
    if use_gpu_s4:
        from .t0_native.gjpeg_rgb_cuda import decode_batch_420_gpu_rgb4, _read_jpeg_bytes_cached_or_disk
        t2_pin_holder = get_pin_holder()
        t2_hdr_cache = get_jpeg_hdr_cache()
        chunks = [scan_js[s : s + img_bs] for s in range(0, len(scan_js), img_bs)]
        with ThreadPoolExecutor(max_workers=io_w_t2) as pool:
            raw_fut_chunks: list[list[object] | None] = [
                [pool.submit(_read_jpeg_bytes_cached_or_disk, img_paths[jj]) for jj in c_js]
                for c_js in chunks[:2]
            ]
            for ci, c_js in enumerate(chunks):
                if ci + 2 < len(chunks):
                    raw_fut_chunks.append([pool.submit(_read_jpeg_bytes_cached_or_disk, img_paths[jj]) for jj in chunks[ci + 2]])
                futs_ci = raw_fut_chunks[ci]
                raw_fut_chunks[ci] = None
                assert futs_ci is not None
                raw_chunk = [f.result() for f in futs_ci]
                c_paths = [img_paths[jj] for jj in c_js]
                gpu_b = decode_batch_420_gpu_rgb4(
                    raw_chunk, dev, hdr_cache=t2_hdr_cache, cache_keys=c_paths,
                    pin_holder=t2_pin_holder, return_gpu=True,
                )
                del raw_chunk
                fb_futs = {
                    li: pool.submit(_read_reduced, img_paths[c_js[li]], 4)
                    for li in range(len(c_js))
                    if gpu_b is None or li not in gpu_b.orig_idx_to_slot
                }
                for li, j in enumerate(c_js):
                    img_g = gpu_b.get_gpu_nchw_f32(li) if gpu_b is not None else None
                    if img_g is None:
                        rgb4 = fb_futs[li].result()
                        if rgb4 is None or rgb4.size == 0:
                            continue
                        img_g = (
                            torch.from_numpy(rgb4 if rgb4.flags.c_contiguous else np.ascontiguousarray(rgb4))
                            .to(dev, non_blocking=True)
                            .permute(2, 0, 1)
                            .unsqueeze(0)
                            .float()
                        )
                    _append_img_tiles(j, img_g)
                    del img_g
                del gpu_b
                if len(batch_slices) >= img_bs:
                    _flush_dense_batch()
    else:
        scan_paths = [img_paths[j] for j in scan_js]
        with ThreadPoolExecutor(max_workers=io_w_t2) as pool:
            for j, rgb4 in zip(scan_js, prefetch(pool, lambda p: _read_reduced(p, 4), scan_paths, ahead=ahead_t2)):
                if rgb4 is None or rgb4.size == 0:
                    continue
                img_g = (
                    torch.from_numpy(rgb4 if rgb4.flags.c_contiguous else np.ascontiguousarray(rgb4))
                    .to(dev, non_blocking=True)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                )
                _append_img_tiles(j, img_g)
                del img_g
                if len(batch_slices) >= img_bs:
                    _flush_dense_batch()
    _flush_dense_batch()

    rr_k = min(ni_cnt, max(cfg.top_k + 16, 64))
    order_d = np.argsort(-cal_score, axis=1, kind="stable")
    jobs_1b: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i in range(np_cnt):
        for r in range(rr_k):
            j = int(order_d[i, r])
            for p in range(min(2, max_peaks)):
                if float(peaks_xy_s[i, j, p, 2]) > 0.0:
                    jobs_1b[j].append((i, p))

    if jobs_1b:
        q_crop_emb = encode_queries(backbone, patch_imgs, 168, cfg.batch_size).view(np_cnt, 8, -1)
        rr_imgs = sorted(jobs_1b.keys(), key=lambda idx: (-len(jobs_1b[idx]), idx))
        buf_crops: list[torch.Tensor] = []
        buf_meta: list[tuple[int, int, int]] = []
        crop_best = np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32)

        def _flush_rr() -> None:
            if not buf_crops:
                return
            xb = torch.cat(buf_crops, dim=0)
            emb = backbone.embed_global(xb).half()
            q_idx_t = torch.tensor([m[0] for m in buf_meta], device=dev, dtype=torch.long)
            sims = torch.bmm(q_crop_emb[q_idx_t], emb.unsqueeze(-1)).squeeze(-1).float()
            vmax, vidx = sims.max(dim=1)
            for (qi, ji, pk), sv, vi in zip(buf_meta, vmax.cpu().tolist(), vidx.cpu().tolist()):
                peaks_score[qi, ji, pk, 1] = float(sv)
                peaks_view[qi, ji, pk] = int(vi)
                if float(sv) > crop_best[qi, ji]:
                    crop_best[qi, ji] = float(sv)
            buf_crops.clear()
            buf_meta.clear()

        def _load_rr(j_idx: int) -> tuple[np.ndarray | None, int, int]:
            im_meta = dataset.images[j_idx]
            min_sw = min((float(peaks_xy_s[qi_r, j_idx, pk_r, 2]) for qi_r, pk_r in jobs_1b[j_idx]), default=0.0)
            if min_sw >= 336.0 and im_meta.width >= 1024 and im_meta.height >= 1024:
                return read_rgb_half(im_meta.path, im_meta.width, im_meta.height)
            rgb_f = read_rgb(im_meta.path)
            if rgb_f is None:
                return None, 0, 0
            return rgb_f, int(rgb_f.shape[1]), int(rgb_f.shape[0])

        ahead_rr = 16 if os.name != "nt" else 8
        use_gpu_rr = (
            dev.type == "cuda"
            and os.environ.get("ZM_T2_GPU_RR", "1").strip().lower() not in ("0", "false", "no", "off")
            and get_gjpeg_kernels(dev) is not None
        )
        rr_bs_lim = min(cfg.batch_size, 512 if high_vram_t2 else 256)
        cpu_rr_imgs: list[int] = []
        if use_gpu_rr:
            from .t0_native.gjpeg_rgb_cuda import _read_jpeg_bytes_cached_or_disk
            rr_pin_holder = get_pin_holder()
            rr_hdr_cache = get_jpeg_hdr_cache()
            jpg_rr_imgs: list[int] = []
            for j in rr_imgs:
                p_j = dataset.images[j].path
                if (not is_rgb_cached(p_j)) and p_j.lower().endswith((".jpg", ".jpeg")):
                    jpg_rr_imgs.append(j)
                else:
                    cpu_rr_imgs.append(j)
            rr_gpu_bs = 64 if high_vram_t2 else 32
            with ThreadPoolExecutor(max_workers=io_w_t2) as pool:
                for g0 in range(0, len(jpg_rr_imgs), rr_gpu_bs):
                    c_js = jpg_rr_imgs[g0 : g0 + rr_gpu_bs]
                    c_paths = [dataset.images[jj].path for jj in c_js]
                    raws_rr = list(pool.map(_read_jpeg_bytes_cached_or_disk, c_paths))
                    roi_lists_rr: list[list[tuple[int, int, int, int]]] = []
                    crop_specs: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
                    for ci, jj in enumerate(c_js):
                        im_m = dataset.images[jj]
                        w_o, h_o = int(im_m.width), int(im_m.height)
                        boxes_j: list[tuple[int, int, int, int]] = []
                        specs_j: list[tuple[int, int, int, int, int, int, int]] = []
                        for qi_r, pk_r in jobs_1b[jj]:
                            cx, cy, sw = map(float, peaks_xy_s[qi_r, jj, pk_r])
                            s_i = max(64, min(max(h_o, w_o), int(round(sw))))
                            x0 = max(0, min(max(0, w_o - s_i), int(round(cx - 0.5 * s_i))))
                            y0 = max(0, min(max(0, h_o - s_i), int(round(cy - 0.5 * s_i))))
                            x1 = min(w_o, x0 + s_i)
                            y1 = min(h_o, y0 + s_i)
                            if x1 <= x0 or y1 <= y0:
                                continue
                            boxes_j.append((x0, y0, x1, y1))
                            specs_j.append((qi_r, pk_r, x0, y0, x1, y1, s_i))
                        m_boxes, m_assign = _merge_img_rois(boxes_j, w_o, h_o)
                        roi_lists_rr.append(m_boxes)
                        for (qi_r, pk_r, x0, y0, x1, y1, s_i), l_rid in zip(specs_j, m_assign):
                            crop_specs.append((ci, l_rid, jj, qi_r, pk_r, x0, y0, x1, y1, s_i))
                    mb_rr = decode_batch_420_gpu_multi_rois(
                        raws_rr, roi_lists_rr, dev, hdr_cache=rr_hdr_cache,
                        cache_keys=c_paths, pin_holder=rr_pin_holder,
                    )
                    del raws_rr
                    if mb_rr is None:
                        cpu_rr_imgs.extend(c_js)
                        continue
                    ok_rr: set[int] = set()
                    for ci, jj in enumerate(c_js):
                        if mb_rr.img_ok_by_orig.get(ci, False):
                            ok_rr.add(ci)
                        else:
                            cpu_rr_imgs.append(jj)
                    for ci, l_rid, jj, qi_r, pk_r, x0, y0, x1, y1, s_i in crop_specs:
                        if ci not in ok_rr:
                            continue
                        rid = mb_rr.roi_slices_by_orig[ci][l_rid]
                        rx0_r = int(mb_rr.roi_rx0_np[rid])
                        ry0_r = int(mb_rr.roi_ry0_np[rid])
                        rw_r = int(mb_rr.roi_rw_np[rid])
                        rh_r = int(mb_rr.roi_rh_np[rid])
                        o_r = int(mb_rr.roi_rgb_off_np[rid])
                        lx0 = max(0, min(rw_r, x0 - rx0_r))
                        ly0 = max(0, min(rh_r, y0 - ry0_r))
                        lx1 = max(lx0, min(rw_r, x1 - rx0_r))
                        ly1 = max(ly0, min(rh_r, y1 - ry0_r))
                        if lx1 <= lx0 or ly1 <= ly0:
                            continue
                        t_roi = mb_rr.d_out_rgbs[o_r : o_r + rw_r * rh_r * 3].view(rh_r, rw_r, 3)
                        patch = t_roi[ly0:ly1, lx0:lx1].permute(2, 0, 1).unsqueeze(0).float()
                        patch = F.interpolate(
                            patch, (168, 168), mode="bilinear", align_corners=False, antialias=(s_i > 168)
                        ).clamp_(0.0, 255.0)
                        buf_crops.append(patch)
                        buf_meta.append((qi_r, jj, pk_r))
                        if len(buf_crops) >= rr_bs_lim:
                            _flush_rr()
                    del mb_rr
        else:
            cpu_rr_imgs = rr_imgs

        if cpu_rr_imgs:
            with ThreadPoolExecutor(max_workers=io_w_t2) as pool:
                for j, (rgb, w_orig_j, h_orig_j) in zip(cpu_rr_imgs, prefetch(pool, _load_rr, cpu_rr_imgs, ahead=ahead_rr)):
                    if rgb is None or rgb.size == 0:
                        continue
                    img_g = (
                        torch.from_numpy(np.ascontiguousarray(rgb))
                        .to(dev, non_blocking=True)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                    )
                    _, _, h_i, w_i = img_g.shape
                    sx_r = float(w_i) / float(max(1, w_orig_j))
                    sy_r = float(h_i) / float(max(1, h_orig_j))
                    s_r = 0.5 * (sx_r + sy_r)
                    for i, p in jobs_1b[j]:
                        cx, cy, sw = map(float, peaks_xy_s[i, j, p])
                        cx_l, cy_l, sw_l = cx * sx_r, cy * sy_r, sw * s_r
                        s_i = max(64, min(max(h_i, w_i), int(round(sw_l))))
                        x0 = max(0, min(max(0, w_i - s_i), int(round(cx_l - 0.5 * s_i))))
                        y0 = max(0, min(max(0, h_i - s_i), int(round(cy_l - 0.5 * s_i))))
                        patch = img_g[:, :, y0 : min(h_i, y0 + s_i), x0 : min(w_i, x0 + s_i)].float()
                        patch = F.interpolate(
                            patch, (168, 168), mode="bilinear", align_corners=False, antialias=(s_i > 168)
                        ).clamp_(0.0, 255.0)
                        buf_crops.append(patch)
                        buf_meta.append((i, j, p))
                        if len(buf_crops) >= rr_bs_lim:
                            _flush_rr()
                    del img_g
        _flush_rr()
        for i in range(np_cnt):
            top_js = order_d[i, :rr_k]
            valid = crop_best[i, top_js] > -1e8
            if valid.sum() >= 2:
                d_v = cal_score[i, top_js[valid]]
                c_v = crop_best[i, top_js[valid]]
                d_med, d_std = float(np.median(d_v)), max(float(np.std(d_v)), 1e-4)
                c_med, c_std = float(np.median(c_v)), max(float(np.std(c_v)), 1e-4)
                for j in top_js:
                    if crop_best[i, j] > -1e8:
                        zd = (float(cal_score[i, j]) - d_med) / d_std
                        zc = (float(crop_best[i, j]) - c_med) / c_std
                        cal_score[i, j] = float(d_med + (0.40 * zd + 0.60 * zc) * d_std)
                        raw_score[i, j] = float(crop_best[i, j])

    if len(scan_js) < ni_cnt:
        z_mat = np.full((np_cnt, ni_cnt), -5.0, dtype=np.float32)
        if scan_js:
            z_mat[:, scan_js] = compute_robust_z(cal_score[:, scan_js])
    else:
        z_mat = compute_robust_z(cal_score)
    log_fn(f"[tier2-dense-s1] scanned {len(scan_js)}/{ni_cnt} imgs for {np_cnt} outlier queries in {time.perf_counter() - t0:.1f}s")
    return ScanResult(
        cal_score=cal_score,
        raw_score=raw_score,
        peaks_xy_s=peaks_xy_s,
        peaks_score=peaks_score,
        peaks_view=peaks_view,
        image_snr=image_snr,
        z_score=z_mat,
    )
