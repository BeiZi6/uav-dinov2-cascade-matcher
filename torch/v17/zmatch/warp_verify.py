from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import math
import os
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .aligned_verify import AlignedQueryBank
from .backbone import DinoBackbone, is_high_vram
from .io_utils import prefetch, read_rgb, read_rgb_half, sanitize_rgb
from .sift_geo import _grid_coverage_4x4
from .types import Config, Dataset, LocalGeoResult, WarpVerifyResult

_MAGSAC = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
from .cpu_verify import (
    _ECC_U,
    _ECC_V,
    _ECC_XX,
    _ECC_YY,
    _PSF_SIGMAS,
    _block_metrics,
    _block_p25_and_center,
    _compute_burst_consensus_diff,
    _extract_h_geom,
    _outer_rim_p10,
    _prep_query_photo,
    _refine_affine_ecc_from_h,
    _refine_sim2_ecc,
    _score_warped_patch,
    _snap_translation_homography,
    _validate_ecc_mat,
    _verify_direct_2dof_core,
    _verify_direct_3x_2dof,
    _warm_ecc_cache,
    _warp_padded_gray,
    _warp_roi_perspective,
    _zncc,
    compute_photometric_metrics,
)


def query_view_pts_to_orig128(pts: np.ndarray, q_res: float, view_idx: int) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    u = (pts[:, 0].astype(np.float64) + 0.5) / float(q_res) - 0.5
    v = (pts[:, 1].astype(np.float64) + 0.5) / float(q_res) - 0.5
    k = view_idx % 4
    for _ in range(k):
        u, v = -v, u
    if view_idx >= 4:
        u = -u
    x = (u + 0.5) * 128.0 - 0.5
    y = (v + 0.5) * 128.0 - 0.5
    return np.stack((x, y), axis=1).astype(np.float32)


def gallery_crop_pts_to_full(
    pts: np.ndarray,
    search_res: float,
    cx: float,
    cy: float,
    a: float,
    b: float,
    view_idx: int,
) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    u_c = (pts[:, 0].astype(np.float64) + 0.5) / float(search_res) - 0.5
    v_c = (pts[:, 1].astype(np.float64) + 0.5) / float(search_res) - 0.5
    if view_idx >= 4:
        u_c = -u_c
    for _ in range(view_idx % 4):
        u_c, v_c = v_c, -u_c
    gx = cx + a * u_c - b * v_c - 0.5
    gy = cy + b * u_c + a * v_c - 0.5
    return np.stack((gx, gy), axis=1).astype(np.float32)


def fit_canonical_similarity(
    corr_q: np.ndarray,
    corr_g: np.ndarray,
    corr_w: np.ndarray,
) -> tuple[float, float, int]:
    if len(corr_q) < 2:
        return 0.0, 0.0, 0
    w = np.maximum(corr_w.astype(np.float64), 1e-4)
    w_sum = float(w.sum())
    if w_sum <= 1e-8:
        return 0.0, 0.0, 0
    wn = w / w_sum
    uq0 = (corr_q[:, 0].astype(np.float64) + 0.5) / 128.0 - 0.5
    vq0 = (corr_q[:, 1].astype(np.float64) + 0.5) / 128.0 - 0.5
    gx = corr_g[:, 0].astype(np.float64) + 0.5
    gy = corr_g[:, 1].astype(np.float64) + 0.5
    gxm = float((wn * gx).sum())
    gym = float((wn * gy).sum())
    rcx = gx - gxm
    rcy = gy - gym

    best_err = float("inf")
    best_abv = (0.0, 0.0, 0)
    for vid, sign in ((0, 1.0), (4, -1.0)):
        uq = uq0 * sign
        vq = vq0
        uqm = float((wn * uq).sum())
        vqm = float((wn * vq).sum())
        qu = uq - uqm
        qv = vq - vqm
        denom = float((w * (qu * qu + qv * qv)).sum())
        if denom <= 1e-8:
            continue
        a = float((w * (qu * rcx + qv * rcy)).sum()) / denom
        b = float((w * (qu * rcy - qv * rcx)).sum()) / denom
        px = a * qu - b * qv
        py = b * qu + a * qv
        err = float((wn * ((px - rcx) ** 2 + (py - rcy) ** 2)).sum())
        if err < best_err:
            best_err = err
            best_abv = (a, b, vid)
    return best_abv


def extract_canonical_corrs(
    src_v: np.ndarray,
    dst_r: np.ndarray,
    conf: np.ndarray,
    q_res: float,
    q_view_idx: int,
    search_res: float,
    tf_wide_cx: float,
    tf_wide_cy: float,
    tf_wide_a: float,
    tf_wide_b: float,
    tf_wide_view: int,
    max_keep: int = 320,
    inl_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(src_v)
    if n == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    if n > max_keep:
        if inl_mask is not None and len(inl_mask) == n:
            inl_idx = np.flatnonzero(inl_mask)
            if len(inl_idx) > max_keep:
                sel = inl_idx[np.argpartition(-conf[inl_idx], max_keep)[:max_keep]]
            elif len(inl_idx) == max_keep:
                sel = inl_idx
            else:
                out_idx = np.flatnonzero(~inl_mask)
                rem = max_keep - len(inl_idx)
                if len(out_idx) > rem:
                    out_idx = out_idx[np.argpartition(-conf[out_idx], rem)[:rem]]
                sel = np.concatenate((inl_idx, out_idx), axis=0)
        else:
            sel = np.argpartition(-conf, max_keep)[:max_keep]
        src_v = src_v[sel]
        dst_r = dst_r[sel]
        conf = conf[sel]
    cq = query_view_pts_to_orig128(src_v, q_res, q_view_idx)
    cg = gallery_crop_pts_to_full(
        dst_r, search_res, tf_wide_cx, tf_wide_cy, tf_wide_a, tf_wide_b, tf_wide_view
    )
    return cq, cg, conf.astype(np.float32, copy=False)


def _solve_homography_orient(
    src: np.ndarray,
    dst: np.ndarray,
    w: np.ndarray,
    img_w: int,
    img_h: int,
    flip_q: bool,
) -> tuple[
    np.ndarray | None,
    int,
    int,
    int,
    float,
    float,
    float,
    tuple[float, float] | None,
    float,
    np.ndarray | None,
]:
    if flip_q:
        dst_u = dst.copy()
        dst_u[:, 0] = 127.0 - dst_u[:, 0]
    else:
        dst_u = dst

    H_u, mask = cv2.findHomography(
        src, dst_u, _MAGSAC, 2.5, maxIters=2000, confidence=0.998
    )
    if H_u is None or mask is None or not np.all(np.isfinite(H_u)):
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None

    inl = mask.ravel().astype(bool)
    n_inl = int(inl.sum())
    if n_inl < 4:
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None

    if flip_q:
        F_x = np.array([[-1.0, 0.0, 127.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_mat = F_x @ H_u.astype(np.float64)
    else:
        H_mat = H_u.astype(np.float64)

    try:
        H_inv = np.linalg.inv(H_mat)
    except np.linalg.LinAlgError:
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None
    if not np.all(np.isfinite(H_inv)):
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None

    q_corners = np.float32([[0.0, 0.0], [127.0, 0.0], [127.0, 127.0], [0.0, 127.0], [63.5, 63.5]])
    gal_q = cv2.perspectiveTransform(q_corners.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    if not np.all(np.isfinite(gal_q)):
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None

    cx, cy = float(gal_q[4, 0]) + 0.5, float(gal_q[4, 1]) + 0.5
    if cx < -64.0 or cx > float(img_w) + 64.0 or cy < -64.0 or cy > float(img_h) + 64.0:
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None

    u_edge = gal_q[1] - gal_q[0]
    v_edge = gal_q[3] - gal_q[0]
    u_len = float(np.linalg.norm(u_edge))
    v_len = float(np.linalg.norm(v_edge))
    if u_len < 16.0 or v_len < 16.0 or u_len > 2200.0 or v_len > 2200.0:
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None
    aniso = max(u_len, v_len) / max(1e-6, min(u_len, v_len))
    if aniso > 2.8:
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None
    area_signed = float(u_edge[0] * v_edge[1] - u_edge[1] * v_edge[0])
    if abs(area_signed) < 256.0:
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None
    est_scale = math.sqrt(abs(area_signed))

    proj = cv2.perspectiveTransform(src[inl].reshape(-1, 1, 2), H_mat).reshape(-1, 2)
    errs = np.linalg.norm(proj - dst[inl], axis=1)
    tight_1px = int((errs < 1.0).sum())
    med_err = float(np.median(errs))
    cov = _grid_coverage_4x4(dst[inl], 128.0)

    gauss_w = w[inl] * np.exp(-0.5 * (errs / 0.75) ** 2)
    gauss_score = float(gauss_w.sum()) * (0.45 + 0.55 * cov)

    A_sim, mask_sim = cv2.estimateAffinePartial2D(
        src, dst_u, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=1000, confidence=0.99
    )
    n_sim = int(mask_sim.sum()) if (A_sim is not None and mask_sim is not None) else 0
    H_sim: np.ndarray | None = None
    if A_sim is not None and n_sim >= 10 and np.all(np.isfinite(A_sim)):
        H_s = np.eye(3, dtype=np.float64)
        H_s[:2, :] = A_sim.astype(np.float64)
        if flip_q:
            F_x = np.array([[-1.0, 0.0, 127.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_s = F_x @ H_s
        try:
            H_s_inv = np.linalg.inv(H_s)
            if np.all(np.isfinite(H_s_inv)):
                s_c = cv2.perspectiveTransform(q_corners.reshape(-1, 1, 2), H_s_inv).reshape(-1, 2)
                if np.all(np.isfinite(s_c)):
                    scx, scy = float(s_c[4, 0]) + 0.5, float(s_c[4, 1]) + 0.5
                    su = float(np.linalg.norm(s_c[1] - s_c[0]))
                    sv = float(np.linalg.norm(s_c[3] - s_c[0]))
                    if (
                        -64.0 <= scx <= float(img_w) + 64.0
                        and -64.0 <= scy <= float(img_h) + 64.0
                        and 16.0 <= su <= 2200.0
                        and 16.0 <= sv <= 2200.0
                    ):
                        H_sim = H_s
        except np.linalg.LinAlgError:
            H_sim = None

    return H_mat, n_inl, n_sim, tight_1px, gauss_score, med_err, cov, (cx, cy), est_scale, H_sim


def solve_canonical_homography(
    gal_pts: np.ndarray,
    q_pts_128: np.ndarray,
    weights: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[
    np.ndarray | None,
    int,
    int,
    int,
    float,
    float,
    float,
    tuple[float, float] | None,
    float,
    np.ndarray | None,
]:
    if len(gal_pts) < 4:
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None

    src = gal_pts.astype(np.float32)
    dst = q_pts_128.astype(np.float32)
    w = weights.astype(np.float32)

    _, _, v_hint = fit_canonical_similarity(dst, src, w)
    first_flip = v_hint >= 4
    res1 = _solve_homography_orient(src, dst, w, img_w, img_h, first_flip)
    if res1[0] is not None and res1[1] >= max(24, int(0.45 * len(src))):
        return res1
    res2 = _solve_homography_orient(src, dst, w, img_w, img_h, not first_flip)
    if res2[0] is None:
        return res1
    if res1[0] is None:
        return res2
    return res2 if (res2[4], res2[1]) > (res1[4], res1[1]) else res1




def _align_and_score_pair(
    rgb_img: np.ndarray,
    H_img: int,
    W_img: int,
    q_pc: tuple,
    H_mat: np.ndarray,
    center: tuple[float, float] | None,
    n_inl: int,
    H_sim: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    tuple[float, float] | None,
    float,
    float,
    np.ndarray,
    float,
    float,
    float,
    bool,
]:
    qg = q_pc[0]
    qg_s = q_pc[7]
    q_hp_c = q_pc[8]
    q_hp_s = q_pc[9]

    w144, v128 = _warp_roi_perspective(rgb_img, H_mat, 128, pad_px=8)
    w128 = w144[8:136, 8:136]
    best_m = _score_warped_patch(q_pc, w144, v128)
    base_psf = best_m[3]
    H_pre = H_mat
    c_use = center

    if n_inl >= 8 and v128 >= 0.55 and best_m[3] < 0.85:
        H_snap = _snap_translation_homography(rgb_img, H_mat, qg, max_shift=8)
        if H_snap is not None:
            try:
                H_snap_inv = np.linalg.inv(H_snap)
                if np.all(np.isfinite(H_snap_inv)):
                    c_s = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), H_snap_inv)[0, 0]
                    sx, sy = float(c_s[0]) + 0.5, float(c_s[1]) + 0.5
                    if -64.0 <= sx <= float(W_img) + 64.0 and -64.0 <= sy <= float(H_img) + 64.0:
                        w_s144, v_s = _warp_roi_perspective(rgb_img, H_snap, 128, pad_px=8)
                        if v_s >= 0.50:
                            m_s = _score_warped_patch(q_pc, w_s144, v_s)
                            if m_s[3] > best_m[3] + 0.01:
                                H_pre = H_snap
                                w128, v128 = w_s144[8:136, 8:136], v_s
                                best_m = m_s
                                if m_s[3] >= 0.55 and (m_s[3] >= base_psf + 0.015 or m_s[3] >= 0.72):
                                    c_use = (sx, sy)
            except np.linalg.LinAlgError:
                pass

    H_use = H_pre
    v_use = v128
    w_use = w128
    direct_hp = 0.0
    direct_raw_l1 = 999.0
    direct_min_blk = 0.0
    direct_valid = False
    direct_done_early = False
    if (
        v_use >= 0.50
        and best_m[3] >= 0.72
        and os.environ.get("ZM_2C_DIRECT_FIRST", "1").strip().lower() not in ("0", "false", "no", "off")
    ):
        h_geom_e = _extract_h_geom(H_use)
        if h_geom_e is not None:
            cx_e, cy_e, sc_e, ang_e, flp_e = h_geom_e
            ang_res_e = abs(ang_e - 90.0 * round(ang_e / 90.0))
            if 372.0 <= sc_e <= 396.0 and ang_res_e <= 2.0 and not flp_e:
                direct_hp, direct_raw_l1, direct_min_blk, direct_valid, c_dir_e, w_dir_e = _verify_direct_2dof_core(
                    rgb_img, q_pc, cx_e, cy_e, sc_e, ang_e, flp_e
                )
                if direct_valid and direct_hp >= 0.97 and direct_raw_l1 <= 3.5 and w_dir_e is not None and c_dir_e is not None:
                    m_dir = _score_warped_patch(q_pc, w_dir_e, 1.0)
                    if m_dir[3] > best_m[3]:
                        best_m = m_dir
                    c_use = c_dir_e
                    w_use = w_dir_e
                    v_use = 1.0
                    k90_e = int(round(ang_e / 90.0)) % 4
                    rad_e = math.radians(-90.0 * float(k90_e))
                    ce_v = math.cos(rad_e)
                    se_v = math.sin(rad_e)
                    inv_se = 128.0 / 384.0
                    a00_e = ce_v * inv_se
                    a01_e = -se_v * inv_se
                    a10_e = se_v * inv_se
                    a11_e = ce_v * inv_se
                    tx_e = 63.5 - a00_e * (float(c_dir_e[0]) - 0.5) - a01_e * (float(c_dir_e[1]) - 0.5)
                    ty_e = 63.5 - a10_e * (float(c_dir_e[0]) - 0.5) - a11_e * (float(c_dir_e[1]) - 0.5)
                    H_use = np.array([[a00_e, a01_e, tx_e], [a10_e, a11_e, ty_e], [0.0, 0.0, 1.0]], dtype=np.float64)
                    direct_done_early = True

    if (not direct_done_early) and n_inl >= 8 and v128 >= 0.50 and best_m[1] < 0.996:
        wg = cv2.cvtColor(w128, cv2.COLOR_RGB2GRAY).astype(np.float32)
        q_hp = q_pc[1]
        q_sh = float(q_hp[4:-4, 4:-4].std()) / max(2.0, float(qg[4:-4, 4:-4].std()))
        w_hp0 = wg - cv2.GaussianBlur(wg, (15, 15), 3.0)
        w_sh = float(w_hp0[4:-4, 4:-4].std()) / max(2.0, float(wg[4:-4, 4:-4].std()))
        ecc_blur_sig = 1.2 if q_sh < 0.78 * w_sh else 0.0
        wg_e = cv2.GaussianBlur(wg, (0, 0), ecc_blur_sig) if ecc_blur_sig > 0.0 else wg
        wg_s = cv2.GaussianBlur(wg_e, (7, 7), 1.5)[8:-8, 8:-8]
        w_hp_c = (wg_e - cv2.GaussianBlur(wg_e, (15, 15), 3.0))[8:-8, 8:-8]
        w_hp_s = cv2.GaussianBlur(w_hp_c, (7, 7), 1.5)

        crit_c = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-3)
        crit_f = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5)
        crit_h = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-5)
        for idx_s, (cq, cw, fq, fw) in enumerate(
            ((q_hp_s, w_hp_s, q_hp_c, w_hp_c), (qg_s, wg_s, qg_s, wg_s))
        ):
            if idx_s == 1 and best_m[3] >= 0.85:
                break
            w_euc = np.eye(2, 3, dtype=np.float32)
            if best_m[3] < 0.88:
                try:
                    _, w_euc = cv2.findTransformECC(cq, cw, w_euc, cv2.MOTION_EUCLIDEAN, crit_c, None, 3)
                    if _validate_ecc_mat(w_euc, max_drift=10.5, max_aniso=1.40) is None:
                        w_euc = np.eye(2, 3, dtype=np.float32)
                except cv2.error:
                    w_euc = np.eye(2, 3, dtype=np.float32)

            M_ok: np.ndarray | None = None
            wm_aff = w_euc.copy()
            aff_aniso = 1.20 if best_m[3] >= 0.75 else 1.40
            try:
                _, wm_aff = cv2.findTransformECC(fq, fw, wm_aff, cv2.MOTION_AFFINE, crit_f, None, 3)
                M_ok = _validate_ecc_mat(wm_aff, max_drift=10.5, max_aniso=aff_aniso)
            except cv2.error:
                M_ok = None
            if M_ok is None and best_m[3] >= 0.75:
                try:
                    wm_e2 = w_euc.copy()
                    _, wm_e2 = cv2.findTransformECC(fq, fw, wm_e2, cv2.MOTION_EUCLIDEAN, crit_f, None, 3)
                    M_ok = _validate_ecc_mat(wm_e2, max_drift=10.5, max_aniso=1.05)
                    if M_ok is not None:
                        wm_aff = wm_e2
                except cv2.error:
                    M_ok = None
            if M_ok is None:
                M_ok = _validate_ecc_mat(w_euc, max_drift=10.5, max_aniso=1.40)
                wm_aff = w_euc.copy()
            cand_mats: list[np.ndarray] = []
            if M_ok is not None:
                cand_mats.append(M_ok)
                if idx_s == 0 and 0.45 <= best_m[3] < 0.78:
                    wh = np.eye(3, dtype=np.float32)
                    wh[:2, :] = wm_aff
                    try:
                        _, wh = cv2.findTransformECC(fq, fw, wh, cv2.MOTION_HOMOGRAPHY, crit_h, None, 3)
                        M_h = _validate_ecc_mat(wh, max_drift=10.5, max_aniso=1.40)
                        if M_h is not None:
                            cand_mats.append(M_h)
                    except cv2.error:
                        pass
            for M_try in cand_mats:
                try:
                    H_cand = np.linalg.inv(M_try) @ H_pre
                    H_cand_inv = np.linalg.inv(H_cand)
                except np.linalg.LinAlgError:
                    continue
                if not (np.all(np.isfinite(H_cand)) and np.all(np.isfinite(H_cand_inv))):
                    continue
                c_ref = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), H_cand_inv)[0, 0]
                rx, ry = float(c_ref[0]) + 0.5, float(c_ref[1]) + 0.5
                if not (-64.0 <= rx <= float(W_img) + 64.0 and -64.0 <= ry <= float(H_img) + 64.0):
                    continue
                w_r144, v_r = _warp_roi_perspective(rgb_img, H_cand, 128, pad_px=8)
                if v_r < 0.50:
                    continue
                m_r = _score_warped_patch(q_pc, w_r144, v_r)
                if m_r[3] > best_m[3] + 1e-5:
                    H_use = H_cand
                    v_use = v_r
                    w_use = w_r144[8:136, 8:136]
                    best_m = m_r
                    if m_r[3] >= 0.55 and (m_r[3] >= base_psf + 0.015 or m_r[3] >= 0.72):
                        c_use = (rx, ry)

        if best_m[3] >= 0.72 and best_m[1] < 0.996 and v_use >= 0.50:
            H_s2 = _refine_sim2_ecc(rgb_img, H_use, q_pc, ecc_blur_sig=ecc_blur_sig, coarse=(best_m[3] < 0.86))
            if H_s2 is not None:
                try:
                    H_s2_inv = np.linalg.inv(H_s2)
                except np.linalg.LinAlgError:
                    H_s2_inv = None
                if H_s2_inv is not None and np.all(np.isfinite(H_s2)) and np.all(np.isfinite(H_s2_inv)):
                    c_ref2 = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), H_s2_inv)[0, 0]
                    rx2, ry2 = float(c_ref2[0]) + 0.5, float(c_ref2[1]) + 0.5
                    if -64.0 <= rx2 <= float(W_img) + 64.0 and -64.0 <= ry2 <= float(H_img) + 64.0:
                        w_r2_144, v_r2 = _warp_roi_perspective(rgb_img, H_s2, 128, pad_px=8)
                        if v_r2 >= 0.50:
                            m_r2 = _score_warped_patch(q_pc, w_r2_144, v_r2)
                            if m_r2[3] > best_m[3] + 1e-5:
                                H_use = H_s2
                                v_use = v_r2
                                w_use = w_r2_144[8:136, 8:136]
                                best_m = m_r2
                                if m_r2[3] >= 0.55 and (m_r2[3] >= base_psf + 0.015 or m_r2[3] >= 0.72):
                                    c_use = (rx2, ry2)

    if (not direct_done_early) and H_sim is not None and n_inl >= 10:
        ws144, vs128 = _warp_roi_perspective(rgb_img, H_sim, 128, pad_px=8)
        if vs128 >= 0.50:
            ms_best = _score_warped_patch(q_pc, ws144, vs128)
            Hs_use = H_sim
            vs_use = vs128
            ws_use = ws144[8:136, 8:136]
            cs_use = c_use
            try:
                Hs_inv0 = np.linalg.inv(H_sim)
                if np.all(np.isfinite(Hs_inv0)):
                    c_s0 = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), Hs_inv0)[0, 0]
                    sx0, sy0 = float(c_s0[0]) + 0.5, float(c_s0[1]) + 0.5
                    if -64.0 <= sx0 <= float(W_img) + 64.0 and -64.0 <= sy0 <= float(H_img) + 64.0:
                        cs_use = (sx0, sy0)
            except np.linalg.LinAlgError:
                pass
            if ms_best[3] >= 0.35 and ms_best[1] < 0.996:
                wgs = cv2.cvtColor(ws_use, cv2.COLOR_RGB2GRAY).astype(np.float32)
                q_hp_s0 = q_pc[1]
                q_shs = float(q_hp_s0[4:-4, 4:-4].std()) / max(2.0, float(qg[4:-4, 4:-4].std()))
                w_hps0 = wgs - cv2.GaussianBlur(wgs, (15, 15), 3.0)
                w_shs = float(w_hps0[4:-4, 4:-4].std()) / max(2.0, float(wgs[4:-4, 4:-4].std()))
                s_blur = 1.2 if q_shs < 0.78 * w_shs else 0.0
                Hs_ref = _refine_sim2_ecc(rgb_img, Hs_use, q_pc, ecc_blur_sig=s_blur, coarse=(ms_best[3] < 0.86))
                if Hs_ref is not None:
                    try:
                        Hs_r_inv = np.linalg.inv(Hs_ref)
                    except np.linalg.LinAlgError:
                        Hs_r_inv = None
                    if Hs_r_inv is not None and np.all(np.isfinite(Hs_ref)) and np.all(np.isfinite(Hs_r_inv)):
                        c_sr = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), Hs_r_inv)[0, 0]
                        srx, sry = float(c_sr[0]) + 0.5, float(c_sr[1]) + 0.5
                        if -64.0 <= srx <= float(W_img) + 64.0 and -64.0 <= sry <= float(H_img) + 64.0:
                            ws_r144, vs_r = _warp_roi_perspective(rgb_img, Hs_ref, 128, pad_px=8)
                            if vs_r >= 0.50:
                                ms_r = _score_warped_patch(q_pc, ws_r144, vs_r)
                                if ms_r[3] > ms_best[3] + 1e-5:
                                    Hs_use = Hs_ref
                                    vs_use = vs_r
                                    ws_use = ws_r144[8:136, 8:136]
                                    ms_best = ms_r
                                    if ms_r[3] >= 0.55 and (ms_r[3] >= base_psf + 0.015 or ms_r[3] >= 0.72):
                                        cs_use = (srx, sry)
            if ms_best[3] > best_m[3] + 1e-5:
                H_use = Hs_use
                v_use = vs_use
                w_use = ws_use
                best_m = ms_best
                if ms_best[3] >= 0.55 and cs_use is not None:
                    c_use = cs_use

    if (not direct_done_early) and best_m[3] >= 0.65 and v_use >= 0.50:
        h_geom = _extract_h_geom(H_use)
        if h_geom is not None:
            cx_h, cy_h, sc_h, ang_h, flp_h = h_geom
            ang_res_h = abs(ang_h - 90.0 * round(ang_h / 90.0))
            if 372.0 <= sc_h <= 396.0 and ang_res_h <= 2.0 and not flp_h:
                direct_hp, direct_raw_l1, direct_min_blk, direct_valid, c_dir, w_dir = _verify_direct_2dof_core(
                    rgb_img, q_pc, cx_h, cy_h, sc_h, ang_h, flp_h
                )
                if direct_valid and c_dir is not None and direct_hp >= max(0.92, best_m[3] - 0.01):
                    c_use = c_dir
                if direct_valid and w_dir is not None and direct_hp >= best_m[3]:
                    w_use = w_dir

    zncc, hp0, grad_cos, psf_hp, rgb_hp, lab_sim, loc_hp, ctr_hp, raw_l1, min_blk_hp = best_m
    return (
        H_use,
        v_use,
        zncc,
        hp0,
        grad_cos,
        psf_hp,
        rgb_hp,
        lab_sim,
        loc_hp,
        ctr_hp,
        c_use,
        raw_l1,
        min_blk_hp,
        w_use,
        direct_hp,
        direct_raw_l1,
        direct_min_blk,
        direct_valid,
    )


def _single_source_corrs(
    res: LocalGeoResult | None,
    w_mult: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        res is not None
        and res.inliers >= 4
        and res.corr_q is not None
        and res.corr_g is not None
        and res.corr_w is not None
        and len(res.corr_q) >= 4
    ):
        return res.corr_q, res.corr_g, res.corr_w * float(w_mult)
    return (
        np.zeros((0, 2), dtype=np.float32),
        np.zeros((0, 2), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
    )


def _solve_best_pair_homography(
    lres: LocalGeoResult | None,
    eres: LocalGeoResult | None,
    rres: LocalGeoResult | None,
    img_w: int,
    img_h: int,
):
    lg_inl = lres.inliers if lres is not None else 0
    el_inl = eres.inliers if eres is not None else 0
    lg_ok = lg_inl >= 12 and lres is not None and lres.center is not None
    el_ok = el_inl >= 20 and eres is not None and eres.center is not None

    if lg_ok and el_ok and lres is not None and eres is not None and lres.center is not None and eres.center is not None:
        ref_s = max(128.0, float(lres.scale), float(eres.scale))
        dist = math.hypot(lres.center[0] - eres.center[0], lres.center[1] - eres.center[1])
        if dist > 0.65 * ref_s:
            q1, g1, w1 = _single_source_corrs(lres, 1.30)
            q2, g2, w2 = _single_source_corrs(eres, 1.00)
            r1 = (
                solve_canonical_homography(g1, q1, w1, img_w, img_h)
                if len(q1) >= 4
                else (None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None)
            )
            r2 = (
                solve_canonical_homography(g2, q2, w2, img_w, img_h)
                if len(q2) >= 4
                else (None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None)
            )
            if r1[0] is None:
                return r2
            if r2[0] is None:
                return r1
            return r1 if (r1[4], r1[1]) >= (r2[4], r2[1]) else r2

    qs: list[np.ndarray] = []
    gs: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    use_roma = (lg_inl < 12) and (el_inl < 20)
    roma_agree = False
    if (
        not use_roma
        and rres is not None
        and rres.inliers >= 48
        and rres.center is not None
    ):
        ref_res = lres if lg_ok else (eres if el_ok else None)
        if ref_res is not None and ref_res.center is not None:
            ref_s = max(128.0, float(ref_res.scale), float(rres.scale))
            if math.hypot(rres.center[0] - ref_res.center[0], rres.center[1] - ref_res.center[1]) <= 0.45 * ref_s:
                roma_agree = True
    if use_roma:
        sources = ((lres, 1.30), (eres, 1.00), (rres, 1.00))
    elif roma_agree:
        sources = ((lres, 1.30), (eres, 1.00), (rres, 0.65))
    else:
        sources = ((lres, 1.30), (eres, 1.00))
    for res, w_mult in sources:
        cq, cg, cw = _single_source_corrs(res, w_mult)
        if len(cq) >= 4:
            qs.append(cq)
            gs.append(cg)
            ws.append(cw)
    if not qs:
        return None, 0, 0, 0, 0.0, 999.0, 0.0, None, 0.0, None
    cq_all = np.concatenate(qs, axis=0)
    cg_all = np.concatenate(gs, axis=0)
    cw_all = np.concatenate(ws, axis=0)
    return solve_canonical_homography(cg_all, cq_all, cw_all, img_w, img_h)


def _warp_box(solved, w, h):
    pad = max(128, int(solved[8]))
    corners = np.array([[[0, 0], [127, 0], [0, 127], [127, 127]]], np.float64)
    pts = []
    for H in (solved[0], solved[9]):
        if H is None:
            continue
        try:
            inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        den = corners[0] @ inv[2, :2] + inv[2, 2]
        if den.min() <= 0 <= den.max():
            return None
        pts.extend(cv2.perspectiveTransform(corners, inv)[0])
    if not pts or not np.isfinite(pts).all():
        return None
    x, y = np.floor(np.min(pts, axis=0)).astype(int) - pad
    x1, y1 = np.ceil(np.max(pts, axis=0)).astype(int) + pad + 1
    box = max(0, int(x)), max(0, int(y)), min(w, int(x1)), min(h, int(y1))
    return box if box[0] < box[2] and box[1] < box[3] else None


def _local_solution(solved, x, y):
    if not (x or y):
        return solved
    shift = np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])
    H, *stats, center, scale, sim = solved
    if center is not None:
        center = (center[0]-x, center[1]-y)
    return (H @ shift, *stats, center, scale, None if sim is None else sim @ shift)


@torch.inference_mode()
def run_stage2c_warp_verify(
    backbone: DinoBackbone,
    backbone2: DinoBackbone | None,
    aligned_qbank: AlignedQueryBank | None,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    cand_pairs_by_img: dict[int, list[int]],
    local_map: dict[tuple[int, int], LocalGeoResult],
    eloftr_map: dict[tuple[int, int], LocalGeoResult],
    roma_map: dict[tuple[int, int], LocalGeoResult],
    cfg: Config,
    t_start: float,
    log_fn: Callable[..., None],
    qbank2: AlignedQueryBank | None = None,
    burst_qs: set[int] | None = None,
) -> dict[tuple[int, int], WarpVerifyResult]:
    if not cand_pairs_by_img or dataset.num_patches == 0:
        return {}

    device = backbone.device
    align_res = aligned_qbank.align_res if aligned_qbank is not None else cfg.align_res
    qbank1 = aligned_qbank if aligned_qbank is not None else AlignedQueryBank(backbone, patch_imgs, align_res, cfg.batch_size)
    own_qbank2 = qbank2 is None
    if qbank2 is not None and backbone2 is not None:
        qbank2_use: AlignedQueryBank | None = qbank2
    elif backbone2 is not None:
        qbank2_use = AlignedQueryBank(backbone2, patch_imgs, align_res, min(cfg.batch_size, 64))
    else:
        qbank2_use = None

    active_w_qs = {qi for qs in cand_pairs_by_img.values() for qi in qs}
    q_photo_cache: list[tuple | None] = [None] * len(patch_imgs)
    q_rgb_list: list[np.ndarray | None] = [None] * len(patch_imgs)
    for qi_w in active_w_qs:
        p = patch_imgs[qi_w]
        arr = sanitize_rgb(p, fallback_size=128)
        if arr.shape[0] != 128 or arr.shape[1] != 128:
            arr = cv2.resize(
                arr,
                (128, 128),
                interpolation=cv2.INTER_AREA if max(arr.shape[0], arr.shape[1]) > 128 else cv2.INTER_CUBIC,
            )
        q_rgb_list[qi_w] = arr
        q_pc_w = _prep_query_photo(arr)
        _warm_ecc_cache(q_pc_w)
        q_photo_cache[qi_w] = q_pc_w

    img_indices = sorted(cand_pairs_by_img.keys(), key=lambda idx: (-len(cand_pairs_by_img[idx]), idx))
    from .dense_geo import _decode_gpu_rois_batched, _merge_img_rois_dg

    out: dict[tuple[int, int], WarpVerifyResult] = {}
    burst_patches: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    dino_buf: list[tuple[np.ndarray, int, int, tuple]] = []
    flush_bs = 128 if is_high_vram(device) else 64
    b2_thr = float(os.environ.get("ZM_S2C_B2_THR", "0.42"))
    strong: set[int] = set()
    vitb_count = vitl_count = 0

    def _w_rank(wv: WarpVerifyResult) -> float:
        base_hp = max(wv.ecc_hp, wv.direct_hp if wv.direct_valid else 0.0)
        ecc_b = base_hp if base_hp >= 0.45 else 0.0
        return 1.3 * ecc_b + 1.4 * wv.dino_diag + 0.4 * wv.dino_glob + 0.15 * math.log1p(max(0.0, wv.gauss_score))

    def _flush_dino() -> None:
        nonlocal vitb_count, vitl_count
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
        tok_valid = torch.nn.functional.avg_pool2d(valid_px, kernel_size=14, stride=14).reshape(len(dino_buf), -1)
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
            diag = d_sim.tolist()
            vitb_count += len(diag)
            if burst_qs is not None:
                strong.update(i for i, m, d in zip(q_ids, metas, diag)
                              if i not in burst_qs and m[10] >= 0.85 and d >= 0.80)
            keep = [k for k, (i, m, d) in enumerate(zip(q_ids, metas, diag))
                    if (m[10] >= 0.30 or m[20] >= 0.30 or d >= b2_thr or m[0] >= 20)
                    and not (i in strong and m[10] < 0.25 and m[20] < 0.25 and d < 0.45 and m[0] < 12)]
            vitl_count += len(keep)
            if keep:
                rows = torch.tensor(keep, device=device, dtype=torch.long)
                q2_idx = q_idx_t[rows]
                c2_glob, c2_tok, c2_cln = backbone2.extract_global_and_dense(batch[rows])
                q2_g = qbank2_use.q_global[q2_idx]
                q2_t = qbank2_use.q_tokens[q2_idx].reshape(len(keep), -1, backbone2.embed_dim)
                q2_c = qbank2_use.q_clean[q2_idx].reshape(len(keep), -1)
                g2 = (q2_g * c2_glob).sum(dim=-1)
                t2_cos = (q2_t.float() * c2_tok.float()).sum(dim=-1)
                w2 = q2_c * c2_cln * tok_valid[rows]
                w2_sum = w2.sum(dim=-1)
                d2 = torch.where(w2_sum > 1e-6, (t2_cos * w2).sum(dim=-1) / w2_sum.clamp(min=1e-6), t2_cos.mean(dim=-1))
                g_sim[rows] = (0.55 * g_sim[rows] + 0.45 * g2).to(g_sim.dtype)
                d_sim[rows] = (0.55 * d_sim[rows] + 0.45 * d2).to(d_sim.dtype)

        g_list, d_list = torch.stack((g_sim, d_sim)).cpu().tolist()
        for q_i, j_i, meta, gv, dv in zip(q_ids, j_ids, metas, g_list, d_list):
            (
                n_inl,
                n_sim,
                tight_1px,
                gauss_sc,
                med_err,
                cov,
                valid_f,
                zncc,
                hp_zncc,
                grad_cos,
                ecc_hp,
                rgb_hp,
                lab_sim,
                loc_hp,
                ctr_hp,
                center,
                est_scale,
                raw_l1,
                min_blk_hp,
                w128_opt,
                direct_hp,
                direct_raw_l1,
                direct_min_blk,
                direct_valid,
            ) = meta
            vf_s = 1.0 if valid_f >= 0.60 else (0.30 + 0.70 * (valid_f / 0.60))
            cand_res = WarpVerifyResult(
                joint_inl=n_inl,
                joint_sim_inl=n_sim,
                tight_1px=tight_1px,
                gauss_score=gauss_sc,
                med_err_q=med_err,
                coverage=cov,
                valid_mask=valid_f,
                zncc=zncc,
                hp_zncc=hp_zncc,
                grad_cos=grad_cos,
                ecc_hp=ecc_hp,
                dino_glob=float(gv) * vf_s,
                dino_diag=float(dv) * vf_s,
                center=center,
                scale=est_scale,
                rgb_hp=rgb_hp,
                lab_sim=lab_sim,
                loc_hp=loc_hp,
                ctr_hp=ctr_hp,
                color_sim=0.45 * lab_sim + 0.55 * rgb_hp,
                raw_l1=raw_l1,
                min_blk_hp=min_blk_hp,
                burst_diff=0.0,
                direct_hp=direct_hp,
                direct_raw_l1=direct_raw_l1,
                direct_min_blk=direct_min_blk,
                direct_valid=direct_valid,
            )
            prev_w = out.get((q_i, j_i))
            if prev_w is None or _w_rank(cand_res) > _w_rank(prev_w):
                out[(q_i, j_i)] = cand_res
                if w128_opt is not None:
                    burst_patches[q_i][j_i] = w128_opt
                elif q_i in burst_patches:
                    burst_patches[q_i].pop(j_i, None)
        dino_buf.clear()

    def _eval_solved_cpu(
        rgb_img: np.ndarray,
        H_img: int,
        W_img: int,
        q_pc: tuple,
        solved: tuple,
    ):
        H_mat, n_inl, n_sim, t10, g_sc, med_e, cov, center, est_sc, H_sim = solved
        if H_mat is None or n_inl < 4:
            return None
        (
            H_use,
            v128,
            zncc,
            hp0,
            grad_cos,
            psf_hp,
            rgb_hp,
            lab_sim,
            loc_hp,
            ctr_hp,
            c_use,
            raw_l1,
            min_blk_hp,
            w_use,
            direct_hp,
            direct_raw_l1,
            direct_min_blk,
            direct_valid,
        ) = _align_and_score_pair(rgb_img, H_img, W_img, q_pc, H_mat, center, n_inl, H_sim=H_sim)
        eff_hp_k = max(psf_hp, direct_hp if direct_valid else 0.0)
        w_keep = w_use if (eff_hp_k >= 0.72 and v128 >= 0.45 and n_inl >= 10) else None
        return (
            H_use,
            n_inl,
            n_sim,
            t10,
            g_sc,
            med_e,
            cov,
            v128,
            zncc,
            hp0,
            grad_cos,
            psf_hp,
            rgb_hp,
            lab_sim,
            loc_hp,
            ctr_hp,
            c_use,
            est_sc,
            raw_l1,
            min_blk_hp,
            w_keep,
            direct_hp,
            direct_raw_l1,
            direct_min_blk,
            direct_valid,
        )

    def _pack_item(rgb_img: np.ndarray, i: int, j: int, item_res: tuple):
        (
            H_use,
            n_inl,
            n_sim,
            t10,
            g_sc,
            med_e,
            cov,
            v128,
            zncc,
            hp0,
            grad_cos,
            psf_hp,
            rgb_hp,
            lab_sim,
            loc_hp,
            ctr_hp,
            c_use,
            est_sc,
            raw_l1,
            min_blk_hp,
            w_keep,
            direct_hp,
            direct_raw_l1,
            direct_min_blk,
            direct_valid,
        ) = item_res
        w224, v224 = _warp_roi_perspective(rgb_img, H_use, align_res)
        vf = min(v128, v224)
        w128_opt = w_keep if (w_keep is not None and vf >= 0.45) else None
        return (
            w224,
            i,
            j,
            (
                n_inl,
                n_sim,
                t10,
                g_sc,
                med_e,
                cov,
                vf,
                zncc,
                hp0,
                grad_cos,
                psf_hp,
                rgb_hp,
                lab_sim,
                loc_hp,
                ctr_hp,
                c_use,
                est_sc,
                raw_l1,
                min_blk_hp,
                w128_opt,
                direct_hp,
                direct_raw_l1,
                direct_min_blk,
                direct_valid,
            ),
        )

    def _solve_pair(pair):
        i, j = pair
        im = dataset.images[j]
        W_img, H_img = im.width, im.height
        lres = local_map.get((i, j))
        eres = eloftr_map.get((i, j))
        rres = roma_map.get((i, j))
        solved = _solve_best_pair_homography(lres, eres, rres, W_img, H_img)
        if solved[0] is None or solved[1] < 4:
            solved = None
        alternatives = []
        n_sources = sum(
            1
            for res in (lres, eres, rres)
            if res is not None and res.inliers >= 4 and res.corr_q is not None and len(res.corr_q) >= 4
        )
        if n_sources >= 2:
            for res, w_m in ((lres, 1.30), (eres, 1.00), (rres, 0.85)):
                if (
                    res is None
                    or res.inliers < 12
                    or res.corr_q is None
                    or res.corr_g is None
                    or res.corr_w is None
                    or len(res.corr_q) < 8
                ):
                    continue
                s_alt = solve_canonical_homography(
                    res.corr_g, res.corr_q, res.corr_w * float(w_m), W_img, H_img
                )
                if s_alt[0] is not None and s_alt[1] >= 4:
                    alternatives.append((res, s_alt))
        return solved, alternatives

    def _verify_pair_cpu(i, j, solved, alternatives, crops):
        def evaluate(sol):
            (x, y, _, _), rgb = next(crops)
            h, w = rgb.shape[:2]
            result = _eval_solved_cpu(rgb, h, w, q_photo_cache[i], _local_solution(sol, x, y))
            if result[16] is not None and (x or y):
                cx, cy = result[16]
                result = (*result[:16], (cx+x, cy+y), *result[17:])
            return result, rgb

        best, best_rgb = evaluate(solved) if solved is not None else (None, None)
        alt = None
        need_fallback = best is None or best[1] < 10 or best[11] < 0.45
        for res, s_alt in alternatives:
            is_distinct = (
                best is not None
                and best[16] is not None
                and res.center is not None
                and math.hypot(res.center[0] - best[16][0], res.center[1] - best[16][1])
                > 0.50 * max(float(best[17]), 64.0)
                and res.inliers >= max(24, int(1.4 * best[1]))
            )
            if not (need_fallback or is_distinct):
                next(crops)
                continue
            cand, rgb = evaluate(s_alt)
            c_key = (cand[11] if cand[11] >= 0.45 else 0.0, cand[4], cand[1])
            if is_distinct:
                if alt is None or c_key > (alt[11] if alt[11] >= 0.45 else 0.0, alt[4], alt[1]):
                    alt, alt_rgb = cand, rgb
            elif best is None or c_key > (best[11] if best[11] >= 0.45 else 0.0, best[4], best[1]):
                best, best_rgb = cand, rgb

        items_out = []
        if best is not None:
            items_out.append(_pack_item(best_rgb, i, j, best))
        if alt is not None:
            items_out.append(_pack_item(alt_rgb, i, j, alt))
        return items_out

    done_imgs = 0
    n_cpus_2c = int(os.cpu_count() or cfg.io_threads)
    cpu_w_2c = max(4, min(64 if os.name != "nt" else 8, n_cpus_2c))
    bs = min(48 if is_high_vram(device) else 16, cpu_w_2c)
    with ThreadPoolExecutor(max_workers=cpu_w_2c) as cpu_pool:
        pairs = [(i, j) for j in img_indices for i in cand_pairs_by_img[j]]
        plans = defaultdict(list)
        for (i, j), (solved, alternatives) in zip(pairs, cpu_pool.map(_solve_pair, pairs)):
            if solved is not None or alternatives:
                plans[j].append((i, solved, alternatives))

        def _process_image(j, rois, assignment):
            if not rois:
                rgb = read_rgb(dataset.images[j].path)
                if rgb is None:
                    return []
                rois = [((0, 0, rgb.shape[1], rgb.shape[0]), rgb)]
                assignment = [0] * sum(int(s is not None)+len(a) for _, s, a in plans[j])
            crops = (rois[r] for r in assignment)
            return [item for i, s, a in plans[j] for item in _verify_pair_cpu(i, j, s, a, crops)]

        active = list(plans)
        pending = []
        for start in range(0, len(active)+bs, bs):
            js = active[start:start+bs] if time.time()-t_start <= cfg.dense_deadline_s() else []
            boxes, assignments = [], []
            for j in js:
                im = dataset.images[j]
                rects = [_warp_box(sol, im.width, im.height) for _, s, a in plans[j]
                         for sol in [s, *(v for _, v in a)] if sol is not None]
                merged, ids = _merge_img_rois_dg(rects) if None not in rects else ([], [])
                boxes.append(merged)
                assignments.append(ids)
            decoded = _decode_gpu_rois_batched([dataset.images[j].path for j in js], boxes, device, cpu_pool, cpu=True)
            current = []
            for j, rois, ids in zip(js, decoded, assignments):
                if rois and len(plans[j]) > 1:
                    # Submit per-pair tasks so hot multi-pair images never create single-thread stragglers.
                    pos_c = 0
                    futs_j = []
                    for i_p, s_p, a_p in plans[j]:
                        need_c = int(s_p is not None) + len(a_p)
                        p_rois = [rois[r] for r in ids[pos_c : pos_c + need_c]]
                        pos_c += need_c
                        futs_j.append(cpu_pool.submit(_verify_pair_cpu, i_p, j, s_p, a_p, iter(p_rois)))
                    current.append(futs_j)
                else:
                    current.append([cpu_pool.submit(_process_image, j, rois, ids)])
            for futs_j in pending:
                for fut in futs_j:
                    for item in fut.result():
                        dino_buf.append(item)
                        if len(dino_buf) >= flush_bs:
                            _flush_dino()
                done_imgs += 1
            pending = current
            if not js:
                break

    _flush_dino()
    n_bdiff_q = 0
    for q_i, j_patch_map in burst_patches.items():
        if len(j_patch_map) >= 2:
            scored_js: list[tuple[float, int]] = []
            for jj in j_patch_map.keys():
                wr = out.get((q_i, jj))
                if wr is not None:
                    eh = max(float(wr.ecc_hp), float(wr.direct_hp) if wr.direct_valid else 0.0)
                    scored_js.append((eh, jj))
            if len(scored_js) < 2:
                continue
            scored_js.sort(key=lambda x: (-x[0], x[1]))
            top_eh = scored_js[0][0]
            contenders = [jj for eh, jj in scored_js if eh >= top_eh - 0.08]
            if len(contenders) < 2 and scored_js[1][0] >= top_eh - 0.15:
                contenders = [scored_js[0][1], scored_js[1][1]]
            if len(contenders) < 2:
                continue
            ws_b = [j_patch_map[jj] for jj in contenders]
            bdiffs = _compute_burst_consensus_diff(q_rgb_list[q_i], ws_b)
            for jj, bd in zip(contenders, bdiffs):
                prev_r = out.get((q_i, jj))
                if prev_r is not None:
                    out[(q_i, jj)] = replace(prev_r, burst_diff=float(bd))
            n_bdiff_q += 1
    burst_patches.clear()
    if own_qbank2 and qbank2_use is not None:
        del qbank2_use
    log_fn(
        f"[stage2c] warp-verified {len(out)} pairs across {done_imgs}/{len(img_indices)} images "
        f"(dual={backbone2 is not None}, vitl={vitl_count}/{vitb_count}, bdiff_q={n_bdiff_q}, {time.time() - t_start:.1f}s)"
    )
    return out


def _orient_patch_and_corners(
    arr: np.ndarray, view_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    corners = np.float32([[0.0, 0.0], [127.0, 0.0], [127.0, 127.0], [0.0, 127.0]])
    out = arr
    if view_idx >= 4:
        out = np.fliplr(out)
        corners = corners[[1, 0, 3, 2]]
    k = view_idx % 4
    if k > 0:
        out = np.rot90(out, k=k)
        idx_rot = ([1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2])[k - 1]
        corners = corners[idx_rot]
    return np.ascontiguousarray(out), corners


@torch.inference_mode()
def run_stage2c_template_peak_rescue(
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
) -> dict[tuple[int, int], WarpVerifyResult]:
    if not tpl_jobs or dataset.num_patches == 0:
        return {}

    device = backbone.device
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

    unique_qs = sorted({item[0] for lst in tpl_jobs.values() for item in lst})
    q_photo_map: dict[int, tuple] = {}
    q_tpl_views: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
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

    img_indices = sorted(tpl_jobs.keys(), key=lambda idx: (-len(tpl_jobs[idx]), idx))
    paths = [dataset.images[j].path for j in img_indices]

    out: dict[tuple[int, int], WarpVerifyResult] = {}
    dino_buf: list[tuple[np.ndarray, int, int, tuple]] = []
    flush_bs = 128 if is_high_vram(device) else 48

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
        tok_valid = torch.nn.functional.avg_pool2d(valid_px, kernel_size=14, stride=14).reshape(len(dino_buf), -1)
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
                n_inl,
                n_sim,
                t10,
                g_sc,
                med_e,
                cov,
                vf,
                zncc,
                hp0,
                grad_cos,
                psf_hp,
                rgb_hp,
                lab_sim,
                loc_hp,
                ctr_hp,
                c_use,
                est_sc,
                raw_l1,
                min_blk_hp,
                direct_hp,
                direct_raw_l1,
                direct_min_blk,
                direct_valid,
            ) = meta
            vf_s = 1.0 if vf >= 0.60 else (0.30 + 0.70 * (vf / 0.60))
            cand_res = WarpVerifyResult(
                joint_inl=n_inl,
                joint_sim_inl=n_sim,
                tight_1px=t10,
                gauss_score=g_sc,
                med_err_q=med_e,
                coverage=cov,
                valid_mask=vf,
                zncc=zncc,
                hp_zncc=hp0,
                grad_cos=grad_cos,
                ecc_hp=psf_hp,
                dino_glob=float(gv) * vf_s,
                dino_diag=float(dv) * vf_s,
                center=c_use,
                scale=est_sc,
                rgb_hp=rgb_hp,
                lab_sim=lab_sim,
                loc_hp=loc_hp,
                ctr_hp=ctr_hp,
                color_sim=0.45 * lab_sim + 0.55 * rgb_hp,
                raw_l1=raw_l1,
                min_blk_hp=min_blk_hp,
                burst_diff=0.0,
                direct_hp=direct_hp,
                direct_raw_l1=direct_raw_l1,
                direct_min_blk=direct_min_blk,
                direct_valid=direct_valid,
            )
            prev_w = out.get((q_i, j_i))
            if prev_w is None or _w_rank(cand_res) > _w_rank(prev_w):
                out[(q_i, j_i)] = cand_res
        dino_buf.clear()

    use_gpu_fft = (
        device.type == "cuda"
        and os.environ.get("ZM_TPL13_GPU_FFT", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    rot_view_ids = (1, 2, 3, 4, 5, 6, 7) if allow_flips else (1, 2, 3)

    def _prep_gpu_fft(img_np: np.ndarray) -> tuple:
        from .dense_geo import _CublasFFT2D
        img_t = torch.from_numpy(np.ascontiguousarray(img_np)).to(device=device, dtype=torch.float32)
        img_c = img_t - img_t.mean()
        fft = _CublasFFT2D(*img_t.shape, device)
        scale = img_c.std().clamp_min(1e-4)
        g_fft = (fft, scale, *fft.rfft2d((img_c / scale).unsqueeze(0)))
        img_d = img_c.double()
        s1 = F.pad(img_d, (1, 0, 1, 0)).cumsum(0).cumsum(1)
        s2 = F.pad(img_d * img_d, (1, 0, 1, 0)).cumsum(0).cumsum(1)
        return g_fft, s1, s2, int(img_t.shape[0]), int(img_t.shape[1])

    def _match_gpu_fft(
        fft_ctx: tuple,
        tpl_np: np.ndarray,
        need_second: bool = False,
    ) -> tuple[float, tuple[int, int], tuple[float, tuple[int, int]] | None]:
        g_fft, s1, s2, gh, gw = fft_ctx
        th, tw = int(tpl_np.shape[0]), int(tpl_np.shape[1])
        oh, ow = gh - th + 1, gw - tw + 1
        if oh <= 0 or ow <= 0 or th <= 0 or tw <= 0:
            return -1.0, (0, 0), None
        tpl_t = torch.from_numpy(np.ascontiguousarray(tpl_np)).to(device=device, dtype=torch.float32)
        tpl_zm = tpl_t - tpl_t.mean()
        t_norm = torch.sqrt((tpl_zm * tpl_zm).sum())
        if float(t_norm.item()) <= 0.25 * math.sqrt(float(th * tw)):
            return -1.0, (0, 0), None
        fft, scale, gr, gi = g_fft
        tr, ti = fft.rfft2d(F.pad((tpl_zm / t_norm).unsqueeze(0), (0, fft.wp-tw, 0, fft.hp-th)))
        cc = fft.irfft2d(gr * tr + gi * ti, gi * tr - gr * ti)
        cc_num = cc[0, :oh, :ow].float() * (scale * t_norm * fft.sqrt_hw)
        w_s1 = s1[th:, tw:] - s1[:oh, tw:] - s1[th:, :ow] + s1[:oh, :ow]
        w_s2 = s2[th:, tw:] - s2[:oh, tw:] - s2[th:, :ow] + s2[:oh, :ow]
        var_w = w_s2 - (w_s1 * w_s1) / float(th * tw)
        min_var = 0.25 * 0.25 * float(th * tw)
        raw_cc = (cc_num / (torch.sqrt(var_w.clamp(min=min_var)).float() * t_norm)).clamp(-1.0, 1.0)
        cc_map = torch.where(var_w >= min_var, raw_cc, torch.full_like(raw_cc, -1.0))
        mv0_t, idx0_t = cc_map.reshape(-1).max(dim=0)
        mv0 = float(mv0_t.item())
        idx0 = int(idx0_t.item())
        lx0, ly0 = idx0 % ow, idx0 // ow
        sec_out: tuple[float, tuple[int, int]] | None = None
        if need_second and math.isfinite(mv0):
            r_y0 = max(0, ly0 - 32)
            r_y1 = min(oh, ly0 + 33)
            r_x0 = max(0, lx0 - 32)
            r_x1 = min(ow, lx0 + 33)
            cc_map[r_y0:r_y1, r_x0:r_x1] = -1.0
            mv1_t, idx1_t = cc_map.reshape(-1).max(dim=0)
            mv1 = float(mv1_t.item())
            idx1 = int(idx1_t.item())
            sec_out = (mv1, (idx1 % ow, idx1 // ow))
        return mv0, (lx0, ly0), sec_out

    def _search_pair_cpu(
        get_full_rgb: Callable[[], np.ndarray | None],
        g3_gray: np.ndarray,
        g3_hp: np.ndarray,
        H_img: int,
        W_img: int,
        j: int,
        job: tuple[int, int, tuple[float, float] | None, float, float],
        fft_ctx: tuple | None = None,
    ) -> list[tuple[np.ndarray, int, int, tuple]]:
        qi, j_top, c_old, s_old, ow_ecc = job
        q_pc = q_photo_map[qi]
        views_qi = q_tpl_views[qi]
        tpl0, corners0 = views_qi[0]
        if g3_hp.shape[0] < tpl0.shape[0] or g3_hp.shape[1] < tpl0.shape[1]:
            return []

        is_nogeo = qi in nogeo_set
        eff_pre_thr = 0.45 if is_nogeo else pre_thr
        eff_zncc_thr = 0.50 if is_nogeo else zncc_thr
        sf_list = (1.0, 0.88, 1.14, 0.80, 1.25) if is_nogeo else (1.0, 0.88, 1.14)
        cand_peaks: list[tuple[float, float, float, float, np.ndarray]] = []
        best_s0 = (-1.0, 0.0, 0.0, 384.0, corners0)
        for sf in sf_list:
            ts = 124 if sf == 1.0 else max(48, int(round(124.0 * sf)))
            if g3_hp.shape[0] < ts or g3_hp.shape[1] < ts:
                continue
            tpl_s = (
                tpl0
                if sf == 1.0
                else cv2.resize(tpl0, (ts, ts), interpolation=cv2.INTER_AREA if sf < 1.0 else cv2.INTER_CUBIC)
            )
            if fft_ctx is not None:
                mvs, locs, sec_p = _match_gpu_fft(fft_ctx, tpl_s, need_second=(sf == 1.0 and j == j_top))
                if math.isfinite(mvs):
                    sz_full = float(round(384.0 * sf))
                    cx_s = 3.0 * (float(locs[0]) + 0.5 * float(ts))
                    cy_s = 3.0 * (float(locs[1]) + 0.5 * float(ts))
                    if float(mvs) > best_s0[0]:
                        best_s0 = (float(mvs), cx_s, cy_s, sz_full, corners0)
                    if sf == 1.0 and float(mvs) >= eff_pre_thr and sec_p is not None:
                        mv1, loc1 = sec_p
                        if math.isfinite(mv1) and float(mv1) >= eff_pre_thr:
                            cx_1 = 3.0 * (float(loc1[0]) + 0.5 * float(ts))
                            cy_1 = 3.0 * (float(loc1[1]) + 0.5 * float(ts))
                            cand_peaks.append((float(mv1), cx_1, cy_1, 384.0, corners0))
                    if sf == 1.0 and float(mvs) >= 0.84:
                        break
            else:
                res_s = cv2.matchTemplate(g3_hp, tpl_s, cv2.TM_CCOEFF_NORMED)
                _, mvs, _, locs = cv2.minMaxLoc(res_s)
                if math.isfinite(mvs):
                    sz_full = float(round(384.0 * sf))
                    cx_s = 3.0 * (float(locs[0]) + 0.5 * float(ts))
                    cy_s = 3.0 * (float(locs[1]) + 0.5 * float(ts))
                    if float(mvs) > best_s0[0]:
                        best_s0 = (float(mvs), cx_s, cy_s, sz_full, corners0)
                    if sf == 1.0 and float(mvs) >= eff_pre_thr and j == j_top:
                        res_m = res_s.copy()
                        r_y0 = max(0, int(locs[1]) - 32)
                        r_y1 = min(res_m.shape[0], int(locs[1]) + 33)
                        r_x0 = max(0, int(locs[0]) - 32)
                        r_x1 = min(res_m.shape[1], int(locs[0]) + 33)
                        res_m[r_y0:r_y1, r_x0:r_x1] = -1.0
                        _, mv1, _, loc1 = cv2.minMaxLoc(res_m)
                        if math.isfinite(mv1) and float(mv1) >= eff_pre_thr:
                            cx_1 = 3.0 * (float(loc1[0]) + 0.5 * float(ts))
                            cy_1 = 3.0 * (float(loc1[1]) + 0.5 * float(ts))
                            cand_peaks.append((float(mv1), cx_1, cy_1, 384.0, corners0))
                    if sf == 1.0 and float(mvs) >= 0.84:
                        break
        if best_s0[0] >= eff_pre_thr:
            cand_peaks.insert(0, best_s0)

        if not cand_peaks:
            best_v = (-1.0, 0.0, 0.0, 384.0, corners0)
            for v_idx in rot_view_ids:
                tpl_v, corners_v = views_qi[v_idx]
                if fft_ctx is not None:
                    mv_v, loc_v, _ = _match_gpu_fft(fft_ctx, tpl_v, need_second=False)
                else:
                    res_v = cv2.matchTemplate(g3_hp, tpl_v, cv2.TM_CCOEFF_NORMED)
                    _, mv_v, _, loc_v = cv2.minMaxLoc(res_v)
                if math.isfinite(mv_v) and float(mv_v) > best_v[0]:
                    cx_v = 3.0 * (float(loc_v[0]) + 62.0)
                    cy_v = 3.0 * (float(loc_v[1]) + 62.0)
                    best_v = (float(mv_v), cx_v, cy_v, 384.0, corners_v)
                    if best_v[0] >= 0.85:
                        break
            if best_v[0] >= eff_pre_thr:
                cand_peaks.append(best_v)

        blur_h_cands: list[tuple[np.ndarray, float, float, float]] = []
        if not cand_peaks and is_nogeo:
            qg_64 = cv2.resize(q_pc[0], (64, 64), interpolation=cv2.INTER_AREA)
            qhp_64 = qg_64 - cv2.GaussianBlur(qg_64, (9, 9), 2.0)
            g6_w = max(64, g3_gray.shape[1] // 2)
            g6_h = max(64, g3_gray.shape[0] // 2)
            g6 = cv2.resize(g3_gray, (g6_w, g6_h), interpolation=cv2.INTER_AREA)
            is_q_blur = float(q_pc[1][6:-6, 6:-6].std()) < 4.5
            g6_ref = cv2.GaussianBlur(g6, (0, 0), 1.0) if is_q_blur else g6
            g6_hp = g6_ref - cv2.GaussianBlur(g6_ref, (9, 9), 2.0)
            best_b = (-1.0, 0.0, 0.0, 384.0, 0.0)
            for ang_d in (-6.0, 0.0, 6.0):
                if abs(ang_d) < 1e-6:
                    r_raw = qg_64
                    r_hp = qhp_64
                else:
                    rm = cv2.getRotationMatrix2D((31.5, 31.5), ang_d, 1.0)
                    r_raw = cv2.warpAffine(qg_64, rm, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                    r_hp = cv2.warpAffine(qhp_64, rm, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                for sf in (0.84, 0.92, 1.00, 1.06, 1.12, 1.18, 1.24):
                    ts6 = max(24, int(round(56.0 * sf)))
                    if g6_h < ts6 + 2 or g6_w < ts6 + 2:
                        continue
                    t_hp_s = cv2.resize(r_hp[4:-4, 4:-4], (ts6, ts6), interpolation=cv2.INTER_AREA if ts6 < 56 else cv2.INTER_CUBIC)
                    res_h6 = cv2.matchTemplate(g6_hp, t_hp_s, cv2.TM_CCOEFF_NORMED)
                    if is_q_blur:
                        t_raw_s = cv2.resize(r_raw[4:-4, 4:-4], (ts6, ts6), interpolation=cv2.INTER_AREA if ts6 < 56 else cv2.INTER_CUBIC)
                        res_r6 = cv2.matchTemplate(g6_ref, t_raw_s, cv2.TM_CCOEFF_NORMED)
                        res_6 = 0.55 * res_h6 + 0.45 * res_r6
                    else:
                        res_6 = res_h6
                    _, mv6, _, loc6 = cv2.minMaxLoc(res_6)
                    if math.isfinite(mv6) and float(mv6) > best_b[0]:
                        sx6 = float(W_img) / float(g6_w)
                        sy6 = float(H_img) / float(g6_h)
                        cx6 = (float(loc6[0]) + 0.5 * float(ts6)) * sx6
                        cy6 = (float(loc6[1]) + 0.5 * float(ts6)) * sy6
                        best_b = (float(mv6), cx6, cy6, float(round(384.0 * sf)), float(ang_d))
            if best_b[0] >= 0.40:
                rgb_full = get_full_rgb()
                if rgb_full is not None:
                    _, cxb, cyb, szb, angb = best_b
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
                    blur_h_cands.append((h_b, cxb, cyb, szb))

        items: list[tuple[np.ndarray, int, int, tuple]] = []
        if blur_h_cands or cand_peaks:
            rgb_full = get_full_rgb()
        else:
            rgb_full = None
        if rgb_full is None:
            return items
        for h_b, cxb, cyb, szb in blur_h_cands:
            w144_b, v128_b = _warp_roi_perspective(rgb_full, h_b, 128, pad_px=8)
            if v128_b < 0.50:
                continue
            mb = _score_warped_patch(q_pc, w144_b, v128_b)
            if mb[3] < 0.48:
                continue
            w224_b, v224_b = _warp_roi_perspective(rgb_full, h_b, align_res)
            vf_b = min(v128_b, v224_b)
            if vf_b < 0.50:
                continue
            try:
                cpb = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), np.linalg.inv(h_b))[0, 0]
                cb_use = (float(cpb[0]) + 0.5, float(cpb[1]) + 0.5)
            except np.linalg.LinAlgError:
                cb_use = (cxb, cyb)
            ec_b = min(1.0, max(0.0, float(mb[3])))
            n_inl_b = max(20, int(round(36.0 * ec_b)))
            items.append(
                (
                    w224_b,
                    qi,
                    j,
                    (
                        n_inl_b,
                        n_inl_b,
                        max(12, int(round(28.0 * ec_b))),
                        max(14.0, 32.0 * ec_b),
                        max(0.20, 1.2 * max(0.0, 1.0 - ec_b)),
                        min(0.95, vf_b),
                        vf_b,
                        float(mb[0]),
                        float(mb[1]),
                        float(mb[2]),
                        float(mb[3]),
                        float(mb[4]),
                        float(mb[5]),
                        float(mb[6]),
                        float(mb[7]),
                        cb_use,
                        szb,
                        float(mb[8]),
                        float(mb[9]),
                        0.0,
                        999.0,
                        0.0,
                        False,
                    ),
                )
            )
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
            gal_4 = np.float32(
                [
                    [x0 + 1.0, y0 + 1.0],
                    [x0 + sz_p - 2.0, y0 + 1.0],
                    [x0 + sz_p - 2.0, y0 + sz_p - 2.0],
                    [x0 + 1.0, y0 + sz_p - 2.0],
                ]
            )
            H_tpl = cv2.getPerspectiveTransform(gal_4, corners_v).astype(np.float64)
            (
                H_use,
                v128,
                zncc,
                hp0,
                grad_cos,
                psf_hp,
                rgb_hp,
                lab_sim,
                loc_hp,
                ctr_hp,
                c_use,
                raw_l1,
                min_blk_hp,
                _,
                direct_hp,
                direct_raw_l1,
                direct_min_blk,
                direct_valid,
            ) = _align_and_score_pair(rgb_full, H_img, W_img, q_pc, H_tpl, (cx, cy), n_inl=32, H_sim=H_tpl)
            eff_hp = max(psf_hp, direct_hp if direct_valid else 0.0)
            if v128 < 0.50 or eff_hp < eff_zncc_thr:
                continue
            w224, v224 = _warp_roi_perspective(rgb_full, H_use, align_res)
            vf = min(v128, v224)
            if vf < 0.50:
                continue
            eff_clamped = min(1.0, max(0.0, eff_hp))
            n_inl = max(24, int(round(40.0 * eff_clamped)))
            t10 = max(16, int(round(32.0 * eff_clamped)))
            g_sc = max(18.0, 35.0 * eff_clamped)
            med_e = max(0.15, 1.2 * max(0.0, 1.0 - eff_clamped))
            cov = min(0.95, vf)
            items.append(
                (
                    w224,
                    qi,
                    j,
                    (
                        n_inl,
                        n_inl,
                        t10,
                        g_sc,
                        med_e,
                        cov,
                        vf,
                        zncc,
                        hp0,
                        grad_cos,
                        psf_hp,
                        rgb_hp,
                        lab_sim,
                        loc_hp,
                        ctr_hp,
                        c_use,
                        sz_p,
                        raw_l1,
                        min_blk_hp,
                        direct_hp,
                        direct_raw_l1,
                        direct_min_blk,
                        direct_valid,
                    ),
                )
            )
        return items

    def _search_fft_peaks_gpu(
        g3_hp: np.ndarray,
        j: int,
        job_item: tuple[int, int, tuple[float, float] | None, float, float],
        fft_ctx: tuple,
    ) -> tuple[list[tuple[float, float, float, float, np.ndarray]], bool, float]:
        qi, j_top, _, _, _ = job_item
        views_qi = q_tpl_views[qi]
        tpl0, corners0 = views_qi[0]
        is_nogeo = qi in nogeo_set
        eff_pre_thr = 0.45 if is_nogeo else pre_thr
        eff_zncc_thr = 0.50 if is_nogeo else zncc_thr
        if g3_hp.shape[0] < tpl0.shape[0] or g3_hp.shape[1] < tpl0.shape[1]:
            return [], is_nogeo, eff_zncc_thr
        sf_list = (1.0, 0.88, 1.14, 0.80, 1.25) if is_nogeo else (1.0, 0.88, 1.14)
        cand_peaks: list[tuple[float, float, float, float, np.ndarray]] = []
        best_s0 = (-1.0, 0.0, 0.0, 384.0, corners0)
        for sf in sf_list:
            ts = 124 if sf == 1.0 else max(48, int(round(124.0 * sf)))
            if g3_hp.shape[0] < ts or g3_hp.shape[1] < ts:
                continue
            tpl_s = (
                tpl0
                if sf == 1.0
                else cv2.resize(tpl0, (ts, ts), interpolation=cv2.INTER_AREA if sf < 1.0 else cv2.INTER_CUBIC)
            )
            mvs, locs, sec_p = _match_gpu_fft(fft_ctx, tpl_s, need_second=(sf == 1.0 and j == j_top))
            if math.isfinite(mvs):
                sz_full = float(round(384.0 * sf))
                cx_s = 3.0 * (float(locs[0]) + 0.5 * float(ts))
                cy_s = 3.0 * (float(locs[1]) + 0.5 * float(ts))
                if float(mvs) > best_s0[0]:
                    best_s0 = (float(mvs), cx_s, cy_s, sz_full, corners0)
                if sf == 1.0 and float(mvs) >= eff_pre_thr and sec_p is not None:
                    mv1, loc1 = sec_p
                    if math.isfinite(mv1) and float(mv1) >= eff_pre_thr:
                        cx_1 = 3.0 * (float(loc1[0]) + 0.5 * float(ts))
                        cy_1 = 3.0 * (float(loc1[1]) + 0.5 * float(ts))
                        cand_peaks.append((float(mv1), cx_1, cy_1, 384.0, corners0))
                if sf == 1.0 and float(mvs) >= 0.84:
                    break
        if best_s0[0] >= eff_pre_thr:
            cand_peaks.insert(0, best_s0)
        if not cand_peaks:
            best_v = (-1.0, 0.0, 0.0, 384.0, corners0)
            for v_idx in rot_view_ids:
                tpl_v, corners_v = views_qi[v_idx]
                mv_v, loc_v, _ = _match_gpu_fft(fft_ctx, tpl_v, need_second=False)
                if math.isfinite(mv_v) and float(mv_v) > best_v[0]:
                    cx_v = 3.0 * (float(loc_v[0]) + 62.0)
                    cy_v = 3.0 * (float(loc_v[1]) + 62.0)
                    best_v = (float(mv_v), cx_v, cy_v, 384.0, corners_v)
                    if best_v[0] >= 0.85:
                        break
            if best_v[0] >= eff_pre_thr:
                cand_peaks.append(best_v)
        return cand_peaks, is_nogeo, eff_zncc_thr

    def _finish_pair_cpu(
        get_full_rgb: Callable[[], np.ndarray | None],
        g3_gray: np.ndarray,
        H_img: int,
        W_img: int,
        j: int,
        job_item: tuple[int, int, tuple[float, float] | None, float, float],
        cand_peaks: list[tuple[float, float, float, float, np.ndarray]],
        is_nogeo: bool,
        eff_zncc_thr: float,
    ) -> list[tuple[np.ndarray, int, int, tuple]]:
        qi, j_top, c_old, s_old, ow_ecc = job_item
        q_pc = q_photo_map[qi]
        blur_h_cands: list[tuple[np.ndarray, float, float, float]] = []
        if not cand_peaks and is_nogeo:
            qg_64 = cv2.resize(q_pc[0], (64, 64), interpolation=cv2.INTER_AREA)
            qhp_64 = qg_64 - cv2.GaussianBlur(qg_64, (9, 9), 2.0)
            g6_w = max(64, g3_gray.shape[1] // 2)
            g6_h = max(64, g3_gray.shape[0] // 2)
            g6 = cv2.resize(g3_gray, (g6_w, g6_h), interpolation=cv2.INTER_AREA)
            is_q_blur = float(q_pc[1][6:-6, 6:-6].std()) < 4.5
            g6_ref = cv2.GaussianBlur(g6, (0, 0), 1.0) if is_q_blur else g6
            g6_hp = g6_ref - cv2.GaussianBlur(g6_ref, (9, 9), 2.0)
            best_b = (-1.0, 0.0, 0.0, 384.0, 0.0)
            for ang_d in (-6.0, 0.0, 6.0):
                if abs(ang_d) < 1e-6:
                    r_raw = qg_64
                    r_hp = qhp_64
                else:
                    rm = cv2.getRotationMatrix2D((31.5, 31.5), ang_d, 1.0)
                    r_raw = cv2.warpAffine(qg_64, rm, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                    r_hp = cv2.warpAffine(qhp_64, rm, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                for sf in (0.84, 0.92, 1.00, 1.06, 1.12, 1.18, 1.24):
                    ts6 = max(24, int(round(56.0 * sf)))
                    if g6_h < ts6 + 2 or g6_w < ts6 + 2:
                        continue
                    t_hp_s = cv2.resize(r_hp[4:-4, 4:-4], (ts6, ts6), interpolation=cv2.INTER_AREA if ts6 < 56 else cv2.INTER_CUBIC)
                    res_h6 = cv2.matchTemplate(g6_hp, t_hp_s, cv2.TM_CCOEFF_NORMED)
                    if is_q_blur:
                        t_raw_s = cv2.resize(r_raw[4:-4, 4:-4], (ts6, ts6), interpolation=cv2.INTER_AREA if ts6 < 56 else cv2.INTER_CUBIC)
                        res_r6 = cv2.matchTemplate(g6_ref, t_raw_s, cv2.TM_CCOEFF_NORMED)
                        res_6 = 0.55 * res_h6 + 0.45 * res_r6
                    else:
                        res_6 = res_h6
                    _, mv6, _, loc6 = cv2.minMaxLoc(res_6)
                    if math.isfinite(mv6) and float(mv6) > best_b[0]:
                        sx6 = float(W_img) / float(g6_w)
                        sy6 = float(H_img) / float(g6_h)
                        cx6 = (float(loc6[0]) + 0.5 * float(ts6)) * sx6
                        cy6 = (float(loc6[1]) + 0.5 * float(ts6)) * sy6
                        best_b = (float(mv6), cx6, cy6, float(round(384.0 * sf)), float(ang_d))
            if best_b[0] >= 0.40:
                rgb_full = get_full_rgb()
                if rgb_full is not None:
                    _, cxb, cyb, szb, angb = best_b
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
                    blur_h_cands.append((h_b, cxb, cyb, szb))
        items: list[tuple[np.ndarray, int, int, tuple]] = []
        if blur_h_cands or cand_peaks:
            rgb_full = get_full_rgb()
        else:
            rgb_full = None
        if rgb_full is None:
            return items
        for h_b, cxb, cyb, szb in blur_h_cands:
            w144_b, v128_b = _warp_roi_perspective(rgb_full, h_b, 128, pad_px=8)
            if v128_b < 0.50:
                continue
            mb = _score_warped_patch(q_pc, w144_b, v128_b)
            if mb[3] < 0.48:
                continue
            w224_b, v224_b = _warp_roi_perspective(rgb_full, h_b, align_res)
            vf_b = min(v128_b, v224_b)
            if vf_b < 0.50:
                continue
            try:
                cpb = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), np.linalg.inv(h_b))[0, 0]
                cb_use = (float(cpb[0]) + 0.5, float(cpb[1]) + 0.5)
            except np.linalg.LinAlgError:
                cb_use = (cxb, cyb)
            ec_b = min(1.0, max(0.0, float(mb[3])))
            n_inl_b = max(20, int(round(36.0 * ec_b)))
            items.append(
                (
                    w224_b,
                    qi,
                    j,
                    (
                        n_inl_b,
                        n_inl_b,
                        max(12, int(round(28.0 * ec_b))),
                        max(14.0, 32.0 * ec_b),
                        max(0.20, 1.2 * max(0.0, 1.0 - ec_b)),
                        min(0.95, vf_b),
                        vf_b,
                        float(mb[0]),
                        float(mb[1]),
                        float(mb[2]),
                        float(mb[3]),
                        float(mb[4]),
                        float(mb[5]),
                        float(mb[6]),
                        float(mb[7]),
                        cb_use,
                        szb,
                        float(mb[8]),
                        float(mb[9]),
                        0.0,
                        999.0,
                        0.0,
                        False,
                    ),
                )
            )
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
            gal_4 = np.float32(
                [
                    [x0 + 1.0, y0 + 1.0],
                    [x0 + sz_p - 2.0, y0 + 1.0],
                    [x0 + sz_p - 2.0, y0 + sz_p - 2.0],
                    [x0 + 1.0, y0 + sz_p - 2.0],
                ]
            )
            H_tpl = cv2.getPerspectiveTransform(gal_4, corners_v).astype(np.float64)
            (
                H_use,
                v128,
                zncc,
                hp0,
                grad_cos,
                psf_hp,
                rgb_hp,
                lab_sim,
                loc_hp,
                ctr_hp,
                c_use,
                raw_l1,
                min_blk_hp,
                _,
                direct_hp,
                direct_raw_l1,
                direct_min_blk,
                direct_valid,
            ) = _align_and_score_pair(rgb_full, H_img, W_img, q_pc, H_tpl, (cx, cy), n_inl=32, H_sim=H_tpl)
            eff_hp = max(psf_hp, direct_hp if direct_valid else 0.0)
            if v128 < 0.50 or eff_hp < eff_zncc_thr:
                continue
            w224, v224 = _warp_roi_perspective(rgb_full, H_use, align_res)
            vf = min(v128, v224)
            if vf < 0.50:
                continue
            eff_clamped = min(1.0, max(0.0, eff_hp))
            n_inl = max(24, int(round(40.0 * eff_clamped)))
            t10 = max(16, int(round(32.0 * eff_clamped)))
            g_sc = max(18.0, 35.0 * eff_clamped)
            med_e = max(0.15, 1.2 * max(0.0, 1.0 - eff_clamped))
            cov = min(0.95, vf)
            items.append(
                (
                    w224,
                    qi,
                    j,
                    (
                        n_inl,
                        n_inl,
                        t10,
                        g_sc,
                        med_e,
                        cov,
                        vf,
                        zncc,
                        hp0,
                        grad_cos,
                        psf_hp,
                        rgb_hp,
                        lab_sim,
                        loc_hp,
                        ctr_hp,
                        c_use,
                        sz_p,
                        raw_l1,
                        min_blk_hp,
                        direct_hp,
                        direct_raw_l1,
                        direct_min_blk,
                        direct_valid,
                    ),
                )
            )
        return items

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
    cpu_w_tpl = max(4, min(96 if os.name != "nt" else 8, n_cpus_tpl))
    io_w_tpl = max(2, min(64 if os.name != "nt" else 8, n_cpus_tpl))
    ahead_tpl = 32 if os.name != "nt" else 4
    cpu_pool = ThreadPoolExecutor(max_workers=cpu_w_tpl)
    pending_futs: list = []

    def _drain_tpl(limit_keep: int = 0) -> None:
        while len(pending_futs) > limit_keep:
            fut_p = pending_futs.pop(0)
            for item in fut_p.result():
                dino_buf.append(item)
                if len(dino_buf) >= flush_bs:
                    _flush_dino()

    try:
        with ThreadPoolExecutor(max_workers=io_w_tpl) as pool:
            for j, (rgb_h, orig_w, orig_h, g3_gray, g3_hp) in zip(
                img_indices, prefetch(pool, _load_tpl13_img, img_indices, ahead=ahead_tpl)
            ):
                if time.time() - t_start > cfg.dense_deadline_s():
                    break
                if rgb_h is None or g3_gray is None or g3_hp is None:
                    continue
                H_img, W_img = int(orig_h), int(orig_w)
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

                jobs_j = tpl_jobs[j]
                if use_gpu_fft:
                    fft_ctx = _prep_gpu_fft(g3_hp)
                    gpu_peaks = [_search_fft_peaks_gpu(g3_hp, j, jb, fft_ctx) for jb in jobs_j]
                    del fft_ctx
                    for jb, (c_pks, is_ng, ez_thr) in zip(jobs_j, gpu_peaks):
                        if c_pks or is_ng:
                            pending_futs.append(
                                cpu_pool.submit(
                                    _finish_pair_cpu, _get_full_rgb, g3_gray, H_img, W_img, j, jb, c_pks, is_ng, ez_thr
                                )
                            )
                    _drain_tpl(min(32, cpu_w_tpl))
                else:
                    for jb in jobs_j:
                        pending_futs.append(
                            cpu_pool.submit(_search_pair_cpu, _get_full_rgb, g3_gray, g3_hp, H_img, W_img, j, jb)
                        )
                    _drain_tpl(min(32, cpu_w_tpl))
                done_imgs += 1
        _drain_tpl(0)
    finally:
        for fut_rem in pending_futs:
            fut_rem.cancel()
        cpu_pool.shutdown(wait=True)

    _flush_dino()
    if own_qbank2 and qbank2_use is not None:
        del qbank2_use
    log_fn(
        f"[stage2c-tpl13] searched {len(unique_qs)} flagged queries across {done_imgs}/{len(img_indices)} images "
        f"(hits={len(out)}, {time.time() - t_start:.1f}s)"
    )
    return out
