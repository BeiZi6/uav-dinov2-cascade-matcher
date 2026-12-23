from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes
import math
import multiprocessing as mp
import os
import queue
import signal
import threading

import cv2
import numpy as np

from .io_utils import clear_rgb_cache, is_rgb_cached, read_rgb, read_rgb_half, sanitize_rgb

_PSF_SIGMAS = (0.0, 0.45, 0.7, 1.2, 1.8, 2.5)
_ECC_YY, _ECC_XX = np.mgrid[0:112, 0:112].astype(np.float64)
_ECC_U = _ECC_XX - 55.5
_ECC_V = _ECC_YY - 55.5


def _v36_exact_ecc() -> int:
    raw = os.environ.get("ZM_V36_EXACT_ECC", "0").strip().lower()
    if raw in ("0", "false", "no", "off", ""):
        return 0
    if raw in ("2", "safe", "safe_fast"):
        return 2
    return 1


def _zncc_flat(va: np.ndarray, vb: np.ndarray) -> float:
    if va.size < 32:
        return 0.0
    da = va - float(va.mean())
    return _zncc_centered(da, float(np.dot(da, da)), vb)


def _zncc_centered(da: np.ndarray, na: float, vb: np.ndarray) -> float:
    db = vb - float(vb.mean())
    nb = float(np.dot(db, db))
    denom = math.sqrt(na * nb)
    return float(np.dot(da, db) / denom) if denom > 1e-6 else 0.0


def _zncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    va = a[mask]
    vb = b[mask]
    if va.dtype != np.float32:
        va = va.astype(np.float32)
    if vb.dtype != np.float32:
        vb = vb.astype(np.float32)
    return _zncc_flat(va, vb)


def _warp_roi_perspective(
    gal_rgb: np.ndarray,
    H_gal_to_q: np.ndarray,
    out_res: int,
    pad_px: int = 0,
) -> tuple[np.ndarray, float]:
    H_img, W_img = gal_rgb.shape[:2]
    scale_out = float(out_res) / 128.0
    full_res = out_res + 2 * pad_px
    S = np.array(
        [
            [scale_out, 0.0, 0.5 * scale_out - 0.5 + float(pad_px)],
            [0.0, scale_out, 0.5 * scale_out - 0.5 + float(pad_px)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_out = S @ H_gal_to_q
    try:
        H_inv = np.linalg.inv(H_out)
    except np.linalg.LinAlgError:
        return np.zeros((full_res, full_res, 3), dtype=np.uint8), 0.0

    corners = np.float32(
        [[0.0, 0.0], [full_res - 1.0, 0.0], [full_res - 1.0, full_res - 1.0], [0.0, full_res - 1.0]]
    )
    gal_c = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    if not np.all(np.isfinite(gal_c)):
        return np.zeros((full_res, full_res, 3), dtype=np.uint8), 0.0

    pad = 12
    x0 = max(0, int(math.floor(float(gal_c[:, 0].min()))) - pad)
    y0 = max(0, int(math.floor(float(gal_c[:, 1].min()))) - pad)
    x1 = min(W_img, int(math.ceil(float(gal_c[:, 0].max()))) + pad)
    y1 = min(H_img, int(math.ceil(float(gal_c[:, 1].max()))) + pad)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return np.zeros((full_res, full_res, 3), dtype=np.uint8), 0.0

    roi = gal_rgb[y0:y1, x0:x1]
    T_shift = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_roi = H_out @ T_shift

    e_u = float(np.linalg.norm(gal_c[1] - gal_c[0]))
    e_v = float(np.linalg.norm(gal_c[3] - gal_c[0]))
    s_jac = 0.5 * (e_u + e_v) / float(max(1, full_res))
    if s_jac > 6.5:
        ds = 1.05 / s_jac
        nw = max(16, int(round((x1 - x0) * ds)))
        nh = max(16, int(round((y1 - y0) * ds)))
        roi = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)
        sx = float(x1 - x0) / float(nw)
        sy = float(y1 - y0) / float(nh)
        H_roi = H_roi @ np.array(
            [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64
        )
    elif s_jac > 1.25:
        sigma = 0.44 * math.sqrt(max(0.0, s_jac * s_jac - 1.0))
        if sigma >= 0.25:
            ksize = max(3, int(round(sigma * 6.0)) | 1)
            roi = cv2.GaussianBlur(roi, (ksize, ksize), sigma)

    warped = cv2.warpPerspective(
        roi, H_roi, (full_res, full_res), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    ones = np.full(roi.shape[:2], 255, dtype=np.uint8)
    wmask = cv2.warpPerspective(
        ones, H_roi, (full_res, full_res), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    if pad_px > 0:
        wmask_c = wmask[pad_px:-pad_px, pad_px:-pad_px]
    else:
        wmask_c = wmask
    return warped, float((wmask_c > 127).mean())


def _warp_padded_gray(
    gal_rgb: np.ndarray,
    H_gal_to_q: np.ndarray,
    pad_px: int = 8,
) -> np.ndarray | None:
    out_res = 128 + 2 * pad_px
    T_pad = np.array(
        [[1.0, 0.0, float(pad_px)], [0.0, 1.0, float(pad_px)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H_out = T_pad @ H_gal_to_q
    try:
        H_inv = np.linalg.inv(H_out)
    except np.linalg.LinAlgError:
        return None
    H_img, W_img = gal_rgb.shape[:2]
    corners = np.float32(
        [[0.0, 0.0], [out_res - 1.0, 0.0], [out_res - 1.0, out_res - 1.0], [0.0, out_res - 1.0]]
    )
    gal_c = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    if not np.all(np.isfinite(gal_c)):
        return None
    pad = 8
    x0 = max(0, int(math.floor(float(gal_c[:, 0].min()))) - pad)
    y0 = max(0, int(math.floor(float(gal_c[:, 1].min()))) - pad)
    x1 = min(W_img, int(math.ceil(float(gal_c[:, 0].max()))) + pad)
    y1 = min(H_img, int(math.ceil(float(gal_c[:, 1].max()))) + pad)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    roi = gal_rgb[y0:y1, x0:x1]
    T_shift = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_roi = H_out @ T_shift
    e_u = float(np.linalg.norm(gal_c[1] - gal_c[0]))
    e_v = float(np.linalg.norm(gal_c[3] - gal_c[0]))
    s_jac = 0.5 * (e_u + e_v) / float(out_res)
    if s_jac > 1.65:
        ds = 1.20 / s_jac
        nw = max(16, int(round((x1 - x0) * ds)))
        nh = max(16, int(round((y1 - y0) * ds)))
        roi = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)
        sx = float(x1 - x0) / float(nw)
        sy = float(y1 - y0) / float(nh)
        H_roi = H_roi @ np.array(
            [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64
        )
    warped = cv2.warpPerspective(
        roi, H_roi, (out_res, out_res), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    return cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _snap_translation_homography(
    gal_rgb: np.ndarray,
    H_gal_to_q: np.ndarray,
    q_gray_128: np.ndarray,
    max_shift: int = 8,
) -> np.ndarray | None:
    w_pad = _warp_padded_gray(gal_rgb, H_gal_to_q, pad_px=max_shift)
    if w_pad is None:
        return None
    q_tpl = q_gray_128[8:-8, 8:-8]
    if q_tpl.std() < 2.0 or w_pad.std() < 2.0:
        return None
    res = cv2.matchTemplate(w_pad, q_tpl, cv2.TM_CCOEFF_NORMED)
    c_idx = 8 + max_shift
    y0 = max(0, c_idx - max_shift)
    y1 = min(res.shape[0], c_idx + max_shift + 1)
    x0 = max(0, c_idx - max_shift)
    x1 = min(res.shape[1], c_idx + max_shift + 1)
    sub = res[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    _, max_val, _, max_loc = cv2.minMaxLoc(sub)
    zero_val = float(res[c_idx, c_idx]) if (0 <= c_idx < res.shape[0] and 0 <= c_idx < res.shape[1]) else 0.0
    if not math.isfinite(max_val) or max_val < 0.25 or max_val <= zero_val + 0.02:
        return None
    dx = int(x0 + max_loc[0] - c_idx)
    dy = int(y0 + max_loc[1] - c_idx)
    if dx == 0 and dy == 0:
        return None
    T_snap = np.array([[1.0, 0.0, float(-dx)], [0.0, 1.0, float(-dy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    return T_snap @ H_gal_to_q


def _build_ecc_lvl(q_hp: np.ndarray, sk: float) -> tuple[np.ndarray, np.ndarray] | None:
    t_img = cv2.GaussianBlur(q_hp, (0, 0), sk) if sk > 0.0 else q_hp
    T = t_img[8:-8, 8:-8].astype(np.float64)
    T = T - T.mean()
    tn = float(np.linalg.norm(T))
    if tn < 1e-6:
        return None
    T_u = T / tn
    gx = cv2.Sobel(T_u, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(T_u, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    J = np.stack(
        (gx.ravel(), gy.ravel(), (_ECC_U * gx + _ECC_V * gy).ravel(), (-_ECC_V * gx + _ECC_U * gy).ravel()),
        axis=1,
    )
    Hess = J.T @ J + 1e-6 * np.eye(4)
    H_inv_JT = np.ascontiguousarray(np.linalg.solve(Hess, J.T), dtype=np.float32)
    T_u32 = np.ascontiguousarray(T_u, dtype=np.float32)
    return T_u32, H_inv_JT


def _warm_ecc_cache(q_pc: tuple) -> None:
    if len(q_pc) <= 12 or not isinstance(q_pc[12], dict):
        return
    q_hp = q_pc[1]
    ecc_cache = q_pc[12]
    for sk in (0.0, 2.5):
        if sk not in ecc_cache:
            ecc_cache[sk] = _build_ecc_lvl(q_hp, sk)


def _prep_query_photo(
    q_rgb_128: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[float, tuple[np.ndarray, np.ndarray] | None],
]:
    qg = cv2.cvtColor(q_rgb_128, cv2.COLOR_RGB2GRAY).astype(np.float32)
    q_hp = qg - cv2.GaussianBlur(qg, (15, 15), 3.0)
    qf = q_rgb_128.astype(np.float32)
    q_rgb_hp = qf - cv2.GaussianBlur(qf, (15, 15), 3.0)
    q_lab = cv2.cvtColor(q_rgb_128, cv2.COLOR_RGB2LAB).astype(np.float32)
    qgx = cv2.Sobel(qg, cv2.CV_32F, 1, 0, ksize=3)
    qgy = cv2.Sobel(qg, cv2.CV_32F, 0, 1, ksize=3)
    qg_s = cv2.GaussianBlur(qg, (7, 7), 1.5)[8:-8, 8:-8]
    q_hp_c = q_hp[8:-8, 8:-8]
    q_hp_s = cv2.GaussianBlur(q_hp_c, (7, 7), 1.5)
    return qg, q_hp, q_rgb_hp, q_lab[:, :, 1], q_lab[:, :, 2], qgx, qgy, qg_s, q_hp_c, q_hp_s, qf, q_lab, {}


def _block_metrics(
    q_hp: np.ndarray, w_hp: np.ndarray, mask: np.ndarray, full_inner: bool = False
) -> tuple[float, float, float]:
    if full_inner:
        qb_all = q_hp[2:126, 2:126].reshape(4, 31, 4, 31).transpose(0, 2, 1, 3).reshape(16, 961)
        wb_all = w_hp[2:126, 2:126].reshape(4, 31, 4, 31).transpose(0, 2, 1, 3).reshape(16, 961)
        q_std_thr = max(1.5, 0.35 * float(qb_all.std()))
        dq = qb_all - qb_all.mean(axis=1, keepdims=True)
        dw = wb_all - wb_all.mean(axis=1, keepdims=True)
        nq = np.sqrt((dq * dq).sum(axis=1))
        nw = np.sqrt((dw * dw).sum(axis=1))
        denom = nq * nw
        dots = (dq * dw).sum(axis=1)
        scs = np.where(denom > 1e-6, dots / np.maximum(denom, 1e-6), 0.0)
        q_stds = nq / math.sqrt(961.0)
        tex_mask = q_stds >= q_std_thr
        if int(tex_mask.sum()) >= 4:
            blk_arr = np.sort(scs[tex_mask])
        else:
            blk_arr = np.sort(scs)
        k = max(0, min(blk_arr.size - 1, blk_arr.size // 4))
        p25 = float(blk_arr[: k + 1].mean())
        p10 = float(blk_arr[: min(2, blk_arr.size)].mean())
        ctr = _zncc_flat(q_hp[32:96, 32:96].reshape(-1), w_hp[32:96, 32:96].reshape(-1))
        return p25, ctr, p10
    q_m = q_hp[mask]
    q_std_thr = max(1.5, 0.35 * float(q_m.std())) if q_m.size >= 64 else 1.5
    tex_scores: list[float] = []
    all_scores: list[float] = []
    for by in range(4):
        y0 = 2 + by * 31
        y1 = y0 + 31
        for bx in range(4):
            x0 = 2 + bx * 31
            x1 = x0 + 31
            m = mask[y0:y1, x0:x1]
            if int(m.sum()) >= 64:
                qb = q_hp[y0:y1, x0:x1]
                sc = _zncc(qb, w_hp[y0:y1, x0:x1], m)
                all_scores.append(sc)
                if float(qb[m].std()) >= q_std_thr:
                    tex_scores.append(sc)
    blk_scores = tex_scores if len(tex_scores) >= 4 else all_scores
    if not blk_scores:
        p25 = 0.0
        p10 = 0.0
    else:
        blk_scores.sort()
        k = max(0, min(len(blk_scores) - 1, len(blk_scores) // 4))
        p25 = float(np.mean(blk_scores[: k + 1]))
        p10 = float(np.mean(blk_scores[: min(2, len(blk_scores))]))
    cm = mask[32:96, 32:96]
    ctr = _zncc(q_hp[32:96, 32:96], w_hp[32:96, 32:96], cm) if int(cm.sum()) >= 128 else 0.0
    return p25, ctr, p10


def _block_p25_and_center(q_hp: np.ndarray, w_hp: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    p25, ctr, _ = _block_metrics(q_hp, w_hp, mask)
    return p25, ctr


def _validate_ecc_mat(warp_mat: np.ndarray, max_drift: float = 10.5, max_aniso: float = 1.40) -> np.ndarray | None:
    if warp_mat.shape == (2, 3):
        M3 = np.eye(3, dtype=np.float64)
        M3[:2, :] = warp_mat.astype(np.float64)
    else:
        M3 = warp_mat.astype(np.float64)
    if not np.all(np.isfinite(M3)):
        return None
    T_p8 = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_m8 = np.array([[1.0, 0.0, -8.0], [0.0, 1.0, -8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_128 = T_p8 @ M3 @ T_m8
    if not np.all(np.isfinite(M_128)):
        return None
    det2 = float(M_128[0, 0] * M_128[1, 1] - M_128[0, 1] * M_128[1, 0])
    if not (0.65 <= det2 <= 1.55):
        return None
    c4 = np.float32([[0.0, 0.0], [127.0, 0.0], [127.0, 127.0], [0.0, 127.0]])
    c4_m = cv2.perspectiveTransform(c4.reshape(-1, 1, 2), M_128).reshape(-1, 2)
    if not np.all(np.isfinite(c4_m)):
        return None
    if float(np.linalg.norm(c4_m - c4, axis=1).max()) > max_drift:
        return None
    eu = float(np.linalg.norm(c4_m[1] - c4_m[0]))
    ev = float(np.linalg.norm(c4_m[3] - c4_m[0]))
    if max(eu, ev) / max(1e-6, min(eu, ev)) > max_aniso:
        return None
    return M_128


def _score_warped_patch(
    q_pc: tuple,
    w_rgb_in: np.ndarray,
    valid_frac: float,
    need_grad: bool = True,
) -> tuple[float, float, float, float, float, float, float, float, float, float]:
    if valid_frac < 0.35:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 999.0, 0.0
    qg, q_hp, q_rgb_hp, q_la, q_lb, qgx, qgy, _, _, _, qf, q_lab = q_pc[:12]
    pad_w = (w_rgb_in.shape[0] - 128) // 2 if w_rgb_in.shape[0] > 128 else 0
    w_rgb_128 = w_rgb_in[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else w_rgb_in
    wg_full = cv2.cvtColor(w_rgb_in, cv2.COLOR_RGB2GRAY).astype(np.float32)
    wg = wg_full[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else wg_full
    inner = w_rgb_128[2:-2, 2:-2]
    if inner.dtype == np.uint8 and inner.shape[2] == 3:
        inner_nz = cv2.inRange(inner, (0, 0, 0), (0, 0, 0)) == 0
    else:
        inner_nz = inner.max(axis=2) > 0
    full_inner = bool(inner_nz.all())
    if full_inner:
        mask = np.empty((0, 0), dtype=bool)
        qg_i = qg[2:-2, 2:-2].reshape(-1)
        wg_i = wg[2:-2, 2:-2].reshape(-1)
        qhp_i = q_hp[2:-2, 2:-2].reshape(-1)
        zncc_raw = _zncc_flat(qg_i, wg_i)
        w_hp0_full = wg_full - cv2.GaussianBlur(wg_full, (15, 15), 3.0)
        w_hp0 = w_hp0_full[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else w_hp0_full
        whp0_i = w_hp0[2:-2, 2:-2].reshape(-1)
        hp0 = _zncc_flat(qhp_i, whp0_i)
        q_sharp = float(qhp_i.std()) / max(2.0, float(qg_i.std()))
        w_sharp = float(whp0_i.std()) / max(2.0, float(wg_i.std()))
    else:
        mask = np.zeros((128, 128), dtype=bool)
        mask[2:-2, 2:-2] = inner_nz
        zncc_raw = _zncc(qg, wg, mask)
        w_hp0_full = wg_full - cv2.GaussianBlur(wg_full, (15, 15), 3.0)
        w_hp0 = w_hp0_full[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else w_hp0_full
        hp0 = _zncc(q_hp, w_hp0, mask)
        q_m = qg[mask]
        w_m = wg[mask]
        q_sharp = float(q_hp[mask].std()) / max(2.0, float(q_m.std())) if q_m.size >= 64 else 1.0
        w_sharp = float(w_hp0[mask].std()) / max(2.0, float(w_m.std())) if w_m.size >= 64 else 1.0

    best_psf = hp0
    best_sig = 0.0
    best_whp = w_hp0
    sharp_ratio = q_sharp / max(1e-4, w_sharp)
    if hp0 < 0.992 and sharp_ratio < 0.92:
        cand_sigs = _PSF_SIGMAS[1:] if sharp_ratio < 0.80 else (0.7, 1.2)
        for sig in cand_sigs:
            w_hp_f = cv2.GaussianBlur(w_hp0_full, (0, 0), sig)
            w_hp = w_hp_f[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else w_hp_f
            sc = _zncc_flat(qhp_i, w_hp[2:-2, 2:-2].reshape(-1)) if full_inner else _zncc(q_hp, w_hp, mask)
            if sc > best_psf:
                best_psf = sc
                best_sig = sig
                best_whp = w_hp

    if best_psf < 0.25 and zncc_raw < 0.45:
        return zncc_raw, hp0, 0.0, best_psf, 0.0, 0.0, 0.0, 0.0, 999.0, 0.0

    loc_hp, ctr_hp, min_blk_hp = _block_metrics(q_hp, best_whp, mask, full_inner=full_inner)

    wf_full = w_rgb_in.astype(np.float32)
    if best_sig > 0.0:
        wf_full = cv2.GaussianBlur(wf_full, (0, 0), best_sig)
    w_rgb_hp_f = wf_full - cv2.GaussianBlur(wf_full, (15, 15), 3.0)
    w_rgb_hp = w_rgb_hp_f[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else w_rgb_hp_f
    wf = wf_full[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else wf_full
    w_lab = cv2.cvtColor(w_rgb_128, cv2.COLOR_RGB2LAB).astype(np.float32)

    if full_inner:
        qc = q_rgb_hp[2:-2, 2:-2].reshape(-1, 3)
        wc = w_rgb_hp[2:-2, 2:-2].reshape(-1, 3)
        dq_c = qc - qc.mean(axis=0, keepdims=True)
        dw_c = wc - wc.mean(axis=0, keepdims=True)
        dn_c = np.sqrt((dq_c * dq_c).sum(axis=0) * (dw_c * dw_c).sum(axis=0))
        rgb_hp = float(np.where(dn_c > 1e-6, (dq_c * dw_c).sum(axis=0) / np.maximum(dn_c, 1e-6), 0.0).mean())
        lab_sim = 0.5 * (
            _zncc_flat(q_la[2:-2, 2:-2].reshape(-1), w_lab[2:-2, 2:-2, 1].reshape(-1))
            + _zncc_flat(q_lb[2:-2, 2:-2].reshape(-1), w_lab[2:-2, 2:-2, 2].reshape(-1))
        )
        l1_rgb = float(np.abs(qf[2:-2, 2:-2] - wf[2:-2, 2:-2]).mean())
        l1_lab = float(np.abs(q_lab[2:-2, 2:-2] - w_lab[2:-2, 2:-2]).mean())
        raw_l1 = 0.65 * l1_rgb + 0.35 * l1_lab
    else:
        rgb_hp = (
            _zncc(q_rgb_hp[:, :, 0], w_rgb_hp[:, :, 0], mask)
            + _zncc(q_rgb_hp[:, :, 1], w_rgb_hp[:, :, 1], mask)
            + _zncc(q_rgb_hp[:, :, 2], w_rgb_hp[:, :, 2], mask)
        ) / 3.0
        lab_sim = 0.5 * (_zncc(q_la, w_lab[:, :, 1], mask) + _zncc(q_lb, w_lab[:, :, 2], mask))
        if int(mask.sum()) >= 64:
            l1_rgb = float(np.abs(qf[mask] - wf[mask]).mean())
            l1_lab = float(np.abs(q_lab[mask] - w_lab[mask]).mean())
            raw_l1 = 0.65 * l1_rgb + 0.35 * l1_lab
        else:
            raw_l1 = 999.0

    grad_cos = 0.0
    if need_grad:
        wgx_f = cv2.Sobel(wg_full, cv2.CV_32F, 1, 0, ksize=3)
        wgy_f = cv2.Sobel(wg_full, cv2.CV_32F, 0, 1, ksize=3)
        wgx = wgx_f[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else wgx_f
        wgy = wgy_f[pad_w : pad_w + 128, pad_w : pad_w + 128] if pad_w > 0 else wgy_f
        if full_inner:
            qgx_v = qgx[2:-2, 2:-2].reshape(-1)
            qgy_v = qgy[2:-2, 2:-2].reshape(-1)
            wgx_v = wgx[2:-2, 2:-2].reshape(-1)
            wgy_v = wgy[2:-2, 2:-2].reshape(-1)
        else:
            qgx_v = qgx[mask]
            qgy_v = qgy[mask]
            wgx_v = wgx[mask]
            wgy_v = wgy[mask]
        dot = float(np.dot(qgx_v, wgx_v) + np.dot(qgy_v, wgy_v))
        n1 = math.sqrt(float(np.dot(qgx_v, qgx_v) + np.dot(qgy_v, qgy_v)))
        n2 = math.sqrt(float(np.dot(wgx_v, wgx_v) + np.dot(wgy_v, wgy_v)))
        grad_cos = float(dot / (n1 * n2)) if (n1 * n2) > 1e-6 else 0.0

    return zncc_raw, hp0, grad_cos, best_psf, rgb_hp, lab_sim, loc_hp, ctr_hp, raw_l1, min_blk_hp


def _compute_burst_consensus_diff(
    q_rgb_128: np.ndarray,
    w_list: list[np.ndarray],
) -> list[float]:
    n_cands = len(w_list)
    if n_cands < 2:
        return [0.0] * n_cands
    mask = np.ones((128, 128), dtype=bool)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    for w in w_list:
        mask &= (w.max(axis=2) > 0)
    if int(mask.sum()) < 256:
        return [0.0] * n_cands

    qg = cv2.cvtColor(q_rgb_128, cv2.COLOR_RGB2GRAY).astype(np.float32)
    q_hp0 = qg - cv2.GaussianBlur(qg, (15, 15), 3.0)
    wgs = [cv2.cvtColor(w, cv2.COLOR_RGB2GRAY).astype(np.float32) for w in w_list]
    whp0s = [wg - cv2.GaussianBlur(wg, (15, 15), 3.0) for wg in wgs]

    q_sharp = float(q_hp0[mask].std()) / max(2.0, float(qg[mask].std()))
    w_sharps = [float(wh[mask].std()) / max(2.0, float(wg[mask].std())) for wh, wg in zip(whp0s, wgs)]
    sr = q_sharp / max(1e-4, float(np.median(w_sharps)))
    best_sig = 0.0
    if sr < 0.92:
        cand_sigs = _PSF_SIGMAS if sr < 0.80 else (0.0, 0.7, 1.2)
        best_sc = -9.0
        for sig in cand_sigs:
            scs = []
            for wg in wgs:
                wb = cv2.GaussianBlur(wg, (0, 0), sig) if sig > 0.0 else wg
                wh = wb - cv2.GaussianBlur(wb, (15, 15), 3.0)
                scs.append(_zncc(q_hp0, wh, mask))
            ms = max(scs)
            if ms > best_sc:
                best_sc = ms
                best_sig = sig

    sig_q = 0.7 if best_sig >= 1.2 else 0.0
    sig_w = math.hypot(best_sig, 0.7) if best_sig >= 1.2 else best_sig

    def _prep_chans(rgb: np.ndarray, sig: float) -> tuple[list[np.ndarray], float]:
        rf = rgb.astype(np.float32)
        if sig > 0.0:
            rf = cv2.GaussianBlur(rf, (0, 0), sig)
        rhp = rf - cv2.GaussianBlur(rf, (15, 15), 3.0)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        if sig > 0.0:
            lab = cv2.GaussianBlur(lab, (0, 0), sig)
        ab_std = max(float(lab[:, :, 1][mask].std()), float(lab[:, :, 2][mask].std()))
        chans = [rhp[:, :, 0], rhp[:, :, 1], rhp[:, :, 2], lab[:, :, 1], lab[:, :, 2]]
        norms: list[np.ndarray] = []
        for ch in chans:
            cm = ch[mask]
            norms.append((ch - float(cm.mean())) / max(1e-4, float(cm.std())))
        return norms, ab_std

    q_ch, q_ab_std = _prep_chans(q_rgb_128, sig_q)
    w_chs = [_prep_chans(w, sig_w)[0] for w in w_list]
    ch_w = (0.24, 0.24, 0.24, 0.14, 0.14) if q_ab_std >= 0.8 else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0)

    var_acc = np.zeros((128, 128), dtype=np.float32)
    for ci, cw in enumerate(ch_w):
        if cw <= 0.0:
            continue
        st = np.stack([wc[ci] for wc in w_chs], axis=0)
        var_acc += cw * np.var(st, axis=0).astype(np.float32)
    var_map = cv2.GaussianBlur(var_acc, (5, 5), 1.0)
    var_map[~mask] = 0.0
    w_vec = var_map[mask]
    w_sum = float(w_vec.sum())
    if w_sum < 1e-5:
        return [0.0] * n_cands
    w_norm = w_vec / w_sum

    out_scores = [0.0] * n_cands
    for ci, cw in enumerate(ch_w):
        if cw <= 0.0:
            continue
        qv = q_ch[ci][mask]
        qd = qv - float(np.dot(w_norm, qv))
        qn = math.sqrt(float(np.dot(w_norm, qd * qd)))
        if qn <= 1e-6:
            continue
        for k in range(n_cands):
            hv = w_chs[k][ci][mask]
            hd = hv - float(np.dot(w_norm, hv))
            hn = math.sqrt(float(np.dot(w_norm, hd * hd)))
            zc = float(np.dot(w_norm, qd * hd) / (qn * hn)) if hn > 1e-6 else 0.0
            out_scores[k] += cw * zc
    return out_scores


def compute_photometric_metrics(
    q_rgb_128: np.ndarray,
    w_rgb_128: np.ndarray,
    valid_frac: float,
    run_ecc: bool = True,
    q_cache: tuple | None = None,
) -> tuple[float, float, float, float, float, float, float, float, np.ndarray | None]:
    if valid_frac < 0.35:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None
    q_pc = q_cache if q_cache is not None else _prep_query_photo(q_rgb_128)
    zncc_raw, hp0, grad_cos, psf_hp, rgb_hp, lab_sim, loc_hp, ctr_hp, _, _ = _score_warped_patch(
        q_pc, w_rgb_128, valid_frac
    )
    ecc_m128: np.ndarray | None = None
    if run_ecc and valid_frac >= 0.50 and psf_hp < 0.96:
        qg_s, q_hp_c, q_hp_s = q_pc[7], q_pc[8], q_pc[9]
        wg = cv2.cvtColor(w_rgb_128, cv2.COLOR_RGB2GRAY).astype(np.float32)
        wg_s = cv2.GaussianBlur(wg, (7, 7), 1.5)[8:-8, 8:-8]
        w_hp_c = (wg - cv2.GaussianBlur(wg, (15, 15), 3.0))[8:-8, 8:-8]
        w_hp_s = cv2.GaussianBlur(w_hp_c, (7, 7), 1.5)

        crit_c = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-3)
        crit_f = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
        best_cc = -1.0
        for cq, cw, fq, fw in ((q_hp_s, w_hp_s, q_hp_c, w_hp_c), (qg_s, wg_s, qg_s, wg_s)):
            w_euc = np.eye(2, 3, dtype=np.float32)
            try:
                _, w_euc = cv2.findTransformECC(cq, cw, w_euc, cv2.MOTION_EUCLIDEAN, crit_c, None, 3)
                if _validate_ecc_mat(w_euc, max_drift=10.5, max_aniso=1.40) is None:
                    w_euc = np.eye(2, 3, dtype=np.float32)
            except cv2.error:
                w_euc = np.eye(2, 3, dtype=np.float32)
            try:
                wm = w_euc.copy()
                cc_v, wm = cv2.findTransformECC(fq, fw, wm, cv2.MOTION_AFFINE, crit_f, None, 3)
                M_ok = _validate_ecc_mat(wm, max_drift=10.5, max_aniso=1.40)
                if M_ok is not None and math.isfinite(cc_v) and float(cc_v) > best_cc:
                    best_cc = float(cc_v)
                    ecc_m128 = M_ok
            except cv2.error:
                pass
            if ecc_m128 is None:
                ecc_m128 = _validate_ecc_mat(w_euc, max_drift=10.5, max_aniso=1.40)

    return zncc_raw, hp0, grad_cos, psf_hp, rgb_hp, lab_sim, loc_hp, ctr_hp, ecc_m128


def _outer_rim_p10(q_hp: np.ndarray, w_hp: np.ndarray, mask: np.ndarray) -> float:
    q_m = q_hp[mask]
    q_std_thr = max(1.5, 0.35 * float(q_m.std())) if q_m.size >= 64 else 1.5
    tex_scores: list[float] = []
    all_scores: list[float] = []
    for by in range(4):
        y0 = 2 + by * 31
        y1 = y0 + 31
        for bx in range(4):
            if 1 <= by <= 2 and 1 <= bx <= 2:
                continue
            x0 = 2 + bx * 31
            x1 = x0 + 31
            m = mask[y0:y1, x0:x1]
            if int(m.sum()) >= 64:
                qb = q_hp[y0:y1, x0:x1]
                sc = _zncc(qb, w_hp[y0:y1, x0:x1], m)
                all_scores.append(sc)
                if float(qb[m].std()) >= q_std_thr:
                    tex_scores.append(sc)
    blk_scores = tex_scores if len(tex_scores) >= 4 else all_scores
    if not blk_scores:
        return 0.0
    return float(np.percentile(blk_scores, 10.0))


def _extract_h_geom(H_mat: np.ndarray) -> tuple[float, float, float, float, bool] | None:
    try:
        H_inv = np.linalg.inv(H_mat)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(H_inv)):
        return None
    q_pts = np.float32([[-0.5, -0.5], [127.5, -0.5], [127.5, 127.5], [-0.5, 127.5], [63.5, 63.5]])
    gal_q = cv2.perspectiveTransform(q_pts.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    if not np.all(np.isfinite(gal_q)):
        return None
    cx = float(gal_q[4, 0]) + 0.5
    cy = float(gal_q[4, 1]) + 0.5
    u_edge = gal_q[1] - gal_q[0]
    v_edge = gal_q[3] - gal_q[0]
    area_signed = float(u_edge[0] * v_edge[1] - u_edge[1] * v_edge[0])
    if abs(area_signed) < 256.0:
        return None
    scale_px = math.sqrt(abs(area_signed))
    angle_deg = math.degrees(math.atan2(float(u_edge[1]), float(u_edge[0])))
    flipped = area_signed < 0.0
    return cx, cy, scale_px, angle_deg, flipped


def _direct_rgb_unit(q_rgb_hp):
    q_rgb_c = q_rgb_hp[2:-2, 2:-2].reshape(-1, 3)
    q_rgb_c = q_rgb_c - q_rgb_c.mean(axis=0, keepdims=True)
    q_rgb_n = np.linalg.norm(q_rgb_c, axis=0, keepdims=True)
    return np.where(q_rgb_n > 1e-6, q_rgb_c / np.maximum(q_rgb_n, 1e-6), 0.0)


def _direct_rgb_zncc(q_rgb_u, w_rgb_hp):
    wc = w_rgb_hp[2:-2, 2:-2].reshape(-1, 3)
    wc = wc - wc.mean(axis=0, keepdims=True)
    wn = np.linalg.norm(wc, axis=0)
    dots = (wc * q_rgb_u).sum(axis=0)
    valid_c = wn > 1e-6
    vals = np.where(valid_c, dots / np.maximum(wn, 1e-6), 0.0)
    return float(vals.mean())


def _verify_direct_2dof_core(
    rgb_img: np.ndarray,
    q_pc: tuple,
    cx: float,
    cy: float,
    scale_px: float,
    angle_deg: float,
    flipped: bool,
    pre_snapped: bool = False,
) -> tuple[float, float, float, bool, tuple[float, float] | None, np.ndarray | None]:
    k90_raw = int(round(angle_deg / 90.0))
    ang_res = abs(angle_deg - 90.0 * float(k90_raw))
    k90 = k90_raw % 4
    if flipped or not (372.0 <= scale_px <= 396.0) or ang_res > 2.0:
        return 0.0, 999.0, 0.0, False, None, None
    H_img, W_img = rgb_img.shape[:2]
    if H_img < 384 or W_img < 384:
        return 0.0, 999.0, 0.0, False, None, None

    q_hp = q_pc[1]
    q_rgb_hp = q_pc[2]
    q_tpl = np.ascontiguousarray(q_hp[2:-2, 2:-2])
    q_rgb_u = None

    def _rgb_hp_zncc_fast(w_rgb_hp):
        nonlocal q_rgb_u
        if q_rgb_u is None:
            q_rgb_u = _direct_rgb_unit(q_rgb_hp)
        return _direct_rgb_zncc(q_rgb_u, w_rgb_hp)

    best_dhp = -9.0
    best_cx = cx
    best_cy = cy
    best_w_rgb: np.ndarray | None = None
    best_wf: np.ndarray | None = None

    use_fast_384 = (k90 == 0) and (372.0 <= scale_px <= 396.0) and H_img >= 384 and W_img >= 384
    if use_fast_384:
        x0_nom = int(round(cx - 192.0))
        y0_nom = int(round(cy - 192.0))
        max_x0 = W_img - 384
        max_y0 = H_img - 384
        if -12 <= x0_nom <= max_x0 + 12 and -12 <= y0_nom <= max_y0 + 12:
            if pre_snapped:
                bx = max(0, min(max_x0, x0_nom))
                by = max(0, min(max_y0, y0_nom))
            else:
                x_vals = [x0_nom + dx for dx in (-12, -9, -6, -3, 0, 3, 6, 9, 12) if 0 <= x0_nom + dx <= max_x0]
                y_vals = [y0_nom + dy for dy in (-12, -9, -6, -3, 0, 3, 6, 9, 12) if 0 <= y0_nom + dy <= max_y0]
                if x_vals and y_vals:
                    rx0, ry0 = x_vals[0], y_vals[0]
                    cw_c = 128 + len(x_vals) - 1
                    ch_c = 128 + len(y_vals) - 1
                    roi_c = cv2.resize(
                        rgb_img[ry0 : ry0 + ch_c * 3, rx0 : rx0 + cw_c * 3],
                        (cw_c, ch_c),
                        interpolation=cv2.INTER_AREA,
                    )
                    g_c = cv2.cvtColor(roi_c, cv2.COLOR_RGB2GRAY).astype(np.float32)
                    ghp_c = g_c - cv2.GaussianBlur(g_c, (15, 15), 3.0)
                    res_c = cv2.matchTemplate(ghp_c[2:-2, 2:-2], q_tpl, cv2.TM_CCOEFF_NORMED)
                    _, _, _, max_loc = cv2.minMaxLoc(res_c)
                    bx = rx0 + 3 * int(max_loc[0])
                    by = ry0 + 3 * int(max_loc[1])
                else:
                    bx = max(0, min(max_x0, x0_nom))
                    by = max(0, min(max_y0, y0_nom))

            fine_cands: list[tuple[float, int, int]] = []
            fx_lo = max(0, bx - 3)
            fy_lo = max(0, by - 3)
            fx_hi = min(max_x0, bx + 3)
            fy_hi = min(max_y0, by + 3)
            if fx_lo <= fx_hi and fy_lo <= fy_hi:
                gray_win = cv2.cvtColor(
                    rgb_img[fy_lo : fy_hi + 384, fx_lo : fx_hi + 384],
                    cv2.COLOR_RGB2GRAY,
                )
                phase_hit = False
                py0 = (by - fy_lo) % 3
                px0 = (bx - fx_lo) % 3
                py_ord = (py0, (py0 + 1) % 3, (py0 + 2) % 3)
                px_ord = (px0, (px0 + 1) % 3, (px0 + 2) % 3)
                for py in py_ord:
                    if fy_lo + py > fy_hi:
                        continue
                    ny_s = (fy_hi - (fy_lo + py)) // 3 + 1
                    ch_p = 128 + ny_s - 1
                    for px in px_ord:
                        if fx_lo + px > fx_hi:
                            continue
                        nx_s = (fx_hi - (fx_lo + px)) // 3 + 1
                        cw_p = 128 + nx_s - 1
                        gp = cv2.resize(
                            gray_win[py : py + ch_p * 3, px : px + cw_p * 3],
                            (cw_p, ch_p),
                            interpolation=cv2.INTER_AREA,
                        ).astype(np.float32)
                        ghp_p = gp - cv2.GaussianBlur(gp, (15, 15), 3.0)
                        res_p = cv2.matchTemplate(ghp_p[2:-2, 2:-2], q_tpl, cv2.TM_CCOEFF_NORMED)
                        p_max = -9.0
                        for sy in range(ny_s):
                            yy = fy_lo + py + 3 * sy
                            for sx in range(nx_s):
                                xx = fx_lo + px + 3 * sx
                                v_p = float(res_p[sy, sx])
                                if v_p > p_max:
                                    p_max = v_p
                                fine_cands.append((v_p, xx, yy))
                        if p_max >= 0.990:
                            phase_hit = True
                            break
                    if phase_hit:
                        break

            if fine_cands:
                fine_cands.sort(key=lambda item: -item[0])
                eval_pts: list[tuple[int, int]] = []
                seen_pts: set[tuple[int, int]] = set()
                top_f_sc = fine_cands[0][0]
                if top_f_sc < 0.45:
                    fine_cands.clear()
                for sc_f, xx, yy in fine_cands[:3]:
                    if len(eval_pts) >= 1 and sc_f < top_f_sc - 0.008:
                        break
                    if (xx, yy) not in seen_pts:
                        seen_pts.add((xx, yy))
                        eval_pts.append((xx, yy))
                        if len(eval_pts) >= 2:
                            break
                for idx_pt, (xx, yy) in enumerate(eval_pts):
                    crop_rgb = rgb_img[yy : yy + 384, xx : xx + 384]
                    interps = (
                        (cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4)
                        if idx_pt == 0
                        else (cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC)
                    )
                    pt_best = -9.0
                    for interp in interps:
                        w_rgb = cv2.resize(crop_rgb, (128, 128), interpolation=interp)
                        wf = w_rgb.astype(np.float32)
                        w_rgb_hp = wf - cv2.GaussianBlur(wf, (15, 15), 3.0)
                        dhp = _rgb_hp_zncc_fast(w_rgb_hp)
                        if dhp > pt_best:
                            pt_best = dhp
                        if dhp > best_dhp:
                            best_dhp = dhp
                            best_cx = float(xx) + 192.0
                            best_cy = float(yy) + 192.0
                            best_w_rgb = w_rgb
                            best_wf = wf
                            if best_dhp >= 0.992:
                                break
                    if best_dhp >= 0.992:
                        break
                    if idx_pt > 0 and pt_best >= best_dhp - 0.003:
                        w_rgb = cv2.resize(crop_rgb, (128, 128), interpolation=cv2.INTER_LANCZOS4)
                        wf = w_rgb.astype(np.float32)
                        w_rgb_hp = wf - cv2.GaussianBlur(wf, (15, 15), 3.0)
                        dhp = _rgb_hp_zncc_fast(w_rgb_hp)
                        if dhp > best_dhp:
                            best_dhp = dhp
                            best_cx = float(xx) + 192.0
                            best_cy = float(yy) + 192.0
                            best_w_rgb = w_rgb
                            best_wf = wf
                    if best_dhp >= 0.992:
                        break

    if (not use_fast_384) and k90 != 0:
        sz_t = 384
        if sz_t <= H_img and sz_t <= W_img:
            x0_n = max(0, min(W_img - sz_t, int(round(cx - 192.0))))
            y0_n = max(0, min(H_img - sz_t, int(round(cy - 192.0))))
            # Rotate the union of the coarse (+/-9) and fine (+/-2) search crops once.
            margin = 9 + 2
            left, top = max(0, x0_n - margin), max(0, y0_n - margin)
            right = min(W_img, x0_n + sz_t + margin)
            bottom = min(H_img, y0_n + sz_t + margin)
            rotation = (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE)[k90 - 1]
            rotated = cv2.rotate(rgb_img[top:bottom, left:right], rotation)

            def _rot_xy(x: int, y: int) -> tuple[int, int]:
                if k90 == 1:
                    return y - top, right - x - sz_t
                if k90 == 2:
                    return right - x - sz_t, bottom - y - sz_t
                return bottom - y - sz_t, x - left

            # All coarse crops share the same 3x3 area cells, even when the union clips an edge.
            rx0, ry0 = _rot_xy(x0_n, y0_n)
            aligned = rotated[ry0 % 3 :, rx0 % 3 :]
            ch, cw = aligned.shape[0] // 3, aligned.shape[1] // 3
            coarse = cv2.resize(aligned[: ch * 3, : cw * 3], (cw, ch), interpolation=cv2.INTER_AREA)
            coarse_g = cv2.cvtColor(coarse, cv2.COLOR_RGB2GRAY).astype(np.float32)
            coarse_hp = coarse_g - cv2.GaussianBlur(coarse_g, (15, 15), 3.0)
            res_rot_c = cv2.matchTemplate(coarse_hp[2:-2, 2:-2], q_tpl, cv2.TM_CCOEFF_NORMED)
            c_best = (-9.0, x0_n, y0_n)
            for dy in (-9, -6, -3, 0, 3, 6, 9):
                yy = y0_n + dy
                if yy < 0 or yy + sz_t > H_img:
                    continue
                for dx in (-9, -6, -3, 0, 3, 6, 9):
                    xx = x0_n + dx
                    if xx < 0 or xx + sz_t > W_img:
                        continue
                    rx, ry = _rot_xy(xx, yy)
                    sc = float(res_rot_c[ry // 3, rx // 3])
                    if sc > c_best[0]:
                        c_best = (sc, xx, yy)
            bx_g, by_g = c_best[1], c_best[2]
            rot_gray = cv2.cvtColor(rotated, cv2.COLOR_RGB2GRAY)
            gen_best = (-9.0, bx_g, by_g)
            fine_pts: list[tuple[int, int, int, int]] = []
            for dy in (-2, -1, 0, 1, 2):
                yy = by_g + dy
                if yy < 0 or yy + sz_t > H_img:
                    continue
                for dx in (-2, -1, 0, 1, 2):
                    xx = bx_g + dx
                    if xx < 0 or xx + sz_t > W_img:
                        continue
                    rx, ry = _rot_xy(xx, yy)
                    fine_pts.append((xx, yy, rx, ry))
            if fine_pts:
                rxs = [p[2] for p in fine_pts]
                rys = [p[3] for p in fine_pts]
                rx_lo, rx_hi = min(rxs), max(rxs)
                ry_lo, ry_hi = min(rys), max(rys)
                pt_by_r = {(rx, ry): (xx, yy) for xx, yy, rx, ry in fine_pts}
                for py in (0, 1, 2):
                    if ry_lo + py > ry_hi:
                        continue
                    ny_s = (ry_hi - (ry_lo + py)) // 3 + 1
                    ch_p = 128 + ny_s - 1
                    for px in (0, 1, 2):
                        if rx_lo + px > rx_hi:
                            continue
                        nx_s = (rx_hi - (rx_lo + px)) // 3 + 1
                        cw_p = 128 + nx_s - 1
                        gp = cv2.resize(
                            rot_gray[ry_lo + py : ry_lo + py + ch_p * 3, rx_lo + px : rx_lo + px + cw_p * 3],
                            (cw_p, ch_p),
                            interpolation=cv2.INTER_AREA,
                        ).astype(np.float32)
                        ghp_p = gp - cv2.GaussianBlur(gp, (15, 15), 3.0)
                        res_p = cv2.matchTemplate(ghp_p[2:-2, 2:-2], q_tpl, cv2.TM_CCOEFF_NORMED)
                        for sy in range(ny_s):
                            ry_c = ry_lo + py + 3 * sy
                            for sx in range(nx_s):
                                rx_c = rx_lo + px + 3 * sx
                                orig_xy = pt_by_r.get((rx_c, ry_c))
                                if orig_xy is not None:
                                    sc = float(res_p[sy, sx])
                                    if sc > gen_best[0]:
                                        gen_best = (sc, orig_xy[0], orig_xy[1])
            if gen_best[0] > 0.50:
                _, gx0, gy0 = gen_best
                rx, ry = _rot_xy(gx0, gy0)
                crop_g = rotated[ry : ry + sz_t, rx : rx + sz_t]
                for interp in (cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4):
                    w_rgb = cv2.resize(crop_g, (128, 128), interpolation=interp)
                    wf = w_rgb.astype(np.float32)
                    w_rgb_hp = wf - cv2.GaussianBlur(wf, (15, 15), 3.0)
                    dhp = _rgb_hp_zncc_fast(w_rgb_hp)
                    if dhp > best_dhp:
                        best_dhp = dhp
                        best_cx = float(gx0) + 192.0
                        best_cy = float(gy0) + 192.0
                        best_w_rgb = w_rgb
                        best_wf = wf

    if best_w_rgb is None or best_wf is None or not math.isfinite(best_dhp):
        return 0.0, 999.0, 0.0, False, None, None
    return _finish_direct(q_pc, best_w_rgb, best_wf, best_dhp, best_cx, best_cy, _rgb_hp_zncc_fast)


def _finish_direct(q_pc, best_w_rgb, best_wf, best_dhp, best_cx, best_cy, rgb_zncc):
    q_hp, qf, q_lab = q_pc[1], q_pc[10], q_pc[11]
    mask2 = np.ones((128, 128), dtype=bool)
    mask2[:2, :] = False
    mask2[-2:, :] = False
    mask2[:, :2] = False
    mask2[:, -2:] = False

    wg = cv2.cvtColor(best_w_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    w_hp = wg - cv2.GaussianBlur(wg, (15, 15), 3.0)
    if best_dhp < 0.985:
        qg = q_pc[0]
        q_sh = float(q_hp[mask2].std()) / max(2.0, float(qg[mask2].std()))
        w_sh = float(w_hp[mask2].std()) / max(2.0, float(wg[mask2].std()))
        if q_sh < 0.90 * w_sh:
            for sig_d in (0.5, 0.9):
                wfb = cv2.GaussianBlur(best_wf, (0, 0), sig_d)
                wfb_hp = wfb - cv2.GaussianBlur(wfb, (15, 15), 3.0)
                dhp_b = rgb_zncc(wfb_hp)
                if dhp_b > best_dhp:
                    best_dhp = dhp_b
                    best_wf = wfb
                    wgb = cv2.GaussianBlur(wg, (0, 0), sig_d)
                    w_hp = wgb - cv2.GaussianBlur(wgb, (15, 15), 3.0)

    w_lab = cv2.cvtColor(np.clip(best_wf, 0.0, 255.0).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    l1_rgb = float(np.abs(qf[2:-2, 2:-2] - best_wf[2:-2, 2:-2]).mean())
    l1_lab = float(np.abs(q_lab[2:-2, 2:-2] - w_lab[2:-2, 2:-2]).mean())
    direct_raw_l1 = 0.65 * l1_rgb + 0.35 * l1_lab
    direct_min_blk = _outer_rim_p10(q_hp, w_hp, mask2)

    refined_center = (float(best_cx), float(best_cy))
    return float(best_dhp), float(direct_raw_l1), float(direct_min_blk), True, refined_center, best_w_rgb


def _verify_direct_3x_2dof(
    rgb_img: np.ndarray,
    q_pc: tuple,
    cx: float,
    cy: float,
    scale_px: float,
    angle_deg: float,
    flipped: bool,
) -> tuple[float, float, float, bool, tuple[float, float] | None]:
    if flipped or not (372.0 <= scale_px <= 396.0) or abs(angle_deg) > 2.0:
        return 0.0, 999.0, 0.0, False, None
    dhp, dl1, dblk, dval, rc, _ = _verify_direct_2dof_core(
        rgb_img, q_pc, cx, cy, scale_px, angle_deg, flipped
    )
    return dhp, dl1, dblk, dval, rc


def _refine_sim2_ecc(
    gal_rgb: np.ndarray,
    H_init: np.ndarray,
    q_pc: tuple,
    ecc_blur_sig: float = 0.0,
    coarse: bool = False,
) -> np.ndarray | None:
    H_img, W_img = gal_rgb.shape[:2]
    H_cur = H_init.astype(np.float64).copy()
    T_pad = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    try:
        H_inv0 = np.linalg.inv(T_pad @ H_cur)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(H_inv0)):
        return None
    c4 = np.float32([[0.0, 0.0], [143.0, 0.0], [143.0, 143.0], [0.0, 143.0]])
    gc = cv2.perspectiveTransform(c4.reshape(-1, 1, 2), H_inv0).reshape(-1, 2)
    if not np.all(np.isfinite(gc)):
        return None
    e_u = float(np.linalg.norm(gc[1] - gc[0]))
    e_v = float(np.linalg.norm(gc[3] - gc[0]))
    s_jac = 0.5 * (e_u + e_v) / 144.0
    if not (0.2 <= s_jac <= 12.0):
        return None
    pad = max(20, int(round(14.0 * max(1.0, s_jac))))
    x0 = max(0, int(math.floor(float(gc[:, 0].min()))) - pad)
    y0 = max(0, int(math.floor(float(gc[:, 1].min()))) - pad)
    x1 = min(W_img, int(math.ceil(float(gc[:, 0].max()))) + pad)
    y1 = min(H_img, int(math.ceil(float(gc[:, 1].max()))) + pad)
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        return None
    roi_g = cv2.cvtColor(gal_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    T_shift = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    ecc_mode = _v36_exact_ecc()
    v36_ecc = ecc_mode == 1
    if s_jac > (6.5 if v36_ecc else 1.80):
        ds_p = (1.05 if (v36_ecc or s_jac > 6.5) else 1.25) / s_jac
        nw = max(16, int(round((x1 - x0) * ds_p)))
        nh = max(16, int(round((y1 - y0) * ds_p)))
        roi_g = cv2.resize(roi_g, (nw, nh), interpolation=cv2.INTER_AREA)
        sx = float(x1 - x0) / float(nw)
        sy = float(y1 - y0) / float(nh)
        T_shift = T_shift @ np.array(
            [[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]], dtype=np.float64
        )
    elif s_jac > 1.25:
        sigma = 0.44 * math.sqrt(max(0.0, s_jac * s_jac - 1.0))
        if sigma >= 0.25:
            ksize = max(3, int(round(sigma * 6.0)) | 1)
            roi_g = cv2.GaussianBlur(roi_g, (ksize, ksize), sigma)

    q_hp = q_pc[1]
    ecc_cache: dict[float, tuple[np.ndarray, np.ndarray] | None] | None = (
        q_pc[12] if len(q_pc) > 12 and isinstance(q_pc[12], dict) else None
    )

    def _prep_lvl(sig_val: float) -> tuple[np.ndarray, np.ndarray] | None:
        sk = float(sig_val)
        if ecc_cache is not None and sk in ecc_cache:
            return ecc_cache[sk]
        res_lvl = _build_ecc_lvl(q_hp, sk)
        if ecc_cache is not None:
            ecc_cache[sk] = res_lvl
        return res_lvl

    stages: list[tuple[float, int]] = [(2.5, 10), (0.0, 14)] if coarse else [(0.0, 14)]
    for sig_b, n_it in stages:
        lvl = _prep_lvl(sig_b)
        if lvl is None:
            continue
        T_u32, H_inv_JT = lvl
        T_u_flat = T_u32.ravel()
        best_cc = -9.0
        best_H = H_cur
        no_imp = 0
        warp_flag = cv2.INTER_CUBIC if (v36_ecc or sig_b <= 0.0) else cv2.INTER_LINEAR
        for it_k in range(n_it):
            H_roi = T_pad @ H_cur @ T_shift
            w144 = cv2.warpPerspective(
                roi_g, H_roi, (144, 144), flags=warp_flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
            if ecc_blur_sig > 0.0:
                w144 = cv2.GaussianBlur(w144, (0, 0), ecc_blur_sig)
            whp = w144 - cv2.GaussianBlur(w144, (15, 15), 3.0)
            if sig_b > 0.0:
                whp = cv2.GaussianBlur(whp, (0, 0), sig_b)
            wc = whp[16:128, 16:128].astype(np.float32, copy=True)
            wc -= float(wc.mean())
            wc_flat = wc.ravel()
            wn = float(np.sqrt(float(np.dot(wc_flat, wc_flat))))
            if wn < 1e-6:
                break
            inv_wn = np.float32(1.0 / wn)
            W_u_flat = wc_flat * inv_wn
            cc = float(np.dot(T_u_flat, W_u_flat))
            if cc > best_cc + 1e-4:
                best_cc = cc
                best_H = H_cur
                no_imp = 0
            else:
                if cc > best_cc:
                    best_cc = cc
                    best_H = H_cur
                no_imp += 1
            if not v36_ecc:
                if sig_b > 0.0:
                    if it_k >= 2 and best_cc < 0.20:
                        break
                    if no_imp >= 2 and cc < best_cc - 0.008:
                        break
                else:
                    if it_k >= 3 and best_cc < 0.22:
                        break
                    if no_imp >= 2 and best_cc >= 0.40:
                        break
            if it_k + 1 == n_it:
                break
            inv_denom = np.float32(1.0 / max(0.30, cc))
            err = W_u_flat
            err *= inv_denom
            err -= T_u_flat
            dp = H_inv_JT @ err
            if not np.all(np.isfinite(dp)):
                break
            dx = max(-2.5, min(2.5, float(dp[0])))
            dy = max(-2.5, min(2.5, float(dp[1])))
            ds = max(-0.035, min(0.035, float(dp[2])))
            dth = max(-0.035, min(0.035, float(dp[3])))
            c_s = (1.0 + ds) * math.cos(dth)
            s_s = (1.0 + ds) * math.sin(dth)
            D = np.array(
                [
                    [c_s, -s_s, 63.5 - c_s * 63.5 + s_s * 63.5 + dx],
                    [s_s, c_s, 63.5 - s_s * 63.5 - c_s * 63.5 + dy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            H_cur = D @ H_cur
            tol_xy = 1e-3 if v36_ecc else (0.01 if ecc_mode == 2 else 0.02)
            tol_sr = 1e-4 if v36_ecc else (3e-4 if ecc_mode == 2 else 5e-4)
            if abs(dx) < tol_xy and abs(dy) < tol_xy and abs(ds) < tol_sr and abs(dth) < tol_sr:
                break
        H_cur = best_H

    try:
        M_rel = H_cur @ np.linalg.inv(H_init.astype(np.float64))
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(M_rel)):
        return None
    det2 = float(M_rel[0, 0] * M_rel[1, 1] - M_rel[0, 1] * M_rel[1, 0])
    if not (0.82 <= det2 <= 1.22):
        return None
    q4 = np.float32([[0.0, 0.0], [127.0, 0.0], [127.0, 127.0], [0.0, 127.0]])
    q4_m = cv2.perspectiveTransform(q4.reshape(-1, 1, 2), M_rel).reshape(-1, 2)
    if not np.all(np.isfinite(q4_m)) or float(np.linalg.norm(q4_m - q4, axis=1).max()) > 8.0:
        return None
    return H_cur


def _refine_affine_ecc_from_h(
    rgb_img: np.ndarray,
    H_init: np.ndarray,
    q_pc: tuple,
    max_aniso: float = 1.35,
) -> tuple[np.ndarray, np.ndarray, float, tuple] | None:
    H_img, W_img = rgb_img.shape[:2]
    w144, v128 = _warp_roi_perspective(rgb_img, H_init, 128, pad_px=8)
    if v128 < 0.50:
        return None
    w128 = w144[8:136, 8:136]
    base_m = _score_warped_patch(q_pc, w144, v128)
    if base_m[3] >= 0.992:
        return None
    qg, q_hp = q_pc[0], q_pc[1]
    qg_s, q_hp_c, q_hp_s = q_pc[7], q_pc[8], q_pc[9]
    wg = cv2.cvtColor(w128, cv2.COLOR_RGB2GRAY).astype(np.float32)
    q_sh = float(q_hp[4:-4, 4:-4].std()) / max(2.0, float(qg[4:-4, 4:-4].std()))
    w_hp0 = wg - cv2.GaussianBlur(wg, (15, 15), 3.0)
    w_sh = float(w_hp0[4:-4, 4:-4].std()) / max(2.0, float(wg[4:-4, 4:-4].std()))
    ecc_blur_sig = 1.2 if q_sh < 0.78 * w_sh else 0.0
    wg_e = cv2.GaussianBlur(wg, (0, 0), ecc_blur_sig) if ecc_blur_sig > 0.0 else wg
    wg_s = cv2.GaussianBlur(wg_e, (7, 7), 1.5)[8:-8, 8:-8]
    w_hp_c = (wg_e - cv2.GaussianBlur(wg_e, (15, 15), 3.0))[8:-8, 8:-8]
    w_hp_s = cv2.GaussianBlur(w_hp_c, (7, 7), 1.5)

    crit_c = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 1e-3)
    crit_f = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 1e-4)
    best_out: tuple[np.ndarray, np.ndarray, float, tuple] | None = None
    best_hp = float(base_m[3])

    for idx_s, (cq, cw, fq, fw) in enumerate(
        ((q_hp_s, w_hp_s, q_hp_c, w_hp_c), (qg_s, wg_s, qg_s, wg_s))
    ):
        if idx_s == 1 and best_hp >= 0.85:
            break
        w_euc = np.eye(2, 3, dtype=np.float32)
        if best_hp < 0.85:
            try:
                _, w_euc = cv2.findTransformECC(cq, cw, w_euc, cv2.MOTION_EUCLIDEAN, crit_c, None, 3)
                if _validate_ecc_mat(w_euc, max_drift=10.5, max_aniso=max_aniso) is None:
                    w_euc = np.eye(2, 3, dtype=np.float32)
            except cv2.error:
                w_euc = np.eye(2, 3, dtype=np.float32)
        M_ok: np.ndarray | None = None
        try:
            wm_aff = w_euc.copy()
            _, wm_aff = cv2.findTransformECC(fq, fw, wm_aff, cv2.MOTION_AFFINE, crit_f, None, 3)
            M_ok = _validate_ecc_mat(wm_aff, max_drift=10.5, max_aniso=max_aniso)
        except cv2.error:
            M_ok = None
        if M_ok is None:
            continue
        try:
            H_cand = np.linalg.inv(M_ok) @ H_init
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
        if float(m_r[3]) > best_hp + 0.005:
            best_hp = float(m_r[3])
            best_out = (H_cand, w_r144[8:136, 8:136], float(v_r), m_r)
    return best_out


def _empty_ver() -> dict[str, object]:
    return {
        "ecc_hp": 0.0,
        "direct_hp": 0.0,
        "direct_valid": False,
        "direct_raw_l1": 999.0,
        "direct_min_blk": 0.0,
        "loc_hp": 0.0,
        "ctr_hp": 0.0,
        "rgb_hp": 0.0,
        "lab_sim": 0.0,
        "zncc": 0.0,
        "raw_l1": 999.0,
        "min_blk_hp": 0.0,
        "valid_mask": 0.0,
        "center": (0.0, 0.0),
        "w128": None,
    }


def _prep_q_fast_grid(q_rgb_128: np.ndarray) -> tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]:
    qg = cv2.cvtColor(q_rgb_128, cv2.COLOR_RGB2GRAY).astype(np.float32)
    q32 = cv2.resize(qg, (32, 32), interpolation=cv2.INTER_AREA)
    q32_hp = q32 - cv2.GaussianBlur(q32, (5, 5), 1.0)
    is_blurry = bool(float(q32_hp[3:-3, 3:-3].std()) < 3.5)
    tpls: list[tuple[float, np.ndarray, np.ndarray]] = []
    for da in (-10.0, -5.0, 0.0, 5.0, 10.0):
        if abs(da) < 1e-6:
            rot_hp = q32_hp
            rot_raw = q32
        else:
            mat = cv2.getRotationMatrix2D((15.5, 15.5), da, 1.0)
            rot_hp = cv2.warpAffine(
                q32_hp, mat, (32, 32), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            rot_raw = cv2.warpAffine(
                q32, mat, (32, 32), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
        tpls.append(
            (
                da,
                np.ascontiguousarray(rot_hp[3:-3, 3:-3], dtype=np.float32),
                np.ascontiguousarray(rot_raw[3:-3, 3:-3], dtype=np.float32),
            )
        )
    return is_blurry, tpls


def _coarse_scale_angle_snap(
    rgb_img: np.ndarray,
    cx: float,
    cy: float,
    sc_init: float,
    ang_init: float,
    q_grid: tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]],
) -> tuple[float, float, float, float, float]:
    is_blurry, q_tpls32 = q_grid
    h_img, w_img = rgb_img.shape[:2]
    k90 = int(round(ang_init / 90.0)) % 4
    half_roi = int(round(0.85 * max(96.0, sc_init)))
    x0 = int(round(cx)) - half_roi
    y0 = int(round(cy)) - half_roi
    x1 = x0 + 2 * half_roi
    y1 = y0 + 2 * half_roi
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(w_img, x1), min(h_img, y1)
    if ix1 - ix0 < 32 or iy1 - iy0 < 32:
        return 0.0, cx, cy, sc_init, 0.0
    roi_side = float(2 * half_roi)
    roi = rgb_img[iy0:iy1, ix0:ix1]
    if ix0 > x0 or iy0 > y0 or ix1 < x1 or iy1 < y1:
        roi = cv2.copyMakeBorder(
            roi, iy0 - y0, y1 - iy1, ix0 - x0, x1 - ix1, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    if roi.shape[0] > 96 or roi.shape[1] > 96:
        roi = cv2.resize(roi, (96, 96), interpolation=cv2.INTER_AREA)
    if k90 == 1:
        roi = cv2.rotate(roi, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif k90 == 2:
        roi = cv2.rotate(roi, cv2.ROTATE_180)
    elif k90 == 3:
        roi = cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE)
    rg = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)

    best_cc = -1.0
    base_ccw = (0.0, -90.0, 180.0, 90.0)[k90]
    best_params = (cx, cy, sc_init, base_ccw)
    scale_cache: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    tpl_zero = [item for item in q_tpls32 if abs(item[0]) < 1e-6]
    tpl_rot = [item for item in q_tpls32 if abs(item[0]) >= 1e-6]
    best_sc_idx = -1

    def _eval_one(sc_try: float, out_s: int, r_s: np.ndarray, r_hp: np.ndarray, da: float, tpl_hp: np.ndarray, tpl_raw: np.ndarray) -> bool:
        nonlocal best_cc, best_params
        res_hp = cv2.matchTemplate(r_hp, tpl_hp, cv2.TM_CCOEFF_NORMED)
        if is_blurry:
            res_raw = cv2.matchTemplate(r_s, tpl_raw, cv2.TM_CCOEFF_NORMED)
            res = 0.25 * res_hp + 0.75 * res_raw
        else:
            res = res_hp
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best_cc:
            best_cc = float(mv)
            rcx = (float(ml[0]) + 13.0) * (roi_side / float(out_s)) - 0.5 * roi_side
            rcy = (float(ml[1]) + 13.0) * (roi_side / float(out_s)) - 0.5 * roi_side
            if k90 == 0:
                dx, dy = rcx, rcy
            elif k90 == 1:
                dx, dy = -rcy, rcx
            elif k90 == 2:
                dx, dy = -rcx, -rcy
            else:
                dx, dy = rcy, -rcx
            best_params = (cx + dx, cy + dy, sc_try, base_ccw + da)
            return True
        return False

    for sm in (0.78, 0.88, 0.96, 1.04, 1.14, 1.26):
        sc_try = max(80.0, min(600.0, sc_init * sm))
        out_s = max(32, int(round(roi_side * 32.0 / sc_try)))
        if out_s > 96:
            continue
        r_s = cv2.resize(rg, (out_s, out_s), interpolation=cv2.INTER_AREA)
        r_hp = r_s - cv2.GaussianBlur(r_s, (5, 5), 1.0)
        s_idx = len(scale_cache)
        scale_cache.append((sc_try, out_s, r_s, r_hp))
        for da, tpl_hp, tpl_raw in tpl_zero:
            if _eval_one(sc_try, out_s, r_s, r_hp, da, tpl_hp, tpl_raw):
                best_sc_idx = s_idx

    ecc_m_cs = _v36_exact_ecc()
    fast_cs_thr = 0.88 if ecc_m_cs == 2 else 0.82
    if ecc_m_cs != 1 and best_cc >= fast_cs_thr and 0 <= best_sc_idx < len(scale_cache):
        sc_try, out_s, r_s, r_hp = scale_cache[best_sc_idx]
        for da, tpl_hp, tpl_raw in tpl_rot:
            if abs(da) <= 5.5:
                _eval_one(sc_try, out_s, r_s, r_hp, da, tpl_hp, tpl_raw)
    else:
        for sc_try, out_s, r_s, r_hp in scale_cache:
            for da, tpl_hp, tpl_raw in tpl_rot:
                _eval_one(sc_try, out_s, r_s, r_hp, da, tpl_hp, tpl_raw)
    return best_cc, best_params[0], best_params[1], best_params[2], best_params[3]


def _coarse_snap_small(
    rgb_s: np.ndarray,
    cx_s: float,
    cy_s: float,
    sc_s: float,
    ang_init: float,
    q_grid: tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]],
    accept_cc: float,
) -> float:
    is_blurry, q_tpls32 = q_grid
    h_img, w_img = rgb_s.shape[:2]
    k90 = int(round(ang_init / 90.0)) % 4
    half_roi = max(16, int(round(0.85 * max(20.0, sc_s))))
    x0 = int(round(cx_s)) - half_roi
    y0 = int(round(cy_s)) - half_roi
    x1 = x0 + 2 * half_roi
    y1 = y0 + 2 * half_roi
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(w_img, x1), min(h_img, y1)
    if ix1 - ix0 < 12 or iy1 - iy0 < 12:
        return 0.0
    roi_side = float(2 * half_roi)
    roi = rgb_s[iy0:iy1, ix0:ix1]
    if ix0 > x0 or iy0 > y0 or ix1 < x1 or iy1 < y1:
        roi = cv2.copyMakeBorder(
            roi, iy0 - y0, y1 - iy1, ix0 - x0, x1 - ix1, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    if k90 == 1:
        roi = cv2.rotate(roi, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif k90 == 2:
        roi = cv2.rotate(roi, cv2.ROTATE_180)
    elif k90 == 3:
        roi = cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE)
    rg = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)

    best_cc = -1.0
    scale_cache: list[tuple[np.ndarray, np.ndarray]] = []
    tpl_zero = [item for item in q_tpls32 if abs(item[0]) < 1e-6]
    tpl_rot = [item for item in q_tpls32 if abs(item[0]) >= 1e-6]

    for sm in (0.78, 0.88, 0.96, 1.04, 1.14, 1.26):
        sc_try = max(12.0, sc_s * sm)
        out_s = max(32, int(round(roi_side * 32.0 / sc_try)))
        if out_s > 96:
            continue
        interp = cv2.INTER_AREA if out_s < rg.shape[0] else cv2.INTER_LINEAR
        r_s = cv2.resize(rg, (out_s, out_s), interpolation=interp)
        r_hp = r_s - cv2.GaussianBlur(r_s, (5, 5), 1.0)
        scale_cache.append((r_s, r_hp))
        for _, tpl_hp, tpl_raw in tpl_zero:
            res_hp = cv2.matchTemplate(r_hp, tpl_hp, cv2.TM_CCOEFF_NORMED)
            if is_blurry:
                res_raw = cv2.matchTemplate(r_s, tpl_raw, cv2.TM_CCOEFF_NORMED)
                res = 0.25 * res_hp + 0.75 * res_raw
            else:
                res = res_hp
            _, mv, _, _ = cv2.minMaxLoc(res)
            if mv > best_cc:
                best_cc = float(mv)
                if best_cc >= accept_cc:
                    return best_cc

    for r_s, r_hp in scale_cache:
        for _, tpl_hp, tpl_raw in tpl_rot:
            res_hp = cv2.matchTemplate(r_hp, tpl_hp, cv2.TM_CCOEFF_NORMED)
            if is_blurry:
                res_raw = cv2.matchTemplate(r_s, tpl_raw, cv2.TM_CCOEFF_NORMED)
                res = 0.25 * res_hp + 0.75 * res_raw
            else:
                res = res_hp
            _, mv, _, _ = cv2.minMaxLoc(res)
            if mv > best_cc:
                best_cc = float(mv)
                if best_cc >= accept_cc:
                    return best_cc
    return best_cc


def _build_h_from_ccw(cx: float, cy: float, scale_px: float, ccw_deg: float) -> np.ndarray:
    rad = math.radians(ccw_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    inv_sc = 128.0 / max(16.0, float(scale_px))
    a00 = c * inv_sc
    a01 = -s * inv_sc
    a10 = s * inv_sc
    a11 = c * inv_sc
    tx = 63.5 - a00 * (cx - 0.5) - a01 * (cy - 0.5)
    ty = 63.5 - a10 * (cx - 0.5) - a11 * (cy - 0.5)
    return np.array([[a00, a01, tx], [a10, a11, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def _snap_translation_hp(
    gal_rgb: np.ndarray,
    H_gal_to_q: np.ndarray,
    q_hp_128: np.ndarray,
    max_shift: int = 12,
) -> np.ndarray | None:
    w_pad = _warp_padded_gray(gal_rgb, H_gal_to_q, pad_px=max_shift)
    if w_pad is None:
        return None
    q_tpl = q_hp_128[8:-8, 8:-8]
    if float(q_tpl.std()) < 0.35:
        return None
    w_hp = w_pad - cv2.GaussianBlur(w_pad, (15, 15), 3.0)
    if float(w_hp.std()) < 0.35:
        return None
    res = cv2.matchTemplate(w_hp, q_tpl, cv2.TM_CCOEFF_NORMED)
    c_idx = 8 + max_shift
    y0 = max(0, c_idx - max_shift)
    y1 = min(res.shape[0], c_idx + max_shift + 1)
    x0 = max(0, c_idx - max_shift)
    x1 = min(res.shape[1], c_idx + max_shift + 1)
    sub = res[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    _, max_val, _, max_loc = cv2.minMaxLoc(sub)
    zero_val = float(res[c_idx, c_idx]) if (0 <= c_idx < res.shape[0] and 0 <= c_idx < res.shape[1]) else 0.0
    if not math.isfinite(max_val) or max_val < 0.22 or max_val <= zero_val + 0.02:
        return None
    dx = int(x0 + max_loc[0] - c_idx)
    dy = int(y0 + max_loc[1] - c_idx)
    if dx == 0 and dy == 0:
        return None
    T_snap = np.array([[1.0, 0.0, float(-dx)], [0.0, 1.0, float(-dy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    return T_snap @ H_gal_to_q


def _verify_pair_tier0b(
    rgb_img: np.ndarray,
    q_pc: tuple,
    q_tpls32: tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]],
    cx: float,
    cy: float,
    sc_px: float,
    ang_deg: float,
) -> dict[str, object]:
    h_img, w_img = rgb_img.shape[:2]
    qg, q_hp = q_pc[0], q_pc[1]

    if 110.0 <= sc_px <= 146.0 and abs(ang_deg % 90.0) < 1e-3:
        pad = 20
        x0 = max(0, int(round(cx - 64.0)) - pad)
        y0 = max(0, int(round(cy - 64.0)) - pad)
        x1 = min(w_img, int(round(cx + 64.0)) + pad)
        y1 = min(h_img, int(round(cy + 64.0)) + pad)
        if x1 - x0 >= 128 and y1 - y0 >= 128:
            roi = rgb_img[y0:y1, x0:x1]
            k_rot = int(round(ang_deg / 90.0)) % 4
            if k_rot == 1:
                roi_r = cv2.rotate(roi, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif k_rot == 2:
                roi_r = cv2.rotate(roi, cv2.ROTATE_180)
            elif k_rot == 3:
                roi_r = cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE)
            else:
                roi_r = roi
            rg = cv2.cvtColor(roi_r, cv2.COLOR_RGB2GRAY).astype(np.float32)
            rhp = rg - cv2.GaussianBlur(rg, (15, 15), 3.0)
            res = cv2.matchTemplate(rhp, q_hp[2:-2, 2:-2], cv2.TM_CCOEFF_NORMED)
            _, mval, _, mloc = cv2.minMaxLoc(res)
            if mval < 0.38:
                return _empty_ver()
            rx = max(0, min(roi_r.shape[1] - 128, int(mloc[0]) - 2))
            ry = max(0, min(roi_r.shape[0] - 128, int(mloc[1]) - 2))
            w128 = roi_r[ry : ry + 128, rx : rx + 128]
            rh_r, rw_r = roi_r.shape[:2]
            cx_r, cy_r = float(rx) + 64.0, float(ry) + 64.0
            if k_rot == 0:
                cx_f, cy_f = x0 + cx_r, y0 + cy_r
            elif k_rot == 1:
                cx_f, cy_f = x0 + (rh_r - cy_r), y0 + cx_r
            elif k_rot == 2:
                cx_f, cy_f = x0 + (rw_r - cx_r), y0 + (rh_r - cy_r)
            else:
                cx_f, cy_f = x0 + cy_r, y0 + (rw_r - cx_r)
            m = _score_warped_patch(q_pc, w128, 1.0, need_grad=False)
            return {
                "ecc_hp": float(m[3]),
                "direct_hp": float(m[3]),
                "direct_valid": True,
                "direct_raw_l1": float(m[8]),
                "direct_min_blk": float(m[9]),
                "loc_hp": float(m[6]),
                "ctr_hp": float(m[7]),
                "rgb_hp": float(m[4]),
                "lab_sim": float(m[5]),
                "zncc": float(m[0]),
                "raw_l1": float(m[8]),
                "min_blk_hp": float(m[9]),
                "valid_mask": 1.0,
                "center": (cx_f, cy_f),
                "scale": 128.0,
                "w128": w128,
            }

    direct_hp = 0.0
    direct_l1 = 999.0
    direct_blk = 0.0
    direct_valid = False
    c_dir = None
    w_dir = None
    pre_384_cc = -1.0
    if 360.0 <= sc_px <= 408.0 and abs(ang_deg % 90.0) < 1e-3:
        k_rot = int(round(ang_deg / 90.0)) % 4
        cx_s, cy_s = cx, cy
        if h_img >= 384 and w_img >= 384:
            rx0 = max(0, int(round(cx - 192.0)) - 36)
            ry0 = max(0, int(round(cy - 192.0)) - 36)
            rx1 = min(w_img, int(round(cx + 192.0)) + 36)
            ry1 = min(h_img, int(round(cy + 192.0)) + 36)
            rw3 = (rx1 - rx0) // 3
            rh3 = (ry1 - ry0) // 3
            if rw3 >= 128 and rh3 >= 128:
                sub3 = cv2.resize(
                    rgb_img[ry0 : ry0 + rh3 * 3, rx0 : rx0 + rw3 * 3],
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
        if pre_384_cc >= (0.42 if k_rot == 0 else 0.55):
            direct_hp, direct_l1, direct_blk, direct_valid, c_dir, w_dir = _verify_direct_2dof_core(
                rgb_img, q_pc, cx_s, cy_s, 384.0, float(k_rot * 90), False, pre_snapped=(k_rot == 0 and pre_384_cc >= 0.0)
            )
            if direct_valid and direct_hp >= 0.95 and w_dir is not None and c_dir is not None:
                m = _score_warped_patch(q_pc, w_dir, 1.0, need_grad=False)
                return {
                    "ecc_hp": max(float(m[3]), float(direct_hp)),
                    "direct_hp": float(direct_hp),
                    "direct_valid": True,
                    "direct_raw_l1": float(direct_l1),
                    "direct_min_blk": float(direct_blk),
                    "loc_hp": float(m[6]),
                    "ctr_hp": float(m[7]),
                    "rgb_hp": float(m[4]),
                    "lab_sim": float(m[5]),
                    "zncc": float(m[0]),
                    "raw_l1": min(float(m[8]), float(direct_l1)),
                    "min_blk_hp": max(float(m[9]), float(direct_blk)),
                    "valid_mask": 1.0,
                    "center": c_dir,
                    "scale": 384.0,
                    "w128": w_dir,
                }

    best_cc, cx_g, cy_g, sc_g, ccw_g = _coarse_scale_angle_snap(rgb_img, cx, cy, sc_px, ang_deg, q_tpls32)
    min_cc = 0.30 if q_tpls32[0] else 0.36
    if best_cc < min_cc and (not direct_valid or direct_hp < 0.40):
        return _empty_ver()

    h_cur = _build_h_from_ccw(cx_g, cy_g, sc_g, ccw_g)
    h_snap = _snap_translation_homography(rgb_img, h_cur, qg, max_shift=12)
    if h_snap is not None:
        h_cur = h_snap
    if q_tpls32[0] or h_snap is None:
        h_snap_hp = _snap_translation_hp(rgb_img, h_cur, q_hp, max_shift=12)
        if h_snap_hp is not None:
            h_cur = h_snap_hp
    v36_g = _v36_exact_ecc() >= 1
    if best_cc < (0.48 if v36_g else 0.54) and (not direct_valid or direct_hp < 0.40):
        w_pre, v_pre = _warp_roi_perspective(rgb_img, h_cur, 128, pad_px=0)
        if v_pre < 0.45:
            return _empty_ver()
        wg_p = cv2.cvtColor(w_pre, cv2.COLOR_RGB2GRAY).astype(np.float32)
        whp_p = wg_p - cv2.GaussianBlur(wg_p, (15, 15), 3.0)
        a_hp = q_hp[6:-6, 6:-6].reshape(-1)
        b_hp = whp_p[6:-6, 6:-6].reshape(-1)
        a_hp = a_hp - a_hp.mean()
        b_hp = b_hp - b_hp.mean()
        dn_hp = float(np.linalg.norm(a_hp) * np.linalg.norm(b_hp))
        cc_hp = float(np.dot(a_hp, b_hp) / dn_hp) if dn_hp > 1e-6 else 0.0
        a_g = qg[6:-6, 6:-6].reshape(-1)
        b_g = wg_p[6:-6, 6:-6].reshape(-1)
        a_g = a_g - a_g.mean()
        b_g = b_g - b_g.mean()
        dn_g = float(np.linalg.norm(a_g) * np.linalg.norm(b_g))
        cc_g = float(np.dot(a_g, b_g) / dn_g) if dn_g > 1e-6 else 0.0
        if cc_hp < (0.22 if v36_g else 0.25) and cc_g < (0.42 if v36_g else 0.46):
            return _empty_ver()
    h_init_ecc = h_cur.copy()
    h_ref = _refine_sim2_ecc(rgb_img, h_cur, q_pc, ecc_blur_sig=0.0, coarse=True)
    if h_ref is not None:
        h_cur = h_ref
    w144, v128 = _warp_roi_perspective(rgb_img, h_cur, 128, pad_px=8)
    w128 = w144[8:136, 8:136]
    m = _score_warped_patch(q_pc, w144, v128, need_grad=False)
    try:
        c_pt = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), np.linalg.inv(h_cur))[0, 0]
        c_use = (float(c_pt[0]) + 0.5, float(c_pt[1]) + 0.5)
    except np.linalg.LinAlgError:
        c_use = (cx_g, cy_g)

    if v128 >= 0.50 and m[3] < 0.90:
        wg = cv2.cvtColor(w128, cv2.COLOR_RGB2GRAY).astype(np.float32)
        q_sh = float(q_hp[4:-4, 4:-4].std()) / max(2.0, float(qg[4:-4, 4:-4].std()))
        w_hp0 = wg - cv2.GaussianBlur(wg, (15, 15), 3.0)
        w_sh = float(w_hp0[4:-4, 4:-4].std()) / max(2.0, float(wg[4:-4, 4:-4].std()))
        if q_tpls32[0] or q_sh < 0.78 * w_sh:
            blur_sig = 1.5 if q_tpls32[0] else 1.2
            cand_hs = [h_cur]
            if q_tpls32[0] and m[3] < 0.50:
                cand_hs.append(h_init_ecc)
            for h_seed in cand_hs:
                h_ref2 = _refine_sim2_ecc(rgb_img, h_seed, q_pc, ecc_blur_sig=blur_sig, coarse=False)
                if h_ref2 is not None:
                    w144_2, v2 = _warp_roi_perspective(rgb_img, h_ref2, 128, pad_px=8)
                    m2 = _score_warped_patch(q_pc, w144_2, v2, need_grad=False)
                    if m2[3] > m[3] + 1e-4:
                        h_cur, w128, v128, m = h_ref2, w144_2[8:136, 8:136], v2, m2
                        try:
                            c_pt = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), np.linalg.inv(h_cur))[0, 0]
                            c_use = (float(c_pt[0]) + 0.5, float(c_pt[1]) + 0.5)
                        except np.linalg.LinAlgError:
                            pass

    ecc_hp = float(m[3])
    if direct_valid and direct_hp > ecc_hp and c_dir is not None and w_dir is not None:
        c_use = c_dir
        w128 = w_dir
    return {
        "ecc_hp": ecc_hp,
        "direct_hp": float(direct_hp),
        "direct_valid": bool(direct_valid),
        "direct_raw_l1": float(direct_l1),
        "direct_min_blk": float(direct_blk),
        "loc_hp": float(m[6]),
        "ctr_hp": float(m[7]),
        "rgb_hp": float(m[4]),
        "lab_sim": float(m[5]),
        "zncc": float(m[0]),
        "raw_l1": float(m[8]),
        "min_blk_hp": float(m[9]),
        "valid_mask": float(v128),
        "center": c_use,
        "scale": float(sc_g),
        "w128": w128,
        "h_mat": h_cur,
    }


_FORK_Q_PHOTO: list[tuple] = []
_FORK_Q_TPLS: list[tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]] = []


def _prep_one_fork_query(
    p: np.ndarray | None,
) -> tuple[np.ndarray, tuple, tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]]:
    arr = sanitize_rgb(p, fallback_size=128)
    if arr.shape[0] != 128 or arr.shape[1] != 128:
        arr = cv2.resize(
            arr,
            (128, 128),
            interpolation=cv2.INTER_AREA if max(arr.shape[0], arr.shape[1]) > 128 else cv2.INTER_CUBIC,
        )
    qp = _prep_query_photo(arr)
    qt = _prep_q_fast_grid(arr)
    return arr, qp, qt


def init_fork_state(
    patch_imgs: Sequence[np.ndarray | None],
) -> tuple[list[np.ndarray], list[tuple], list[tuple[bool, list[tuple[float, np.ndarray, np.ndarray]]]]]:
    global _FORK_Q_PHOTO, _FORK_Q_TPLS
    n_p = len(patch_imgs)
    if n_p >= 16:
        n_w = max(2, min(32 if os.name != "nt" else 8, int(os.cpu_count() or 4), n_p))
        with ThreadPoolExecutor(max_workers=n_w) as pool:
            res_all = list(pool.map(_prep_one_fork_query, patch_imgs))
    else:
        res_all = [_prep_one_fork_query(p) for p in patch_imgs]
    patch_128 = [r[0] for r in res_all]
    q_photo = [r[1] for r in res_all]
    q_tpls = [r[2] for r in res_all]
    _FORK_Q_PHOTO = q_photo
    _FORK_Q_TPLS = q_tpls
    return patch_128, q_photo, q_tpls


def clear_fork_state() -> None:
    global _FORK_Q_PHOTO, _FORK_Q_TPLS
    _FORK_Q_PHOTO = []
    _FORK_Q_TPLS = []


def worker_init() -> None:
    cv2.setNumThreads(1)
    os.environ["ZM_IMG_CACHE_MB"] = os.environ.get("ZM_FORK_CACHE_MB", "128")
    clear_rgb_cache()
    if os.name != "nt":
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.prctl.argtypes = [
                ctypes.c_int,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
            ]
            libc.prctl(1, int(signal.SIGKILL), 0, 0, 0)
        except Exception:
            pass


def _read_reduced_4_fast(path: str) -> np.ndarray | None:
    if not path.lower().endswith((".jpg", ".jpeg")):
        return None
    img = None
    if os.name != "nt" and path.isascii():
        try:
            img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4)
        except (cv2.error, MemoryError):
            img = None
    if img is None:
        try:
            buf = np.fromfile(path, np.uint8)
        except OSError:
            return None
        if buf.size == 0:
            return None
        try:
            img = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_4)
        except (cv2.error, MemoryError):
            return None
    if img is None or img.size == 0:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=img)


def verify_img_tier0b_worker(
    task: tuple,
) -> tuple[int, list[tuple[int, dict[str, object]]]]:
    if len(task) >= 5:
        j, img_path, q_items, orig_w, orig_h = task[0], task[1], task[2], int(task[3]), int(task[4])
    else:
        j, img_path, q_items = task[0], task[1], task[2]
        orig_w, orig_h = 0, 0
    out: list[tuple[int, dict[str, object]]] = []
    surv_items = q_items
    half_ecc = os.environ.get("ZM_T0B_HALF_ECC", "0").strip().lower() not in ("0", "false", "no", "off")
    lazy_full = os.environ.get("ZM_T0B_LAZY_FULL", "0").strip().lower() not in ("0", "false", "no", "off")
    if (
        half_ecc
        and q_items
        and orig_w >= 1024
        and orig_h >= 1024
        and not is_rgb_cached(img_path)
        and all(pks[0][2] >= 240.0 and pks[0][4] < 0.85 for _, pks in q_items)
    ):
        rgb_h, _, _ = read_rgb_half(img_path, orig_w, orig_h)
        if rgb_h is not None and rgb_h.size > 0 and rgb_h.shape[1] < orig_w:
            hh, wh = rgb_h.shape[:2]
            sxh = float(wh) / float(orig_w)
            syh = float(hh) / float(orig_h)
            sh_avg = 0.5 * (sxh + syh)
            surv_items = []
            for qi, pks in q_items:
                q_tp = _FORK_Q_TPLS[qi]
                thrh = 0.24 if q_tp[0] else 0.30
                kept_h = False
                for cxp, cyp, scp, angp, _ in pks:
                    if scp <= 0.0:
                        continue
                    cch = _coarse_snap_small(rgb_h, cxp * sxh, cyp * syh, scp * sh_avg, angp, q_tp, thrh)
                    if cch >= thrh:
                        kept_h = True
                        break
                if kept_h:
                    surv_items.append((qi, pks))
                else:
                    out.append((qi, _empty_ver()))
            if not surv_items:
                return j, out
    elif (
        lazy_full
        and q_items
        and orig_w >= 1024
        and orig_h >= 1024
        and not is_rgb_cached(img_path)
        and all(pks[0][2] >= 240.0 and pks[0][4] < 0.78 for _, pks in q_items)
    ):
        rgb_q4 = _read_reduced_4_fast(img_path)
        if rgb_q4 is not None and rgb_q4.size > 0:
            h4, w4 = rgb_q4.shape[:2]
            sx4 = float(w4) / float(orig_w)
            sy4 = float(h4) / float(orig_h)
            s4_avg = 0.5 * (sx4 + sy4)
            surv_items = []
            for qi, pks in q_items:
                q_tp = _FORK_Q_TPLS[qi]
                cx0, cy0, sc0, ang0, _ = pks[0]
                thr4 = 0.24 if q_tp[0] else 0.30
                cc4 = _coarse_snap_small(rgb_q4, cx0 * sx4, cy0 * sy4, sc0 * s4_avg, ang0, q_tp, thr4)
                if cc4 >= thr4:
                    surv_items.append((qi, pks))
                else:
                    out.append((qi, _empty_ver()))
            if not surv_items:
                return j, out
    rgb = read_rgb(img_path, retain_evicted=True)
    if rgb is None or rgb.size == 0:
        return j, out
    for qi, pks in surv_items:
        q_pc = _FORK_Q_PHOTO[qi]
        q_tp = _FORK_Q_TPLS[qi]
        cx0, cy0, sc0, ang0, s_p0 = pks[0]
        best_r = _verify_pair_tier0b(rgb, q_pc, q_tp, cx0, cy0, sc0, ang0)
        best_hp = max(
            float(best_r["ecc_hp"]),
            float(best_r["direct_hp"]) if bool(best_r["direct_valid"]) else 0.0,
        )
        if best_hp < 0.82 and s_p0 >= 0.78 and len(pks) > 1:
            pk_thr = max(0.75, s_p0 - 0.06)
            for cx2, cy2, sc2, ang2, sp2 in pks[1:]:
                if sc2 <= 0.0:
                    continue
                if sp2 < pk_thr:
                    break
                r2 = _verify_pair_tier0b(rgb, q_pc, q_tp, cx2, cy2, sc2, ang2)
                hp2 = max(
                    float(r2["ecc_hp"]),
                    float(r2["direct_hp"]) if bool(r2["direct_valid"]) else 0.0,
                )
                if (hp2, float(r2["zncc"])) > (best_hp, float(best_r["zncc"])):
                    best_r = r2
                    best_hp = hp2
                    if best_hp >= 0.90:
                        break
        if float(best_r["valid_mask"]) < 0.45 or (best_hp < 0.20 and float(best_r["zncc"]) < 0.45 and not bool(best_r["direct_valid"])):
            best_r = _empty_ver()
        out.append((qi, best_r))
    return j, out


def refine_affine_img_worker(
    task: tuple[int, str, list[tuple[int, np.ndarray, float, bool, float, tuple[float, float]]]],
) -> list[tuple[int, int, dict[str, object]]]:
    jj, img_path, jobs_j = task
    rgb_j = read_rgb(img_path)
    if rgb_j is None or rgb_j.size == 0:
        return []
    outs_j: list[tuple[int, int, dict[str, object]]] = []
    for qi_a, h_in, old_ecc_hp, dir_valid, dir_hp, old_center in jobs_j:
        res_a = _refine_affine_ecc_from_h(rgb_j, h_in, _FORK_Q_PHOTO[qi_a])
        if res_a is None:
            continue
        H_aff, w128_aff, v_aff, m_aff = res_a
        if float(m_aff[3]) <= old_ecc_hp + 0.005:
            continue
        try:
            c_pt = cv2.perspectiveTransform(np.float32([[[63.5, 63.5]]]), np.linalg.inv(H_aff))[0, 0]
            c_aff = (float(c_pt[0]) + 0.5, float(c_pt[1]) + 0.5)
        except np.linalg.LinAlgError:
            c_aff = old_center
        upd: dict[str, object] = {
            "ecc_hp": float(m_aff[3]),
            "loc_hp": float(m_aff[6]),
            "ctr_hp": float(m_aff[7]),
            "rgb_hp": float(m_aff[4]),
            "lab_sim": float(m_aff[5]),
            "zncc": float(m_aff[0]),
            "raw_l1": float(m_aff[8]),
            "min_blk_hp": float(m_aff[9]),
            "valid_mask": float(v_aff),
            "h_mat": H_aff,
        }
        if not (dir_valid and dir_hp > float(m_aff[3])):
            upd["center"] = c_aff
            upd["w128"] = w128_aff
        outs_j.append((qi_a, jj, upd))
    return outs_j


def _affinity_worker_main(in_q: object, out_q: object) -> None:
    worker_init()
    while True:
        item = in_q.get()
        if item is None:
            break
        batch_id, fn_tag, payload = item
        try:
            if fn_tag == 0:
                res = verify_img_tier0b_worker(payload)
            elif fn_tag == 1:
                res = refine_affine_img_worker(payload)
            else:
                raise ValueError(f"Unknown affinity fn_tag {fn_tag}")
            out_q.put((batch_id, True, res))
        except Exception as exc:
            out_q.put((batch_id, False, repr(exc)))


class AffinityForkPool:
    def __init__(self, processes: int) -> None:
        self._n_workers = max(1, int(processes))
        ctx = mp.get_context("fork")
        self._in_qs = [ctx.SimpleQueue() for _ in range(self._n_workers)]
        self._out_q = ctx.Queue()
        self._procs = [
            ctx.Process(target=_affinity_worker_main, args=(self._in_qs[w], self._out_q), daemon=True)
            for w in range(self._n_workers)
        ]
        for p in self._procs:
            p.start()
        self._closed = False
        self._batch_seq = 0
        self._img_worker: dict[int, int] = {}

    def imap_unordered(self, func: object, tasks: Iterable[tuple], chunksize: int = 1) -> Iterator[object]:
        task_list = list(tasks)
        n_total = len(task_list)
        if n_total == 0:
            return
        if func is verify_img_tier0b_worker:
            fn_tag = 0
        elif func is refine_affine_img_worker:
            fn_tag = 1
        else:
            raise ValueError(f"Unsupported AffinityForkPool worker function: {func!r}")
        self._batch_seq += 1
        cur_bid = self._batch_seq
        in_qs = self._in_qs
        n_w = self._n_workers
        loads = [0] * n_w
        routed: list[tuple[int, tuple]] = []
        unseen: list[tuple[int, int, tuple]] = []
        for t in task_list:
            img_j = int(t[0])
            wt = max(1, len(t[2])) if len(t) >= 3 and hasattr(t[2], "__len__") else 1
            prev_w = self._img_worker.get(img_j)
            if prev_w is not None:
                loads[prev_w] += wt
                routed.append((prev_w, t))
            else:
                unseen.append((wt, img_j, t))
        if unseen:
            unseen.sort(key=lambda x: (-x[0], x[1]))
            for wt, img_j, t in unseen:
                best_w = min(range(n_w), key=lambda k: loads[k])
                self._img_worker[img_j] = best_w
                loads[best_w] += wt
                routed.append((best_w, t))
        active_ws = {w for w, _ in routed}

        def _feed() -> None:
            for w, t in routed:
                in_qs[w].put((cur_bid, fn_tag, t))

        feeder = threading.Thread(target=_feed, daemon=True)
        feeder.start()
        got = 0
        while got < n_total:
            try:
                bid, ok, payload = self._out_q.get(timeout=2.0)
            except queue.Empty:
                if any(not self._procs[w].is_alive() for w in active_ws):
                    raise RuntimeError("AffinityForkPool worker exited unexpectedly")
                continue
            if bid != cur_bid:
                continue
            got += 1
            if not ok:
                raise RuntimeError(f"AffinityForkPool worker error: {payload}")
            yield payload
        feeder.join(timeout=1.0)

    def terminate(self) -> None:
        if self._closed:
            return
        self._closed = True
        for p in self._procs:
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass

    def join(self) -> None:
        for p in self._procs:
            try:
                p.join(timeout=0.5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=0.5)
            except Exception:
                pass

    def close_async(self) -> None:
        if self._closed:
            return
        self._closed = True
        procs = self._procs
        for p in procs:
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass

        def _bg_close() -> None:
            for p in procs:
                try:
                    p.join(timeout=0.5)
                    if p.is_alive():
                        p.kill()
                        p.join(timeout=0.3)
                except Exception:
                    pass

        threading.Thread(target=_bg_close, daemon=True).start()
