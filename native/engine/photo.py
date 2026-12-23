from __future__ import annotations

import math

import cv2
import numpy as np

from align import _PSF_SIGMAS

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


def burst_variance(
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


def _refine_ecc_from_h(
    rgb_img: np.ndarray,
    H_init: np.ndarray,
    q_pc: tuple,
    max_aniso: float = 1.35,
) -> tuple[np.ndarray, np.ndarray, float, tuple] | None:
    H_img, W_img = rgb_img.shape[:2]
    w144, v128 = _warp_roi_perspective(rgb_img, H_init, 128, pad_px=8)
    if v128 < 0.45:
        return None
    w128 = w144[8:136, 8:136]
    base_m = _score_warped_patch(q_pc, w144, v128)
    base = H_init, w128, float(v128), base_m
    if v128 < 0.50 or base_m[3] >= 0.992:
        return base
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
    crit_f = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5)
    best_out = base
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
        candidates = [M_ok] if M_ok is not None else []
        if idx_s == 0 and .45 <= best_hp < .98:
            wh = np.eye(3, dtype=np.float32)
            wh[:2] = wm_aff if M_ok is not None else w_euc
            try:
                _, wh = cv2.findTransformECC(fq, fw, wh, cv2.MOTION_HOMOGRAPHY, crit_f, None, 3)
                projective = _validate_ecc_mat(wh, max_aniso=max_aniso)
                if projective is not None:
                    candidates.append(projective)
            except cv2.error:
                pass
        for candidate in candidates:
            try:
                H_cand = np.linalg.inv(candidate) @ H_init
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
            if float(m_r[3]) > best_hp + 1e-5:
                best_hp = float(m_r[3])
                best_out = (H_cand, w_r144[8:136, 8:136], float(v_r), m_r)
    return best_out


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
