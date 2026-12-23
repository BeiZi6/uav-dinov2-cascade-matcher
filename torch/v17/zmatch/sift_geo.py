from __future__ import annotations

import math

import cv2
import numpy as np

from .io_utils import read_gray
from .types import Config, Dataset, ScanResult, SiftResult

Q_SIDE = 192
MAX_REGION_SIDE = 512
_MAGSAC = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)

_QCACHE: dict[
    str,
    tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None],
] = {}


def _to_rootsift(desc: np.ndarray | None) -> np.ndarray | None:
    if desc is None or len(desc) == 0:
        return None
    d = desc.astype(np.float32, copy=False)
    d = d / (d.sum(axis=1, keepdims=True) + np.float32(1e-7))
    return np.sqrt(np.maximum(d, np.float32(0.0))).astype(np.float32, copy=False)


def _extract_rootsift(
    sift: cv2.SIFT, img: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None]:
    kps, desc = sift.detectAndCompute(img, None)
    rdesc = _to_rootsift(desc)
    if not kps or rdesc is None:
        return None, None
    pts = np.array([kp.pt for kp in kps], dtype=np.float32).reshape(-1, 2)
    return pts, rdesc


def _get_query_rootsift(
    path: str,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    cached = _QCACHE.get(path)
    if cached is not None:
        return cached

    q_img = read_gray(path)
    if q_img is None or q_img.size == 0:
        entry: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None] = (
            None,
            None,
            None,
            None,
        )
        _QCACHE[path] = entry
        return entry

    q_resized = cv2.resize(q_img, (Q_SIDE, Q_SIDE), interpolation=cv2.INTER_CUBIC)
    sift = cv2.SIFT_create(nfeatures=500, contrastThreshold=0.025, edgeThreshold=12)
    pts_orig, desc_orig = _extract_rootsift(sift, q_resized)
    pts_flip, desc_flip = _extract_rootsift(sift, cv2.flip(q_resized, 1))
    entry = (pts_orig, desc_orig, pts_flip, desc_flip)
    _QCACHE[path] = entry
    return entry


def _grid_coverage_4x4(pts: np.ndarray, side: float) -> float:
    if len(pts) == 0 or side <= 0.0:
        return 0.0
    scale = 4.0 / float(side)
    gx = np.clip(np.floor(pts[:, 0] * scale).astype(np.int32), 0, 3)
    gy = np.clip(np.floor(pts[:, 1] * scale).astype(np.int32), 0, 3)
    return float(np.unique(gy * 4 + gx).size) / 16.0


def _affine_condition_ok(
    A: np.ndarray,
    min_scale: float,
    max_scale: float,
    max_aniso: float = 2.2,
) -> tuple[bool, float]:
    m00 = float(A[0, 0])
    m01 = float(A[0, 1])
    m10 = float(A[1, 0])
    m11 = float(A[1, 1])
    det = m00 * m11 - m01 * m10
    if not math.isfinite(det) or det <= 0.0:
        return False, 0.0
    frob2 = m00 * m00 + m01 * m01 + m10 * m10 + m11 * m11
    if not math.isfinite(frob2):
        return False, 0.0
    s_plus = math.sqrt(max(0.0, frob2 + 2.0 * det))
    s_minus = math.sqrt(max(0.0, frob2 - 2.0 * det))
    sv_max = 0.5 * (s_plus + s_minus)
    sv_min = 0.5 * (s_plus - s_minus)
    eff_scale = math.sqrt(det)
    ok = (
        sv_min > 1e-5
        and (sv_max / sv_min) <= max_aniso
        and min_scale <= eff_scale <= max_scale
    )
    return ok, eff_scale


def _center_in_bounds(c: np.ndarray, crop_w: int, crop_h: int) -> bool:
    cx = float(c[0])
    cy = float(c[1])
    return (
        -0.05 * crop_w <= cx <= 1.05 * crop_w
        and -0.05 * crop_h <= cy <= 1.05 * crop_h
    )


def _match_one_orientation(
    qk: np.ndarray,
    qd: np.ndarray,
    rk: np.ndarray,
    rd: np.ndarray,
    crop_w: int,
    crop_h: int,
    flipped: bool,
    peak_idx: int,
) -> SiftResult:
    empty = SiftResult.empty(flipped, peak_idx)
    if len(qk) < 4 or len(rk) < 4 or len(qd) < 4 or len(rd) < 4:
        return empty

    sim = qd @ rd.T
    top2_idx = np.argpartition(-sim, 1, axis=1)[:, :2]
    rows = np.arange(len(qd))
    s0 = sim[rows, top2_idx[:, 0]]
    s1 = sim[rows, top2_idx[:, 1]]
    swap = s1 > s0
    best_r = np.where(swap, top2_idx[:, 1], top2_idx[:, 0])
    best_s = np.where(swap, s1, s0)
    sec_s = np.where(swap, s0, s1)

    d0_sq = np.maximum(0.0, 1.0 - best_s)
    d1_sq = np.maximum(0.0, 1.0 - sec_s)
    rev_best = sim.argmax(axis=0)
    is_mutual = rev_best[best_r] == rows
    keep = (is_mutual & (d0_sq < (0.85 * 0.85) * d1_sq)) | (d0_sq < (0.74 * 0.74) * d1_sq)

    q_idxs = np.flatnonzero(keep)
    if len(q_idxs) < 4:
        return empty

    src = qk[q_idxs]
    dst = rk[best_r[q_idxs]]
    q_center = np.array([Q_SIDE * 0.5, Q_SIDE * 0.5, 1.0], dtype=np.float64)

    n_inl = 0
    cov = 0.0
    reproj = 999.0
    est_scale = 0.0
    c: np.ndarray | None = None

    A, mask = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=5.0,
        maxIters=1500,
        confidence=0.995,
        refineIters=15,
    )
    if A is not None and mask is not None and np.all(np.isfinite(A)):
        cand_scale = math.hypot(float(A[0, 0]), float(A[1, 0]))
        cand_c = A @ q_center
        inl_mask = mask.ravel().astype(bool)
        cand_n = int(inl_mask.sum())
        if (
            0.28 <= cand_scale <= 3.5
            and cand_n >= 4
            and _center_in_bounds(cand_c, crop_w, crop_h)
        ):
            src_inl = src[inl_mask]
            dst_inl = dst[inl_mask]
            n_inl = cand_n
            est_scale = cand_scale
            c = cand_c
            cov = _grid_coverage_4x4(src_inl, float(Q_SIDE))
            pred = src_inl @ A[:, :2].T + A[:, 2]
            reproj = float(np.linalg.norm(pred - dst_inl, axis=1).mean())

    try_affine_refine = n_inl >= 10 and cov >= 0.25 and len(q_idxs) >= 10
    try_affine_rescue = (not try_affine_refine) and n_inl >= 5 and len(q_idxs) >= 12
    if try_affine_refine or try_affine_rescue:
        A2, mask2 = cv2.estimateAffine2D(
            src,
            dst,
            method=_MAGSAC,
            ransacReprojThreshold=4.5 if try_affine_refine else 5.0,
            maxIters=800,
            confidence=0.995,
        )
        if A2 is not None and mask2 is not None and np.all(np.isfinite(A2)):
            ok_aff, aff_scale = _affine_condition_ok(A2, 0.28, 3.5, max_aniso=2.2)
            inl2 = mask2.ravel().astype(bool)
            n2 = int(inl2.sum())
            c2 = A2 @ q_center
            if ok_aff and n2 >= 4 and _center_in_bounds(c2, crop_w, crop_h):
                src_inl2 = src[inl2]
                dst_inl2 = dst[inl2]
                cov2 = _grid_coverage_4x4(src_inl2, float(Q_SIDE))
                pred2 = src_inl2 @ A2[:, :2].T + A2[:, 2]
                reproj2 = float(np.linalg.norm(pred2 - dst_inl2, axis=1).mean())
                if try_affine_refine:
                    accept_aff = (
                        c is not None
                        and n2 >= n_inl
                        and cov2 >= 0.25
                        and math.hypot(float(c2[0] - c[0]), float(c2[1] - c[1]))
                        <= 0.35 * Q_SIDE * est_scale
                    )
                else:
                    accept_aff = n2 >= max(9, n_inl + 3) and cov2 >= 0.3125 and reproj2 <= 3.5
                if accept_aff:
                    c = c2
                    n_inl = n2
                    est_scale = aff_scale
                    cov = cov2
                    reproj = reproj2

    if n_inl < 4 or c is None:
        return empty

    return SiftResult(
        inliers=n_inl,
        coverage=cov,
        reproj_err=reproj,
        center=(float(c[0]), float(c[1])),
        scale=est_scale,
        flipped=flipped,
        peak_idx=peak_idx,
    )


def sift_verify_image(
    image_path: str,
    jobs: list[tuple[int, str, list[tuple[float, float, float]]]],
) -> list[tuple[int, SiftResult]]:
    cv2.setNumThreads(1)
    g = read_gray(image_path)
    if g is None or g.size == 0:
        return [(q_idx, SiftResult.empty()) for q_idx, _, _ in jobs]

    H, W = g.shape[:2]
    sift_reg = cv2.SIFT_create(nfeatures=1400, contrastThreshold=0.025)
    results: list[tuple[int, SiftResult]] = []

    for q_idx, q_path, peaks in jobs:
        qk_o, qd_o, qk_f, qd_f = _get_query_rootsift(q_path)
        best_res = SiftResult.empty()
        best_rank = -1.0

        has_orig = qk_o is not None and qd_o is not None and len(qk_o) >= 4
        has_flip = qk_f is not None and qd_f is not None and len(qk_f) >= 4
        if not has_orig and not has_flip:
            results.append((q_idx, best_res))
            continue

        orientations = (
            (qk_o, qd_o, False),
            (qk_f, qd_f, True),
        )

        for p_idx, (cx, cy, s) in enumerate(peaks):
            if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(s)):
                continue
            rad = int(max(260.0, 1.5 * s))
            cx_i = int(round(cx))
            cy_i = int(round(cy))
            x0 = max(0, cx_i - rad)
            y0 = max(0, cy_i - rad)
            x1 = min(W, cx_i + rad)
            y1 = min(H, cy_i + rad)
            region = g[y0:y1, x0:x1]
            if region.size == 0 or min(region.shape[:2]) < 16:
                continue

            reg_h, reg_w = region.shape[:2]
            rs = max(0.35, min(1.0, Q_SIDE / max(float(s), 64.0)))
            max_side = max(reg_h, reg_w)
            if max_side * rs > MAX_REGION_SIDE:
                rs = MAX_REGION_SIDE / float(max_side)

            if abs(rs - 1.0) > 0.03:
                interp = cv2.INTER_AREA if rs < 1.0 else cv2.INTER_CUBIC
                reg_scaled = cv2.resize(
                    region,
                    (max(16, round(reg_w * rs)), max(16, round(reg_h * rs))),
                    interpolation=interp,
                )
                fx = reg_scaled.shape[1] / float(reg_w)
                fy = reg_scaled.shape[0] / float(reg_h)
            else:
                reg_scaled = region
                fx = 1.0
                fy = 1.0

            rk, rd = _extract_rootsift(sift_reg, reg_scaled)
            if rk is None or rd is None or len(rk) < 4:
                continue

            crop_h, crop_w = reg_scaled.shape[:2]
            for qk, qd, flipped in orientations:
                if flipped and best_res.inliers >= 12 and best_res.coverage >= 0.25 and best_res.peak_idx == p_idx:
                    continue
                if qk is None or qd is None or len(qk) < 4:
                    continue
                r = _match_one_orientation(qk, qd, rk, rd, crop_w, crop_h, flipped, p_idx)
                if r.inliers > 0 and r.center is not None:
                    rank_score = r.inliers * (0.4 + 0.6 * r.coverage) - 0.1 * r.reproj_err
                    if rank_score > best_rank:
                        best_rank = rank_score
                        mapped_center = (x0 + r.center[0] / fx, y0 + r.center[1] / fy)
                        phys_scale = r.scale * Q_SIDE / (0.5 * (fx + fy))
                        best_res = SiftResult(
                            inliers=r.inliers,
                            coverage=r.coverage,
                            reproj_err=r.reproj_err,
                            center=mapped_center,
                            scale=phys_scale,
                            flipped=r.flipped,
                            peak_idx=r.peak_idx,
                        )

        results.append((q_idx, best_res))

    return results


def build_sift_jobs(
    dataset: Dataset,
    scan: ScanResult,
    order: np.ndarray,
    cfg: Config,
) -> dict[int, list[tuple[int, str, list[tuple[float, float, float]]]]]:
    num_patches = dataset.num_patches
    num_images = dataset.num_images
    if num_patches == 0 or num_images == 0 or order.ndim != 2:
        return {}

    k_eff = min(cfg.sift_k, num_images, int(order.shape[1]))
    if k_eff <= 0:
        return {}

    jobs: dict[int, list[tuple[int, str, list[tuple[float, float, float]]]]] = {}

    for i in range(num_patches):
        q_path = dataset.patch_paths[i]
        for r in range(k_eff):
            j = int(order[i, r])
            peak_idxs = scan.select_peaks(i, j, r, min(8, cfg.dense_top2_k), cfg.dense_top2_margin)
            peaks: list[tuple[float, float, float]] = []
            for p_idx in peak_idxs:
                p = scan.peaks_xy_s[i, j, p_idx]
                s = float(p[2])
                if s > 0.0:
                    peaks.append((float(p[0]), float(p[1]), s))
            if peaks:
                jobs.setdefault(j, []).append((i, q_path, peaks))

    return jobs
