from __future__ import annotations

from dataclasses import dataclass
import math
import os

import numpy as np


def norm_z(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D score matrix, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] <= 1:
        return np.zeros_like(arr, dtype=np.float32)
    med = np.median(arr, axis=1, keepdims=True)
    mad = np.median(np.abs(arr - med), axis=1, keepdims=True)
    std = np.std(arr, axis=1, keepdims=True)
    scale = np.maximum(np.maximum(1.4826 * mad, std), 1e-4)
    return ((arr - med) / scale).astype(np.float32, copy=False)


@dataclass(frozen=True)
class SimilarityTransform:
    cx: float
    cy: float
    a: float
    b: float
    view_idx: int

    @property
    def scale(self) -> float:
        return math.hypot(self.a, self.b)

    @property
    def angle_rad(self) -> float:
        return math.atan2(self.b, self.a)

    @property
    def flipped(self) -> bool:
        return self.view_idx >= 4

    @property
    def rot_k(self) -> int:
        return self.view_idx % 4


@dataclass(frozen=True)
class CoarseScore:
    score: float
    inliers: int
    coverage: float
    transform: SimilarityTransform | None
    peak_idx: int

    @classmethod
    def empty(cls, peak_idx: int = 0) -> CoarseScore:
        return cls(0.0, 0, 0.0, None, peak_idx)


@dataclass(frozen=True)
class AlignedView:
    global_sim: float
    local_sim: float
    diag_sim: float
    mask_ratio: float
    refined_center: tuple[float, float] | None

    def composite_score(self) -> float:
        mr = max(0.0, min(1.0, float(self.mask_ratio)))
        return float(
            (0.40 * self.global_sim + 0.40 * self.local_sim + 0.20 * self.diag_sim)
            * (0.30 + 0.70 * mr)
        )


@dataclass(frozen=True)
class SiftResult:
    inliers: int
    coverage: float
    reproj_err: float
    center: tuple[float, float] | None
    scale: float
    flipped: bool
    peak_idx: int

    @classmethod
    def empty(cls, flipped: bool = False, peak_idx: int = 0) -> SiftResult:
        return cls(0, 0.0, 999.0, None, 0.0, flipped, peak_idx)


@dataclass(frozen=True)
class SparseMatch:
    inliers: int
    score: float
    coverage: float
    reproj_err: float
    center: tuple[float, float] | None
    scale: float
    tight_1px: int = 0
    gauss_score: float = 0.0
    med_err_q: float = 999.0
    a: float = 0.0
    b: float = 0.0
    view_idx: int = 0
    corr_q: np.ndarray | None = None
    corr_g: np.ndarray | None = None
    corr_w: np.ndarray | None = None

    @classmethod
    def empty(cls) -> SparseMatch:
        return cls(0, 0.0, 0.0, 999.0, None, 0.0)


@dataclass(frozen=True)
class PatchMetrics:
    joint_inl: int
    joint_sim_inl: int
    tight_1px: int
    gauss_score: float
    med_err_q: float
    coverage: float
    valid_mask: float
    zncc: float
    hp_zncc: float
    grad_cos: float
    ecc_hp: float
    emb_glob: float
    emb_diag: float
    center: tuple[float, float] | None
    scale: float
    rgb_hp: float = 0.0
    lab_sim: float = 0.0
    loc_hp: float = 0.0
    ctr_hp: float = 0.0
    color_sim: float = 0.0
    raw_l1: float = 999.0
    min_blk_hp: float = 0.0
    burst_diff: float = 0.0
    direct_hp: float = 0.0
    direct_raw_l1: float = 999.0
    direct_min_blk: float = 0.0
    direct_valid: bool = False

    @classmethod
    def empty(cls) -> PatchMetrics:
        return cls(
            0, 0, 0, 0.0, 999.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 999.0, 0.0, 0.0,
            0.0, 999.0, 0.0, False,
        )


@dataclass(frozen=True)
class FinalDecision:
    ranking: list[int]
    top_image_id: int
    score: float
    center: tuple[float, float]


class Config:
    top_k = 24
    rank_out = 50
    s2_hub_beta = .10
    w_scan_z = 0.40
    w_scan_raw = 1.20
    w_scan_snr = 0.25
    w_dense = 0.32
    w_aligned = 1.00
    w_sift = 0.32
    w_local = 0.34
    w_dense_hit = 0.28
    w_roma = 0.15
    w_agree = 0.30
    w_warp_gauss = 0.48
    w_warp_photo = 1.25
    w_warp_emb = 1.35
    w_warp_err = 0.40
    w_warp_snr = 2.60
    w_warp_bdiff = 0.85
    w_warp_raw_l1 = 0.45
    w_warp_sim = 0.85
    min_sift_inliers = 8
    min_dense_inliers = 10
    min_local_inliers = 8
    min_dense_hit_inliers = 14
    min_roma_inliers = 16


def _best_dense_center(
    dense: CoarseScore,
    aligned: AlignedView | None,
) -> tuple[float, float] | None:
    if aligned is not None and aligned.refined_center is not None:
        return aligned.refined_center
    if dense.transform is not None:
        return (dense.transform.cx, dense.transform.cy)
    return None


def _pick_grounding_center(
    scan_center: tuple[float, float],
    s_win: float,
    sift_scan_center: tuple[float, float],
    sift_s_win: float,
    img_w: int,
    img_h: int,
    dense: CoarseScore,
    aligned: AlignedView | None,
    sift: SiftResult,
    local: SparseMatch,
    dense_hit: SparseMatch,
    roma: SparseMatch,
    warp: PatchMetrics,
    cfg: Config,
) -> tuple[float, float]:
    dense_center = _best_dense_center(dense, aligned)
    ref_s = max(128.0, dense.transform.scale if dense.transform is not None else s_win)

    warp_trusted = (
        warp.joint_inl >= 10
        and warp.coverage >= 0.25
        and warp.center is not None
        and (warp.emb_diag >= 0.45 or warp.ecc_hp >= 0.40 or warp.tight_1px >= 12)
    )
    li_min = int(os.environ.get("AERO_GROUND_LOWINL", "4"))
    if not warp_trusted and li_min < 10:
        warp_trusted = (
            warp.center is not None
            and warp.joint_inl >= li_min
            and warp.valid_mask >= 0.50
            and warp.coverage >= 0.15
            and (warp.emb_diag >= 0.48 or warp.ecc_hp >= 0.45)
        )
    if warp_trusted and warp.center is not None:
        if (
            warp.joint_inl < 20
            and warp.emb_diag < 0.52
            and dense_center is not None
            and dense.inliers >= 16
            and aligned is not None
            and aligned.local_sim >= 0.62
            and math.hypot(warp.center[0] - dense_center[0], warp.center[1] - dense_center[1]) > 1.2 * ref_s
        ):
            chosen = dense_center
        else:
            chosen = warp.center
        cx, cy = float(chosen[0]), float(chosen[1])
        if math.isfinite(cx) and math.isfinite(cy):
            return (
                max(0.0, min(float(max(1, img_w)), cx)),
                max(0.0, min(float(max(1, img_h)), cy)),
            )

    sift_strong = (
        sift.inliers >= cfg.min_sift_inliers + 2 and sift.coverage >= 0.22 and sift.center is not None
    )
    local_strong = (
        local.inliers >= cfg.min_local_inliers + 2
        and local.coverage >= 0.22
        and local.center is not None
    )
    dense_hit_strong = (
        dense_hit.inliers >= cfg.min_dense_hit_inliers + 4
        and dense_hit.coverage >= 0.25
        and dense_hit.center is not None
    )
    roma_bad = (
        local.inliers < 10
        and dense_hit.inliers < 18
        and warp.joint_inl >= 4
        and warp.ecc_hp < 0.45
        and warp.emb_diag < 0.38
        and warp.emb_glob < 0.48
    )
    roma_strong = (
        not roma_bad
        and roma.inliers >= cfg.min_roma_inliers + 10
        and roma.score >= 50.0
        and roma.coverage >= 0.30
        and roma.center is not None
    )

    strong_cands: list[tuple[float, tuple[float, float], int]] = []
    if local_strong and local.center is not None:
        strong_cands.append((1.20 * local.inliers * (0.45 + 0.55 * local.coverage), local.center, local.inliers))
    if sift_strong and sift.center is not None:
        strong_cands.append((1.20 * sift.inliers * (0.45 + 0.55 * sift.coverage), sift.center, sift.inliers))
    if dense_hit_strong and dense_hit.center is not None:
        strong_cands.append(
            (0.75 * dense_hit.inliers * (0.45 + 0.55 * dense_hit.coverage), dense_hit.center, dense_hit.inliers)
        )
    if roma_strong and roma.center is not None:
        strong_cands.append(
            (min(30.0, 0.25 * roma.inliers * (0.45 + 0.55 * roma.coverage)), roma.center, roma.inliers)
        )

    if len(strong_cands) >= 2:
        strong_cands.sort(key=lambda x: -x[0])
        w0, c0, _ = strong_cands[0]
        w_acc, x_acc, y_acc = w0, w0 * c0[0], w0 * c0[1]
        for wk, ck, _ in strong_cands[1:]:
            if math.hypot(ck[0] - c0[0], ck[1] - c0[1]) <= 0.35 * ref_s:
                w_acc += wk
                x_acc += wk * ck[0]
                y_acc += wk * ck[1]
        chosen = (x_acc / w_acc, y_acc / w_acc)
    elif len(strong_cands) == 1:
        _, c0, n0 = strong_cands[0]
        if (
            n0 < 14
            and dense_center is not None
            and dense.inliers >= 18
            and aligned is not None
            and aligned.local_sim >= 0.62
            and math.hypot(c0[0] - dense_center[0], c0[1] - dense_center[1]) > 1.2 * ref_s
        ):
            chosen = dense_center
        else:
            chosen = c0
    elif (
        not roma_bad
        and roma.inliers >= cfg.min_roma_inliers + 8
        and roma.score >= 35.0
        and roma.center is not None
        and (
            roma.coverage >= 0.30
            or (
                dense_center is not None
                and math.hypot(roma.center[0] - dense_center[0], roma.center[1] - dense_center[1]) <= 0.80 * ref_s
            )
        )
    ):
        chosen = roma.center
    elif local.inliers >= max(6, cfg.min_local_inliers - 1) and local.center is not None and (
        local.coverage >= 0.25
        or (
            dense_center is not None
            and math.hypot(local.center[0] - dense_center[0], local.center[1] - dense_center[1]) <= 0.80 * ref_s
        )
    ):
        chosen = local.center
    elif dense_hit.inliers >= cfg.min_dense_hit_inliers and dense_hit.center is not None and (
        dense_hit.coverage >= 0.25
        or (
            dense_center is not None
            and math.hypot(dense_hit.center[0] - dense_center[0], dense_hit.center[1] - dense_center[1])
            <= 0.80 * ref_s
        )
    ):
        chosen = dense_hit.center
    elif sift.inliers >= max(5, cfg.min_sift_inliers - 1) and sift.center is not None:
        if sift.coverage >= 0.25:
            chosen = sift.center
        elif (
            dense_center is not None
            and math.hypot(sift.center[0] - dense_center[0], sift.center[1] - dense_center[1]) <= 0.80 * ref_s
        ):
            chosen = sift.center
        elif (
            math.hypot(sift.center[0] - sift_scan_center[0], sift.center[1] - sift_scan_center[1])
            <= 0.90 * max(128.0, sift_s_win)
        ):
            chosen = sift.center
        elif dense_center is not None and dense.inliers >= cfg.min_dense_inliers and dense.coverage >= 0.25:
            chosen = dense_center
        elif sift.inliers >= cfg.min_sift_inliers:
            chosen = sift.center
        else:
            chosen = scan_center
    elif (
        dense_center is not None
        and dense.inliers >= cfg.min_dense_inliers
        and dense.coverage >= 0.22
        and (aligned is None or aligned.local_sim >= 0.38)
    ):
        chosen = dense_center
    elif aligned is not None and aligned.refined_center is not None and aligned.local_sim >= 0.48:
        chosen = aligned.refined_center
    else:
        chosen = scan_center

    cx, cy = float(chosen[0]), float(chosen[1])
    if not (math.isfinite(cx) and math.isfinite(cy)):
        cx, cy = float(scan_center[0]), float(scan_center[1])
    if not (math.isfinite(cx) and math.isfinite(cy)):
        cx, cy = 0.0, 0.0
    cx = max(0.0, min(float(max(1, img_w)), cx))
    cy = max(0.0, min(float(max(1, img_h)), cy))
    return (cx, cy)


def select_candidates(
    dataset,
    scan,
    order: np.ndarray,
    dense_map: dict[tuple[int, int], CoarseScore],
    aligned_map: dict[tuple[int, int], AlignedView],
    sift_map: dict[tuple[int, int], SiftResult],
    cfg: Config,
    local_map: dict[tuple[int, int], SparseMatch] | None = None,
    dense_hit_map: dict[tuple[int, int], SparseMatch] | None = None,
    roma_map: dict[tuple[int, int], SparseMatch] | None = None,
    warp_map: dict[tuple[int, int], PatchMetrics] | None = None,
) -> dict[str, FinalDecision]:
    num_patches = dataset.num_patches
    num_images = dataset.num_images
    k_eff = min(cfg.top_k, num_images)
    local_lookup = local_map if local_map is not None else {}
    dense_hit_lookup = dense_hit_map if dense_hit_map is not None else {}
    roma_lookup = roma_map if roma_map is not None else {}
    warp_lookup = warp_map if warp_map is not None else {}

    img_align_hub: dict[int, float] = {}
    if cfg.s2_hub_beta > 0.0 and aligned_map:
        per_img: dict[int, list[float]] = {}
        all_ac: list[float] = []
        for (_, j_id), al_v in aligned_map.items():
            ac = al_v.composite_score()
            per_img.setdefault(j_id, []).append(ac)
            all_ac.append(ac)
        if all_ac:
            global_align_med = float(np.median(all_ac))
            for j_id, vals in per_img.items():
                if len(vals) >= 6:
                    vals_sorted = sorted(vals)
                    trimmed = vals_sorted[:-2]
                    img_align_hub[j_id] = float(np.mean(trimmed)) - global_align_med

    rh_ecc_thr = float(os.environ.get("AERO_ROMA_HALLU_ECC", "0.15"))
    al_missing_strict = os.environ.get("AERO_AL_MISSING_STRICT", "1").strip() in ("1", "true", "True")
    burst_ecc_dz = float(os.environ.get("AERO_BURST_ECC_DZ", "0.006"))

    decisions: dict[str, FinalDecision] = {}

    if num_images == 0 or k_eff == 0:
        for patch_rel in dataset.patches:
            decisions[patch_rel] = FinalDecision(
                ranking=[],
                top_image_id=-1,
                score=0.0,
                center=(0.0, 0.0),
            )
    else:
        num_peaks = scan.peaks_xy_s.shape[2]
        empty_dense = CoarseScore.empty()
        empty_sift = SiftResult.empty()
        empty_local = SparseMatch.empty()
        empty_warp = PatchMetrics.empty()
        for patch_rel in dataset.patches:
            i = patch_rel
            cand_js = [int(order[i, t]) for t in range(k_eff)]

            aligned_comps: list[float | None] = []
            valid_comps: list[float] = []
            for j in cand_js:
                al = aligned_map.get((i, j))
                if al is not None:
                    ac = al.composite_score()
                    aligned_comps.append(ac)
                    valid_comps.append(ac)
                else:
                    aligned_comps.append(None)
            a_med = float(np.median(valid_comps)) if valid_comps else 0.0

            warp_embs: list[float] = []
            n_burst_warp = 0
            max_warp_ecc = 0.0
            min_raw_l1 = 999.0
            max_direct_hp = 0.0
            min_direct_raw_l1 = 999.0
            query_has_strong_geo = False
            for j in cand_js:
                wv = warp_lookup.get((i, j))
                if wv is not None and wv.joint_inl >= 4:
                    warp_embs.append(0.45 * wv.emb_glob + 0.55 * wv.emb_diag)
                    if wv.joint_inl >= 10 and wv.valid_mask >= 0.45:
                        eff_hp_j = max(float(wv.ecc_hp), float(wv.direct_hp) if wv.direct_valid else 0.0)
                        if eff_hp_j > max_warp_ecc:
                            max_warp_ecc = eff_hp_j
                        if wv.ecc_hp >= 0.72 and wv.raw_l1 < min_raw_l1:
                            min_raw_l1 = float(wv.raw_l1)
                        if wv.direct_valid:
                            if wv.direct_hp > max_direct_hp:
                                max_direct_hp = float(wv.direct_hp)
                            if wv.direct_hp >= 0.80 and wv.direct_raw_l1 < min_direct_raw_l1:
                                min_direct_raw_l1 = float(wv.direct_raw_l1)
                    if (
                        wv.joint_inl >= 14
                        and wv.valid_mask >= 0.45
                        and max(float(wv.ecc_hp), float(wv.direct_hp) if wv.direct_valid else 0.0) >= 0.78
                    ):
                        n_burst_warp += 1
                    if wv.joint_inl >= 20 and wv.coverage >= 0.35 and wv.emb_diag >= 0.48:
                        query_has_strong_geo = True
            wd_med = float(np.median(warp_embs)) if warp_embs else 0.45
            ecc_top_q = max(
                (
                    float(warp_lookup[(i, jj)].ecc_hp)
                    for jj in cand_js
                    if (i, jj) in warp_lookup and warp_lookup[(i, jj)].joint_inl >= 10
                ),
                default=-1.0,
            )
            high_photo_mode = max_warp_ecc >= 0.78
            burst_photo_mode = (n_burst_warp >= 2) and (max_warp_ecc >= 0.80)
            l1_gate = max(0.0, min(1.0, (6.0 - min_raw_l1) / 3.0))
            direct_active = max_direct_hp >= max(0.92, max_warp_ecc - 0.01)
            direct_l1_gate = (
                max(0.0, min(1.0, (4.0 - min_direct_raw_l1) / 2.0))
                if min_direct_raw_l1 < 4.0
                else 0.0
            )
            scan_mult = 0.35 if query_has_strong_geo else 1.0

            def _excess_snr(val: float, base: float = 0.60, cap: float = 0.992, max_val: float = 4.2) -> float:
                v = max(0.0, min(cap, float(val)))
                if v <= base:
                    return 0.0
                raw = -math.log(max(1e-4, 1.0 - v)) + math.log(1.0 - base)
                return max_val * math.tanh(raw / max_val)

            cands: list[
                tuple[
                    float,
                    int,
                    int,
                    CoarseScore,
                    AlignedView | None,
                    SiftResult,
                    SparseMatch,
                    SparseMatch,
                    SparseMatch,
                    PatchMetrics,
                ]
            ] = []
            for t, j in enumerate(cand_js):
                dense = dense_map.get((i, j), empty_dense)
                aligned = aligned_map.get((i, j))
                sift = sift_map.get((i, j), empty_sift)
                local = local_lookup.get((i, j), empty_local)
                dense_hit = dense_hit_lookup.get((i, j), empty_local)
                roma = roma_lookup.get((i, j), empty_local)
                warp = warp_lookup.get((i, j), empty_warp)

                cal_sim = float(scan.cal_score[i, j]) * scan_mult
                z_term = max(-2.0, min(6.0, float(scan.z_score[i, j]))) * 0.15 * scan_mult
                snr_term = max(0.0, min(0.5, float(scan.image_snr[i, j]))) * scan_mult

                dense_term = math.log1p(max(0.0, dense.score - 0.45)) * (0.25 if query_has_strong_geo else 1.0)

                ac_opt = aligned_comps[t]
                if ac_opt is not None:
                    a_comp = ac_opt
                    a_adj = a_comp - cfg.s2_hub_beta * img_align_hub.get(j, 0.0)
                    if len(valid_comps) >= 2:
                        a_delta = a_adj - a_med
                        aligned_term = 0.65 * a_delta + 0.35 * max(0.0, a_delta)
                    else:
                        aligned_term = 0.50 * (a_adj - 0.45)
                else:
                    a_comp = float("nan")
                    aligned_term = 0.0

                sift_eff = sift.inliers * (0.4 + 0.6 * sift.coverage)
                sift_term = math.log1p(max(0.0, sift_eff - 3.5))
                local_term = math.log1p(max(0.0, local.score - 3.0)) if local.inliers >= 7 else 0.0
                dense_hit_term = math.log1p(max(0.0, dense_hit.score - 5.5)) if dense_hit.inliers >= 12 else 0.0
                roma_term = (
                    math.log1p(max(0.0, roma.score - 35.0))
                    if (roma.inliers >= 24 and roma.coverage >= 0.30)
                    else 0.0
                )

                warp_gauss_term = 0.0
                warp_err_term = 0.0
                warp_photo_term = 0.0
                warp_emb_term = 0.0
                warp_snr_term = 0.0
                warp_bdiff_term = 0.0
                warp_raw_l1_term = 0.0
                warp_sim_term = 0.0
                warp_direct_term = 0.0
                is_roma_hallu = False
                if warp.joint_inl >= 4:
                    ecc_eff = warp.ecc_hp
                    if (
                        burst_photo_mode
                        and burst_ecc_dz > 0.0
                        and warp.joint_inl >= 10
                        and 0.0 <= ecc_top_q - warp.ecc_hp <= burst_ecc_dz
                    ):
                        ecc_eff = ecc_top_q
                    wd_comb = 0.45 * warp.emb_glob + 0.55 * warp.emb_diag
                    al_comp = aligned.composite_score() if aligned is not None else 0.0
                    roma_only = (local.inliers < 10) and (dense_hit.inliers < 18) and (roma.inliers >= 24)
                    roma_weak_geo = (local.inliers < 14) and (dense_hit.inliers < 18) and (roma.inliers >= 24)
                    is_roma_hallu = (
                        (rh_ecc_thr > 0.0)
                        and roma_weak_geo
                        and (warp.ecc_hp < rh_ecc_thr)
                        and (warp.emb_diag < 0.44 or al_comp < 0.50)
                    )
                    al_weak = (
                        (aligned is None or al_comp < 0.45)
                        if al_missing_strict
                        else (al_comp > 0.0 and al_comp < 0.45)
                    )
                    sem_bad = (
                        ((warp.emb_diag < 0.26) and (warp.emb_glob < 0.34) and (warp.ecc_hp < 0.25))
                        or is_roma_hallu
                        or (
                            roma_only
                            and (warp.ecc_hp < 0.45)
                            and ((warp.emb_diag < 0.38) or (al_weak and warp.emb_diag < 0.42))
                        )
                    )
                    if sem_bad:
                        local_term *= 0.35
                        dense_hit_term *= 0.35
                        roma_term *= 0.15 if (roma_only or is_roma_hallu) else 0.35
                    else:
                        corrob_roma = (
                            warp.emb_diag >= 0.35
                            and warp.emb_glob >= 0.58
                            and (local.inliers >= 8 or dense_hit.inliers >= 24)
                            and not (rh_ecc_thr > 0.0 and warp.ecc_hp < rh_ecc_thr and warp.emb_diag < 0.45)
                        )
                        if (
                            roma_term > 0.0
                            and warp.joint_inl >= 12
                            and roma.inliers >= 48
                            and (warp.emb_diag >= 0.45 or warp.ecc_hp >= 0.30 or corrob_roma)
                        ):
                            roma_term *= 2.2
                        warp_gauss_term = math.log1p(max(0.0, warp.gauss_score - 2.5))
                        warp_err_term = max(0.0, 1.5 - warp.med_err_q) * min(1.0, warp.joint_inl / 20.0)
                        if warp.joint_inl >= 8 and warp.joint_sim_inl >= 6:
                            sim_ratio = min(1.0, float(warp.joint_sim_inl) / max(1.0, float(warp.joint_inl)))
                            warp_sim_term = sim_ratio * math.log1p(max(0.0, float(warp.joint_sim_inl) - 4.0)) * 0.25
                        vm_soft = 1.0 if warp.valid_mask >= 0.55 else max(0.0, warp.valid_mask / 0.55)
                        warp_photo_term = (
                            0.35 * max(0.0, ecc_eff)
                            + 0.20 * max(0.0, warp.loc_hp)
                            + 0.15 * max(0.0, warp.ctr_hp)
                            + 0.15 * max(0.0, warp.rgb_hp)
                            + 0.15 * max(0.0, warp.lab_sim)
                        ) * vm_soft
                        wd_delta = wd_comb - wd_med
                        warp_emb_term = max(0.0, wd_comb - 0.42) + max(0.0, 0.50 * wd_delta)
                        if high_photo_mode and warp.joint_inl >= 10 and warp.valid_mask >= 0.45:
                            e_s = _excess_snr(ecc_eff, base=0.60, cap=0.992)
                            q_s = _excess_snr(warp.loc_hp, base=0.50, cap=0.992)
                            c_s = _excess_snr(warp.ctr_hp, base=0.55, cap=0.992)
                            r_s = _excess_snr(warp.rgb_hp if warp.rgb_hp > 0.25 else warp.hp_zncc, base=0.58, cap=0.992)
                            l_s = _excess_snr(warp.lab_sim, base=0.45, cap=0.990)
                            warp_snr_term = (
                                0.35 * e_s + 0.25 * q_s + 0.15 * c_s + 0.15 * r_s + 0.10 * l_s
                            ) * vm_soft
                            if burst_photo_mode:
                                be_s = _excess_snr(ecc_eff, base=0.72, cap=0.992)
                                bq_s = _excess_snr(warp.loc_hp, base=0.62, cap=0.992)
                                bp_s = _excess_snr(warp.min_blk_hp, base=0.58, cap=0.992)
                                bc_s = _excess_snr(warp.ctr_hp, base=0.66, cap=0.992)
                                br_s = _excess_snr(
                                    warp.rgb_hp if warp.rgb_hp > 0.25 else warp.hp_zncc, base=0.68, cap=0.992
                                )
                                bl_s = _excess_snr(warp.lab_sim, base=0.50, cap=0.990)
                                bz_s = _excess_snr(warp.zncc, base=0.68, cap=0.992)
                                warp_snr_term += (
                                    0.32 * be_s
                                    + 0.20 * bq_s
                                    + 0.10 * bp_s
                                    + 0.13 * bc_s
                                    + 0.12 * br_s
                                    + 0.08 * bl_s
                                    + 0.05 * bz_s
                                ) * vm_soft
                                if warp.burst_diff > 0.0:
                                    bd_s = _excess_snr(warp.burst_diff, base=0.68, cap=0.992)
                                    warp_bdiff_term = (max(0.0, warp.burst_diff) + 0.35 * bd_s) * vm_soft
                                if l1_gate > 0.0 and warp.raw_l1 < 25.0:
                                    warp_raw_l1_term = (
                                        l1_gate
                                        * max(0.0, math.log(10.0 / (max(0.0, warp.raw_l1) + 0.8)))
                                        * vm_soft
                                    )
                                if direct_active and warp.direct_valid:
                                    dh_s = _excess_snr(warp.direct_hp, base=0.72, cap=0.996, max_val=4.5)
                                    db_s = _excess_snr(warp.direct_min_blk, base=0.60, cap=0.994, max_val=4.0)
                                    dl1_s = 0.0
                                    if direct_l1_gate > 0.0 and warp.direct_raw_l1 < 25.0:
                                        dl1_s = direct_l1_gate * min(
                                            2.5, max(0.0, math.log(8.0 / (max(0.0, warp.direct_raw_l1) + 0.5)))
                                        )
                                    warp_direct_term = (1.60 * dh_s + 0.75 * db_s + 0.65 * dl1_s) * vm_soft

                if burst_photo_mode:
                    local_term = min(local_term, 3.2)
                    dense_hit_term = min(dense_hit_term, 3.2)
                    warp_gauss_term = min(warp_gauss_term, 3.4)
                    if aligned_term > 0.0:
                        aligned_term *= 0.35
                    dense_term *= 0.20
                    warp_err_term *= 0.35

                agree_term = 0.0
                dense_c = _best_dense_center(dense, aligned)
                base_scale = (
                    dense.transform.scale
                    if dense.transform is not None
                    else float(scan.peaks_xy_s[i, j, 0, 2])
                )
                tol = 0.55 * max(128.0, base_scale)
                geo_pts: list[tuple[float, float]] = []
                if sift.inliers >= 6 and sift.center is not None:
                    geo_pts.append(sift.center)
                if local.inliers >= 7 and local.score >= 3.0 and local.center is not None:
                    geo_pts.append(local.center)
                if dense_hit.inliers >= 12 and dense_hit.score >= 5.5 and dense_hit.center is not None:
                    geo_pts.append(dense_hit.center)
                if roma.inliers >= 24 and roma.score >= 35.0 and roma.coverage >= 0.30 and roma.center is not None:
                    geo_pts.append(roma.center)
                if dense.inliers >= 8 and dense_c is not None:
                    geo_pts.append(dense_c)
                if len(geo_pts) >= 2:
                    best_pair = 0.0
                    pairs_ok = 0
                    for a_idx in range(len(geo_pts)):
                        for b_idx in range(a_idx + 1, len(geo_pts)):
                            dist = math.hypot(
                                geo_pts[a_idx][0] - geo_pts[b_idx][0],
                                geo_pts[a_idx][1] - geo_pts[b_idx][1],
                            )
                            if dist <= tol:
                                pairs_ok += 1
                                sc_pair = 1.0 - 0.5 * (dist / tol)
                                if sc_pair > best_pair:
                                    best_pair = sc_pair
                    if pairs_ok >= 1:
                        agree_term = best_pair + (0.25 if pairs_ok >= 2 else 0.0)

                total_sc = (
                    cfg.w_scan_raw * cal_sim
                    + cfg.w_scan_z * z_term
                    + cfg.w_scan_snr * snr_term
                    + cfg.w_dense * dense_term
                    + cfg.w_aligned * aligned_term
                    + cfg.w_sift * sift_term
                    + cfg.w_local * local_term
                    + cfg.w_dense_hit * dense_hit_term
                    + cfg.w_roma * roma_term
                    + cfg.w_agree * agree_term
                    + cfg.w_warp_gauss * warp_gauss_term
                    + cfg.w_warp_err * warp_err_term
                    + cfg.w_warp_photo * warp_photo_term
                    + cfg.w_warp_emb * warp_emb_term
                    + cfg.w_warp_snr * warp_snr_term
                    + cfg.w_warp_bdiff * warp_bdiff_term
                    + cfg.w_warp_raw_l1 * warp_raw_l1_term
                    + cfg.w_warp_sim * warp_sim_term
                    + warp_direct_term
                )

                cands.append((total_sc, t, j, dense, aligned, sift, local, dense_hit, roma, warp))

            cands.sort(key=lambda item: (-item[0] if math.isfinite(item[0]) else float("inf"), item[1]))
            # Sparse inlier counts alone can favor a sibling over a better registered frame.
            if len(cands) > 1:
                best = max(cands, key=lambda c: c[-1].ecc_hp)
                w, first = best[-1], cands[0][-1]
                if (w.ecc_hp >= .75 and w.valid_mask >= .80
                        and (w.ecc_hp > first.ecc_hp + .006 or
                             (w.ecc_hp >= .90 and w.emb_diag > first.emb_diag+.10 and w.raw_l1 < first.raw_l1*.5))
                        and w.emb_diag > first.emb_diag
                        and w.min_blk_hp > first.min_blk_hp and (w.raw_l1 < first.raw_l1 or w.ecc_hp > first.ecc_hp+.05)):
                    cands.remove(best)
                    cands.insert(0,best)
            if len(cands) > 1 and 0 <= cands[0][0] - cands[1][0] < 1.0:
                first, second = cands[0][-1], cands[1][-1]
                if (min(first.ecc_hp,second.ecc_hp) >= .75 and abs(first.ecc_hp-second.ecc_hp) < .02
                        and second.valid_mask >= .80 and second.emb_diag > first.emb_diag+.01
                        and second.min_blk_hp > first.min_blk_hp+.05 and second.loc_hp > first.loc_hp+.05
                        and second.raw_l1 < first.raw_l1):
                    cands[0], cands[1] = cands[1], cands[0]
                elif (first.ecc_hp >= .75 and second.valid_mask >= .80
                        and second.ecc_hp > first.ecc_hp + .03
                        and second.emb_diag > first.emb_diag + .03
                        and second.min_blk_hp > first.min_blk_hp
                        and second.raw_l1 < min(2., first.raw_l1)):
                    cands[0], cands[1] = cands[1], cands[0]
            # Identical registrations may differ slightly after batched FP16 encoding.
            first = cands[0]
            if first[-1].center is not None:
                tied = [c for c in cands if abs(first[0]-c[0])<.001 and c[-1].center==first[-1].center
                        and c[-1].ecc_hp==first[-1].ecc_hp and c[-1].raw_l1==first[-1].raw_l1]
                if tied:
                    best = min(tied,key=lambda c:c[2])
                    cands.remove(best)
                    cands.insert(0,best)
            top_sc, _, j_top, dense_top, aligned_top, sift_top, local_top, dense_hit_top, roma_top, warp_top = cands[0]

            p_idx = (
                dense_top.peak_idx
                if (
                    dense_top.inliers >= cfg.min_dense_inliers
                    and dense_top.score >= 0.65
                    and 0 <= dense_top.peak_idx < num_peaks
                )
                else 0
            )
            scan_cx, scan_cy, s_win = map(float, scan.peaks_xy_s[i, j_top, p_idx])
            sp_idx = (
                sift_top.peak_idx
                if (sift_top.inliers > 0 and 0 <= sift_top.peak_idx < num_peaks)
                else p_idx
            )
            if float(scan.peaks_xy_s[i, j_top, sp_idx, 2]) > 0.0:
                sift_cx, sift_cy, sift_s_win = map(float, scan.peaks_xy_s[i, j_top, sp_idx])
            else:
                sift_cx, sift_cy, sift_s_win = scan_cx, scan_cy, s_win
            img_meta = dataset.images[j_top]
            center = _pick_grounding_center(
                (scan_cx, scan_cy),
                s_win,
                (sift_cx, sift_cy),
                sift_s_win,
                img_meta.width,
                img_meta.height,
                dense_top,
                aligned_top,
                sift_top,
                local_top,
                dense_hit_top,
                roma_top,
                warp_top,
                cfg,
            )

            raw_ranking = [dataset.images[c[2]].image_id for c in cands] + [
                dataset.images[int(j2)].image_id for j2 in order[i, k_eff : cfg.rank_out]
            ]
            ranking: list[int] = []
            seen_ids: set[int] = set()
            for iid in raw_ranking:
                if iid not in seen_ids:
                    seen_ids.add(iid)
                    ranking.append(iid)
                    if len(ranking) >= cfg.rank_out:
                        break
            decisions[patch_rel] = FinalDecision(
                ranking=ranking,
                top_image_id=img_meta.image_id,
                score=float(top_sc),
                center=center,
            )

    return decisions
