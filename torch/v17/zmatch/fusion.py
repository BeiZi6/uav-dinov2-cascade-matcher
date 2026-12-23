from __future__ import annotations

import json
import math
import os

import numpy as np

from .types import (
    AlignedResult,
    Config,
    Dataset,
    DenseResult,
    FinalDecision,
    LocalGeoResult,
    ScanResult,
    SiftResult,
    WarpVerifyResult,
)


def _best_dense_center(
    dense: DenseResult,
    aligned: AlignedResult | None,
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
    dense: DenseResult,
    aligned: AlignedResult | None,
    sift: SiftResult,
    local: LocalGeoResult,
    eloftr: LocalGeoResult,
    roma: LocalGeoResult,
    warp: WarpVerifyResult,
    cfg: Config,
) -> tuple[float, float]:
    dense_center = _best_dense_center(dense, aligned)
    ref_s = max(128.0, dense.transform.scale if dense.transform is not None else s_win)

    warp_trusted = (
        warp.joint_inl >= 10
        and warp.coverage >= 0.25
        and warp.center is not None
        and (warp.dino_diag >= 0.45 or warp.ecc_hp >= 0.40 or warp.tight_1px >= 12)
    )
    li_min = int(os.environ.get("ZM_GROUND_LOWINL", "4"))
    if not warp_trusted and li_min < 10:
        warp_trusted = (
            warp.center is not None
            and warp.joint_inl >= li_min
            and warp.valid_mask >= 0.50
            and warp.coverage >= 0.15
            and (warp.dino_diag >= 0.48 or warp.ecc_hp >= 0.45)
        )
    if warp_trusted and warp.center is not None:
        if (
            warp.joint_inl < 20
            and warp.dino_diag < 0.52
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
    eloftr_strong = (
        eloftr.inliers >= cfg.min_eloftr_inliers + 4
        and eloftr.coverage >= 0.25
        and eloftr.center is not None
    )
    roma_bad = (
        local.inliers < 10
        and eloftr.inliers < 18
        and warp.joint_inl >= 4
        and warp.ecc_hp < 0.45
        and warp.dino_diag < 0.38
        and warp.dino_glob < 0.48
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
    if eloftr_strong and eloftr.center is not None:
        strong_cands.append(
            (0.75 * eloftr.inliers * (0.45 + 0.55 * eloftr.coverage), eloftr.center, eloftr.inliers)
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
    elif eloftr.inliers >= cfg.min_eloftr_inliers and eloftr.center is not None and (
        eloftr.coverage >= 0.25
        or (
            dense_center is not None
            and math.hypot(eloftr.center[0] - dense_center[0], eloftr.center[1] - dense_center[1])
            <= 0.80 * ref_s
        )
    ):
        chosen = eloftr.center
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


def fuse_and_decide(
    dataset: Dataset,
    scan: ScanResult,
    order: np.ndarray,
    dense_map: dict[tuple[int, int], DenseResult],
    aligned_map: dict[tuple[int, int], AlignedResult],
    sift_map: dict[tuple[int, int], SiftResult],
    cfg: Config,
    local_map: dict[tuple[int, int], LocalGeoResult] | None = None,
    eloftr_map: dict[tuple[int, int], LocalGeoResult] | None = None,
    roma_map: dict[tuple[int, int], LocalGeoResult] | None = None,
    warp_map: dict[tuple[int, int], WarpVerifyResult] | None = None,
) -> tuple[dict[str, FinalDecision], dict[str, np.ndarray]]:
    num_patches = dataset.num_patches
    num_images = dataset.num_images
    k_eff = min(cfg.top_k, num_images)
    local_lookup = local_map if local_map is not None else {}
    eloftr_lookup = eloftr_map if eloftr_map is not None else {}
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

    inl_arr = np.zeros((num_patches, k_eff), dtype=np.int32)
    dense_score_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    dense_inl_arr = np.zeros((num_patches, k_eff), dtype=np.int32)
    local_inl_arr = np.zeros((num_patches, k_eff), dtype=np.int32)
    local_sc_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    local_cov_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    eloftr_inl_arr = np.zeros((num_patches, k_eff), dtype=np.int32)
    eloftr_sc_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    eloftr_cov_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    roma_inl_arr = np.zeros((num_patches, k_eff), dtype=np.int32)
    roma_sc_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    roma_cov_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    dc_arr = np.full((num_patches, k_eff, 2), np.nan, dtype=np.float32)
    mc_arr = np.full((num_patches, k_eff, 2), np.nan, dtype=np.float32)
    lc_arr = np.full((num_patches, k_eff, 2), np.nan, dtype=np.float32)
    ec_arr = np.full((num_patches, k_eff, 2), np.nan, dtype=np.float32)
    rc_arr = np.full((num_patches, k_eff, 2), np.nan, dtype=np.float32)
    aligned_arr = np.full((num_patches, k_eff), np.nan, dtype=np.float32)
    sift_cov_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    dense_cov_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    dense_scale_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_inl_arr = np.zeros((num_patches, k_eff), dtype=np.int32)
    warp_sim_arr = np.zeros((num_patches, k_eff), dtype=np.int32)
    warp_t10_arr = np.zeros((num_patches, k_eff), dtype=np.int32)
    warp_gauss_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_err_arr = np.full((num_patches, k_eff), 999.0, dtype=np.float32)
    warp_cov_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_mask_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_zncc_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_hp_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_grad_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_ecc_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_rgb_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_lab_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_loc_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_ctr_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_raw_l1_arr = np.full((num_patches, k_eff), 999.0, dtype=np.float32)
    warp_min_blk_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_bdiff_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    direct_hp_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    direct_raw_l1_arr = np.full((num_patches, k_eff), 999.0, dtype=np.float32)
    direct_min_blk_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_dg_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    warp_dd_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    wc_arr = np.full((num_patches, k_eff, 2), np.nan, dtype=np.float32)
    final_sc_arr = np.zeros((num_patches, k_eff), dtype=np.float32)
    roma_hallu_arr = np.zeros((num_patches, k_eff), dtype=np.uint8)
    rh_ecc_thr = float(os.environ.get("ZM_ROMA_HALLU_ECC", "0.15"))
    al_missing_strict = os.environ.get("ZM_AL_MISSING_STRICT", "1").strip() in ("1", "true", "True")
    burst_ecc_dz = float(os.environ.get("ZM_BURST_ECC_DZ", "0.006"))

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
        empty_dense = DenseResult.empty()
        empty_sift = SiftResult.empty()
        empty_local = LocalGeoResult.empty()
        empty_warp = WarpVerifyResult.empty()
        for i, patch_rel in enumerate(dataset.patches):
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

            warp_dinos: list[float] = []
            n_burst_warp = 0
            max_warp_ecc = 0.0
            min_raw_l1 = 999.0
            max_direct_hp = 0.0
            min_direct_raw_l1 = 999.0
            query_has_strong_geo = False
            for j in cand_js:
                wv = warp_lookup.get((i, j))
                if wv is not None and wv.joint_inl >= 4:
                    warp_dinos.append(0.45 * wv.dino_glob + 0.55 * wv.dino_diag)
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
                    if wv.joint_inl >= 20 and wv.coverage >= 0.35 and wv.dino_diag >= 0.48:
                        query_has_strong_geo = True
            wd_med = float(np.median(warp_dinos)) if warp_dinos else 0.45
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
                    DenseResult,
                    AlignedResult | None,
                    SiftResult,
                    LocalGeoResult,
                    LocalGeoResult,
                    LocalGeoResult,
                    WarpVerifyResult,
                ]
            ] = []
            for t, j in enumerate(cand_js):
                dense = dense_map.get((i, j), empty_dense)
                aligned = aligned_map.get((i, j))
                sift = sift_map.get((i, j), empty_sift)
                local = local_lookup.get((i, j), empty_local)
                eloftr = eloftr_lookup.get((i, j), empty_local)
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
                eloftr_term = math.log1p(max(0.0, eloftr.score - 5.5)) if eloftr.inliers >= 12 else 0.0
                roma_term = (
                    math.log1p(max(0.0, roma.score - 35.0))
                    if (roma.inliers >= 24 and roma.coverage >= 0.30)
                    else 0.0
                )

                warp_gauss_term = 0.0
                warp_err_term = 0.0
                warp_photo_term = 0.0
                warp_dino_term = 0.0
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
                    wd_comb = 0.45 * warp.dino_glob + 0.55 * warp.dino_diag
                    al_comp = aligned.composite_score() if aligned is not None else 0.0
                    roma_only = (local.inliers < 10) and (eloftr.inliers < 18) and (roma.inliers >= 24)
                    roma_weak_geo = (local.inliers < 14) and (eloftr.inliers < 18) and (roma.inliers >= 24)
                    is_roma_hallu = (
                        (rh_ecc_thr > 0.0)
                        and roma_weak_geo
                        and (warp.ecc_hp < rh_ecc_thr)
                        and (warp.dino_diag < 0.44 or al_comp < 0.50)
                    )
                    al_weak = (
                        (aligned is None or al_comp < 0.45)
                        if al_missing_strict
                        else (al_comp > 0.0 and al_comp < 0.45)
                    )
                    sem_bad = (
                        ((warp.dino_diag < 0.26) and (warp.dino_glob < 0.34) and (warp.ecc_hp < 0.25))
                        or is_roma_hallu
                        or (
                            roma_only
                            and (warp.ecc_hp < 0.45)
                            and ((warp.dino_diag < 0.38) or (al_weak and warp.dino_diag < 0.42))
                        )
                    )
                    if sem_bad:
                        local_term *= 0.35
                        eloftr_term *= 0.35
                        roma_term *= 0.15 if (roma_only or is_roma_hallu) else 0.35
                    else:
                        corrob_roma = (
                            warp.dino_diag >= 0.35
                            and warp.dino_glob >= 0.58
                            and (local.inliers >= 8 or eloftr.inliers >= 24)
                            and not (rh_ecc_thr > 0.0 and warp.ecc_hp < rh_ecc_thr and warp.dino_diag < 0.45)
                        )
                        if (
                            roma_term > 0.0
                            and warp.joint_inl >= 12
                            and roma.inliers >= 48
                            and (warp.dino_diag >= 0.45 or warp.ecc_hp >= 0.30 or corrob_roma)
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
                        warp_dino_term = max(0.0, wd_comb - 0.42) + max(0.0, 0.50 * wd_delta)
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
                    eloftr_term = min(eloftr_term, 3.2)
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
                if eloftr.inliers >= 12 and eloftr.score >= 5.5 and eloftr.center is not None:
                    geo_pts.append(eloftr.center)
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
                    + cfg.w_eloftr * eloftr_term
                    + cfg.w_roma * roma_term
                    + cfg.w_agree * agree_term
                    + cfg.w_warp_gauss * warp_gauss_term
                    + cfg.w_warp_err * warp_err_term
                    + cfg.w_warp_photo * warp_photo_term
                    + cfg.w_warp_dino * warp_dino_term
                    + cfg.w_warp_snr * warp_snr_term
                    + cfg.w_warp_bdiff * warp_bdiff_term
                    + cfg.w_warp_raw_l1 * warp_raw_l1_term
                    + cfg.w_warp_sim * warp_sim_term
                    + warp_direct_term
                )

                inl_arr[i, t] = sift.inliers
                dense_score_arr[i, t] = dense.score
                dense_inl_arr[i, t] = dense.inliers
                local_inl_arr[i, t] = local.inliers
                local_sc_arr[i, t] = local.score
                local_cov_arr[i, t] = local.coverage
                eloftr_inl_arr[i, t] = eloftr.inliers
                eloftr_sc_arr[i, t] = eloftr.score
                eloftr_cov_arr[i, t] = eloftr.coverage
                roma_inl_arr[i, t] = roma.inliers
                roma_sc_arr[i, t] = roma.score
                roma_cov_arr[i, t] = roma.coverage
                warp_inl_arr[i, t] = warp.joint_inl
                warp_sim_arr[i, t] = warp.joint_sim_inl
                warp_t10_arr[i, t] = warp.tight_1px
                warp_gauss_arr[i, t] = warp.gauss_score
                warp_err_arr[i, t] = warp.med_err_q
                warp_cov_arr[i, t] = warp.coverage
                warp_mask_arr[i, t] = warp.valid_mask
                warp_zncc_arr[i, t] = warp.zncc
                warp_hp_arr[i, t] = warp.hp_zncc
                warp_grad_arr[i, t] = warp.grad_cos
                warp_ecc_arr[i, t] = warp.ecc_hp
                warp_rgb_arr[i, t] = warp.rgb_hp
                warp_lab_arr[i, t] = warp.lab_sim
                warp_loc_arr[i, t] = warp.loc_hp
                warp_ctr_arr[i, t] = warp.ctr_hp
                warp_raw_l1_arr[i, t] = warp.raw_l1
                warp_min_blk_arr[i, t] = warp.min_blk_hp
                warp_bdiff_arr[i, t] = warp.burst_diff
                direct_hp_arr[i, t] = warp.direct_hp
                direct_raw_l1_arr[i, t] = warp.direct_raw_l1
                direct_min_blk_arr[i, t] = warp.direct_min_blk
                warp_dg_arr[i, t] = warp.dino_glob
                warp_dd_arr[i, t] = warp.dino_diag
                if warp.center is not None:
                    wc_arr[i, t, 0] = warp.center[0]
                    wc_arr[i, t, 1] = warp.center[1]
                if dense_c is not None:
                    dc_arr[i, t, 0] = dense_c[0]
                    dc_arr[i, t, 1] = dense_c[1]
                if sift.center is not None:
                    mc_arr[i, t, 0] = sift.center[0]
                    mc_arr[i, t, 1] = sift.center[1]
                if local.center is not None:
                    lc_arr[i, t, 0] = local.center[0]
                    lc_arr[i, t, 1] = local.center[1]
                if eloftr.center is not None:
                    ec_arr[i, t, 0] = eloftr.center[0]
                    ec_arr[i, t, 1] = eloftr.center[1]
                if roma.center is not None:
                    rc_arr[i, t, 0] = roma.center[0]
                    rc_arr[i, t, 1] = roma.center[1]
                aligned_arr[i, t] = a_comp
                sift_cov_arr[i, t] = sift.coverage
                dense_cov_arr[i, t] = dense.coverage
                if dense.transform is not None:
                    dense_scale_arr[i, t] = dense.transform.scale
                final_sc_arr[i, t] = total_sc
                if is_roma_hallu:
                    roma_hallu_arr[i, t] = 1

                cands.append((total_sc, t, j, dense, aligned, sift, local, eloftr, roma, warp))

            cands.sort(key=lambda item: (-item[0] if math.isfinite(item[0]) else float("inf"), item[1]))
            # Low-texture pairs can have few correspondences despite a precise warp.
            if len(cands) > 1 and cands[0][0] - cands[1][0] < 1.0:
                first, second = cands[0][-1], cands[1][-1]
                if (first.ecc_hp >= 0.75 and second.valid_mask >= 0.80
                        and second.ecc_hp > first.ecc_hp + 0.03
                        and second.dino_diag > first.dino_diag + 0.03
                        and second.min_blk_hp > first.min_blk_hp
                        and second.raw_l1 < min(2.0, first.raw_l1)):
                    cands[0], cands[1] = cands[1], cands[0]
            top_sc, _, j_top, dense_top, aligned_top, sift_top, local_top, eloftr_top, roma_top, warp_top = cands[0]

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
                eloftr_top,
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

    diag_arrays: dict[str, np.ndarray] = {
        "best": scan.cal_score,
        "where": scan.primary_where,
        "order": order[:, :k_eff],
        "inl": inl_arr,
        "dinl": dense_score_arr,
        "dinl_cnt": dense_inl_arr,
        "local_inl": local_inl_arr,
        "local_sc": local_sc_arr,
        "local_cov": local_cov_arr,
        "eloftr_inl": eloftr_inl_arr,
        "eloftr_sc": eloftr_sc_arr,
        "eloftr_cov": eloftr_cov_arr,
        "roma_inl": roma_inl_arr,
        "roma_sc": roma_sc_arr,
        "roma_cov": roma_cov_arr,
        "dc": dc_arr,
        "mc": mc_arr,
        "lc": lc_arr,
        "ec": ec_arr,
        "rc": rc_arr,
        "patches": np.array(dataset.patches),
        "aligned": aligned_arr,
        "sift_cov": sift_cov_arr,
        "dense_cov": dense_cov_arr,
        "dense_scale": dense_scale_arr,
        "warp_inl": warp_inl_arr,
        "warp_sim": warp_sim_arr,
        "warp_t10": warp_t10_arr,
        "warp_gauss": warp_gauss_arr,
        "warp_err": warp_err_arr,
        "warp_cov": warp_cov_arr,
        "warp_mask": warp_mask_arr,
        "warp_zncc": warp_zncc_arr,
        "warp_hp": warp_hp_arr,
        "warp_grad": warp_grad_arr,
        "warp_ecc": warp_ecc_arr,
        "warp_rgb": warp_rgb_arr,
        "warp_lab": warp_lab_arr,
        "warp_loc": warp_loc_arr,
        "warp_ctr": warp_ctr_arr,
        "warp_raw_l1": warp_raw_l1_arr,
        "warp_min_blk": warp_min_blk_arr,
        "warp_bdiff": warp_bdiff_arr,
        "direct_hp": direct_hp_arr,
        "direct_raw_l1": direct_raw_l1_arr,
        "direct_min_blk": direct_min_blk_arr,
        "warp_dg": warp_dg_arr,
        "warp_dd": warp_dd_arr,
        "wc": wc_arr,
        "final_sc": final_sc_arr,
        "roma_hallu": roma_hallu_arr,
    }
    return decisions, diag_arrays


def write_predictions(
    dataset: Dataset,
    decisions: dict[str, FinalDecision],
    out_dir: str,
) -> int:
    kinds = {q.kind.strip().lower() for q in dataset.queries}
    unique_qids = {q.query_id for q in dataset.queries}
    split_task_ids = (
        len(unique_qids) == len(dataset.queries)
        and "retrieval" in kinds
        and "grounding" in kinds
    )
    img_dims = {im.image_id: (im.width, im.height) for im in dataset.images}

    def _make_grounding(qid: int | str, d: FinalDecision) -> dict[str, object]:
        cx, cy = d.center
        w, h = img_dims.get(d.top_image_id, (0, 0))
        x = cx - 64.0
        y = cy - 64.0
        if w >= 128:
            x = max(0.0, min(float(w - 128), x))
        if h >= 128:
            y = max(0.0, min(float(h - 128), y))
        sc = float(d.score) if math.isfinite(d.score) else 0.0
        return {
            "query_id": qid,
            "type": "grounding",
            "image_id": d.top_image_id,
            "category_id": 1,
            "score": sc,
            "bbox": [x, y, 128.0, 128.0],
        }

    out: list[dict[str, object]] = []
    if split_task_ids:
        for q in dataset.queries:
            d = decisions[q.patch_relpath]
            if q.kind.strip().lower() == "retrieval":
                out.append({"query_id": q.query_id, "type": "retrieval", "ranking": d.ranking})
            else:
                out.append(_make_grounding(q.query_id, d))
    else:
        seen_qids: set[int | str] = set()
        for q in dataset.queries:
            if q.query_id in seen_qids:
                continue
            seen_qids.add(q.query_id)
            d = decisions[q.patch_relpath]
            out.append({"query_id": q.query_id, "type": "retrieval", "ranking": d.ranking})
            out.append(_make_grounding(q.query_id, d))

    os.makedirs(out_dir, exist_ok=True)
    tmp_path = os.path.join(out_dir, "pred.json.tmp")
    final_path = os.path.join(out_dir, "pred.json")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, final_path)
    return len(out)


def save_dump(path: str, diag_arrays: dict[str, np.ndarray]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez(path, **diag_arrays)
