from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os

import numpy as np


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in ("", "0", "false", "no", "off"):
        return False
    return True


def _parse_int_tuple(raw: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if not raw:
        return default
    vals = tuple(int(v) for v in raw.split(",") if v.strip())
    return vals if vals else default


def _snap_patch14(size: int) -> int:
    return max(14, round(size / 14) * 14)


def compute_robust_z(scores: np.ndarray) -> np.ndarray:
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
class ScanLevel:
    res: int
    wins: tuple[int, ...]
    step: float
    win_res: tuple[int, ...] | None = None

    def pairs(self) -> tuple[tuple[int, int], ...]:
        if self.win_res is not None and len(self.win_res) == len(self.wins):
            return tuple(zip(self.wins, self.win_res))
        return tuple((w, self.res) for w in self.wins)


@dataclass(frozen=True)
class Config:
    inp: str
    out: str
    models: str
    ckpt: str | None
    ckpt2: str | None
    scan_cache: str | None
    dump_path: str | None
    levels: tuple[ScanLevel, ...]
    scan_budget_s: float
    total_budget_s: float
    batch_size: int
    step: float
    peaks_per_image: int
    csls_alpha: float
    nms_frac: float
    layers: tuple[int, ...] | None
    top_k: int
    rank_out: int
    dense_qk: int
    dense_rk: int
    dense_reg: float
    dense_top2_k: int
    dense_top2_margin: float
    max_sel_peaks: int
    geo_extra_peaks_k: int
    align_k: int
    align_res: int
    local_k: int
    local_res: int
    eloftr_k: int
    eloftr_res: int
    roma_k: int
    roma_q_res: int
    roma_res: int
    roma_cascade_k: int
    roma_cascade_max_q: int
    warp_k: int
    pass2_k: int
    eloftr_early_inl: int
    pass2_early_inl: int
    s2_hub_beta: float
    sift_k: int
    sift_procs: int
    io_threads: int
    verbose: bool
    w_scan_z: float
    w_scan_raw: float
    w_scan_snr: float
    w_dense: float
    w_aligned: float
    w_sift: float
    w_local: float
    w_eloftr: float
    w_roma: float
    w_agree: float
    w_warp_gauss: float
    w_warp_photo: float
    w_warp_dino: float
    w_warp_err: float
    w_warp_snr: float
    w_warp_bdiff: float
    w_warp_raw_l1: float
    w_warp_sim: float
    min_sift_inliers: int
    min_dense_inliers: int
    min_local_inliers: int
    min_eloftr_inliers: int
    min_roma_inliers: int

    @classmethod
    def from_env(cls) -> Config:
        cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
        step = max(0.05, min(2.0, _env_float("ZM_STEP", 0.667)))

        raw_res = (os.environ.get("ZM_RES") or "").strip()
        raw_win_res = (os.environ.get("ZM_WIN_RES") or "").strip()
        if raw_res or raw_win_res:
            wins = tuple(
                w for w in _parse_int_tuple(os.environ.get("ZM_WINS"), (128, 192, 288, 432, 648, 960)) if w > 0
            )
            if not wins:
                wins = (128, 192, 288, 432, 648, 960)
            if raw_win_res:
                wres = tuple(_snap_patch14(v) for v in _parse_int_tuple(raw_win_res, ()))
                if len(wres) != len(wins):
                    base_r = _snap_patch14(int(raw_res)) if raw_res else (wres[-1] if wres else 168)
                    wres = tuple(base_r for _ in wins)
                res = max(wres)
                levels = (ScanLevel(res, wins, step, win_res=wres),)
            else:
                res = _snap_patch14(int(raw_res or "224"))
                levels = (ScanLevel(res, wins, step),)
        else:
            u_step = max(0.05, min(2.0, _env_float("ZM_STEP", 0.72)))
            s1_fast = os.environ.get("ZM_S1_FAST", "1").strip().lower() not in ("0", "false", "no", "off")
            if s1_fast:
                levels = (
                    ScanLevel(168, (128, 192, 288, 432, 648, 960), u_step, win_res=(112, 140, 168, 168, 168, 168)),
                    ScanLevel(168, (128, 192, 288, 432, 648, 960), u_step, win_res=(112, 126, 140, 168, 168, 168)),
                    ScanLevel(112, (224, 384, 576, 864), u_step),
                )
            else:
                levels = (
                    ScanLevel(224, (128, 192, 288, 432, 648, 960), step, win_res=(126, 168, 224, 224, 224, 224)),
                    ScanLevel(168, (128, 192, 288, 432, 648, 960), step, win_res=(126, 140, 140, 168, 168, 168)),
                    ScanLevel(168, (128, 192, 288, 432, 648, 960), u_step, win_res=(112, 126, 140, 168, 168, 168)),
                    ScanLevel(112, (224, 384, 576, 864), step),
                )

        total_budget_s = max(1.0, _env_float("ZM_TOTAL_BUDGET", 3420.0))
        scan_budget_s = max(1.0, min(total_budget_s, _env_float("ZM_BUDGET", 2100.0)))

        raw_layers_str = os.environ.get("ZM_LAYERS")
        if raw_layers_str:
            parsed_layers = _parse_int_tuple(raw_layers_str, ())
            layers: tuple[int, ...] | None = tuple(sorted({max(0, idx) for idx in parsed_layers})) or None
        else:
            layers = None

        top_k = max(1, _env_int("ZM_K", 48))
        rank_out = max(top_k, _env_int("ZM_RANK", 50))
        dense_qk = max(2, _env_int("ZM_DENSE_QK", 10))
        dense_rk = max(dense_qk, _env_int("ZM_DENSE_RK", 30))
        align_k = max(0, min(top_k, _env_int("ZM_ALIGN_K", 32)))
        align_res = _snap_patch14(_env_int("ZM_ALIGN_RES", 224))
        local_k = max(0, min(top_k, _env_int("ZM_LOCAL_K", 32)))
        local_res = max(128, round(_env_int("ZM_LOCAL_RES", 384) / 8) * 8)
        eloftr_k = max(0, min(top_k, _env_int("ZM_ELOFTR_K", 24)))
        eloftr_res = max(128, round(_env_int("ZM_ELOFTR_RES", 384) / 32) * 32)
        roma_k = max(0, min(top_k, _env_int("ZM_ROMA_K", 0)))
        roma_q_res = _snap_patch14(_env_int("ZM_ROMA_QRES", 224))
        roma_res = _snap_patch14(_env_int("ZM_ROMA_RES", 336))
        roma_cascade_k = max(0, min(top_k, _env_int("ZM_ROMA_CASCADE_K", 10)))
        roma_cascade_max_q = max(0, _env_int("ZM_ROMA_CASCADE_MAX_Q", 180))
        warp_k = max(0, min(top_k, _env_int("ZM_WARP_K", 48)))
        pass2_k = max(0, min(top_k, _env_int("ZM_PASS2_K", 8)))
        eloftr_early_inl = max(0, _env_int("ZM_EL_SKIP_INL", 40))
        pass2_early_inl = max(0, _env_int("ZM_P2_SKIP_INL", 50))
        s2_hub_beta = max(0.0, min(1.0, _env_float("ZM_S2_HUB", 0.10)))
        sift_k = max(0, min(top_k, _env_int("ZM_SIFT_K", 0)))
        max_sel_peaks = max(1, min(8, _env_int("ZM_MAX_PEAKS_SEL", 2)))
        geo_extra_peaks_k = max(0, min(top_k, _env_int("ZM_GEO_PEAKS_K", 8)))

        return cls(
            inp=os.environ.get("ZM_IN") or "/input_path",
            out=os.environ.get("ZM_OUT") or "/output_path",
            models=os.environ.get("ZM_MODELS") or "/workspace/models",
            ckpt=os.environ.get("ZM_CKPT") or None,
            ckpt2=os.environ.get("ZM_CKPT2") or None,
            scan_cache=os.environ.get("ZM_SCAN") or None,
            dump_path=os.environ.get("ZM_DUMP") or None,
            levels=levels,
            scan_budget_s=scan_budget_s,
            total_budget_s=total_budget_s,
            batch_size=max(1, _env_int("ZM_BS", 512)),
            step=step,
            peaks_per_image=max(1, min(16, _env_int("ZM_PEAKS", 3))),
            csls_alpha=max(0.0, min(2.0, _env_float("ZM_CSLS", 0.5))),
            nms_frac=max(0.0, min(2.0, _env_float("ZM_NMS", 0.55))),
            layers=layers,
            top_k=top_k,
            rank_out=rank_out,
            dense_qk=dense_qk,
            dense_rk=dense_rk,
            dense_reg=max(1.0, _env_float("ZM_DENSE_REG", 3.0)),
            dense_top2_k=max(0, _env_int("ZM_TOP2K", 14)),
            dense_top2_margin=max(0.0, _env_float("ZM_TOP2M", 0.08)),
            max_sel_peaks=max_sel_peaks,
            geo_extra_peaks_k=geo_extra_peaks_k,
            align_k=align_k,
            align_res=align_res,
            local_k=local_k,
            local_res=local_res,
            eloftr_k=eloftr_k,
            eloftr_res=eloftr_res,
            roma_k=roma_k,
            roma_q_res=roma_q_res,
            roma_res=roma_res,
            roma_cascade_k=roma_cascade_k,
            roma_cascade_max_q=roma_cascade_max_q,
            warp_k=warp_k,
            pass2_k=pass2_k,
            eloftr_early_inl=eloftr_early_inl,
            pass2_early_inl=pass2_early_inl,
            s2_hub_beta=s2_hub_beta,
            sift_k=sift_k,
            sift_procs=max(1, _env_int("ZM_SIFTP", max(2, min(8, cpu // 4)))),
            io_threads=max(
                1,
                _env_int(
                    "ZM_THREADS",
                    max(4, min(48, cpu // 2)) if os.name != "nt" else max(2, min(4, cpu // 4)),
                ),
            ),
            verbose=_env_bool("ZM_VERB", False),
            w_scan_z=_env_float("ZM_WSCANZ", 0.40),
            w_scan_raw=_env_float("ZM_WSCANRAW", 1.20),
            w_scan_snr=_env_float("ZM_WSCANSNR", 0.25),
            w_dense=_env_float("ZM_WDEN", 0.32),
            w_aligned=_env_float("ZM_WALIGN", 1.00),
            w_sift=_env_float("ZM_WINL", 0.32),
            w_local=_env_float("ZM_WLOCAL", 0.34),
            w_eloftr=_env_float("ZM_WELOFTR", 0.28),
            w_roma=_env_float("ZM_WROMA", 0.15),
            w_agree=_env_float("ZM_WAGREE", 0.30),
            w_warp_gauss=_env_float("ZM_WWARP_GAUSS", 0.48),
            w_warp_photo=_env_float("ZM_WWARP_PHOTO", 1.25),
            w_warp_dino=_env_float("ZM_WWARP_DINO", 1.35),
            w_warp_err=_env_float("ZM_WWARP_ERR", 0.40),
            w_warp_snr=_env_float("ZM_WWARP_SNR", 2.60),
            w_warp_bdiff=_env_float("ZM_WWARP_BDIFF", 0.85),
            w_warp_raw_l1=_env_float("ZM_WWARP_RAWL1", 0.45),
            w_warp_sim=_env_float("ZM_WWARP_SIM", 0.85),
            min_sift_inliers=max(1, _env_int("ZM_MIN_INL", 8)),
            min_dense_inliers=max(1, _env_int("ZM_MIN_DINL", 10)),
            min_local_inliers=max(1, _env_int("ZM_MIN_LOCAL", 8)),
            min_eloftr_inliers=max(1, _env_int("ZM_MIN_ELOFTR", 14)),
            min_roma_inliers=max(1, _env_int("ZM_MIN_ROMA", 16)),
        )

    def dense_deadline_s(self) -> float:
        return self.total_budget_s - min(60.0, 0.10 * self.total_budget_s)

    def roma_deadline_s(self) -> float:
        return self.total_budget_s - min(180.0, 0.12 * self.total_budget_s)

    def align_deadline_s(self) -> float:
        return self.total_budget_s - min(300.0, 0.15 * self.total_budget_s)

    def sift_deadline_s(self) -> float:
        return self.total_budget_s - min(25.0, 0.05 * self.total_budget_s)


@dataclass(frozen=True)
class ImageMeta:
    index: int
    image_id: int
    file_name: str
    path: str
    width: int
    height: int


@dataclass(frozen=True)
class QueryTask:
    query_id: int | str
    kind: str
    patch_relpath: str
    patch_index: int


@dataclass(frozen=True)
class Dataset:
    images: tuple[ImageMeta, ...]
    patches: tuple[str, ...]
    patch_paths: tuple[str, ...]
    queries: tuple[QueryTask, ...]

    @classmethod
    def load(cls, inp: str) -> Dataset:
        with open(os.path.join(inp, "info.json"), "r", encoding="utf-8") as f:
            raw_info = json.load(f)
        with open(os.path.join(inp, "queries.json"), "r", encoding="utf-8") as f:
            raw_queries = json.load(f)

        images = tuple(
            ImageMeta(
                index=idx,
                image_id=int(im["image_id"]),
                file_name=str(im["file_name"]),
                path=os.path.join(inp, "images", str(im["file_name"])),
                width=int(im.get("width", 4032)),
                height=int(im.get("height", 3024)),
            )
            for idx, im in enumerate(raw_info)
        )
        patches = tuple(sorted({str(q["image_patch"]) for q in raw_queries}))
        patch_to_idx = {p: idx for idx, p in enumerate(patches)}
        patch_paths = tuple(os.path.join(inp, p) for p in patches)
        queries = tuple(
            QueryTask(
                query_id=q["query_id"],
                kind=str(q.get("type", "")),
                patch_relpath=str(q["image_patch"]),
                patch_index=patch_to_idx[str(q["image_patch"])],
            )
            for q in raw_queries
        )
        return cls(images=images, patches=patches, patch_paths=patch_paths, queries=queries)

    @property
    def num_images(self) -> int:
        return len(self.images)

    @property
    def num_patches(self) -> int:
        return len(self.patches)


@dataclass
class ScanResult:
    cal_score: np.ndarray
    raw_score: np.ndarray
    peaks_xy_s: np.ndarray
    peaks_score: np.ndarray
    peaks_view: np.ndarray
    image_snr: np.ndarray
    z_score: np.ndarray

    @property
    def primary_where(self) -> np.ndarray:
        return self.peaks_xy_s[:, :, 0, :]

    def select_peaks(
        self,
        patch_idx: int,
        image_idx: int,
        rank: int,
        top2_k: int,
        top2_margin: float,
        max_sel: int = 2,
    ) -> list[int]:
        n_pk = self.peaks_xy_s.shape[2]
        if n_pk < 1:
            return []
        peaks = [0]
        if rank >= top2_k or n_pk < 2 or self.peaks_score.shape[2] < 2:
            return peaks
        s0 = float(self.peaks_score[patch_idx, image_idx, 0, 0])
        cap = min(n_pk, self.peaks_score.shape[2], max(1, max_sel))
        for p in range(1, cap):
            if float(self.peaks_xy_s[patch_idx, image_idx, p, 2]) <= 0.0:
                continue
            if float(self.peaks_score[patch_idx, image_idx, p, 0]) >= s0 - top2_margin:
                peaks.append(p)
        return peaks

    def fuse_with(self, other: ScanResult, w1: float = 0.60, w2: float = 0.40) -> ScanResult:
        def _norm(mat: np.ndarray) -> np.ndarray:
            med = np.median(mat, axis=1, keepdims=True)
            std = np.maximum(np.std(mat, axis=1, keepdims=True), 1e-4)
            return (mat - med) / std

        cal_fused = (w1 * self.cal_score + w2 * other.cal_score).astype(np.float32)
        raw_fused = (w1 * self.raw_score + w2 * other.raw_score).astype(np.float32)
        snr_fused = (w1 * self.image_snr + w2 * other.image_snr).astype(np.float32)
        z_fused = (w1 * _norm(self.cal_score) + w2 * _norm(other.cal_score)).astype(np.float32)

        peaks_xy_s = self.peaks_xy_s.copy()
        peaks_score = self.peaks_score.copy()
        peaks_view = self.peaks_view.copy()
        n_peaks = peaks_xy_s.shape[2]
        if n_peaks >= 2:
            p1 = self.peaks_xy_s[:, :, 0, :]
            p2 = other.peaks_xy_s[:, :, 0, :]
            dist = np.hypot(p1[:, :, 0] - p2[:, :, 0], p1[:, :, 1] - p2[:, :, 1])
            ref_s = np.maximum(np.maximum(p1[:, :, 2], p2[:, :, 2]), 128.0)
            distinct = (p2[:, :, 2] > 0.0) & (dist > 0.45 * ref_s)
            if n_peaks >= 3:
                old_p1_xy = peaks_xy_s[:, :, 1, :].copy()
                old_p1_vw = peaks_view[:, :, 1].copy()
                old_p1_sc = peaks_score[:, :, 1, 0].copy()
                peaks_xy_s[:, :, 2, :] = np.where(distinct[:, :, None], old_p1_xy, peaks_xy_s[:, :, 2, :])
                peaks_view[:, :, 2] = np.where(distinct, old_p1_vw, peaks_view[:, :, 2])
                peaks_score[:, :, 2, 0] = np.where(distinct, old_p1_sc, peaks_score[:, :, 2, 0])
            peaks_xy_s[:, :, 1, :] = np.where(distinct[:, :, None], p2, peaks_xy_s[:, :, 1, :])
            peaks_view[:, :, 1] = np.where(distinct, other.peaks_view[:, :, 0], peaks_view[:, :, 1])
            peaks_score[:, :, 1, 0] = np.where(
                distinct, np.maximum(peaks_score[:, :, 1, 0], cal_fused - 0.02), peaks_score[:, :, 1, 0]
            )
        peaks_score[:, :, 0, 0] = cal_fused
        peaks_score[:, :, 0, 1] = raw_fused
        return ScanResult(
            cal_score=cal_fused,
            raw_score=raw_fused,
            peaks_xy_s=peaks_xy_s,
            peaks_score=peaks_score,
            peaks_view=peaks_view,
            image_snr=snr_fused,
            z_score=z_fused,
        )

    def save_npz(self, path: str) -> None:
        np.savez(
            path,
            best=self.cal_score.astype(np.float32, copy=False),
            raw=self.raw_score.astype(np.float32, copy=False),
            where=self.primary_where.astype(np.float32, copy=False),
            peaks_xy_s=self.peaks_xy_s.astype(np.float32, copy=False),
            peaks_score=self.peaks_score.astype(np.float32, copy=False),
            peaks_view=self.peaks_view.astype(np.uint8, copy=False),
            snr=self.image_snr.astype(np.float32, copy=False),
            z=self.z_score.astype(np.float32, copy=False),
        )

    @classmethod
    def load_npz(cls, path: str) -> ScanResult:
        with np.load(path) as data:
            keys = set(data.files)
            cal_score = np.asarray(data["best"], dtype=np.float32)
            num_patches, num_images = cal_score.shape
            raw_score = np.asarray(data["raw"], dtype=np.float32) if "raw" in keys else cal_score.copy()

            if "peaks_xy_s" in keys:
                peaks_xy_s = np.asarray(data["peaks_xy_s"], dtype=np.float32)
            else:
                where = np.asarray(data["where"], dtype=np.float32)
                peaks_xy_s = where[:, :, None, :]

            num_peaks = peaks_xy_s.shape[2]
            if "peaks_score" in keys:
                peaks_score = np.asarray(data["peaks_score"], dtype=np.float32)
            else:
                peaks_score = np.zeros((num_patches, num_images, num_peaks, 2), dtype=np.float32)
                peaks_score[:, :, 0, 0] = cal_score
                peaks_score[:, :, 0, 1] = raw_score

            if "peaks_view" in keys:
                peaks_view = np.asarray(data["peaks_view"], dtype=np.uint8)
            else:
                peaks_view = np.zeros((num_patches, num_images, num_peaks), dtype=np.uint8)

            if "snr" in keys:
                image_snr = np.asarray(data["snr"], dtype=np.float32)
            else:
                image_snr = np.zeros((num_patches, num_images), dtype=np.float32)

            if "z" in keys:
                z_score = np.asarray(data["z"], dtype=np.float32)
            else:
                z_score = compute_robust_z(cal_score)

        return cls(
            cal_score=cal_score,
            raw_score=raw_score,
            peaks_xy_s=peaks_xy_s,
            peaks_score=peaks_score,
            peaks_view=peaks_view,
            image_snr=image_snr,
            z_score=z_score,
        )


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
class DenseResult:
    score: float
    inliers: int
    coverage: float
    transform: SimilarityTransform | None
    peak_idx: int

    @classmethod
    def empty(cls, peak_idx: int = 0) -> DenseResult:
        return cls(0.0, 0, 0.0, None, peak_idx)


@dataclass(frozen=True)
class AlignedResult:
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
class LocalGeoResult:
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
    def empty(cls) -> LocalGeoResult:
        return cls(0, 0.0, 0.0, 999.0, None, 0.0)


@dataclass(frozen=True)
class WarpVerifyResult:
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
    dino_glob: float
    dino_diag: float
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
    def empty(cls) -> WarpVerifyResult:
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
