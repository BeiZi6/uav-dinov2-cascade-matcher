from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import torch
import torch.nn.functional as F

from .backbone import DinoBackbone
from .geometry import (
    count_image_crops,
    dihedral_views,
    extract_fallback_crop,
    extract_scale_crops,
)
from .io_utils import prefetch, read_rgb, sanitize_rgb
from .types import Config, Dataset, ScanLevel, ScanResult, compute_robust_z


@torch.inference_mode()
def choose_scan_level(
    backbone: DinoBackbone,
    dataset: Dataset,
    cfg: Config,
    log_fn: Callable[..., None],
    budget_s: float | None = None,
) -> ScanLevel:
    if len(cfg.levels) == 1:
        return cfg.levels[0]

    lim_s = float(cfg.scan_budget_s if budget_s is None else budget_s)
    is_cuda = backbone.device.type == "cuda"
    max_bs = min(cfg.batch_size, 320 if backbone.embed_dim >= 1024 else cfg.batch_size)
    rate_cache: dict[int, float] = {}

    def _bench_res(res: int, total_for_res: int) -> float:
        cached = rate_cache.get(res)
        if cached is not None:
            return cached
        bs = min(max_bs, max(1, total_for_res))
        dummy = torch.rand((bs, 3, res, res), device=backbone.device) * 255.0
        backbone.embed_global(dummy)
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            backbone.embed_global(dummy)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        del dummy
        rate = (3 * bs) / max(elapsed, 1e-4)
        rate_cache[res] = rate
        return rate

    for level in cfg.levels:
        by_res: dict[int, list[int]] = {}
        for w, r in level.pairs():
            by_res.setdefault(r, []).append(w)

        total_crops = 0
        est_raw = 0.0
        for r, wins_r in by_res.items():
            crops_r = sum(
                count_image_crops(im.height, im.width, r, wins_r, level.step)
                for im in dataset.images
            )
            total_crops += crops_r
            if crops_r > 0:
                rate_r = _bench_res(r, crops_r)
                est_raw += crops_r / rate_r
        if total_crops == 0:
            return level

        est = est_raw * 1.15
        eff_rate = total_crops / max(est_raw, 1e-4)
        wres_list = [r for _, r in level.pairs()]
        log_fn(
            f"level r={wres_list} wins={list(level.wins)}: "
            f"{total_crops} crops, {eff_rate:.0f}/s, est {est:.0f}s (budget {lim_s:.0f}s)"
        )
        if est <= lim_s:
            return level

    return cfg.levels[-1]


@torch.inference_mode()
def encode_queries(
    backbone: DinoBackbone,
    patch_imgs: Sequence[np.ndarray | None],
    res: int,
    batch_size: int,
) -> torch.Tensor:
    n_patches = len(patch_imgs)
    if n_patches == 0:
        return torch.empty((0, backbone.global_dim), device=backbone.device, dtype=torch.float16)

    device = backbone.device
    bs = max(1, batch_size)
    chunk_size = 64
    out_chunks: list[torch.Tensor] = []

    for start in range(0, n_patches, chunk_size):
        chunk = [
            sanitize_rgb(patch_imgs[i])
            for i in range(start, min(start + chunk_size, n_patches))
        ]
        first_shape = chunk[0].shape
        first_dtype = chunk[0].dtype
        if all(a.shape == first_shape and a.dtype == first_dtype for a in chunk):
            x = (
                torch.stack([torch.from_numpy(a) for a in chunk], dim=0)
                .to(device=device, non_blocking=True)
                .permute(0, 3, 1, 2)
                .float()
            )
            if x.shape[2] != res or x.shape[3] != res:
                x = F.interpolate(
                    x, (res, res), mode="bicubic", align_corners=False, antialias=True
                ).clamp_(0.0, 255.0)
            else:
                x.clamp_(0.0, 255.0)
        else:
            resized: list[torch.Tensor] = []
            for a in chunk:
                t = (
                    torch.from_numpy(a)
                    .to(device=device, non_blocking=True)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                )
                if t.shape[2] != res or t.shape[3] != res:
                    t = F.interpolate(
                        t, (res, res), mode="bicubic", align_corners=False, antialias=True
                    ).clamp_(0.0, 255.0)
                else:
                    t.clamp_(0.0, 255.0)
                resized.append(t)
            x = torch.cat(resized, dim=0)

        views = dihedral_views(x)
        del x
        for k in range(0, views.shape[0], bs):
            out_chunks.append(backbone.embed_global(views[k : k + bs]).half())
        del views

    return torch.cat(out_chunks, dim=0)


def _apply_csls(raw_img: torch.Tensor, csls_alpha: float) -> torch.Tensor:
    n_patches, n_crops = raw_img.shape
    if csls_alpha <= 0.0 or n_patches < 12 or n_crops == 0:
        return raw_img

    eff_alpha = csls_alpha * min(1.0, (n_patches - 8) / 24.0)
    m_excl = min(4, max(1, n_patches // 16))
    rem = n_patches - m_excl
    k_hub = min(48, max(8, rem // 3))
    k_end = min(n_patches, m_excl + k_hub)

    top_vals = raw_img.topk(k_end, dim=0).values
    top_sum = top_vals[:m_excl].sum(dim=0)
    global_hub = (raw_img.sum(dim=0) - top_sum) / float(rem)
    if k_end > m_excl:
        knn_hub = top_vals[m_excl:k_end].mean(dim=0)
        hub = 0.70 * knn_hub + 0.30 * global_hub
    else:
        hub = global_hub
    return raw_img - eff_alpha * hub.unsqueeze(0)


def _extract_top_peaks_gpu(
    cal_img: torch.Tensor,
    raw_img: torch.Tensor,
    view_img: torch.Tensor,
    cent: torch.Tensor,
    max_peaks: int,
    nms_frac: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_patches, n_crops = cal_img.shape
    device = cal_img.device
    p_xy_s = torch.zeros((n_patches, max_peaks, 3), device=device, dtype=torch.float32)
    p_score = torch.full((n_patches, max_peaks, 2), -1e9, device=device, dtype=torch.float32)
    p_view = torch.zeros((n_patches, max_peaks), device=device, dtype=torch.uint8)

    if n_patches == 0 or n_crops == 0 or max_peaks <= 0:
        return p_xy_s, p_score, p_view, torch.zeros((n_patches,), device=device, dtype=torch.float32)

    work = cal_img.clone()
    ar = torch.arange(n_patches, device=device)
    if cent.ndim == 3:
        image_idx = ar // (n_patches // cent.size(0))
        centers = cent[:, None]
    else:
        image_idx = None
        centers = cent[None, None]

    for p in range(max_peaks):
        v_cal, idx = work.max(dim=1)
        valid = v_cal > -1e8
        chosen_cent = cent[idx] if image_idx is None else cent[image_idx, idx]
        chosen_raw = raw_img[ar, idx]
        chosen_view = view_img[ar, idx]

        p_xy_s[:, p] = torch.where(valid.unsqueeze(1), chosen_cent, p_xy_s[:, p])
        p_score[:, p, 0] = torch.where(valid, v_cal, p_score[:, p, 0])
        p_score[:, p, 1] = torch.where(valid, chosen_raw, p_score[:, p, 1])
        p_view[:, p] = torch.where(valid, chosen_view, p_view[:, p])

        if p + 1 < max_peaks:
            chosen = chosen_cent.view(centers.size(0), -1, 1, 3)
            dx = (centers[..., 0] - chosen[..., 0]).abs()
            dy = (centers[..., 1] - chosen[..., 1]).abs()
            rad = (torch.maximum(chosen[..., 2], centers[..., 2]) * nms_frac).clamp(min=96.0)
            suppress = (torch.maximum(dx, dy) < rad).view_as(work)
            suppress[ar, idx] = True
            work.masked_fill_(suppress, -1e9)

    img_med = raw_img.median(dim=1).values
    top_raw = p_score[:, 0, 1]
    snr = torch.where(p_xy_s[:, 0, 2] > 0.0, top_raw - img_med, torch.zeros_like(top_raw))
    return p_xy_s, p_score, p_view, snr


def _score_crops(
    backbone: DinoBackbone,
    q_flat: torch.Tensor,
    crops: torch.Tensor,
    res: int,
    num_patches: int,
    batch_size: int,
    raw_chunks: list[torch.Tensor],
    view_chunks: list[torch.Tensor],
) -> None:
    need_resize = crops.shape[-2] != res or crops.shape[-1] != res
    for k in range(0, crops.shape[0], batch_size):
        chunk = crops[k : k + batch_size]
        if need_resize:
            chunk = F.interpolate(chunk, (res, res), mode="bilinear", align_corners=False).clamp_(
                0.0, 255.0
            )
        emb = backbone.embed_global(chunk).half()
        sim_v = (q_flat @ emb.T).view(num_patches, 8, -1)
        vmax, vidx = sim_v.max(dim=1)
        raw_chunks.append(vmax.float())
        view_chunks.append(vidx.to(torch.uint8))


def scan_gallery(
    backbone: DinoBackbone,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    level: ScanLevel,
    cfg: Config,
    log_fn: Callable[..., None],
) -> ScanResult:
    n_patches = dataset.num_patches
    n_images = dataset.num_images
    max_peaks = max(1, cfg.peaks_per_image)

    if len(patch_imgs) != n_patches:
        raise ValueError(f"Expected {n_patches} patch images, got {len(patch_imgs)}")

    cal_score = np.full((n_patches, n_images), -1e9, dtype=np.float32)
    raw_score = np.full((n_patches, n_images), -1e9, dtype=np.float32)
    peaks_xy_s = np.zeros((n_patches, n_images, max_peaks, 3), dtype=np.float32)
    peaks_score = np.full((n_patches, n_images, max_peaks, 2), -1e9, dtype=np.float32)
    peaks_view = np.zeros((n_patches, n_images, max_peaks), dtype=np.uint8)
    image_snr = np.zeros((n_patches, n_images), dtype=np.float32)

    if n_patches == 0 or n_images == 0:
        return ScanResult(
            cal_score=cal_score,
            raw_score=raw_score,
            peaks_xy_s=peaks_xy_s,
            peaks_score=peaks_score,
            peaks_view=peaks_view,
            image_snr=image_snr,
            z_score=np.zeros((n_patches, n_images), dtype=np.float32),
        )

    bs = max(1, cfg.batch_size)
    pairs = level.pairs()
    by_res_wins: dict[int, list[int]] = {}
    for w, r in pairs:
        by_res_wins.setdefault(r, []).append(w)
    uniq_res = sorted(by_res_wins.keys())
    q_by_res = {r: encode_queries(backbone, patch_imgs, r, bs) for r in uniq_res}
    img_paths = [im.path for im in dataset.images]
    n_workers = max(1, min(4, cfg.io_threads))

    with ThreadPoolExecutor(max_workers=n_workers) as pool, torch.inference_mode():
        for j, rgb in enumerate(prefetch(pool, read_rgb, img_paths, ahead=8)):
            if rgb is None or rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] < 3:
                continue
            if rgb.shape[2] > 3:
                rgb = rgb[:, :, :3]
            if not rgb.flags["C_CONTIGUOUS"]:
                rgb = np.ascontiguousarray(rgb)

            H, W = rgb.shape[:2]
            if H <= 0 or W <= 0:
                continue

            img_gpu = (
                torch.from_numpy(rgb)
                .to(device=backbone.device, non_blocking=True)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
            )

            group_raw: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for r in uniq_res:
                q_flat = q_by_res[r]
                raw_r_chunks: list[torch.Tensor] = []
                view_r_chunks: list[torch.Tensor] = []
                cent_r_chunks: list[torch.Tensor] = []
                same_r_crops: list[torch.Tensor] = []
                same_r_cents: list[torch.Tensor] = []

                for win_size in by_res_wins[r]:
                    res_pair = extract_scale_crops(img_gpu, H, W, r, win_size, level.step)
                    if res_pair is None:
                        continue
                    crops, cent = res_pair
                    if crops.shape[0] <= 0:
                        del crops
                        continue
                    if crops.shape[-2] != r or crops.shape[-1] != r:
                        _score_crops(
                            backbone, q_flat, crops, r, n_patches, bs, raw_r_chunks, view_r_chunks
                        )
                        cent_r_chunks.append(cent)
                        del crops
                    else:
                        same_r_crops.append(crops)
                        same_r_cents.append(cent)

                if same_r_crops:
                    cat_crops = torch.cat(same_r_crops, dim=0)
                    del same_r_crops
                    _score_crops(
                        backbone, q_flat, cat_crops, r, n_patches, bs, raw_r_chunks, view_r_chunks
                    )
                    cent_r_chunks.extend(same_r_cents)
                    del cat_crops, same_r_cents

                if raw_r_chunks:
                    group_raw.append(
                        (
                            r,
                            torch.cat(raw_r_chunks, dim=1),
                            torch.cat(view_r_chunks, dim=1),
                            torch.cat(cent_r_chunks, dim=0),
                        )
                    )

            if not group_raw:
                r_fb = uniq_res[-1]
                crops, cent = extract_fallback_crop(img_gpu, H, W, r_fb)
                raw_fb: list[torch.Tensor] = []
                view_fb: list[torch.Tensor] = []
                _score_crops(backbone, q_by_res[r_fb], crops, r_fb, n_patches, bs, raw_fb, view_fb)
                del crops
                group_raw.append((r_fb, torch.cat(raw_fb, dim=1), torch.cat(view_fb, dim=1), cent))

            del img_gpu

            raw_img = torch.cat([g[1] for g in group_raw], dim=1)
            view_img = torch.cat([g[2] for g in group_raw], dim=1)
            cent_all = torch.cat([g[3] for g in group_raw], dim=0)
            cal_img = _apply_csls(raw_img, cfg.csls_alpha)

            p_xy_s, p_sc, p_vw, snr = _extract_top_peaks_gpu(
                cal_img, raw_img, view_img, cent_all, max_peaks, cfg.nms_frac
            )

            p_sc_np = p_sc.cpu().numpy()
            cal_score[:, j] = p_sc_np[:, 0, 0]
            raw_score[:, j] = p_sc_np[:, 0, 1]
            peaks_xy_s[:, j] = p_xy_s.cpu().numpy()
            peaks_score[:, j] = p_sc_np
            peaks_view[:, j] = p_vw.cpu().numpy()
            image_snr[:, j] = snr.cpu().numpy()

            if j % 50 == 49 or cfg.verbose:
                log_fn(f"scan {j + 1}/{n_images}")

    z_score = compute_robust_z(cal_score)
    return ScanResult(
        cal_score=cal_score,
        raw_score=raw_score,
        peaks_xy_s=peaks_xy_s,
        peaks_score=peaks_score,
        peaks_view=peaks_view,
        image_snr=image_snr,
        z_score=z_score,
    )
