from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import torch
import torch.nn.functional as F

from .io_utils import sanitize_rgb
from .types import SimilarityTransform

_GRID_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
_MASK_LIN_16 = np.linspace(-0.5 + 0.5 / 16.0, 0.5 - 0.5 / 16.0, 16, dtype=np.float32)
_MASK_VY_16, _MASK_VX_16 = np.meshgrid(_MASK_LIN_16, _MASK_LIN_16, indexing="ij")


def _estimate_mask_ratio_cpu(tf: SimilarityTransform, W: int, H: int) -> float:
    wf = float(W)
    hf = float(H)
    xs = (
        tf.cx - 0.5 * tf.a + 0.5 * tf.b,
        tf.cx + 0.5 * tf.a + 0.5 * tf.b,
        tf.cx + 0.5 * tf.a - 0.5 * tf.b,
        tf.cx - 0.5 * tf.a - 0.5 * tf.b,
    )
    ys = (
        tf.cy - 0.5 * tf.b - 0.5 * tf.a,
        tf.cy + 0.5 * tf.b - 0.5 * tf.a,
        tf.cy + 0.5 * tf.b + 0.5 * tf.a,
        tf.cy - 0.5 * tf.b + 0.5 * tf.a,
    )
    if min(xs) >= 0.0 and max(xs) <= wf and min(ys) >= 0.0 and max(ys) <= hf:
        return 1.0
    if max(xs) < 0.0 or min(xs) > wf or max(ys) < 0.0 or min(ys) > hf:
        return 0.0
    xg = tf.cx + tf.a * _MASK_VX_16 - tf.b * _MASK_VY_16
    yg = tf.cy + tf.b * _MASK_VX_16 + tf.a * _MASK_VY_16
    return float(((xg >= 0.0) & (xg <= wf) & (yg >= 0.0) & (yg <= hf)).mean())


def dihedral_views(x: torch.Tensor) -> torch.Tensor:
    views = []
    for base in (x, x.flip(-1)):
        for k in range(4):
            views.append(torch.rot90(base, k, (-2, -1)))
    return torch.stack(views, dim=1).flatten(0, 1)


def invert_dihedral_single(x: torch.Tensor, view_idx: int) -> torch.Tensor:
    k = view_idx % 4
    out = torch.rot90(x, (4 - k) % 4, (-2, -1)) if k else x
    if view_idx >= 4:
        out = out.flip(-1)
    return out


def dihedral_vec(u: float, v: float, view_idx: int) -> tuple[float, float]:
    if view_idx >= 4:
        u = -u
    for _ in range(view_idx % 4):
        u, v = v, -u
    return u, v


def axis_starts(dim: int, win: int, step: int, tail_frac: float = 0.15) -> list[int]:
    if dim < win:
        return []
    starts = list(range(0, dim - win + 1, max(1, step)))
    if dim - win - starts[-1] > max(1, round(win * tail_frac)):
        starts.append(dim - win)
    return starts


def count_image_crops(H: int, W: int, res: int, wins: Sequence[int], step_frac: float) -> int:
    if H <= 0 or W <= 0:
        return 0
    step_res = max(1, round(res * step_frac))
    min_dim = min(H, W)
    total = 0
    for win_size in wins:
        if win_size > min_dim:
            continue
        if win_size < res:
            step_px = max(1, round(win_size * step_frac))
            total += len(axis_starts(H, win_size, step_px)) * len(axis_starts(W, win_size, step_px))
        else:
            sh = max(res, round(H * res / win_size))
            sw = max(res, round(W * res / win_size))
            total += len(axis_starts(sh, res, step_res)) * len(axis_starts(sw, res, step_res))
    return total if total > 0 else 1


def extract_scale_crops(
    img_gpu: torch.Tensor,
    H: int,
    W: int,
    res: int,
    win_size: int,
    step_frac: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if win_size > min(H, W):
        return None
    device = img_gpu.device
    if win_size < res:
        step_px = max(1, round(win_size * step_frac))
        ys = axis_starts(H, win_size, step_px)
        xs = axis_starts(W, win_size, step_px)
        ys_t = torch.tensor(ys, device=device, dtype=torch.long)
        xs_t = torch.tensor(xs, device=device, dtype=torch.long)

        unfolded = img_gpu[0].unfold(1, win_size, 1).unfold(2, win_size, 1)
        crops = (
            unfolded[:, ys_t[:, None], xs_t[None, :]]
            .permute(1, 2, 0, 3, 4)
            .reshape(-1, 3, win_size, win_size)
            .contiguous()
        )

        ys_grid, xs_grid = torch.meshgrid(ys_t.float(), xs_t.float(), indexing="ij")
        cx = xs_grid.reshape(-1) + win_size * 0.5
        cy = ys_grid.reshape(-1) + win_size * 0.5
        scale = torch.full_like(cx, float(win_size))
        cent = torch.stack((cx, cy, scale), dim=1)
        return crops, cent

    sh = max(res, round(H * res / win_size))
    sw = max(res, round(W * res / win_size))
    small = (
        F.interpolate(img_gpu, (sh, sw), mode="bilinear", align_corners=False, antialias=True)
        .clamp_(0.0, 255.0)
        .half()
    )

    step = max(1, round(res * step_frac))
    ys = axis_starts(sh, res, step)
    xs = axis_starts(sw, res, step)
    ys_t = torch.tensor(ys, device=device, dtype=torch.long)
    xs_t = torch.tensor(xs, device=device, dtype=torch.long)

    unfolded = small[0].unfold(1, res, 1).unfold(2, res, 1)
    crops = (
        unfolded[:, ys_t[:, None], xs_t[None, :]]
        .permute(1, 2, 0, 3, 4)
        .reshape(-1, 3, res, res)
        .contiguous()
    )

    ys_grid, xs_grid = torch.meshgrid(ys_t.float(), xs_t.float(), indexing="ij")
    fx = sw / float(W)
    fy = sh / float(H)
    cx = (xs_grid.reshape(-1) + res * 0.5) / fx
    cy = (ys_grid.reshape(-1) + res * 0.5) / fy
    scale = torch.full_like(cx, float(win_size))
    cent = torch.stack((cx, cy, scale), dim=1)
    return crops, cent


def extract_fallback_crop(
    img_gpu: torch.Tensor, H: int, W: int, res: int
) -> tuple[torch.Tensor, torch.Tensor]:
    side = min(H, W)
    y0 = (H - side) // 2
    x0 = (W - side) // 2
    square = img_gpu[:, :, y0 : y0 + side, x0 : x0 + side]
    crop = F.interpolate(
        square, (res, res), mode="bilinear", align_corners=False, antialias=True
    ).clamp(0.0, 255.0)
    cent = torch.tensor(
        [[x0 + side * 0.5, y0 + side * 0.5, float(side)]],
        device=img_gpu.device,
        dtype=torch.float32,
    )
    return crop, cent


def solve_similarity_2pt(
    q1: torch.Tensor,
    q2: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    min_baseline: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dq = q2 - q1
    dr = r2 - r1
    denom = dq[..., 0] * dq[..., 0] + dq[..., 1] * dq[..., 1]
    valid = denom >= (min_baseline * min_baseline)
    safe_denom = denom.clamp(min=1e-8)
    a = (dq[..., 0] * dr[..., 0] + dq[..., 1] * dr[..., 1]) / safe_denom
    b = (dq[..., 0] * dr[..., 1] - dq[..., 1] * dr[..., 0]) / safe_denom
    tx = r1[..., 0] - (a * q1[..., 0] - b * q1[..., 1])
    ty = r1[..., 1] - (b * q1[..., 0] + a * q1[..., 1])
    scale = torch.sqrt((a * a + b * b).clamp(min=1e-12))
    return a, b, tx, ty, scale, valid


def fit_similarity_wls(
    q: torch.Tensor, r: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w_pos = w.clamp(min=0.0)
    w_sum = w_pos.sum(dim=1)
    wn = w_pos / w_sum.clamp(min=1e-8).unsqueeze(1)
    q_bar = (wn.unsqueeze(-1) * q).sum(dim=1)
    r_bar = (wn.unsqueeze(-1) * r).sum(dim=1)
    qc = q - q_bar.unsqueeze(1)
    rc = r - r_bar.unsqueeze(1)
    denom = (w_pos * (qc[..., 0] * qc[..., 0] + qc[..., 1] * qc[..., 1])).sum(dim=1)
    safe_denom = denom.clamp(min=1e-8)
    num_a = (w_pos * (qc[..., 0] * rc[..., 0] + qc[..., 1] * rc[..., 1])).sum(dim=1)
    num_b = (w_pos * (qc[..., 0] * rc[..., 1] - qc[..., 1] * rc[..., 0])).sum(dim=1)
    a = num_a / safe_denom
    b = num_b / safe_denom
    tx = r_bar[:, 0] - (a * q_bar[:, 0] - b * q_bar[:, 1])
    ty = r_bar[:, 1] - (b * q_bar[:, 0] + a * q_bar[:, 1])
    valid = (w_sum > 1e-6) & (denom > 1e-6)
    return a, b, tx, ty, valid


def spatial_grid_coverage(
    pts_norm: torch.Tensor, mask: torch.Tensor, grid: int = 3
) -> torch.Tensor:
    batch_size = pts_norm.shape[0]
    ix = torch.floor((pts_norm[..., 0] + 0.5) * grid).long().clamp(0, grid - 1)
    iy = torch.floor((pts_norm[..., 1] + 0.5) * grid).long().clamp(0, grid - 1)
    cell = iy * grid + ix
    counts = torch.zeros((batch_size, grid * grid), device=pts_norm.device, dtype=torch.float32)
    counts.scatter_add_(1, cell, mask.float())
    return (counts > 0).float().mean(dim=1)


def unit_grid_2d(res: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (res, device)
    cached = _GRID_CACHE.get(key)
    if cached is None:
        lin = torch.linspace(
            -0.5 + 0.5 / res,
            0.5 - 0.5 / res,
            res,
            device=device,
            dtype=torch.float32,
        )
        vy, vx = torch.meshgrid(lin, lin, indexing="ij")
        cached = (vx, vy)
        _GRID_CACHE[key] = cached
    return cached


def unit_grid_pts(k: int, device: torch.device) -> torch.Tensor:
    gx, gy = unit_grid_2d(k, device)
    return torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=1).contiguous()


def prep_patch_tensor(
    img: np.ndarray | None, res: int, device: torch.device
) -> torch.Tensor:
    arr = sanitize_rgb(img, fallback_size=res)
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    t = t.permute(2, 0, 1).unsqueeze(0)
    if t.shape[-2] != res or t.shape[-1] != res:
        t = F.interpolate(
            t, (res, res), mode="bicubic", align_corners=False, antialias=True
        )
    return t.clamp(0.0, 255.0)


def _crop_grid(tf: SimilarityTransform, res: int, device: torch.device, x0: int, y0: int, side: int) -> torch.Tensor:
    vx, vy = unit_grid_2d(res, device)
    axis = vx[0]
    along = tf.a * axis
    if tf.b == 0.0:
        gx = 2.0 * ((tf.cx + along - x0) / float(side)) - 1.0
        gy = 2.0 * ((tf.cy + along - y0) / float(side)) - 1.0
        gx = gx.expand_as(vx)
        gy = gy[:, None].expand_as(vy)
    else:
        across = tf.b * axis
        x_gal = (tf.cx + along) - across[:, None]
        y_gal = (tf.cy + across) + along[:, None]
        gx = 2.0 * ((x_gal - x0) / float(side)) - 1.0
        gy = 2.0 * ((y_gal - y0) / float(side)) - 1.0
    return torch.stack((gx, gy), dim=-1).unsqueeze(0)


def warp_aligned_crop(
    img_gpu: torch.Tensor,
    tf: SimilarityTransform,
    out_res: int = 224,
    return_mask: bool = True,
) -> tuple[torch.Tensor, float]:
    _, _, H, W = img_gpu.shape
    scale = tf.scale
    if not (math.isfinite(tf.cx) and math.isfinite(tf.cy) and math.isfinite(scale)):
        return torch.zeros((1, 3, out_res, out_res), device=img_gpu.device, dtype=torch.float32), 0.0
    roi_half = max(16, min(4096, int(math.ceil(0.8 * max(scale, 16.0))) + 8))
    x0 = int(math.floor(tf.cx)) - roi_half
    y0 = int(math.floor(tf.cy)) - roi_half
    roi_w = roi_h = 2 * roi_half
    x1 = x0 + roi_w
    y1 = y0 + roi_h

    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(W, x1)
    iy1 = min(H, y1)
    if ix1 <= ix0 or iy1 <= iy0:
        roi = torch.zeros((1, 3, roi_h, roi_w), device=img_gpu.device, dtype=torch.float32)
    else:
        patch = img_gpu[:, :, iy0:iy1, ix0:ix1]
        if patch.dtype != torch.float32:
            patch = patch.float()
        pad_l = ix0 - x0
        pad_r = x1 - ix1
        pad_t = iy0 - y0
        pad_b = y1 - iy1
        roi = F.pad(patch, (pad_l, pad_r, pad_t, pad_b)) if (pad_l or pad_r or pad_t or pad_b) else patch

    if scale > out_res * 1.45:
        ds = out_res * 1.25 / scale
        new_h = max(16, int(round(roi_h * ds)))
        new_w = max(16, int(round(roi_w * ds)))
        roi = F.interpolate(roi, (new_h, new_w), mode="bilinear", align_corners=False, antialias=True)

    grid = _crop_grid(tf, out_res, img_gpu.device, x0, y0, roi_w)
    mask_ratio = _estimate_mask_ratio_cpu(tf, W, H) if return_mask else 1.0
    warped = F.grid_sample(roi, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    canon = invert_dihedral_single(warped, tf.view_idx).clamp(0.0, 255.0)
    return canon, mask_ratio


def warp_aligned_crop_np(
    rgb_np: np.ndarray,
    device: torch.device,
    tf: SimilarityTransform,
    out_res: int = 224,
    return_mask: bool = True,
) -> tuple[torch.Tensor, float]:
    H, W = int(rgb_np.shape[0]), int(rgb_np.shape[1])
    scale = tf.scale
    if not (math.isfinite(tf.cx) and math.isfinite(tf.cy) and math.isfinite(scale)):
        return torch.zeros((1, 3, out_res, out_res), device=device, dtype=torch.float32), 0.0
    roi_half = max(16, min(4096, int(math.ceil(0.8 * max(scale, 16.0))) + 8))
    x0 = int(math.floor(tf.cx)) - roi_half
    y0 = int(math.floor(tf.cy)) - roi_half
    roi_w = roi_h = 2 * roi_half
    x1 = x0 + roi_w
    y1 = y0 + roi_h

    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(W, x1)
    iy1 = min(H, y1)
    if ix1 <= ix0 or iy1 <= iy0:
        roi = torch.zeros((1, 3, roi_h, roi_w), device=device, dtype=torch.float32)
    else:
        sub = np.ascontiguousarray(rgb_np[iy0:iy1, ix0:ix1])
        patch = (
            torch.from_numpy(sub)
            .to(device=device, non_blocking=True)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
        )
        pad_l = ix0 - x0
        pad_r = x1 - ix1
        pad_t = iy0 - y0
        pad_b = y1 - iy1
        roi = F.pad(patch, (pad_l, pad_r, pad_t, pad_b)) if (pad_l or pad_r or pad_t or pad_b) else patch

    if scale > out_res * 1.45:
        ds = out_res * 1.25 / scale
        new_h = max(16, int(round(roi_h * ds)))
        new_w = max(16, int(round(roi_w * ds)))
        roi = F.interpolate(roi, (new_h, new_w), mode="bilinear", align_corners=False, antialias=True)

    grid = _crop_grid(tf, out_res, device, x0, y0, roi_w)
    mask_ratio = _estimate_mask_ratio_cpu(tf, W, H) if return_mask else 1.0
    warped = F.grid_sample(roi, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    canon = invert_dihedral_single(warped, tf.view_idx).clamp(0.0, 255.0)
    return canon, mask_ratio
