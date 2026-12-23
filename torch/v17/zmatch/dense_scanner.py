from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import GPU_IMG_CACHE, DinoBackbone, is_high_vram, maybe_empty_cache
from .geometry import dihedral_views, extract_scale_crops
from .io_utils import _detect_avail_mb, is_rgb_cached, prefetch, read_rgb, read_rgb_half, sanitize_rgb
from .scanner import _apply_csls, _extract_top_peaks_gpu, _score_crops, encode_queries
from .types import Config, Dataset, ScanResult, compute_robust_z


class DensePyramidAdapter(nn.Module):
    def __init__(self, embed_dim: int, out_dim: int = 384) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.out_dim = out_dim
        self.gal_norm = nn.LayerNorm(embed_dim)
        self.gal_dw = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim, bias=True)
        self.gal_pw1 = nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=True)
        self.gal_pw2 = nn.Conv2d(embed_dim, out_dim, kernel_size=1, bias=True)
        self.gal_skip = nn.Conv2d(embed_dim, out_dim, kernel_size=1, bias=False)

        self.q_in_dim = embed_dim * 2
        self.q_skip = nn.Linear(self.q_in_dim, out_dim, bias=False)
        self.q_mlp = nn.Sequential(
            nn.LayerNorm(self.q_in_dim),
            nn.Linear(self.q_in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))

    def encode_gallery_map(self, tokens_bhwc: torch.Tensor) -> torch.Tensor:
        x = self.gal_norm(tokens_bhwc.float()).permute(0, 3, 1, 2).contiguous()
        h = self.gal_dw(x)
        h = F.gelu(self.gal_pw1(h))
        return self.gal_skip(x) + 0.5 * self.gal_pw2(h)

    def encode_query_vec(self, q_global: torch.Tensor) -> torch.Tensor:
        qf = q_global.float()
        return F.normalize(self.q_skip(qf) + 0.5 * self.q_mlp(qf), dim=-1)


def _tile_starts(dim: int, tile: int, stride: int) -> list[int]:
    if dim <= tile:
        return [0]
    starts = list(range(0, dim - tile + 1, stride))
    if starts[-1] != dim - tile:
        starts.append(dim - tile)
    return starts


def _build_pyramid_tiles(
    img_gpu: torch.Tensor,
    tile_res: int = 518,
    overlap_tok: int = 10,
    full_hw: tuple[int, int] | None = None,
    fine_only: bool = False,
    include_k2: bool = False,
) -> list[tuple[torch.Tensor, list[tuple[float, float, float, float]], tuple[int, ...], int]]:
    _, _, h_cur, w_cur = img_gpu.shape
    H, W = full_hw if full_hw is not None else (h_cur, w_cur)
    stride_px = tile_res - overlap_tok * 14
    fine_ks: tuple[int, ...] = (2, 3, 5, 7, 10) if include_k2 else (3, 5, 7, 10)
    if fine_only:
        specs: tuple[tuple[float, tuple[int, ...], int], ...] = (
            (0.50, fine_ks, 2),
        )
    else:
        specs = (
            (0.50, fine_ks, 2),
            (0.25, (5, 8, 12), 2),
            (0.125, (5, 8, 11), 1),
        )
    out: list[tuple[torch.Tensor, list[tuple[float, float, float, float]], tuple[int, ...], int]] = []
    for scale_f, ks, pstride in specs:
        sh = max(14 * 12, round((H * scale_f) / 14) * 14)
        sw = max(14 * 12, round((W * scale_f) / 14) * 14)
        if h_cur == sh and w_cur == sw:
            small = img_gpu
        else:
            small = F.interpolate(
                img_gpu,
                (sh, sw),
                mode="bilinear",
                align_corners=False,
                antialias=(h_cur > sh or w_cur > sw),
            ).clamp_(0.0, 255.0)
        sx = float(W) / float(sw)
        sy = float(H) / float(sh)
        if sh <= tile_res and sw <= tile_res:
            out.append((small, [(0.0, 0.0, sx, sy)], ks, pstride))
            continue
        th = min(tile_res, sh)
        tw = min(tile_res, sw)
        ys = _tile_starts(sh, th, stride_px)
        xs = _tile_starts(sw, tw, stride_px)
        tiles: list[torch.Tensor] = []
        metas: list[tuple[float, float, float, float]] = []
        for y0 in ys:
            for x0 in xs:
                tiles.append(small[:, :, y0 : y0 + th, x0 : x0 + tw])
                metas.append((x0 * sx, y0 * sy, sx, sy))
        out.append((torch.cat(tiles, dim=0), metas, ks, pstride))
    return out


_GAUSS_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def _gauss_pool(fmap: torch.Tensor, k: int, stride: int) -> torch.Tensor:
    _, D, H, W = fmap.shape
    if H < k or W < k:
        return F.adaptive_avg_pool2d(fmap, (1, 1))
    key = (k, D, fmap.device)
    w = _GAUSS_CACHE.get(key)
    if w is None:
        lin = torch.linspace(-0.5 + 0.5 / k, 0.5 - 0.5 / k, k, device=fmap.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        g = torch.exp(-0.5 * (xx * xx + yy * yy) / (0.65 * 0.65))
        g = g / g.sum()
        w = g.view(1, 1, k, k).expand(D, 1, k, k).contiguous()
        _GAUSS_CACHE[key] = w
    return F.conv2d(fmap, w, stride=stride, groups=D)


def resolve_dense_stage1_paths(models_dir: str) -> tuple[str, str] | None:
    if os.environ.get("ZM_DENSE_S1", "0").strip().lower() in ("0", "false", "no", "off"):
        return None
    bb_ov = (os.environ.get("ZM_DENSE_BB") or "").strip()
    ad_ov = (os.environ.get("ZM_DENSE_AD") or "").strip()
    if bb_ov and ad_ov:
        bp = bb_ov if os.path.isabs(bb_ov) else os.path.join(models_dir, bb_ov)
        ap = ad_ov if os.path.isabs(ad_ov) else os.path.join(models_dir, ad_ov)
        if os.path.isfile(bp) and os.path.isfile(ap):
            return bp, ap
        return None
    for bb_n, ad_n in (
        ("dense_vits_backbone_fp16.pth", "dense_vits_adapter_fp16.pth"),
        ("dense_vitb_backbone_fp16.pth", "dense_vitb_adapter_fp16.pth"),
    ):
        bp = os.path.join(models_dir, bb_n)
        ap = os.path.join(models_dir, ad_n)
        if os.path.isfile(bp) and os.path.isfile(ap):
            return bp, ap
    return None


def _extract_square_crop(img_gpu: torch.Tensor, cx: float, cy: float, side: float, res: int) -> torch.Tensor:
    _, _, H, W = img_gpu.shape
    s = max(64, min(max(H, W), int(round(side))))
    x0 = int(round(cx - 0.5 * s))
    y0 = int(round(cy - 0.5 * s))
    x0 = max(0, min(max(0, W - s), x0))
    y0 = max(0, min(max(0, H - s), y0))
    x1 = min(W, x0 + s)
    y1 = min(H, y0 + s)
    patch = img_gpu[:, :, y0:y1, x0:x1]
    if patch.dtype != torch.float32:
        patch = patch.float()
    if patch.shape[-2] != res or patch.shape[-1] != res:
        patch = F.interpolate(
            patch, (res, res), mode="bilinear", align_corners=False, antialias=(s > res)
        ).clamp_(0.0, 255.0)
    return patch


@torch.inference_mode()
def scan_gallery_dense_two_stage(
    rerank_backbone: DinoBackbone,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    cfg: Config,
    log_fn: Callable[..., None],
    dense_bb_path: str,
    dense_ad_path: str,
) -> ScanResult:
    n_patches = dataset.num_patches
    n_images = dataset.num_images
    max_peaks = max(1, cfg.peaks_per_image)

    if n_patches == 0 or n_images == 0:
        return ScanResult(
            cal_score=np.full((n_patches, n_images), -1e9, dtype=np.float32),
            raw_score=np.full((n_patches, n_images), -1e9, dtype=np.float32),
            peaks_xy_s=np.zeros((n_patches, n_images, max_peaks, 3), dtype=np.float32),
            peaks_score=np.full((n_patches, n_images, max_peaks, 2), -1e9, dtype=np.float32),
            peaks_view=np.zeros((n_patches, n_images, max_peaks), dtype=np.uint8),
            image_snr=np.zeros((n_patches, n_images), dtype=np.float32),
            z_score=np.zeros((n_patches, n_images), dtype=np.float32),
        )

    t0 = time.perf_counter()
    dev = rerank_backbone.device
    hybrid_s1 = os.environ.get("ZM_S1_HYBRID", "1").strip().lower() not in ("0", "false", "no", "off")
    dense_k2 = os.environ.get("ZM_DENSE_K2", "0").strip().lower() not in ("0", "false", "no", "off")
    k3_pen = float(os.environ.get("ZM_DENSE_K3_PEN", "0.0"))
    s1b_res = max(14, round(int(os.environ.get("ZM_S1B_RES", "168")) / 14) * 14)
    raw_cwins = (os.environ.get("ZM_S1_COARSE_WINS") or "288,432,648,960").strip()
    coarse_wins = tuple(int(v) for v in raw_cwins.split(",") if v.strip()) if hybrid_s1 else ()
    raw_cres = (os.environ.get("ZM_S1_COARSE_RES") or "126,140,168,168").strip()
    parsed_cres = tuple(max(14, round(int(v) / 14) * 14) for v in raw_cres.split(",") if v.strip())
    if hybrid_s1 and coarse_wins:
        if len(parsed_cres) == len(coarse_wins):
            coarse_pairs = tuple(zip(coarse_wins, parsed_cres))
        elif len(parsed_cres) == 1:
            coarse_pairs = tuple((w, parsed_cres[0]) for w in coarse_wins)
        else:
            coarse_pairs = tuple((w, s1b_res) for w in coarse_wins)
    else:
        coarse_pairs = ()
    coarse_step = max(0.25, min(1.0, float(os.environ.get("ZM_S1_COARSE_STEP", "0.70"))))

    dense_bb = DinoBackbone(cfg.models, layers=None, ckpt=dense_bb_path)
    ad_sd = torch.load(dense_ad_path, map_location="cpu", weights_only=True)
    out_dim = int(ad_sd["q_skip.weight"].shape[0])
    adapter = DensePyramidAdapter(dense_bb.embed_dim, out_dim=out_dim).to(dev).eval()
    adapter.load_state_dict({k: v.float() for k, v in ad_sd.items()}, strict=True)

    q_res = 224
    tile_res = 518
    tile_bs = 32 if dense_bb.embed_dim <= 512 else 16

    q_chunks: list[torch.Tensor] = []
    for s in range(0, n_patches, 64):
        chunk = [sanitize_rgb(patch_imgs[i]) for i in range(s, min(s + 64, n_patches))]
        x = torch.stack([torch.from_numpy(a) for a in chunk], dim=0).to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
        if x.shape[-2] != q_res or x.shape[-1] != q_res:
            x = F.interpolate(x, (q_res, q_res), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 255.0)
        views = dihedral_views(x)
        for k in range(0, views.shape[0], 256):
            qg = dense_bb.embed_global(views[k : k + 256])
            q_chunks.append(adapter.encode_query_vec(qg).half())
    q_flat = torch.cat(q_chunks, dim=0)

    s1b_enabled = os.environ.get("ZM_S1B_ENABLE", "1").strip().lower() not in ("0", "false", "no", "off")
    need_res: set[int] = set()
    if s1b_enabled:
        need_res.add(s1b_res)
    for _, c_res in coarse_pairs:
        need_res.add(c_res)
    q_crop_by_res: dict[int, torch.Tensor] = {
        r_v: encode_queries(rerank_backbone, patch_imgs, r_v, cfg.batch_size)
        for r_v in sorted(need_res)
    }
    q_crop_flat = q_crop_by_res.get(s1b_res)

    cal_score = np.full((n_patches, n_images), -1e9, dtype=np.float32)
    raw_score = np.full((n_patches, n_images), -1e9, dtype=np.float32)
    peaks_xy_s = np.zeros((n_patches, n_images, max_peaks, 3), dtype=np.float32)
    peaks_score = np.full((n_patches, n_images, max_peaks, 2), -1e9, dtype=np.float32)
    peaks_view = np.zeros((n_patches, n_images, max_peaks), dtype=np.uint8)
    image_snr = np.zeros((n_patches, n_images), dtype=np.float32)

    coarse_cal = np.full((n_patches, n_images), -1e9, dtype=np.float32) if hybrid_s1 else None
    coarse_raw = np.full((n_patches, n_images), -1e9, dtype=np.float32) if hybrid_s1 else None
    coarse_peaks_xy_s = np.zeros((n_patches, n_images, max_peaks, 3), dtype=np.float32) if hybrid_s1 else None
    coarse_peaks_score = np.full((n_patches, n_images, max_peaks, 2), -1e9, dtype=np.float32) if hybrid_s1 else None
    coarse_peaks_view = np.zeros((n_patches, n_images, max_peaks), dtype=np.uint8) if hybrid_s1 else None
    coarse_snr = np.zeros((n_patches, n_images), dtype=np.float32) if hybrid_s1 else None

    img_paths = [im.path for im in dataset.images]
    n_workers = max(1, min(6, cfg.io_threads))
    coarse_bs = min(cfg.batch_size, 256)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for j, rgb in enumerate(prefetch(pool, read_rgb, img_paths, ahead=8)):
            if rgb is None or rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] < 3:
                continue
            if rgb.shape[2] > 3:
                rgb = rgb[:, :, :3]
            if not rgb.flags["C_CONTIGUOUS"]:
                rgb = np.ascontiguousarray(rgb)
            full_h, full_w = rgb.shape[:2]
            img_gpu = torch.from_numpy(rgb).to(dev, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            levels = _build_pyramid_tiles(
                img_gpu,
                tile_res=tile_res,
                overlap_tok=10,
                full_hw=(full_h, full_w),
                fine_only=hybrid_s1,
                include_k2=dense_k2,
            )

            raw_parts: list[torch.Tensor] = []
            view_parts: list[torch.Tensor] = []
            cent_parts: list[torch.Tensor] = []
            for tiles, metas, ks, pstride in levels:
                n_t, _, th, tw = tiles.shape
                gh, gw = th // 14, tw // 14
                fmaps: list[torch.Tensor] = []
                for s in range(0, n_t, tile_bs):
                    sub = tiles[s : s + tile_bs]
                    tok, cln = dense_bb.extract_dense(sub)
                    tok_4d = tok.reshape(sub.shape[0], gh, gw, dense_bb.embed_dim)
                    cln_4d = cln.reshape(sub.shape[0], gh, gw, 1)
                    fmaps.append(adapter.encode_gallery_map(tok_4d) * cln_4d.permute(0, 3, 1, 2).float())
                fmap_all = torch.cat(fmaps, dim=0)
                meta_t = torch.tensor(metas, device=dev, dtype=torch.float32)
                for k in ks:
                    k_stride = 1 if (k <= 3 and pstride > 1) else pstride
                    pooled = _gauss_pool(fmap_all, k, k_stride)
                    ph, pw = pooled.shape[2], pooled.shape[3]
                    emb = F.normalize(pooled.permute(0, 2, 3, 1).reshape(-1, pooled.shape[1]), dim=-1).half()
                    sim_v = (q_flat @ emb.T).view(n_patches, 8, -1)
                    vmax, vidx = sim_v.max(dim=1)
                    raw_p = vmax.float()
                    if k3_pen > 0.0 and k == 3:
                        raw_p = raw_p - k3_pen
                    raw_parts.append(raw_p)
                    view_parts.append(vidx.to(torch.uint8))

                    if gh < k or gw < k:
                        ys = torch.tensor([0.5 * gh * 14.0], device=dev, dtype=torch.float32)
                        xs = torch.tensor([0.5 * gw * 14.0], device=dev, dtype=torch.float32)
                        eff_k = float(min(k, gh, gw))
                    else:
                        ys = (torch.arange(ph, device=dev, dtype=torch.float32) * k_stride + 0.5 * k) * 14.0
                        xs = (torch.arange(pw, device=dev, dtype=torch.float32) * k_stride + 0.5 * k) * 14.0
                        eff_k = float(k)
                    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
                    xx_f = xx.reshape(1, -1)
                    yy_f = yy.reshape(1, -1)
                    cx = meta_t[:, 0:1] + xx_f * meta_t[:, 2:3]
                    cy = meta_t[:, 1:2] + yy_f * meta_t[:, 3:4]
                    sc = torch.full_like(cx, eff_k * 14.0) * (0.5 * (meta_t[:, 2:3] + meta_t[:, 3:4]))
                    cent_parts.append(torch.stack((cx.reshape(-1), cy.reshape(-1), sc.reshape(-1)), dim=1))

            raw_img = torch.cat(raw_parts, dim=1)
            view_img = torch.cat(view_parts, dim=1)
            cent_all = torch.cat(cent_parts, dim=0)
            cal_img = _apply_csls(raw_img, cfg.csls_alpha)
            p_xy_s, p_sc, p_vw, snr = _extract_top_peaks_gpu(cal_img, raw_img, view_img, cent_all, max_peaks, cfg.nms_frac)

            p_sc_np = p_sc.cpu().numpy()
            cal_score[:, j] = p_sc_np[:, 0, 0]
            raw_score[:, j] = p_sc_np[:, 0, 1]
            peaks_xy_s[:, j] = p_xy_s.cpu().numpy()
            peaks_score[:, j] = p_sc_np
            peaks_view[:, j] = p_vw.cpu().numpy()
            image_snr[:, j] = snr.cpu().numpy()

            if hybrid_s1 and coarse_pairs:
                c_raw_chunks: list[torch.Tensor] = []
                c_view_chunks: list[torch.Tensor] = []
                c_cent_chunks: list[torch.Tensor] = []
                for w_sz, c_res in coarse_pairs:
                    ext_c = extract_scale_crops(img_gpu, full_h, full_w, c_res, w_sz, coarse_step)
                    if ext_c is None:
                        continue
                    crops_c, cent_c = ext_c
                    _score_crops(
                        rerank_backbone,
                        q_crop_by_res[c_res],
                        crops_c,
                        c_res,
                        n_patches,
                        coarse_bs,
                        c_raw_chunks,
                        c_view_chunks,
                    )
                    c_cent_chunks.append(cent_c)
                if c_raw_chunks:
                    c_raw_img = torch.cat(c_raw_chunks, dim=1)
                    c_view_img = torch.cat(c_view_chunks, dim=1)
                    c_cent_all = torch.cat(c_cent_chunks, dim=0)
                    c_cal_img = _apply_csls(c_raw_img, cfg.csls_alpha)
                    cp_xy, cp_sc, cp_vw, c_sn = _extract_top_peaks_gpu(
                        c_cal_img, c_raw_img, c_view_img, c_cent_all, max_peaks, cfg.nms_frac
                    )
                    cp_sc_np = cp_sc.cpu().numpy()
                    assert coarse_cal is not None and coarse_raw is not None
                    assert coarse_peaks_xy_s is not None and coarse_peaks_score is not None
                    assert coarse_peaks_view is not None and coarse_snr is not None
                    coarse_cal[:, j] = cp_sc_np[:, 0, 0]
                    coarse_raw[:, j] = cp_sc_np[:, 0, 1]
                    coarse_peaks_xy_s[:, j] = cp_xy.cpu().numpy()
                    coarse_peaks_score[:, j] = cp_sc_np
                    coarse_peaks_view[:, j] = cp_vw.cpu().numpy()
                    coarse_snr[:, j] = c_sn.cpu().numpy()

            del img_gpu

    del dense_bb, adapter, q_flat
    _GAUSS_CACHE.clear()
    if dev.type == "cuda":
        maybe_empty_cache(dev)
    t1a = time.perf_counter() - t0
    log_fn(
        f"[stage1a-dense] scanned {n_images} imgs in {t1a:.1f}s "
        f"({os.path.basename(dense_bb_path)}, hybrid={hybrid_s1}, k2={dense_k2}, "
        f"s1b_res={s1b_res}, cstep={coarse_step:.2f})"
    )

    def_s1b_k = "48" if hybrid_s1 else "64"
    rerank_k = min(n_images, max(cfg.top_k, int(os.environ.get("ZM_S1B_K", def_s1b_k))))
    rerank_p_hi = max(1, min(max_peaks, int(os.environ.get("ZM_S1B_PEAKS", str(max_peaks)))))
    rerank_p_lo = max(1, min(rerank_p_hi, 2))
    rerank_hi_k = min(rerank_k, 24 if hybrid_s1 else 32)
    if rerank_k <= 0 or (not s1b_enabled) or q_crop_flat is None:
        return ScanResult(
            cal_score=cal_score,
            raw_score=raw_score,
            peaks_xy_s=peaks_xy_s,
            peaks_score=peaks_score,
            peaks_view=peaks_view,
            image_snr=image_snr,
            z_score=compute_robust_z(cal_score),
        )

    t1b_start = time.perf_counter()
    order_1a = np.argsort(-cal_score, axis=1, kind="stable")
    order_raw_1a = np.argsort(-raw_score, axis=1, kind="stable")
    def_raw_k = "14" if hybrid_s1 else "20"
    raw_union_k = min(n_images, int(os.environ.get("ZM_S1B_RAW_K", def_raw_k)))
    rerank_lists: list[list[int]] = []
    jobs_1b: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i in range(n_patches):
        seen_1b: set[int] = set()
        cand_list: list[int] = []
        for r in range(rerank_k):
            j = int(order_1a[i, r])
            seen_1b.add(j)
            cand_list.append(j)
            npk = rerank_p_hi if r < rerank_hi_k else rerank_p_lo
            for p in range(npk):
                if float(peaks_xy_s[i, j, p, 2]) > 0.0:
                    jobs_1b[j].append((i, p))
        for r in range(raw_union_k):
            j = int(order_raw_1a[i, r])
            if j in seen_1b:
                continue
            seen_1b.add(j)
            cand_list.append(j)
            for p in range(rerank_p_lo):
                if float(peaks_xy_s[i, j, p, 2]) > 0.0:
                    jobs_1b[j].append((i, p))
        rerank_lists.append(cand_list)

    assert q_crop_flat is not None
    q_crop_emb = q_crop_flat.view(n_patches, 8, -1)
    crop_best = np.full((n_patches, n_images), -1e9, dtype=np.float32)
    crop_peaks_sc = np.full((n_patches, n_images, max_peaks), -1e9, dtype=np.float32)
    crop_peaks_vw = peaks_view.copy()

    rr_imgs = sorted(jobs_1b.keys(), key=lambda idx: -len(jobs_1b[idx]))
    rr_paths = [dataset.images[j].path for j in rr_imgs]
    rr_bs = min(cfg.batch_size, 256)
    buf_crops: list[torch.Tensor] = []
    buf_meta: list[tuple[int, int, int]] = []

    def _flush_1b() -> None:
        if not buf_crops:
            return
        x = torch.cat(buf_crops, dim=0)
        emb = rerank_backbone.embed_global(x).half()
        q_idx_t = torch.tensor([m[0] for m in buf_meta], device=dev, dtype=torch.long)
        qv = q_crop_emb[q_idx_t]
        sims = torch.bmm(qv, emb.unsqueeze(-1)).squeeze(-1).float()
        vmax, vidx = sims.max(dim=1)
        vm_l = vmax.cpu().tolist()
        vi_l = vidx.cpu().tolist()
        for (qi, ji, pk), sv, vi in zip(buf_meta, vm_l, vi_l):
            crop_peaks_sc[qi, ji, pk] = float(sv)
            crop_peaks_vw[qi, ji, pk] = int(vi)
            if float(sv) > crop_best[qi, ji]:
                crop_best[qi, ji] = float(sv)
        buf_crops.clear()
        buf_meta.clear()

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for j, rgb in zip(rr_imgs, prefetch(pool, read_rgb, rr_paths, ahead=8)):
            if rgb is None or rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] < 3:
                continue
            if rgb.shape[2] > 3:
                rgb = rgb[:, :, :3]
            img_gpu = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
            for i, p in jobs_1b[j]:
                cx, cy, sw = map(float, peaks_xy_s[i, j, p])
                buf_crops.append(_extract_square_crop(img_gpu, cx, cy, sw, s1b_res))
                buf_meta.append((i, j, p))
                if len(buf_crops) >= rr_bs:
                    _flush_1b()
            del img_gpu
    _flush_1b()

    fused_cal = cal_score.copy()
    fused_raw = raw_score.copy()
    raw_floor_k = min(n_images, max(0, int(os.environ.get("ZM_S1B_RAW_FLOOR", "8"))))
    for i in range(n_patches):
        top_js = np.asarray(rerank_lists[i], dtype=np.int64)
        d_vals = cal_score[i, top_js]
        c_vals = crop_best[i, top_js]
        valid = c_vals > -1e8
        if valid.sum() >= 2:
            d_med = float(np.median(d_vals[valid]))
            d_std = max(float(np.std(d_vals[valid])), 1e-4)
            c_med = float(np.median(c_vals[valid]))
            c_std = max(float(np.std(c_vals[valid])), 1e-4)
            d_base = float(np.min(d_vals[valid]))
            w_d = float(os.environ.get("ZM_S1B_WD", "0.45"))
            for j in top_js:
                if crop_best[i, j] <= -1e8:
                    continue
                zd = (float(cal_score[i, j]) - d_med) / d_std
                zc = (float(crop_best[i, j]) - c_med) / c_std
                zf = w_d * zd + (1.0 - w_d) * zc
                val = d_med + zf * d_std
                if n_images > len(top_js) and val <= d_base + 1e-3:
                    val = d_base + 1e-4 * (1.0 + 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, zf)))))
                fused_cal[i, j] = float(val)
                fused_raw[i, j] = float(crop_best[i, j])
                p_order = sorted(
                    range(max_peaks),
                    key=lambda p: float(crop_peaks_sc[i, j, p]) if crop_peaks_sc[i, j, p] > -1e8 else -1e9,
                    reverse=True,
                )
                old_xy = peaks_xy_s[i, j].copy()
                old_vw = peaks_view[i, j].copy()
                for new_p, old_p in enumerate(p_order):
                    peaks_xy_s[i, j, new_p] = old_xy[old_p]
                    if crop_peaks_sc[i, j, old_p] > -1e8:
                        sc_v = float(crop_peaks_sc[i, j, old_p])
                        peaks_score[i, j, new_p, 0] = sc_v
                        peaks_score[i, j, new_p, 1] = sc_v
                        peaks_view[i, j, new_p] = crop_peaks_vw[i, j, old_p]
                    else:
                        peaks_score[i, j, new_p, 0] = -1e9
                        peaks_score[i, j, new_p, 1] = -1e9
                        peaks_view[i, j, new_p] = old_vw[old_p]
            if raw_floor_k > 0 and n_images > cfg.top_k and not hybrid_s1:
                cal_sorted = np.sort(fused_cal[i])[::-1]
                k_thr_idx = min(len(cal_sorted) - 1, max(0, cfg.top_k - 3))
                thr_val = float(cal_sorted[k_thr_idx])
                raw_top = top_js[np.argsort(-crop_best[i, top_js], kind="stable")[:raw_floor_k]]
                for rank_r, jr in enumerate(raw_top):
                    if crop_best[i, jr] > -1e8 and fused_cal[i, jr] < thr_val:
                        fused_cal[i, jr] = thr_val + 1e-3 * float(raw_floor_k - rank_r)

    if (
        hybrid_s1
        and coarse_cal is not None
        and coarse_raw is not None
        and coarse_peaks_xy_s is not None
        and coarse_peaks_score is not None
        and coarse_peaks_view is not None
        and coarse_snr is not None
    ):
        has_coarse = coarse_cal > -1e8
        has_fine = fused_cal > -1e8
        out_cal = np.full((n_patches, n_images), -1e9, dtype=np.float32)
        fine_vitb = np.where(crop_best > -1e8, crop_best, -1e9)
        out_raw_v = np.maximum(fine_vitb, coarse_raw)
        out_raw = np.where(out_raw_v > -1e8, out_raw_v, fused_raw).astype(np.float32)
        out_snr = np.maximum(image_snr, coarse_snr).astype(np.float32)
        for i in range(n_patches):
            vf = has_fine[i]
            vc = has_coarse[i]
            if vf.sum() >= 2 and vc.sum() >= 2:
                f_med = float(np.median(fused_cal[i, vf]))
                f_std = max(float(np.std(fused_cal[i, vf])), 1e-4)
                c_med = float(np.median(coarse_cal[i, vc]))
                c_std = max(float(np.std(coarse_cal[i, vc])), 1e-4)
                zf = np.where(vf, (fused_cal[i] - f_med) / f_std, -10.0)
                zc = np.where(vc, (coarse_cal[i] - c_med) / c_std, -10.0)
                z_max = np.maximum(zf, zc)
                z_min = np.minimum(zf, zc)
                z_comb = z_max + 0.15 * np.maximum(0.0, z_min)
                out_cal[i] = (c_med + z_comb * c_std).astype(np.float32)
                if raw_floor_k > 0 and n_images > cfg.top_k:
                    cal_sorted = np.sort(out_cal[i])[::-1]
                    k_thr_idx = min(len(cal_sorted) - 1, max(0, cfg.top_k - 3))
                    thr_val = float(cal_sorted[k_thr_idx])
                    raw_top = np.argsort(-out_raw[i], kind="stable")[:raw_floor_k]
                    for rank_r, jr in enumerate(raw_top):
                        if out_raw[i, jr] > -1e8 and out_cal[i, jr] < thr_val:
                            out_cal[i, jr] = thr_val + 1e-3 * float(raw_floor_k - rank_r)
                merge_js = np.argsort(-out_cal[i], kind="stable")[: min(n_images, max(cfg.top_k + 24, 64))]
                for j in merge_js:
                    cands_p: list[tuple[float, np.ndarray, int, float]] = []
                    reranked_ij = bool(crop_best[i, j] > -1e8)
                    for p in range(max_peaks):
                        if float(peaks_xy_s[i, j, p, 2]) > 0.0:
                            if reranked_ij:
                                sc_f = float(peaks_score[i, j, p, 1])
                                if sc_f <= -1e8:
                                    continue
                            else:
                                sc_f = float(peaks_score[i, j, p, 1]) - 0.12
                            cands_p.append((sc_f, peaks_xy_s[i, j, p].copy(), int(peaks_view[i, j, p]), float(peaks_score[i, j, p, 0])))
                        if float(coarse_peaks_xy_s[i, j, p, 2]) > 0.0:
                            sc_c = float(coarse_peaks_score[i, j, p, 1])
                            cands_p.append((sc_c, coarse_peaks_xy_s[i, j, p].copy(), int(coarse_peaks_view[i, j, p]), float(coarse_peaks_score[i, j, p, 0])))
                    cands_p.sort(key=lambda x: -x[0])
                    chosen_p: list[tuple[float, np.ndarray, int, float]] = []
                    for sc_v, xys, vw_v, cal_v in cands_p:
                        if any(
                            math.hypot(float(xys[0] - ox[0]), float(xys[1] - ox[1]))
                            <= 0.45 * max(float(xys[2]), float(ox[2]), 96.0)
                            for _, ox, _, _ in chosen_p
                        ):
                            continue
                        chosen_p.append((sc_v, xys, vw_v, cal_v))
                        if len(chosen_p) >= max_peaks:
                            break
                    for np_i in range(max_peaks):
                        if np_i < len(chosen_p):
                            sc_v, xys, vw_v, _ = chosen_p[np_i]
                            peaks_xy_s[i, j, np_i] = xys
                            peaks_score[i, j, np_i, 0] = sc_v
                            peaks_score[i, j, np_i, 1] = sc_v
                            peaks_view[i, j, np_i] = vw_v
                        else:
                            peaks_xy_s[i, j, np_i] = 0.0
                            peaks_score[i, j, np_i, 0] = -1e9
                            peaks_score[i, j, np_i, 1] = -1e9
            elif vc.sum() >= 2:
                out_cal[i] = coarse_cal[i]
                peaks_xy_s[i] = coarse_peaks_xy_s[i]
                peaks_score[i] = coarse_peaks_score[i]
                peaks_view[i] = coarse_peaks_view[i]
            else:
                out_cal[i] = fused_cal[i]
        fused_cal = out_cal
        fused_raw = out_raw
        image_snr = out_snr

    log_fn(
        f"[stage1b-crop] reranked top-{rerank_k} ({sum(len(v) for v in jobs_1b.values())} crops) "
        f"in {time.perf_counter() - t1b_start:.1f}s (total S1={time.perf_counter() - t0:.1f}s)"
    )
    return ScanResult(
        cal_score=fused_cal,
        raw_score=fused_raw,
        peaks_xy_s=peaks_xy_s,
        peaks_score=peaks_score,
        peaks_view=peaks_view,
        image_snr=image_snr,
        z_score=compute_robust_z(fused_cal),
    )


def _merge_img_rois_t2(
    boxes: list[tuple[int, int, int, int]],
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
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
    return [(c[0], c[1], c[2], c[3]) for c in clusters], assign


def _batch_resize_tiles(
    img_g: torch.Tensor,
    boxes: Sequence[tuple[int, int, int, int]],
    tile_res: int,
) -> list[torch.Tensor]:
    # Group equal-sized crops into single batched F.interpolate calls (bit-exact with per-tile calls).
    n = len(boxes)
    if n == 0:
        return []
    out: list[torch.Tensor | None] = [None] * n
    groups: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = defaultdict(list)
    for idx, (ix0, iy0, ix1, iy1) in enumerate(boxes):
        groups[(iy1 - iy0, ix1 - ix0)].append((idx, ix0, iy0, ix1, iy1))
    for items in groups.values():
        if len(items) == 1:
            idx, ix0, iy0, ix1, iy1 = items[0]
            sub = img_g[:, :, iy0:iy1, ix0:ix1]
            if sub.dtype != torch.float32:
                sub = sub.float()
            use_aa = max(iy1 - iy0, ix1 - ix0) > tile_res * 2
            out[idx] = F.interpolate(
                sub, (tile_res, tile_res), mode="bilinear", align_corners=False, antialias=use_aa
            )
        else:
            stacked = torch.cat([img_g[:, :, iy0:iy1, ix0:ix1] for _, ix0, iy0, ix1, iy1 in items], dim=0)
            if stacked.dtype != torch.float32:
                stacked = stacked.float()
            use_aa = max(int(stacked.shape[2]), int(stacked.shape[3])) > tile_res * 2
            resized = F.interpolate(
                stacked, (tile_res, tile_res), mode="bilinear", align_corners=False, antialias=use_aa
            )
            for k_i, (idx, _, _, _, _) in enumerate(items):
                out[idx] = resized[k_i : k_i + 1]
    return [t for t in out if t is not None]


@torch.inference_mode()
def scan_gallery_dense_tokens_fast_v2(
    backbone: DinoBackbone,
    dataset: Dataset,
    patch_imgs: Sequence[np.ndarray | None],
    cfg: Config,
    log_fn: Callable[..., None],
    smalls8: Sequence[np.ndarray | None] | None = None,
    s0_cal: np.ndarray | None = None,
) -> ScanResult:
    """Overlapped-prefetch & ROI-only-H2D drop-in replacement for scan_gallery_dense_tokens_fast."""
    from .fast_cascade import _dense_peaks, _read_reduced, _tile_columns, _tile_groups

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
    img_paths = [im.path for im in dataset.images]
    high_vram_t2 = is_high_vram(dev)
    t0_get_s8_gpu = None
    t0_get_hdr = None
    t0_get_pin = None
    t0_ensure_vram = None
    t0_decode_rgb4 = None
    t0_decode_mroi = None
    t0_read_raw_cached = None
    t0_get_gjpeg_k = None
    if dev.type == "cuda":
        try:
            from .t0_native.gpu_cache import (
                ensure_vram_headroom as t0_ensure_vram,
                get_jpeg_hdr_cache as t0_get_hdr,
                get_pin_holder as t0_get_pin,
                get_smalls8_gpu as t0_get_s8_gpu,
            )
            from .t0_native.gjpeg_rgb_cuda import (
                _read_jpeg_bytes_cached_or_disk as t0_read_raw_cached,
                decode_batch_420_gpu_multi_rois as t0_decode_mroi,
                decode_batch_420_gpu_rgb4 as t0_decode_rgb4,
                get_gjpeg_kernels as t0_get_gjpeg_k,
            )
        except Exception:
            t0_get_s8_gpu = None
            t0_decode_rgb4 = None
            t0_decode_mroi = None
    if t0_ensure_vram is not None:
        t0_ensure_vram(dev, min_free_gib=3.0)

    pre_k = int(os.environ.get("ZM_T2_PRESCREEN_K", "0"))
    has_s8_cpu = smalls8 is not None and len(smalls8) == ni_cnt
    has_s8_gpu = bool(
        t0_get_s8_gpu is not None
        and ni_cnt > 0
        and any(t0_get_s8_gpu(img_paths[j]) is not None for j in range(min(ni_cnt, 8)))
    )
    use_prescreen = bool((has_s8_cpu or has_s8_gpu) and pre_k > 0 and ni_cnt > pre_k)
    io_w_t2 = max(4, min(64 if os.name != "nt" else 8, int(os.cpu_count() or cfg.io_threads)))
    ahead_t2 = 64 if os.name != "nt" else 16

    raw_t2_s4 = os.environ.get("ZM_T2_GPU_S4")
    if raw_t2_s4 is not None and raw_t2_s4.strip() != "":
        want_gpu_s4 = dev.type == "cuda" and raw_t2_s4.strip().lower() not in ("0", "false", "no", "off")
    else:
        want_gpu_s4 = dev.type == "cuda" and high_vram_t2
    use_gpu_s4 = bool(
        want_gpu_s4
        and t0_decode_rgb4 is not None
        and t0_read_raw_cached is not None
        and t0_get_gjpeg_k is not None
        and t0_get_gjpeg_k(dev) is not None
    )

    def _load_t2_tile_src(p: str) -> tuple[torch.Tensor | None, np.ndarray | None]:
        if GPU_IMG_CACHE.enabled(dev):
            hit = GPU_IMG_CACHE.get(p, True, dev)
            if hit is not None:
                return hit[0], None
        return None, _read_reduced(p, 4)

    # When prescreen & GPU s4 are bypassed, start CPU quarter-res decoding immediately in parallel with query encoding.
    early_pool: ThreadPoolExecutor | None = None
    early_iter = None
    if (not use_prescreen) and (not use_gpu_s4):
        early_pool = ThreadPoolExecutor(max_workers=io_w_t2)
        early_iter = prefetch(early_pool, _load_t2_tile_src, img_paths, ahead=ahead_t2)

    try:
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

        tile_res = max(224, round(int(os.environ.get("ZM_T2_TILE_RES", "336")) / 14) * 14)
        grid_n = tile_res // 14
        cal_score = np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32)
        raw_score = np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32)
        peaks_xy_s = np.zeros((np_cnt, ni_cnt, max_peaks, 3), dtype=np.float32)
        peaks_score = np.full((np_cnt, ni_cnt, max_peaks, 2), -1e9, dtype=np.float32)
        peaks_view = np.zeros((np_cnt, ni_cnt, max_peaks), dtype=np.uint8)
        image_snr = np.zeros((np_cnt, ni_cnt), dtype=np.float32)

        img_bs = 48 if high_vram_t2 else 32
        decode_bs = 128 if high_vram_t2 else img_bs
        gpu_s4_count = 0
        scan_js: list[int] = list(range(ni_cnt))
        if use_prescreen:
            t_pre = time.perf_counter()
            pre_res = max(168, round(int(os.environ.get("ZM_T2_PRE_RES", "280")) / 14) * 14)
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
                if dev.type == "cuda" and tok_p.dtype == torch.float16:
                    t_all = (
                        (tok_p * cln_p.half().unsqueeze(-1))
                        .reshape(tb.shape[0], pre_grid, pre_grid, backbone.embed_dim)
                        .permute(0, 3, 1, 2)
                    )
                else:
                    t_all = (
                        (F.normalize(tok_p.float(), dim=-1) * cln_p.unsqueeze(-1))
                        .reshape(tb.shape[0], pre_grid, pre_grid, backbone.embed_dim)
                        .permute(0, 3, 1, 2)
                    )
                n_t_all = int(t_all.shape[0])
                best_tiles = torch.full((np_cnt, n_t_all), -1e9, device=dev, dtype=torch.float32)
                for ks in pre_ks:
                    sim_all = (ker_banks[ks] @ _tile_columns(t_all, ks)).view(np_cnt, 8, n_t_all, -1)
                    best_tiles = torch.maximum(best_tiles, sim_all.amax(dim=(1, 3)).float())
                if all(ed_t - st_t == 2 for _, st_t, ed_t in pre_slices) and n_t_all == 2 * len(pre_slices):
                    batch_mat = best_tiles.view(np_cnt, len(pre_slices), 2).amax(dim=2)
                else:
                    batch_mat = torch.stack(
                        [best_tiles[:, st_t:ed_t].amax(dim=1) for _, st_t, ed_t in pre_slices],
                        dim=1,
                    )
                pre_scores[:, [item[0] for item in pre_slices]] = batch_mat.cpu().numpy()
                pre_tiles.clear()
                pre_slices.clear()
                del tb, tok_p, cln_p, t_all

            # Resize equal-sized windows together, preserving the per-image tile order.
            def _resize_pre():
                groups = defaultdict(list)
                for idx, tile in enumerate(pre_tiles):
                    groups[tile.shape[-2:]].append(idx)
                for shape, ids in groups.items():
                    batch = torch.cat([pre_tiles[k] for k in ids]).float()
                    resized = F.interpolate(batch, (pre_res, pre_res), mode="bilinear",
                                            align_corners=False, antialias=max(shape) > 2*pre_res)
                    for idx, tile in zip(ids, resized.split(1)):
                        pre_tiles[idx] = tile
                _flush_pre()

            for j in range(ni_cnt):
                s8_g = t0_get_s8_gpu(img_paths[j]) if t0_get_s8_gpu is not None else None
                if s8_g is not None and s8_g.numel() > 0:
                    ig = s8_g.to(dev, non_blocking=True)
                    if ig.ndim == 3:
                        ig = ig.unsqueeze(0) if ig.shape[0] == 3 else ig.permute(2, 0, 1).unsqueeze(0)
                    elif ig.ndim == 4 and ig.shape[1] != 3 and ig.shape[-1] == 3:
                        ig = ig.permute(0, 3, 1, 2)
                    hs8, ws8 = int(ig.shape[2]), int(ig.shape[3])
                else:
                    im_s8 = smalls8[j] if (has_s8_cpu and smalls8 is not None) else None
                    if im_s8 is None:
                        continue
                    if isinstance(im_s8, torch.Tensor):
                        if im_s8.numel() == 0:
                            continue
                        ig = im_s8.to(dev, non_blocking=True)
                        if ig.ndim == 3:
                            if ig.shape[0] == 3:
                                ig = ig.unsqueeze(0)
                            else:
                                ig = ig.permute(2, 0, 1).unsqueeze(0)
                        elif ig.ndim == 4 and ig.shape[1] != 3 and ig.shape[-1] == 3:
                            ig = ig.permute(0, 3, 1, 2)
                        hs8, ws8 = int(ig.shape[2]), int(ig.shape[3])
                    else:
                        if im_s8.size == 0:
                            continue
                        hs8, ws8 = im_s8.shape[:2]
                        ig = (
                            torch.from_numpy(im_s8 if im_s8.flags.c_contiguous else np.ascontiguousarray(im_s8))
                            .to(dev, non_blocking=True)
                            .permute(2, 0, 1)
                            .unsqueeze(0)
                            .float()
                        )
                st_t = len(pre_tiles)
                pre_boxes: list[tuple[int, int, int, int]] = []
                if hs8 > ws8:
                    ts = max(64.0, float(hs8) / 1.75, float(ws8))
                    ys = np.linspace(0.0, max(0.0, hs8 - ts), 2)
                    for y0 in ys:
                        iy0 = int(round(y0))
                        iy1 = min(hs8, int(round(y0 + ts)))
                        if iy1 > iy0:
                            pre_boxes.append((0, iy0, ws8, iy1))
                else:
                    ts = max(64.0, float(ws8) / 1.75, float(hs8))
                    xs = np.linspace(0.0, max(0.0, ws8 - ts), 2)
                    for x0 in xs:
                        ix0 = int(round(x0))
                        ix1 = min(ws8, int(round(x0 + ts)))
                        if ix1 > ix0:
                            pre_boxes.append((ix0, 0, ix1, hs8))
                pre_tiles.extend(ig[:, :, y0:y1, x0:x1] for x0, y0, x1, y1 in pre_boxes)
                del ig
                if len(pre_tiles) > st_t:
                    pre_slices.append((j, st_t, len(pre_tiles)))
                    if len(pre_slices) >= pre_bs:
                        _resize_pre()
            _resize_pre()
            sel_set: set[int] = set()
            ord_pre = np.argsort(-pre_scores, axis=1, kind="stable")
            k_use = min(ni_cnt, pre_k)
            for i in range(np_cnt):
                sel_set.update(int(x) for x in ord_pre[i, :k_use])
                if s0_cal is not None and i < s0_cal.shape[0] and s0_cal.shape[1] == ni_cnt:
                    ord_s0 = np.argsort(-s0_cal[i], kind="stable")
                    s0_k = max(0, int(os.environ.get("ZM_T2_S0_K", "48")))
                    sel_set.update(int(x) for x in ord_s0[: min(ni_cnt, s0_k)])
            if sel_set:
                scan_js = sorted(sel_set)
                log_fn(
                    f"[tier2-prescreen] {len(scan_js)}/{ni_cnt} imgs selected for {np_cnt} queries "
                    f"in {time.perf_counter() - t_pre:.1f}s"
                )

        batch_tiles: list[torch.Tensor] = []
        batch_slices: list[tuple[int, int, int, list[tuple[float, float, float, float]]]] = []
        rgb4_cache: dict[int, np.ndarray] = {}
        avail_mb_t2 = _detect_avail_mb()
        rgb4_cache_cap = 256 if (avail_mb_t2 >= 24576 and not use_gpu_s4) else (64 if not use_gpu_s4 else 128)
        smart_rr_res = os.environ.get("ZM_T2_RR_SMART_RES", "1").strip().lower() not in ("0", "false", "no", "off")
        coord_grids = {}
        for ks in ks_list:
            coords = torch.arange(grid_n - ks + 1, device=dev, dtype=torch.float32) + 0.5 * float(ks)
            yy, xx = torch.meshgrid(coords, coords, indexing="ij")
            coord_grids[ks] = (xx.reshape(1, -1), yy.reshape(1, -1))
        first_flushed = False

        def _flush_dense_batch() -> None:
            nonlocal first_flushed
            if not batch_slices:
                return
            t_batch = torch.cat(batch_tiles, dim=0)
            tok, cln = backbone.extract_dense(t_batch)
            if dev.type == "cuda" and tok.dtype == torch.float16:
                tok_all = (
                    (tok * cln.half().unsqueeze(-1))
                    .reshape(t_batch.shape[0], grid_n, grid_n, backbone.embed_dim)
                    .permute(0, 3, 1, 2)
                )
            else:
                tok_all = (
                    (F.normalize(tok.float(), dim=-1) * cln.unsqueeze(-1))
                    .reshape(t_batch.shape[0], grid_n, grid_n, backbone.embed_dim)
                    .permute(0, 3, 1, 2)
                )
            metas_gpu = torch.tensor([m for item in batch_slices for m in item[3]], device=dev, dtype=torch.float32)
            results = []
            tgrp_sz = 16 if high_vram_t2 else 4
            for count, st_t, ed_t in _tile_groups(batch_slices, tgrp_sz):
                results.append(
                    _dense_peaks(
                        tok_all[st_t:ed_t], metas_gpu[st_t:ed_t], count, ker_banks, coord_grids, max_peaks, cfg
                    )
                )
            ids = [item[0] for item in batch_slices]
            cpu_outs = [torch.cat(group, dim=1).to("cpu", non_blocking=True) for group in zip(*results)]
            if dev.type == "cuda":
                torch.cuda.current_stream(dev).synchronize()
            for dest, arr_t in zip((peaks_xy_s, peaks_score, peaks_view, image_snr), cpu_outs):
                dest[:, ids] = arr_t.numpy()
            cal_score[:, ids] = peaks_score[:, ids, 0, 0]
            raw_score[:, ids] = peaks_score[:, ids, 0, 1]
            batch_tiles.clear()
            batch_slices.clear()
            first_flushed = True
            del t_batch, tok, cln, tok_all

        def _append_tiles_from_gpu(j: int, img_g: torch.Tensor) -> None:
            h_orig, w_orig = dataset.images[j].height, dataset.images[j].width
            h4, w4 = int(img_g.shape[2]), int(img_g.shape[3])
            sx_orig = float(w_orig) / float(max(1, w4))
            sy_orig = float(h_orig) / float(max(1, h4))
            boxes: list[tuple[int, int, int, int]] = []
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
                        boxes.append((ix0, iy0, ix1, iy1))
                        metas.append(
                            (
                                ix0 * sx_orig,
                                iy0 * sy_orig,
                                float(ix1 - ix0) * sx_orig / float(grid_n),
                                float(iy1 - iy0) * sy_orig / float(grid_n),
                            )
                        )
            tiles = _batch_resize_tiles(img_g, boxes, tile_res)
            if not tiles:
                return
            st_t = len(batch_tiles)
            batch_tiles.extend(tiles)
            batch_slices.append((j, st_t, len(batch_tiles), metas))
            cur_lim = 16 if not first_flushed else img_bs
            if len(batch_slices) >= cur_lim:
                _flush_dense_batch()

        def _consume_scan_stream(j_iter: Sequence[int], src_iter) -> None:
            for j, (ig_cached, rgb4) in zip(j_iter, src_iter):
                if ig_cached is not None:
                    _append_tiles_from_gpu(j, ig_cached)
                else:
                    if rgb4 is None or rgb4.size == 0:
                        continue
                    if smart_rr_res and len(rgb4_cache) < rgb4_cache_cap:
                        rgb4_cache[j] = rgb4
                    img_g = (
                        torch.from_numpy(rgb4 if rgb4.flags.c_contiguous else np.ascontiguousarray(rgb4))
                        .to(dev, non_blocking=True)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .float()
                    )
                    _append_tiles_from_gpu(j, img_g)
                    del img_g

        if use_gpu_s4 and t0_decode_rgb4 is not None and t0_read_raw_cached is not None:
            t2_pin_holder = t0_get_pin() if t0_get_pin is not None else None
            t2_hdr_cache = t0_get_hdr() if t0_get_hdr is not None else None
            scan_gpu_need: list[int] = []
            for j in scan_js:
                hit_g = GPU_IMG_CACHE.get(img_paths[j], True, dev) if GPU_IMG_CACHE.enabled(dev) else None
                if hit_g is not None:
                    _append_tiles_from_gpu(j, hit_g[0])
                else:
                    scan_gpu_need.append(j)
            if scan_gpu_need:
                chunks = [scan_gpu_need[s : s + decode_bs] for s in range(0, len(scan_gpu_need), decode_bs)]
                with ThreadPoolExecutor(max_workers=io_w_t2) as pool:
                    raw_fut_chunks: list[list[object] | None] = [
                        [pool.submit(t0_read_raw_cached, img_paths[jj]) for jj in c_js]
                        for c_js in chunks[:2]
                    ]
                    for ci, c_js in enumerate(chunks):
                        if ci + 2 < len(chunks):
                            raw_fut_chunks.append(
                                [pool.submit(t0_read_raw_cached, img_paths[jj]) for jj in chunks[ci + 2]]
                            )
                        futs_ci = raw_fut_chunks[ci]
                        raw_fut_chunks[ci] = None
                        assert futs_ci is not None
                        raw_chunk = [f.result() for f in futs_ci]
                        c_paths = [img_paths[jj] for jj in c_js]
                        try:
                            gpu_b = t0_decode_rgb4(
                                raw_chunk, dev, hdr_cache=t2_hdr_cache, cache_keys=c_paths,
                                pin_holder=t2_pin_holder, return_gpu=True,
                            )
                        except torch.cuda.OutOfMemoryError:
                            gpu_b = None
                        del raw_chunk
                        fb_futs = {
                            li: pool.submit(_read_reduced, img_paths[c_js[li]], 4)
                            for li in range(len(c_js))
                            if gpu_b is None or li not in gpu_b.orig_idx_to_slot
                        }
                        gpu_s4_count += len(c_js) - len(fb_futs)
                        for li, j in enumerate(c_js):
                            img_g = gpu_b.get_gpu_nchw_f32(li) if gpu_b is not None else None
                            if img_g is None:
                                rgb4 = fb_futs[li].result()
                                if rgb4 is None or rgb4.size == 0:
                                    continue
                                if smart_rr_res and len(rgb4_cache) < rgb4_cache_cap:
                                    rgb4_cache[j] = rgb4
                                img_g = (
                                    torch.from_numpy(rgb4 if rgb4.flags.c_contiguous else np.ascontiguousarray(rgb4))
                                    .to(dev, non_blocking=True)
                                    .permute(2, 0, 1)
                                    .unsqueeze(0)
                                    .float()
                                )
                            _append_tiles_from_gpu(j, img_g)
                            del img_g
                        del gpu_b
        elif early_iter is not None:
            _consume_scan_stream(scan_js, early_iter)
        else:
            scan_paths = [img_paths[j] for j in scan_js]
            with ThreadPoolExecutor(max_workers=io_w_t2) as pool:
                _consume_scan_stream(scan_js, prefetch(pool, _load_t2_tile_src, scan_paths, ahead=ahead_t2))
        _flush_dense_batch()
        log_fn(f"[tier2-s4] gpu_decoded={gpu_s4_count}/{len(scan_js)} decode_bs={decode_bs}")
    finally:
        if early_pool is not None:
            early_pool.shutdown(wait=True)

    rr_k = min(ni_cnt, max(cfg.top_k + 16, 64))
    order_d = np.argsort(-cal_score, axis=1, kind="stable")
    jobs_1b: dict[int, list[tuple[int, int]]] = defaultdict(list)
    min_rank_1b: dict[int, int] = {}
    for i in range(np_cnt):
        for r in range(rr_k):
            j = int(order_d[i, r])
            if j not in min_rank_1b or r < min_rank_1b[j]:
                min_rank_1b[j] = r
            for p in range(min(2, max_peaks)):
                if float(peaks_xy_s[i, j, p, 2]) > 0.0:
                    jobs_1b[j].append((i, p))

    if jobs_1b:
        rr_imgs = sorted(jobs_1b.keys(), key=lambda idx: (-len(jobs_1b[idx]), idx))
        buf_crops: list[torch.Tensor] = []
        buf_meta: list[tuple[int, int, int]] = []
        crop_best = np.full((np_cnt, ni_cnt), -1e9, dtype=np.float32)

        def _load_rr_rois(j_idx: int) -> tuple[torch.Tensor | None, int, int, list[tuple[int, int, np.ndarray, int]]]:
            im_meta = dataset.images[j_idx]
            min_sw = min((float(peaks_xy_s[qi_r, j_idx, pk_r, 2]) for qi_r, pk_r in jobs_1b[j_idx]), default=0.0)
            want_half_rr = bool(
                (min_sw >= 336.0 or (smart_rr_res and min_rank_1b.get(j_idx, 0) >= 24))
                and im_meta.width >= 1024
                and im_meta.height >= 1024
            )
            if GPU_IMG_CACHE.enabled(dev):
                hit_rr = GPU_IMG_CACHE.get(im_meta.path, want_half_rr or (smart_rr_res and min_sw >= 672.0), dev)
                if hit_rr is not None:
                    return hit_rr[0], hit_rr[1], hit_rr[2], []
            if smart_rr_res and min_sw >= 672.0 and j_idx in rgb4_cache:
                rgb = rgb4_cache[j_idx]
                w_orig_j, h_orig_j = im_meta.width, im_meta.height
            elif want_half_rr:
                rgb, w_orig_j, h_orig_j = read_rgb_half(im_meta.path, im_meta.width, im_meta.height)
            else:
                rgb_f = read_rgb(im_meta.path)
                if rgb_f is None:
                    return None, 0, 0, []
                rgb, w_orig_j, h_orig_j = rgb_f, int(rgb_f.shape[1]), int(rgb_f.shape[0])
            if rgb is None or rgb.size == 0:
                return None, 0, 0, []
            h_i, w_i = rgb.shape[:2]
            sx_r = float(w_i) / float(max(1, w_orig_j))
            sy_r = float(h_i) / float(max(1, h_orig_j))
            s_r = 0.5 * (sx_r + sy_r)
            rois: list[tuple[int, int, np.ndarray, int]] = []
            for qi_r, pk_r in jobs_1b[j_idx]:
                cx, cy, sw = map(float, peaks_xy_s[qi_r, j_idx, pk_r])
                cx_l, cy_l, sw_l = cx * sx_r, cy * sy_r, sw * s_r
                s_i = max(64, min(max(h_i, w_i), int(round(sw_l))))
                x0 = max(0, min(max(0, w_i - s_i), int(round(cx_l - 0.5 * s_i))))
                y0 = max(0, min(max(0, h_i - s_i), int(round(cy_l - 0.5 * s_i))))
                roi = np.ascontiguousarray(rgb[y0 : min(h_i, y0 + s_i), x0 : min(w_i, x0 + s_i)])
                rois.append((qi_r, pk_r, roi, s_i))
            return None, w_orig_j, h_orig_j, rois

        ahead_rr = 64 if os.name != "nt" else 16
        rr_flush_bs = min(cfg.batch_size, 256 if high_vram_t2 else 128)
        q_crop_emb = encode_queries(backbone, patch_imgs, 168, cfg.batch_size).view(np_cnt, 8, -1)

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

        use_gpu_rr = bool(
            dev.type == "cuda"
            and os.environ.get("ZM_T2_GPU_RR", "1").strip().lower() not in ("0", "false", "no", "off")
            and t0_decode_mroi is not None
            and t0_read_raw_cached is not None
            and t0_get_gjpeg_k is not None
            and t0_get_gjpeg_k(dev) is not None
        )
        cpu_rr_imgs: list[int] = []
        if use_gpu_rr:
            rr_pin_holder = t0_get_pin() if t0_get_pin is not None else None
            rr_hdr_cache = t0_get_hdr() if t0_get_hdr is not None else None
            jpg_rr_imgs: list[int] = []
            for j in rr_imgs:
                im_m = dataset.images[j]
                p_j = im_m.path
                min_sw_j = min((float(peaks_xy_s[qi_r, j, pk_r, 2]) for qi_r, pk_r in jobs_1b[j]), default=0.0)
                want_h_j = bool(
                    (min_sw_j >= 336.0 or (smart_rr_res and min_rank_1b.get(j, 0) >= 24))
                    and im_m.width >= 1024
                    and im_m.height >= 1024
                )
                hit_g = (
                    GPU_IMG_CACHE.get(p_j, want_h_j or (smart_rr_res and min_sw_j >= 672.0), dev)
                    if GPU_IMG_CACHE.enabled(dev)
                    else None
                )
                if hit_g is not None:
                    ig_rr, w_orig_j, h_orig_j = hit_g
                    h_i, w_i = int(ig_rr.shape[2]), int(ig_rr.shape[3])
                    sx_r = float(w_i) / float(max(1, w_orig_j))
                    sy_r = float(h_i) / float(max(1, h_orig_j))
                    s_r = 0.5 * (sx_r + sy_r)
                    for qi_r, pk_r in jobs_1b[j]:
                        cx, cy, sw = map(float, peaks_xy_s[qi_r, j, pk_r])
                        cx_l, cy_l, sw_l = cx * sx_r, cy * sy_r, sw * s_r
                        s_i = max(64, min(max(h_i, w_i), int(round(sw_l))))
                        x0 = max(0, min(max(0, w_i - s_i), int(round(cx_l - 0.5 * s_i))))
                        y0 = max(0, min(max(0, h_i - s_i), int(round(cy_l - 0.5 * s_i))))
                        patch = ig_rr[:, :, y0 : min(h_i, y0 + s_i), x0 : min(w_i, x0 + s_i)].float()
                        patch = F.interpolate(
                            patch, (168, 168), mode="bilinear", align_corners=False, antialias=(s_i > 168)
                        ).clamp_(0.0, 255.0)
                        buf_crops.append(patch)
                        buf_meta.append((qi_r, j, pk_r))
                        if len(buf_crops) >= rr_flush_bs:
                            _flush_rr()
                elif (not is_rgb_cached(p_j)) and p_j.lower().endswith((".jpg", ".jpeg")):
                    jpg_rr_imgs.append(j)
                else:
                    cpu_rr_imgs.append(j)
            if jpg_rr_imgs:
                rr_gpu_bs = 64 if high_vram_t2 else 32
                with ThreadPoolExecutor(max_workers=io_w_t2) as pool:
                    for g0 in range(0, len(jpg_rr_imgs), rr_gpu_bs):
                        c_js = jpg_rr_imgs[g0 : g0 + rr_gpu_bs]
                        c_paths = [dataset.images[jj].path for jj in c_js]
                        raws_rr = list(pool.map(t0_read_raw_cached, c_paths))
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
                            m_boxes, m_assign = _merge_img_rois_t2(boxes_j)
                            roi_lists_rr.append(m_boxes)
                            for (qi_r, pk_r, x0, y0, x1, y1, s_i), l_rid in zip(specs_j, m_assign):
                                crop_specs.append((ci, l_rid, jj, qi_r, pk_r, x0, y0, x1, y1, s_i))
                        mb_rr = t0_decode_mroi(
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
                            if len(buf_crops) >= rr_flush_bs:
                                _flush_rr()
                        del mb_rr
        else:
            cpu_rr_imgs = rr_imgs

        if cpu_rr_imgs:
            with ThreadPoolExecutor(max_workers=io_w_t2) as pool:
                rr_stream = prefetch(pool, _load_rr_rois, cpu_rr_imgs, ahead=ahead_rr)
                for j, (ig_rr, w_orig_j, h_orig_j, rois) in zip(cpu_rr_imgs, rr_stream):
                    if ig_rr is not None:
                        h_i, w_i = int(ig_rr.shape[2]), int(ig_rr.shape[3])
                        sx_r = float(w_i) / float(max(1, w_orig_j))
                        sy_r = float(h_i) / float(max(1, h_orig_j))
                        s_r = 0.5 * (sx_r + sy_r)
                        for qi_r, pk_r in jobs_1b[j]:
                            cx, cy, sw = map(float, peaks_xy_s[qi_r, j, pk_r])
                            cx_l, cy_l, sw_l = cx * sx_r, cy * sy_r, sw * s_r
                            s_i = max(64, min(max(h_i, w_i), int(round(sw_l))))
                            x0 = max(0, min(max(0, w_i - s_i), int(round(cx_l - 0.5 * s_i))))
                            y0 = max(0, min(max(0, h_i - s_i), int(round(cy_l - 0.5 * s_i))))
                            patch = ig_rr[:, :, y0 : min(h_i, y0 + s_i), x0 : min(w_i, x0 + s_i)].float()
                            patch = F.interpolate(
                                patch, (168, 168), mode="bilinear", align_corners=False, antialias=(s_i > 168)
                            ).clamp_(0.0, 255.0)
                            buf_crops.append(patch)
                            buf_meta.append((qi_r, j, pk_r))
                            if len(buf_crops) >= rr_flush_bs:
                                _flush_rr()
                        continue
                    if not rois:
                        continue
                    for qi_r, pk_r, roi_np, s_i in rois:
                        patch = (
                            torch.from_numpy(roi_np)
                            .to(dev, non_blocking=True)
                            .permute(2, 0, 1)
                            .unsqueeze(0)
                            .float()
                        )
                        patch = F.interpolate(
                            patch, (168, 168), mode="bilinear", align_corners=False, antialias=(s_i > 168)
                        ).clamp_(0.0, 255.0)
                        buf_crops.append(patch)
                        buf_meta.append((qi_r, j, pk_r))
                        if len(buf_crops) >= rr_flush_bs:
                            _flush_rr()
        _flush_rr()
        rgb4_cache.clear()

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
