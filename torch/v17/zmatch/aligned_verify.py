from __future__ import annotations

from collections.abc import Sequence
import os

import numpy as np
import torch

from .backbone import DinoBackbone
from .geometry import dihedral_vec, prep_patch_tensor, warp_aligned_crop
from .types import AlignedResult, SimilarityTransform


class AlignedQueryBank:
    @torch.inference_mode()
    def __init__(
        self,
        backbone: DinoBackbone,
        patch_imgs: Sequence[np.ndarray | None],
        align_res: int,
        batch_size: int,
    ) -> None:
        self.align_res = int(align_res)
        self.gh = self.align_res // 14
        self.gw = self.align_res // 14
        device = backbone.device
        embed_dim = backbone.embed_dim
        num_patches = len(patch_imgs)

        if num_patches == 0:
            self.q_global = torch.empty((0, 2 * embed_dim), device=device, dtype=torch.float32)
            self.q_tokens = torch.empty(
                (0, self.gh, self.gw, embed_dim), device=device, dtype=torch.float16
            )
            self.q_clean = torch.empty((0, self.gh, self.gw), device=device, dtype=torch.float32)
            return

        step = max(1, min(int(batch_size), 64 if embed_dim >= 1024 else 128))
        globals_list: list[torch.Tensor] = []
        tokens_list: list[torch.Tensor] = []
        clean_list: list[torch.Tensor] = []

        for start in range(0, num_patches, step):
            chunk = patch_imgs[start : start + step]
            batch = torch.cat(
                [prep_patch_tensor(img, self.align_res, device) for img in chunk],
                dim=0,
            )
            g, tok, cln = backbone.extract_global_and_dense(batch)
            b = g.shape[0]
            globals_list.append(g.float())
            tokens_list.append(tok.half().reshape(b, self.gh, self.gw, embed_dim))
            clean_list.append(cln.float().reshape(b, self.gh, self.gw))

        self.q_global = torch.cat(globals_list, dim=0).contiguous()
        self.q_tokens = torch.cat(tokens_list, dim=0).contiguous()
        self.q_clean = torch.cat(clean_list, dim=0).contiguous()

    def to_device(self, device: torch.device) -> None:
        self.q_global = self.q_global.to(device=device, non_blocking=True)
        self.q_tokens = self.q_tokens.to(device=device, non_blocking=True)
        self.q_clean = self.q_clean.to(device=device, non_blocking=True)

    def subset(self, indices: Sequence[int]) -> AlignedQueryBank:
        obj = AlignedQueryBank.__new__(AlignedQueryBank)
        obj.align_res = self.align_res
        obj.gh = self.gh
        obj.gw = self.gw
        idx_t = torch.tensor(list(indices), device=self.q_global.device, dtype=torch.long)
        obj.q_global = self.q_global.index_select(0, idx_t).contiguous()
        obj.q_tokens = self.q_tokens.index_select(0, idx_t).contiguous()
        obj.q_clean = self.q_clean.index_select(0, idx_t).contiguous()
        return obj


def _refine_shift_5x5(
    q_tok: torch.Tensor,
    q_cln: torch.Tensor,
    c_tok: torch.Tensor,
    c_cln: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, gh, gw, _ = q_tok.shape
    device = q_tok.device
    if B == 0:
        empty = torch.empty((0,), device=device, dtype=torch.float32)
        return empty, empty, empty, empty, empty

    corr_grid = torch.full((B, 5, 5), -1.0, device=device, dtype=torch.float32)
    local_map = torch.full((B, gh, gw), -1.0, device=device, dtype=torch.float32)

    for dy in (-2, -1, 0, 1, 2):
        qy0 = max(0, -dy)
        qy1 = min(gh, gh - dy)
        if qy1 <= qy0:
            continue
        cy0 = qy0 + dy
        cy1 = qy1 + dy
        for dx in (-2, -1, 0, 1, 2):
            qx0 = max(0, -dx)
            qx1 = min(gw, gw - dx)
            if qx1 <= qx0:
                continue
            cx0 = qx0 + dx
            cx1 = qx1 + dx

            cos = (q_tok[:, qy0:qy1, qx0:qx1] * c_tok[:, cy0:cy1, cx0:cx1]).sum(
                dim=-1, dtype=torch.float32
            )
            w = q_cln[:, qy0:qy1, qx0:qx1] * c_cln[:, cy0:cy1, cx0:cx1]
            w_sum = w.sum(dim=(1, 2))
            corr = torch.where(
                w_sum > 1e-6,
                (cos * w).sum(dim=(1, 2)) / w_sum.clamp(min=1e-6),
                cos.mean(dim=(1, 2)),
            )
            corr_grid[:, dy + 2, dx + 2] = corr

            if abs(dy) <= 1 and abs(dx) <= 1:
                cos_local = torch.where(
                    c_cln[:, cy0:cy1, cx0:cx1] >= 0.25,
                    cos,
                    torch.full_like(cos, -1.0),
                )
                local_map[:, qy0:qy1, qx0:qx1] = torch.maximum(
                    local_map[:, qy0:qy1, qx0:qx1], cos_local
                )

    diag_sim = corr_grid[:, 2, 2]
    q_sum = q_cln.sum(dim=(1, 2))
    local_sim = torch.where(
        q_sum > 1e-6,
        (local_map * q_cln).sum(dim=(1, 2)) / q_sum.clamp(min=1e-6),
        local_map.mean(dim=(1, 2)),
    )

    best_corr, best_flat = corr_grid.reshape(B, 25).max(dim=1)
    py = torch.div(best_flat, 5, rounding_mode="floor")
    px = best_flat % 5
    gain = best_corr - diag_sim

    b_idx = torch.arange(B, device=device)

    in_y = (py >= 1) & (py <= 3)
    py_s = py.clamp(1, 3)
    vy_m = corr_grid[b_idx, py_s - 1, px]
    vy_0 = corr_grid[b_idx, py_s, px]
    vy_p = corr_grid[b_idx, py_s + 1, px]
    denom_y = vy_m - 2.0 * vy_0 + vy_p
    ok_y = in_y & (denom_y < 0.0) & (denom_y.abs() >= 1e-5)
    safe_dy = torch.where(ok_y, denom_y, torch.ones_like(denom_y))
    delta_y = torch.where(
        ok_y,
        (0.5 * (vy_m - vy_p) / safe_dy).clamp(-0.5, 0.5),
        torch.zeros_like(denom_y),
    )

    in_x = (px >= 1) & (px <= 3)
    px_s = px.clamp(1, 3)
    vx_m = corr_grid[b_idx, py, px_s - 1]
    vx_0 = corr_grid[b_idx, py, px_s]
    vx_p = corr_grid[b_idx, py, px_s + 1]
    denom_x = vx_m - 2.0 * vx_0 + vx_p
    ok_x = in_x & (denom_x < 0.0) & (denom_x.abs() >= 1e-5)
    safe_dx = torch.where(ok_x, denom_x, torch.ones_like(denom_x))
    delta_x = torch.where(
        ok_x,
        (0.5 * (vx_m - vx_p) / safe_dx).clamp(-0.5, 0.5),
        torch.zeros_like(denom_x),
    )

    shift_x = (px.float() - 2.0) + delta_x
    shift_y = (py.float() - 2.0) + delta_y
    return diag_sim, local_sim, shift_x, shift_y, gain


@torch.inference_mode()
def verify_aligned_crop_batch(
    backbone: DinoBackbone,
    qbank: AlignedQueryBank,
    batch: torch.Tensor,
    q_indices: Sequence[int],
    tfs: Sequence[SimilarityTransform],
    mask_ratios: Sequence[float],
    backbone2: DinoBackbone | None = None,
    qbank2: AlignedQueryBank | None = None,
    use_b2_mask: Sequence[bool] | None = None,
    ranks: Sequence[int] | None = None,
) -> list[AlignedResult]:
    b = len(q_indices)
    if b == 0:
        return []
    device = backbone.device
    c_glob, c_tok_flat, c_cln_flat = backbone.extract_global_and_dense(batch)
    c_tok = c_tok_flat.reshape(b, qbank.gh, qbank.gw, -1)
    c_cln = c_cln_flat.reshape(b, qbank.gh, qbank.gw)

    q_idx_t = torch.tensor(q_indices, device=device, dtype=torch.long)
    q_g = qbank.q_global[q_idx_t]
    q_t = qbank.q_tokens[q_idx_t]
    q_c = qbank.q_clean[q_idx_t]

    global_sim = (q_g * c_glob).sum(dim=-1)
    diag_sim, local_sim, shift_x, shift_y, gain = _refine_shift_5x5(
        q_t, q_c, c_tok, c_cln
    )

    if backbone2 is not None and qbank2 is not None:
        if use_b2_mask is None:
            c2_glob, c2_tok_flat, c2_cln_flat = backbone2.extract_global_and_dense(batch)
            c2_tok = c2_tok_flat.reshape(b, qbank2.gh, qbank2.gw, -1)
            c2_cln = c2_cln_flat.reshape(b, qbank2.gh, qbank2.gw)
            g2 = (qbank2.q_global[q_idx_t] * c2_glob).sum(dim=-1)
            d2, l2, _, _, _ = _refine_shift_5x5(
                qbank2.q_tokens[q_idx_t], qbank2.q_clean[q_idx_t], c2_tok, c2_cln
            )
            global_sim = 0.55 * global_sim + 0.45 * g2
            diag_sim = 0.55 * diag_sim + 0.45 * d2
            local_sim = 0.55 * local_sim + 0.45 * l2
        else:
            vitb_comp = (0.40 * global_sim + 0.40 * local_sim + 0.20 * diag_sim).cpu().tolist()
            b2_thr = float(os.environ.get("ZM_S2A_B2_THR", "0.48"))
            b2_pos = [k for k in range(b) if (use_b2_mask[k] or vitb_comp[k] >= b2_thr)
                      and (ranks is None or ranks[k] < 2 or vitb_comp[k] >= 0.45)]
            if b2_pos:
                pos_t = torch.tensor(b2_pos, device=device, dtype=torch.long)
                q2_idx = q_idx_t[pos_t]
                c2_glob, c2_tok_flat, c2_cln_flat = backbone2.extract_global_and_dense(batch[pos_t])
                nb2 = len(b2_pos)
                c2_tok = c2_tok_flat.reshape(nb2, qbank2.gh, qbank2.gw, -1)
                c2_cln = c2_cln_flat.reshape(nb2, qbank2.gh, qbank2.gw)
                g2 = (qbank2.q_global[q2_idx] * c2_glob).sum(dim=-1)
                d2, l2, _, _, _ = _refine_shift_5x5(
                    qbank2.q_tokens[q2_idx], qbank2.q_clean[q2_idx], c2_tok, c2_cln
                )
                global_sim = global_sim.clone()
                diag_sim = diag_sim.clone()
                local_sim = local_sim.clone()
                global_sim[pos_t] = 0.55 * global_sim[pos_t] + 0.45 * g2
                diag_sim[pos_t] = 0.55 * diag_sim[pos_t] + 0.45 * d2
                local_sim[pos_t] = 0.55 * local_sim[pos_t] + 0.45 * l2

    g_list, d_list, l_list, sx_list, sy_list, gn_list = (
        torch.stack((global_sim, diag_sim, local_sim, shift_x, shift_y, gain))
        .cpu()
        .tolist()
    )

    out: list[AlignedResult] = []
    for k, tf in enumerate(tfs):
        mratio = mask_ratios[k]
        lsim = float(l_list[k])
        sx = float(sx_list[k])
        sy = float(sy_list[k])
        gn = float(gn_list[k])

        if (
            mratio >= 0.60
            and lsim >= 0.42
            and gn >= 0.015
            and max(abs(sx), abs(sy)) <= 1.8
        ):
            u_c = sx / float(qbank.gw)
            v_c = sy / float(qbank.gh)
            u_v, v_v = dihedral_vec(u_c, v_c, tf.view_idx)
            dx_gal = tf.a * u_v - tf.b * v_v
            dy_gal = tf.b * u_v + tf.a * v_v
            refined_center: tuple[float, float] | None = (
                float(tf.cx + dx_gal),
                float(tf.cy + dy_gal),
            )
        else:
            refined_center = None

        out.append(
            AlignedResult(
                global_sim=float(g_list[k]),
                local_sim=lsim,
                diag_sim=float(d_list[k]),
                mask_ratio=float(mratio),
                refined_center=refined_center,
            )
        )
    return out


@torch.inference_mode()
def verify_aligned_for_image(
    backbone: DinoBackbone,
    qbank: AlignedQueryBank,
    img_gpu: torch.Tensor,
    items: Sequence[tuple[int, SimilarityTransform]],
    batch_size: int = 32,
    backbone2: DinoBackbone | None = None,
    qbank2: AlignedQueryBank | None = None,
) -> dict[int, AlignedResult]:
    if not items:
        return {}

    step = max(1, int(batch_size))
    out: dict[int, AlignedResult] = {}

    for start in range(0, len(items), step):
        chunk = items[start : start + step]
        crops: list[torch.Tensor] = []
        mask_ratios: list[float] = []
        q_indices: list[int] = []
        tfs: list[SimilarityTransform] = []
        for query_idx, tf in chunk:
            crop, mratio = warp_aligned_crop(img_gpu, tf, qbank.align_res)
            crops.append(crop)
            mask_ratios.append(mratio)
            q_indices.append(query_idx)
            tfs.append(tf)

        batch = torch.cat(crops, dim=0)
        res_list = verify_aligned_crop_batch(
            backbone, qbank, batch, q_indices, tfs, mask_ratios, backbone2=backbone2, qbank2=qbank2
        )
        for query_idx, res in zip(q_indices, res_list):
            prev = out.get(query_idx)
            if prev is None or res.composite_score() > prev.composite_score():
                out[query_idx] = res

    return out
