from __future__ import annotations

from collections.abc import Sequence
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import dihedral_vec, prep_patch_tensor, warp_aligned_crop
from .local_geo import _solve_local_geometry
from .types import LocalGeoResult, SimilarityTransform
from .warp_verify import extract_canonical_corrs, fit_canonical_similarity


def _batched_cg_solve(A: torch.Tensor, B_rhs: torch.Tensor, max_iter: int = 28) -> torch.Tensor:
    x = torch.zeros_like(B_rhs)
    r = B_rhs.clone()
    p = r.clone()
    rs_old = (r * r).sum(dim=1, keepdim=True)
    for it in range(max_iter):
        Ap = torch.bmm(A, p)
        denom = (p * Ap).sum(dim=1, keepdim=True).clamp(min=1e-12)
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = (r * r).sum(dim=1, keepdim=True)
        if (it & 3) == 3 and float(rs_new.max().item()) < 1e-8:
            break
        beta = rs_new / rs_old.clamp(min=1e-12)
        p = r + beta * p
        rs_old = rs_new
    return x


class VGG19BN40(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg: list[int | str] = [
            64, 64, "M",
            128, 128, "M",
            256, 256, 256, 256, "M",
            512, 512, 512, 512, "M",
        ]
        layers: list[nn.Module] = []
        in_c = 3
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                out_c = int(v)
                layers.append(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1))
                layers.append(nn.BatchNorm2d(out_c))
                layers.append(nn.ReLU(inplace=True))
                in_c = out_c
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        feats: dict[int, torch.Tensor] = {}
        scale = 1
        for layer in self.layers:
            if isinstance(layer, nn.MaxPool2d):
                feats[scale] = x
                scale *= 2
            x = layer(x)
        return feats


class CNNandDinov2Encoder(nn.Module):
    def __init__(self, models_dir: str, dinov2_ckpt: str) -> None:
        super().__init__()
        if models_dir not in sys.path:
            sys.path.insert(0, models_dir)
        from dinov2.models.vision_transformer import vit_large

        vit = vit_large(
            img_size=518,
            patch_size=14,
            init_values=1.0,
            ffn_layer="mlp",
            block_chunks=0,
        ).eval()
        sd = torch.load(dinov2_ckpt, map_location="cpu", weights_only=True)
        vit.load_state_dict(sd, strict=True)
        self.cnn = VGG19BN40()
        self.dinov2_vitl14 = [vit]

    def to_device(self, device: torch.device, use_half: bool) -> None:
        vit = self.dinov2_vitl14[0].to(device=device).eval()
        if use_half:
            vit = vit.half()
        self.dinov2_vitl14[0] = vit

    def forward(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        B, _, H, W = x.shape
        feats = self.cnn(x)
        vit = self.dinov2_vitl14[0]
        v_dtype = next(vit.parameters()).dtype
        with torch.inference_mode():
            out = vit.forward_features(x.to(dtype=v_dtype))
            f16 = out["x_norm_patchtokens"].permute(0, 2, 1).reshape(B, 1024, H // 14, W // 14)
        feats[16] = f16
        return feats


def _local_correlation_native(
    feature0: torch.Tensor,
    feature1: torch.Tensor,
    local_radius: int,
    warp: torch.Tensor,
) -> torch.Tensor:
    r = local_radius
    K = (2 * r + 1) ** 2
    B, c, h, w = feature0.shape
    _, _, h2, w2 = feature1.shape
    device = feature0.device
    dtype = feature0.dtype
    w_perm = warp.permute(0, 2, 3, 1)
    gy, gx = torch.meshgrid(
        torch.linspace(-2.0 * r / h2, 2.0 * r / h2, 2 * r + 1, device=device, dtype=w_perm.dtype),
        torch.linspace(-2.0 * r / w2, 2.0 * r / w2, 2 * r + 1, device=device, dtype=w_perm.dtype),
        indexing="ij",
    )
    local_win = torch.stack((gx, gy), dim=-1).reshape(1, 1, 1, K, 2)
    coords = (w_perm[:, :, :, None, :] + local_win).reshape(B, h, w * K, 2)
    sampled = F.grid_sample(
        feature1, coords.to(dtype=feature1.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
    )
    sampled = sampled.reshape(B, c, h, w, K)
    corr = ((feature0.unsqueeze(-1) / math.sqrt(c)) * sampled).sum(dim=1)
    return corr.permute(0, 3, 1, 2).to(dtype=dtype)


class ConvRefiner(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int = 3,
        kernel_size: int = 5,
        hidden_blocks: int = 8,
        displacement_emb_dim: int = 64,
        local_corr_radius: int | None = None,
    ) -> None:
        super().__init__()
        self.block1 = self._make_block(in_dim, hidden_dim, kernel_size)
        self.hidden_blocks = nn.Sequential(
            *[self._make_block(hidden_dim, hidden_dim, kernel_size) for _ in range(hidden_blocks)]
        )
        self.out_conv = nn.Conv2d(hidden_dim, out_dim, 1, 1, 0)
        self.disp_emb = nn.Conv2d(2, displacement_emb_dim, 1, 1, 0)
        self.local_corr_radius = local_corr_radius

    def _make_block(self, in_dim: int, out_dim: int, kernel_size: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size, stride=1, padding=kernel_size // 2, groups=in_dim, bias=True),
            nn.BatchNorm2d(out_dim, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, 1, 1, 0),
        )

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, warp: torch.Tensor, scale_factor: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, hs, ws = x.shape
        x_hat = F.grid_sample(
            y, warp.permute(0, 2, 3, 1).to(dtype=y.dtype), mode="bilinear", align_corners=False
        )
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0 + 1.0 / hs, 1.0 - 1.0 / hs, hs, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0 + 1.0 / ws, 1.0 - 1.0 / ws, ws, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        im_a_coords = torch.stack((gx, gy), dim=0)[None].expand(b, 2, hs, ws)
        in_disp = warp.to(dtype=x.dtype) - im_a_coords
        emb_disp = self.disp_emb((40.0 / 32.0) * scale_factor * in_disp)
        if self.local_corr_radius:
            lcorr = _local_correlation_native(x, y, self.local_corr_radius, warp)
            d = torch.cat((x, x_hat, emb_disp, lcorr), dim=1)
        else:
            d = torch.cat((x, x_hat, emb_disp), dim=1)
        d = self.block1(d)
        d = self.hidden_blocks(d)
        out = self.out_conv(d).float()
        return out[:, :-1], out[:, -1:]


class CosKernel(nn.Module):
    def __init__(self, T: float = 0.2) -> None:
        super().__init__()
        self.T = float(T)

    def forward(self, x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        c = torch.einsum("bnd,bmd->bnm", x, y) / (
            x.norm(dim=-1, keepdim=True) * y.norm(dim=-1).unsqueeze(1) + eps
        )
        return ((c - 1.0) / self.T).exp()


class GPNoCusolver(nn.Module):
    def __init__(self, gp_dim: int = 512, T: float = 0.2, sigma_noise: float = 0.1) -> None:
        super().__init__()
        self.K = CosKernel(T=T)
        self.sigma_noise = float(sigma_noise)
        self.pos_conv = nn.Conv2d(2, gp_dim, 1, 1)
        self.dim = gp_dim

    def prepare_y(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h2, w2 = y.shape
        device = y.device
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0 + 1.0 / h2, 1.0 - 1.0 / h2, h2, device=device, dtype=torch.float32),
            torch.linspace(-1.0 + 1.0 / w2, 1.0 - 1.0 / w2, w2, device=device, dtype=torch.float32),
            indexing="ij",
        )
        coords = torch.stack((gx, gy), dim=0)[None].expand(b, 2, h2, w2)
        f_map = torch.cos(8.0 * math.pi * self.pos_conv(coords.to(dtype=self.pos_conv.weight.dtype)).float())
        f = f_map.permute(0, 2, 3, 1).reshape(b, h2 * w2, self.dim)
        yf = y.float().permute(0, 2, 3, 1).reshape(b, h2 * w2, -1)
        K_yy = self.K(yf, yf)
        A = K_yy + self.sigma_noise * torch.eye(h2 * w2, device=device, dtype=torch.float32)[None]
        pos_emb = _batched_cg_solve(A, f, max_iter=28)
        return yf, pos_emb

    def query_x(self, x: torch.Tensor, yf: torch.Tensor, pos_emb: torch.Tensor) -> torch.Tensor:
        b, _, h1, w1 = x.shape
        xf = x.float().permute(0, 2, 3, 1).reshape(b, h1 * w1, -1)
        K_xy = self.K(xf, yf)
        mu_x = torch.bmm(K_xy, pos_emb)
        return mu_x.permute(0, 2, 1).reshape(b, self.dim, h1, w1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        yf, pos_emb = self.prepare_y(y)
        return self.query_x(x, yf, pos_emb)


class TransformerDecoderNet(nn.Module):
    def __init__(self, models_dir: str, hidden_dim: int = 1024, out_dim: int = 4097) -> None:
        super().__init__()
        if models_dir not in sys.path:
            sys.path.insert(0, models_dir)
        from dinov2.layers.attention import MemEffAttention
        from dinov2.layers.block import Block

        self.blocks = nn.Sequential(*[Block(hidden_dim, 8, attn_class=MemEffAttention) for _ in range(5)])
        self.to_out = nn.Linear(hidden_dim, out_dim)
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

    def forward(self, gp_posterior: torch.Tensor, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat((gp_posterior.to(dtype=features.dtype), features), dim=1)
        B, C, H, W = x.shape
        tokens = x.reshape(B, C, H * W).permute(0, 2, 1)
        z = self.blocks(tokens)
        out = self.to_out(z).permute(0, 2, 1).reshape(B, self.out_dim, H, W)
        return out[:, :-1], out[:, -1:]


def _cls_to_flow_refine(cls_logits: torch.Tensor) -> torch.Tensor:
    C = cls_logits.shape[1]
    device = cls_logits.device
    res = round(math.sqrt(C))
    gy, gx = torch.meshgrid(
        torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=device, dtype=torch.float32),
        torch.linspace(-1.0 + 1.0 / res, 1.0 - 1.0 / res, res, device=device, dtype=torch.float32),
        indexing="ij",
    )
    G = torch.stack((gx, gy), dim=-1).reshape(C, 2)
    probs = cls_logits.float().softmax(dim=1)
    mode = probs.argmax(dim=1)
    index = torch.stack((mode - 1, mode, mode + 1, mode - res, mode + res), dim=1).clamp(0, C - 1).long()
    nb = torch.gather(probs, dim=1, index=index)[..., None]
    flow = (
        nb[:, 0] * G[index[:, 0]]
        + nb[:, 1] * G[index[:, 1]]
        + nb[:, 2] * G[index[:, 2]]
        + nb[:, 3] * G[index[:, 3]]
        + nb[:, 4] * G[index[:, 4]]
    )
    tot = nb.sum(dim=1).clamp(min=1e-8)
    return (flow / tot).permute(0, 3, 1, 2)


class RoMaDecoder(nn.Module):
    def __init__(self, models_dir: str) -> None:
        super().__init__()
        self.embedding_decoder = TransformerDecoderNet(models_dir, hidden_dim=1024, out_dim=64 * 64 + 1)
        self.gps = nn.ModuleDict({"16": GPNoCusolver(gp_dim=512, T=0.2, sigma_noise=0.1)})
        self.proj = nn.ModuleDict(
            {
                "16": nn.Sequential(nn.Conv2d(1024, 512, 1, 1), nn.BatchNorm2d(512)),
                "8": nn.Sequential(nn.Conv2d(512, 512, 1, 1), nn.BatchNorm2d(512)),
                "4": nn.Sequential(nn.Conv2d(256, 256, 1, 1), nn.BatchNorm2d(256)),
                "2": nn.Sequential(nn.Conv2d(128, 64, 1, 1), nn.BatchNorm2d(64)),
                "1": nn.Sequential(nn.Conv2d(64, 9, 1, 1), nn.BatchNorm2d(9)),
            }
        )
        self.conv_refiner = nn.ModuleDict(
            {
                "16": ConvRefiner(2 * 512 + 128 + 15 * 15, 2 * 512 + 128 + 15 * 15, 3, 5, 8, 128, 7),
                "8": ConvRefiner(2 * 512 + 64 + 7 * 7, 2 * 512 + 64 + 7 * 7, 3, 5, 8, 64, 3),
                "4": ConvRefiner(2 * 256 + 32 + 5 * 5, 2 * 256 + 32 + 5 * 5, 3, 5, 8, 32, 2),
                "2": ConvRefiner(2 * 64 + 16, 128 + 16, 3, 5, 8, 16, None),
                "1": ConvRefiner(2 * 9 + 6, 24, 3, 5, 8, 6, None),
            }
        )
        self.scales = ("16", "8", "4", "2", "1")
        self.refine_init = 4.0

    def coarse_16(
        self,
        f1_16_proj: torch.Tensor,
        gp_yf: torch.Tensor,
        gp_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gp_post = self.gps["16"].query_x(f1_16_proj, gp_yf, gp_pos)
        return self.embedding_decoder(gp_post, f1_16_proj)

    def refine_from_16(
        self,
        f1_16_proj: torch.Tensor,
        f2_16_proj: torch.Tensor,
        gm_cls: torch.Tensor,
        cert_c: torch.Tensor,
        f1_cnn: dict[int, torch.Tensor],
        f2_cnn: dict[int, torch.Tensor],
        hb: int,
        wb: int,
        stop_scale: str = "4",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flow = _cls_to_flow_refine(gm_cls)
        certainty = cert_c.float()
        d_flow, d_cert = self.conv_refiner["16"](f1_16_proj, f2_16_proj, flow, scale_factor=1.0)
        disp = 16 * torch.stack(
            (d_flow[:, 0].float() / (self.refine_init * wb), d_flow[:, 1].float() / (self.refine_init * hb)),
            dim=1,
        )
        flow = flow + disp
        certainty = certainty + d_cert.float()
        if stop_scale == "16":
            return flow, certainty[:, 0].sigmoid()
        for sc_str in self.scales[1:]:
            ins = int(sc_str)
            flow = F.interpolate(flow, size=f1_cnn[ins].shape[-2:], mode="bilinear", align_corners=False)
            certainty = F.interpolate(certainty, size=f1_cnn[ins].shape[-2:], mode="bilinear", align_corners=False)
            f1_s = self.proj[sc_str](f1_cnn[ins])
            f2_s = self.proj[sc_str](f2_cnn[ins])
            d_flow, d_cert = self.conv_refiner[sc_str](f1_s, f2_s, flow, scale_factor=1.0)
            disp = ins * torch.stack(
                (d_flow[:, 0].float() / (self.refine_init * wb), d_flow[:, 1].float() / (self.refine_init * hb)),
                dim=1,
            )
            flow = flow + disp
            certainty = certainty + d_cert.float()
            if sc_str == stop_scale:
                break
        return flow, certainty[:, 0].sigmoid()

    def forward(
        self,
        f1: dict[int, torch.Tensor],
        f2: dict[int, torch.Tensor],
        q_hw: tuple[int, int],
        stop_scale: str = "4",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hb, wb = f2[1].shape[-2:]
        f1_16_proj = self.proj["16"](f1[16])
        f2_16_proj = self.proj["16"](f2[16])
        gp_yf, gp_pos = self.gps["16"].prepare_y(f2_16_proj)
        gm_cls, cert_c = self.coarse_16(f1_16_proj, gp_yf, gp_pos)
        return self.refine_from_16(
            f1_16_proj, f2_16_proj, gm_cls, cert_c, f1, f2, hb, wb, stop_scale=stop_scale
        )


class PureRoMaNet(nn.Module):
    def __init__(self, models_dir: str, dinov2_ckpt: str) -> None:
        super().__init__()
        self.encoder = CNNandDinov2Encoder(models_dir, dinov2_ckpt)
        self.decoder = RoMaDecoder(models_dir)


class RoMaQueryBank:
    def __init__(
        self,
        q_norm_views: torch.Tensor,
        q_dino16_views: torch.Tensor,
        q_res: int,
    ) -> None:
        self.q_norm_views = q_norm_views
        self.q_dino16_views = q_dino16_views
        self.q_res = q_res


class RoMaMatcher:
    def __init__(
        self,
        models_dir: str,
        roma_ckpt: str,
        dinov2_ckpt: str,
        device: torch.device,
        q_res: int = 224,
        search_res: int = 336,
        context_mult: float = 2.4,
        stop_scale: str = "4",
        cert_thr: float = 0.45,
    ) -> None:
        self.device = device
        self.q_res = max(112, round(int(q_res) / 14) * 14)
        self.search_res = max(112, round(int(search_res) / 14) * 14)
        self.context_mult = float(context_mult)
        self.stop_scale = stop_scale
        self.cert_thr = float(cert_thr)
        self.use_half = device.type == "cuda"

        net = PureRoMaNet(models_dir, dinov2_ckpt)
        sd = torch.load(roma_ckpt, map_location="cpu", weights_only=True)
        net.load_state_dict(sd, strict=True)
        net = net.to(device=device).eval()
        if self.use_half:
            net = net.half()
        net.encoder.to_device(device, self.use_half)
        self.net = net

        self.mean = (
            torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
        )
        self.std = (
            torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
        )

    @classmethod
    def try_load(
        cls,
        models_dir: str,
        device: torch.device,
        q_res: int = 224,
        search_res: int = 336,
    ) -> RoMaMatcher | None:
        roma_override = os.environ.get("ZM_ROMA_CKPT")
        roma_names = (roma_override,) if roma_override else ("roma_outdoor_fp16.pth", "roma_outdoor.pth")
        roma_path = None
        for name in roma_names:
            p = name if os.path.isabs(name) else os.path.join(models_dir, name)
            if os.path.isfile(p):
                roma_path = p
                break
        dino_path = None
        for name in ("dinov2_vitl14_fp16.pth", "dinov2_vitl14_pretrain.pth"):
            p = os.path.join(models_dir, name)
            if os.path.isfile(p):
                dino_path = p
                break
        if roma_path is None or dino_path is None:
            return None
        return cls(models_dir, roma_path, dino_path, device, q_res=q_res, search_res=search_res)

    def _norm(self, x_0_255: torch.Tensor) -> torch.Tensor:
        out = (x_0_255.float() - self.mean) / self.std
        return out.half() if self.use_half else out

    @torch.inference_mode()
    def encode_queries(self, patch_imgs: Sequence[np.ndarray | None], batch_size: int = 32) -> RoMaQueryBank:
        n = len(patch_imgs)
        dtype = torch.float16 if self.use_half else torch.float32
        gh = self.q_res // 14
        use_rot8 = os.environ.get("ZM_ROMA_ROT8", "1").strip() in ("1", "true", "True")
        n_views = 8 if use_rot8 else 5
        if n == 0:
            return RoMaQueryBank(
                torch.empty((0, n_views, 3, self.q_res, self.q_res), dtype=dtype),
                torch.empty((0, n_views, 1024, gh, gh), dtype=dtype),
                self.q_res,
            )

        vit = self.net.encoder.dinov2_vitl14[0]
        v_dtype = next(vit.parameters()).dtype
        qn_list: list[torch.Tensor] = []
        qd_list: list[torch.Tensor] = []
        step = max(1, int(batch_size))
        for start in range(0, n, step):
            chunk = patch_imgs[start : start + step]
            batch = torch.cat([prep_patch_tensor(img, self.q_res, self.device) for img in chunk], dim=0)
            norm = self._norm(batch)
            if use_rot8:
                nf = norm.flip(-1)
                views = (
                    norm,
                    nf,
                    torch.rot90(norm, 1, (-2, -1)),
                    torch.rot90(norm, 2, (-2, -1)),
                    torch.rot90(norm, 3, (-2, -1)),
                    torch.rot90(nf, 1, (-2, -1)),
                    torch.rot90(nf, 2, (-2, -1)),
                    torch.rot90(nf, 3, (-2, -1)),
                )
            else:
                views = (
                    norm,
                    norm.flip(-1),
                    torch.rot90(norm, 1, (-2, -1)),
                    torch.rot90(norm, 2, (-2, -1)),
                    torch.rot90(norm, 3, (-2, -1)),
                )
            vn, vd = [], []
            for gv in views:
                out = vit.forward_features(gv.to(dtype=v_dtype))
                f16 = out["x_norm_patchtokens"].permute(0, 2, 1).reshape(gv.shape[0], 1024, gh, gh)
                vn.append(gv.cpu())
                vd.append(f16.to(dtype=dtype).cpu())
            qn_list.append(torch.stack(vn, dim=1))
            qd_list.append(torch.stack(vd, dim=1))

        return RoMaQueryBank(
            q_norm_views=torch.cat(qn_list, dim=0).contiguous(),
            q_dino16_views=torch.cat(qd_list, dim=0).contiguous(),
            q_res=self.q_res,
        )

    def _decode_flow_batch(
        self,
        flow_np: np.ndarray,
        cert_np: np.ndarray,
        wide_tfs: Sequence[SimilarityTransform],
        max_pts: int = 400,
        q_view_idx: int = 0,
    ) -> list[LocalGeoResult]:
        _, _, H0, W0 = flow_np.shape
        xs0 = (np.arange(W0, dtype=np.float32) + 0.5) * (float(self.q_res) / float(W0))
        ys0 = (np.arange(H0, dtype=np.float32) + 0.5) * (float(self.q_res) / float(H0))
        yy0, xx0 = np.meshgrid(ys0, xs0, indexing="ij")
        q_pts_all = np.stack((xx0.reshape(-1), yy0.reshape(-1)), axis=1)

        out: list[LocalGeoResult] = []
        for b_i, tf_wide in enumerate(wide_tfs):
            c_flat = cert_np[b_i].reshape(-1)
            keep = np.flatnonzero(c_flat > self.cert_thr)
            if len(keep) < 8:
                out.append(LocalGeoResult.empty())
                continue
            if len(keep) > max_pts:
                top_local = np.argpartition(-c_flat[keep], max_pts)[:max_pts]
                keep = keep[top_local]
            src = q_pts_all[keep]
            fx = flow_np[b_i, 0].reshape(-1)[keep]
            fy = flow_np[b_i, 1].reshape(-1)[keep]
            dst_x = (fx + 1.0) * 0.5 * float(self.search_res)
            dst_y = (fy + 1.0) * 0.5 * float(self.search_res)
            dst = np.stack((dst_x, dst_y), axis=1).astype(np.float32)
            sc_v = c_flat[keep].astype(np.float32)

            n_inl, g_sc, cov, reproj, c_px, est_sc, inl_m = _solve_local_geometry(
                src, dst, sc_v, float(self.q_res), self.search_res
            )
            mean_cert = float(sc_v.mean()) if len(sc_v) > 0 else 0.0
            min_mc = float(
                os.environ.get(
                    "ZM_ROMA_MC",
                    "0.42" if os.environ.get("ZM_V27_ACC", "1").strip().lower() not in ("0", "false", "no", "off") else "0.50",
                )
            )
            if n_inl >= 14 and cov >= 0.30 and mean_cert >= min_mc and c_px is not None:
                u_c = (c_px[0] + 0.5) / float(self.search_res) - 0.5
                v_c = (c_px[1] + 0.5) / float(self.search_res) - 0.5
                u_v, v_v = dihedral_vec(u_c, v_c, tf_wide.view_idx)
                gx = tf_wide.cx + tf_wide.a * u_v - tf_wide.b * v_v
                gy = tf_wide.cy + tf_wide.b * u_v + tf_wide.a * v_v
                phys_scale = est_sc * (float(self.q_res) / float(self.search_res)) * tf_wide.scale
                cal_sc = float(g_sc) * (mean_cert * mean_cert)
                cq, cg, cw = extract_canonical_corrs(
                    src,
                    dst,
                    sc_v,
                    float(self.q_res),
                    q_view_idx,
                    float(self.search_res),
                    tf_wide.cx,
                    tf_wide.cy,
                    tf_wide.a,
                    tf_wide.b,
                    tf_wide.view_idx,
                    max_keep=256,
                    inl_mask=inl_m,
                )
                if inl_m is not None and int(inl_m.sum()) >= 3:
                    cq_i, cg_i, cw_i = extract_canonical_corrs(
                        src[inl_m],
                        dst[inl_m],
                        sc_v[inl_m],
                        float(self.q_res),
                        q_view_idx,
                        float(self.search_res),
                        tf_wide.cx,
                        tf_wide.cy,
                        tf_wide.a,
                        tf_wide.b,
                        tf_wide.view_idx,
                        max_keep=256,
                    )
                    a_est, b_est, v_est = fit_canonical_similarity(cq_i, cg_i, cw_i)
                else:
                    a_est, b_est, v_est = fit_canonical_similarity(cq, cg, cw)
                out.append(
                    LocalGeoResult(
                        inliers=n_inl,
                        score=cal_sc,
                        coverage=float(cov),
                        reproj_err=float(reproj),
                        center=(float(gx), float(gy)),
                        scale=float(phys_scale),
                        a=float(a_est),
                        b=float(b_est),
                        view_idx=int(v_est),
                        corr_q=cq,
                        corr_g=cg,
                        corr_w=cw,
                    )
                )
            else:
                out.append(LocalGeoResult.empty())
        return out

    def _encode_q_view(self, qbank: RoMaQueryBank, q_indices: Sequence[int], view_id: int) -> dict[int, torch.Tensor]:
        idx = torch.tensor(q_indices, dtype=torch.long)
        q_in = qbank.q_norm_views[idx, view_id].to(device=self.device, non_blocking=True)
        f1 = self.net.encoder.cnn(q_in)
        f1[16] = qbank.q_dino16_views[idx, view_id].to(device=self.device, non_blocking=True)
        return f1

    @torch.inference_mode()
    def verify_for_image(
        self,
        img_gpu: torch.Tensor,
        qbank: RoMaQueryBank,
        items: Sequence[tuple[int, SimilarityTransform]],
        batch_size: int = 8,
        try_rotations: bool = True,
        allow_flips: bool = True,
    ) -> dict[int, LocalGeoResult]:
        if not items:
            return {}
        step = max(1, int(batch_size))
        out: dict[int, LocalGeoResult] = {}
        pre16_thr = float(os.environ.get("ZM_ROMA_PRE16_THR", "0.12"))
        dec = self.net.decoder
        enc = self.net.encoder
        vit = enc.dinov2_vitl14[0]
        v_dtype = next(vit.parameters()).dtype
        view_to_dihedral = (0, 4, 1, 2, 3, 5, 6, 7)

        for start in range(0, len(items), step):
            chunk = items[start : start + step]
            crops: list[torch.Tensor] = []
            wide_tfs: list[SimilarityTransform] = []
            q_indices: list[int] = []
            for q_idx, tf in chunk:
                tf_wide = SimilarityTransform(
                    cx=tf.cx,
                    cy=tf.cy,
                    a=tf.a * self.context_mult,
                    b=tf.b * self.context_mult,
                    view_idx=tf.view_idx,
                )
                crop, _ = warp_aligned_crop(img_gpu, tf_wide, self.search_res, return_mask=False)
                crops.append(crop)
                wide_tfs.append(tf_wide)
                q_indices.append(q_idx)

            r_in = self._norm(torch.cat(crops, dim=0))
            bn, _, hb, wb = r_in.shape
            f2_vit_out = vit.forward_features(r_in.to(dtype=v_dtype))
            f2_16 = f2_vit_out["x_norm_patchtokens"].permute(0, 2, 1).reshape(bn, 1024, hb // 14, wb // 14)
            f2_16_proj = dec.proj["16"](f2_16)
            gp_yf, gp_pos = dec.gps["16"].prepare_y(f2_16_proj)

            f2_cnn_cache: dict[int, dict[int, torch.Tensor]] = {}

            def _get_f2_cnn(pos_list: Sequence[int]) -> dict[int, torch.Tensor]:
                missing = sorted({p for p in pos_list if p not in f2_cnn_cache})
                if missing:
                    m_t = torch.tensor(missing, device=self.device, dtype=torch.long)
                    sub_cnn = enc.cnn(r_in[m_t])
                    for idx_m, p in enumerate(missing):
                        f2_cnn_cache[p] = {sc: feat[idx_m : idx_m + 1] for sc, feat in sub_cnn.items()}
                scales_keys = tuple(f2_cnn_cache[pos_list[0]].keys())
                return {sc: torch.cat([f2_cnn_cache[p][sc] for p in pos_list], dim=0) for sc in scales_keys}

            def _coarse_view(pos_list: Sequence[int], v_id: int) -> tuple[list[float], torch.Tensor, torch.Tensor, torch.Tensor]:
                sub_q = torch.tensor([q_indices[p] for p in pos_list], dtype=torch.long)
                f1_16 = qbank.q_dino16_views[sub_q, v_id].to(device=self.device, non_blocking=True)
                f1_16_proj = dec.proj["16"](f1_16)
                pt = torch.tensor(pos_list, device=self.device, dtype=torch.long)
                gm_cls, cert_c = dec.coarse_16(f1_16_proj, gp_yf[pt], gp_pos[pt])
                flat_c = cert_c[:, 0].float().sigmoid().flatten(1)
                k_top = min(6, flat_c.shape[1])
                sc16 = flat_c.topk(k_top, dim=1).values.mean(dim=1).cpu().tolist()
                return sc16, f1_16_proj, gm_cls, cert_c

            def _refine_subset(
                pos_list: Sequence[int],
                v_ids: Sequence[int],
                f1_16_proj_sub: torch.Tensor,
                gm_cls_sub: torch.Tensor,
                cert_c_sub: torch.Tensor,
            ) -> list[LocalGeoResult]:
                q_in_list = [qbank.q_norm_views[q_indices[p], v_id] for p, v_id in zip(pos_list, v_ids)]
                q_in = torch.stack(q_in_list, dim=0).to(device=self.device, non_blocking=True)
                f1_cnn = enc.cnn(q_in)
                f2_cnn = _get_f2_cnn(pos_list)
                pt = torch.tensor(pos_list, device=self.device, dtype=torch.long)
                flow, cert = dec.refine_from_16(
                    f1_16_proj_sub,
                    f2_16_proj[pt],
                    gm_cls_sub,
                    cert_c_sub,
                    f1_cnn,
                    f2_cnn,
                    hb,
                    wb,
                    stop_scale=self.stop_scale,
                )
                flow_np = flow.cpu().numpy()
                cert_np = cert.cpu().numpy()
                res_out: list[LocalGeoResult] = []
                for idx_r, (p, v_id) in enumerate(zip(pos_list, v_ids)):
                    res_out.append(
                        self._decode_flow_batch(
                            flow_np[idx_r : idx_r + 1],
                            cert_np[idx_r : idx_r + 1],
                            [wide_tfs[p]],
                            q_view_idx=view_to_dihedral[v_id],
                        )[0]
                    )
                return res_out

            orig_res: list[LocalGeoResult] = [LocalGeoResult.empty() for _ in range(bn)]
            all_pos = list(range(bn))
            sc0, f1_0, gm0, ct0 = _coarse_view(all_pos, 0)
            act0 = [idx_a for idx_a, s_v in enumerate(sc0) if s_v >= pre16_thr]
            if act0:
                a_t = torch.tensor(act0, device=self.device, dtype=torch.long)
                res0 = _refine_subset(act0, [0] * len(act0), f1_0[a_t], gm0[a_t], ct0[a_t])
                for p, r0 in zip(act0, res0):
                    orig_res[p] = r0

            use_rot8 = try_rotations and qbank.q_norm_views.shape[1] >= 8
            use_rot5 = try_rotations and os.environ.get("ZM_ROMA_ROT5", "0").strip() in ("1", "true", "True")
            if not allow_flips:
                retry_views = (2, 3, 4) if (use_rot8 or use_rot5) else ()
            else:
                retry_views = (1, 2, 3, 4, 5, 6, 7) if use_rot8 else ((1, 2, 3, 4) if use_rot5 else (1,))

            if retry_views and retry_views[0] == 1:
                rp1 = [k_i for k_i, r in enumerate(orig_res) if r.inliers < 22]
                if rp1:
                    sc1, f1_1, gm1, ct1 = _coarse_view(rp1, 1)
                    act1_loc = [idx_a for idx_a, s_v in enumerate(sc1) if s_v >= pre16_thr]
                    if act1_loc:
                        a_t = torch.tensor(act1_loc, device=self.device, dtype=torch.long)
                        act1_pos = [rp1[idx_a] for idx_a in act1_loc]
                        res1 = _refine_subset(act1_pos, [1] * len(act1_pos), f1_1[a_t], gm1[a_t], ct1[a_t])
                        for p, r1 in zip(act1_pos, res1):
                            if (r1.score, r1.inliers) > (orig_res[p].score, orig_res[p].inliers):
                                orig_res[p] = r1

            rem_views = retry_views[1:] if (retry_views and retry_views[0] == 1) else retry_views
            if rem_views:
                rp_rem = [k_i for k_i, r in enumerate(orig_res) if r.inliers < 16]
                if rp_rem:
                    cands_by_p: dict[int, list[tuple[float, int, torch.Tensor, torch.Tensor, torch.Tensor]]] = {
                        p: [] for p in rp_rem
                    }
                    for v_id in rem_views:
                        sc_v, f1_v, gm_v, ct_v = _coarse_view(rp_rem, v_id)
                        for idx_a, s_val in enumerate(sc_v):
                            if s_val >= pre16_thr:
                                p = rp_rem[idx_a]
                                cands_by_p[p].append(
                                    (s_val, v_id, f1_v[idx_a : idx_a + 1], gm_v[idx_a : idx_a + 1], ct_v[idx_a : idx_a + 1])
                                )
                    for p in rp_rem:
                        cands_by_p[p].sort(key=lambda x: -x[0])
                    max_depth = max((len(v) for v in cands_by_p.values()), default=0)
                    for depth in range(max_depth):
                        b_pos: list[int] = []
                        b_vid: list[int] = []
                        b_f1: list[torch.Tensor] = []
                        b_gm: list[torch.Tensor] = []
                        b_ct: list[torch.Tensor] = []
                        for p in rp_rem:
                            if orig_res[p].inliers >= 16 or depth >= len(cands_by_p[p]):
                                continue
                            _, v_id, f1_i, gm_i, ct_i = cands_by_p[p][depth]
                            b_pos.append(p)
                            b_vid.append(v_id)
                            b_f1.append(f1_i)
                            b_gm.append(gm_i)
                            b_ct.append(ct_i)
                        if not b_pos:
                            break
                        v_res = _refine_subset(
                            b_pos,
                            b_vid,
                            torch.cat(b_f1, dim=0),
                            torch.cat(b_gm, dim=0),
                            torch.cat(b_ct, dim=0),
                        )
                        for p, vr in zip(b_pos, v_res):
                            if (vr.score, vr.inliers) > (orig_res[p].score, orig_res[p].inliers):
                                orig_res[p] = vr

            for q_idx, res in zip(q_indices, orig_res):
                prev = out.get(q_idx)
                if prev is None or (res.score, res.inliers) > (prev.score, prev.inliers):
                    out[q_idx] = res

        return out
