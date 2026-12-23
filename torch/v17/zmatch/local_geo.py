from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import math
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import PinnedBufferPool, _unpack_state_to_device, gpu_free_gib, is_high_vram, load_state_cpu, sdpa_priority_ctx, want_cudnn_sdp
from .geometry import dihedral_vec, dihedral_views, prep_patch_tensor, warp_aligned_crop
from .sift_geo import _affine_condition_ok, _center_in_bounds, _grid_coverage_4x4
from .types import LocalGeoResult, SimilarityTransform
from .warp_verify import extract_canonical_corrs, fit_canonical_similarity

_MAGSAC = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
_LG_VIEW_TO_DIHEDRAL = (0, 4, 1, 2, 3, 5, 6, 7)


def _rgb_to_gray_01(x_0_255: torch.Tensor) -> torch.Tensor:
    if x_0_255.shape[1] == 1:
        return (x_0_255 / 255.0).clamp(0.0, 1.0)
    r = x_0_255[:, 0:1]
    g = x_0_255[:, 1:2]
    b = x_0_255[:, 2:3]
    return ((0.299 * r + 0.587 * g + 0.114 * b) / 255.0).clamp(0.0, 1.0)


def _simple_nms(scores: torch.Tensor, nms_radius: int) -> torch.Tensor:
    def max_pool(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius)

    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)


_SAMPLE_DENOM_CACHE: dict[tuple[int, int, int, torch.device, torch.dtype], torch.Tensor] = {}


def _sample_descriptors(
    keypoints: torch.Tensor, descriptors: torch.Tensor, stride: int = 8
) -> torch.Tensor:
    b, c, h, w = descriptors.shape
    k = keypoints - stride / 2.0 + 0.5
    dkey = (w, h, stride, k.device, k.dtype)
    denom = _SAMPLE_DENOM_CACHE.get(dkey)
    if denom is None:
        denom = torch.tensor(
            [w * stride - stride / 2.0 - 0.5, h * stride - stride / 2.0 - 0.5],
            device=k.device,
            dtype=k.dtype,
        )[None]
        _SAMPLE_DENOM_CACHE[dkey] = denom
    k = (k / denom) * 2.0 - 1.0
    sampled = F.grid_sample(
        descriptors, k.view(b, 1, -1, 2), mode="bilinear", align_corners=True
    )
    return F.normalize(sampled.reshape(b, c, -1), p=2, dim=1)


class SuperPointNet(nn.Module):
    def __init__(
        self,
        descriptor_dim: int = 256,
        nms_radius: int = 4,
        detection_threshold: float = 0.0005,
        remove_borders: int = 4,
    ) -> None:
        super().__init__()
        self.descriptor_dim = descriptor_dim
        self.nms_radius = nms_radius
        self.detection_threshold = detection_threshold
        self.remove_borders = remove_borders

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256

        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)

        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)

        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(c5, descriptor_dim, kernel_size=1, stride=1, padding=0)
        self._use_cl = False
        self._graph_enabled = False
        self._graph_pool = None
        self._graph_seen: dict[tuple, int] = {}
        self._graphs: OrderedDict[tuple, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._graph_max = max(0, int(os.environ.get("ZM_SP_GRAPH_MAX", "12")))

    def configure_cuda_graphs(self, device: torch.device) -> None:
        if device.type == "cuda" and self.conv1a.weight.dtype == torch.float16 and not torch.backends.cudnn.enabled:
            from .t0_native.conv3x3_nhwc_cuda import pack_fast_weights
            pack_fast_weights(self)
        self._graphs.clear()
        self._graph_seen.clear()
        self._graph_pool = None
        raw = os.environ.get("ZM_SP_CUDAGRAPH", "0")
        want = raw.strip().lower() not in ("", "0", "false", "no", "off")
        self._graph_enabled = bool(
            want and device.type == "cuda" and self._graph_max > 0 and is_high_vram(device, 16.0)
        )

    @torch.inference_mode()
    def _extract_single_impl(
        self, image_gray_01: torch.Tensor, max_keypoints: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nhwc = (image_gray_01.is_cuda and image_gray_01.dtype == torch.float16
                and not torch.backends.cudnn.enabled
                and os.environ.get("ZM_SP_NHWC_CUDA", "1") == "1")
        if nhwc:
            from .t0_native.conv3x3_nhwc_cuda import conv3x3_nhwc_cublas as conv
            if os.environ.get("ZM_SP_CONV1A_FAST", "1") != "0":
                b, _, h, w = image_gray_01.shape
                w1a_t = getattr(self, "_w1a_t", None)
                if w1a_t is None or w1a_t.device != image_gray_01.device or w1a_t.dtype != image_gray_01.dtype:
                    w1a_t = self.conv1a.weight.detach().reshape(self.conv1a.out_channels, 9).t().contiguous()
                    self._w1a_t = w1a_t
                col1a = F.unfold(image_gray_01, 3, padding=1).transpose(1, 2).reshape(-1, 9)
                x = torch._addmm_activation(self.conv1a.bias, col1a, w1a_t).view(b, h, w, self.conv1a.out_channels)
                del col1a
            else:
                with torch.backends.cudnn.flags(enabled=False):
                    x = self.relu(self.conv1a(image_gray_01)).permute(0, 2, 3, 1).contiguous()
            wm_1b = os.environ.get("ZM_SP_WMMA_1B", "0") == "1"
            wm_hi = os.environ.get("ZM_SP_WMMA_HI", "0") == "1"
            wm_deep = os.environ.get("ZM_SP_WMMA_DEEP", "0") == "1"
            wm_all = os.environ.get("ZM_SP_WMMA", "0") == "1"
            x = conv(x, self.conv1b, pool=True, allow_wmma=wm_1b or wm_hi or wm_all)
            x = conv(conv(x, self.conv2a, allow_wmma=wm_hi or wm_all), self.conv2b, pool=True, allow_wmma=wm_hi or wm_all)
            x = conv(conv(x, self.conv3a, allow_wmma=wm_deep or wm_all), self.conv3b, pool=True, allow_wmma=wm_deep or wm_all)
            x = conv(conv(x, self.conv4a, allow_wmma=wm_deep or wm_all), self.conv4b, allow_wmma=wm_deep or wm_all)
            c_pa = conv(x, self.convPa, allow_wmma=wm_deep or wm_all)
        else:
            with torch.backends.cudnn.flags(enabled=False):
                x = self.relu(self.conv1a(image_gray_01))
            if self._use_cl:
                x = x.to(memory_format=torch.channels_last)
            x = self.relu(self.conv1b(x))
            x = self.pool(x)
            x = self.relu(self.conv2a(x))
            x = self.relu(self.conv2b(x))
            x = self.pool(x)
            x = self.relu(self.conv3a(x))
            x = self.relu(self.conv3b(x))
            x = self.pool(x)
            x = self.relu(self.conv4a(x))
            x = self.relu(self.conv4b(x))

            c_pa = self.relu(self.convPa(x))
        if c_pa.is_cuda and c_pa.dtype == torch.float16:
            w_pb = self.convPb.weight.detach().reshape(65, -1)
            scores = F.linear(c_pa if nhwc else c_pa.permute(0, 2, 3, 1), w_pb, self.convPb.bias).permute(0, 3, 1, 2)
        else:
            scores = self.convPb(c_pa)
        scores = F.softmax(scores, dim=1, dtype=torch.float32)[:, :-1]
        b, _, h, w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)
        used_fused_nms = False
        if (
            scores.is_cuda
            and scores.dtype == torch.float32
            and self.nms_radius == 4
            and os.environ.get("ZM_SP_FUSED_NMS", "1") != "0"
        ):
            from .t0_native.lg_sp_cuda import get_lg_sp_kernels, sp_nms_r4_border_fp32
            kerns = get_lg_sp_kernels(scores.device)
            if kerns is not None:
                scores = sp_nms_r4_border_fp32(kerns, scores.contiguous(), int(self.remove_borders))
                used_fused_nms = True
        if not used_fused_nms:
            scores = _simple_nms(scores, self.nms_radius)
            if self.remove_borders > 0:
                pad = self.remove_borders
                scores[:, :pad] = -1.0
                scores[:, :, :pad] = -1.0
                scores[:, -pad:] = -1.0
                scores[:, :, -pad:] = -1.0

        wm_da = (
            os.environ.get("ZM_SP_WMMA_DEEP", "0") == "1"
            or os.environ.get("ZM_SP_WMMA", "0") == "1"
        )
        c_da = conv(x, self.convDa, allow_wmma=wm_da) if nhwc else self.relu(self.convDa(x))
        if c_da.is_cuda and c_da.dtype == torch.float16:
            w_db = self.convDb.weight.detach().reshape(self.descriptor_dim, -1)
            desc_raw = F.linear(c_da if nhwc else c_da.permute(0, 2, 3, 1), w_db, self.convDb.bias).permute(0, 3, 1, 2)
        else:
            desc_raw = self.convDb(c_da)
        desc_dense = F.normalize(desc_raw.float(), p=2, dim=1)

        H_px, W_px = h * 8, w * 8
        flat_scores = scores.reshape(b, H_px * W_px)
        k_eff = min(max_keypoints, H_px * W_px)
        top_sc, top_idx = torch.topk(flat_scores, k_eff, dim=1)
        valid = top_sc > self.detection_threshold
        ky = torch.div(top_idx, W_px, rounding_mode="floor").float()
        kx = (top_idx % W_px).float()
        kpts = torch.stack((kx, ky), dim=-1)
        desc = _sample_descriptors(kpts, desc_dense, stride=8).transpose(1, 2).contiguous()
        return kpts, desc, valid

    @torch.inference_mode()
    def _extract_single(
        self, image_gray_01: torch.Tensor, max_keypoints: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._graph_enabled and image_gray_01.is_cuda:
            b, c_in, h_in, w_in = image_gray_01.shape
            if b in (4, 8, 12, 16) and c_in == 1:
                gkey = (b, h_in, w_in, int(max_keypoints), image_gray_01.dtype)
                entry = self._graphs.get(gkey)
                if entry is not None:
                    self._graphs.move_to_end(gkey)
                    graph, s_in, o_k, o_d, o_v = entry
                    s_in.copy_(image_gray_01)
                    graph.replay()
                    return o_k.clone(), o_d.clone(), o_v.clone()
                seen = self._graph_seen.get(gkey, 0) + 1
                self._graph_seen[gkey] = seen
                hi_v = is_high_vram(image_gray_01.device, 16.0)
                if (
                    seen >= 2
                    and len(self._graphs) < self._graph_max
                    and gpu_free_gib(image_gray_01.device) >= (3.5 if hi_v else 2.2)
                ):
                    try:
                        if self._graph_pool is None:
                            self._graph_pool = torch.cuda.graph_pool_handle()
                        s_in = image_gray_01.clone()
                        stream = torch.cuda.Stream(device=image_gray_01.device)
                        stream.wait_stream(torch.cuda.current_stream(image_gray_01.device))
                        with torch.cuda.stream(stream):
                            _ = self._extract_single_impl(s_in, max_keypoints)
                        torch.cuda.current_stream(image_gray_01.device).wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=self._graph_pool):
                            o_k, o_d, o_v = self._extract_single_impl(s_in, max_keypoints)
                        self._graphs[gkey] = (graph, s_in, o_k, o_d, o_v)
                        graph.replay()
                        return o_k.clone(), o_d.clone(), o_v.clone()
                    except Exception:
                        self._graph_enabled = False
                        self._graphs.clear()
        return self._extract_single_impl(image_gray_01, max_keypoints)

    @torch.inference_mode()
    def extract(
        self, image_gray_01: torch.Tensor, max_keypoints: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = int(image_gray_01.shape[0])
        if b > 16 and image_gray_01.shape[-1] >= 384 and image_gray_01.is_cuda:
            ks, ds, vs = [], [], []
            for s in range(0, b, 16):
                k_c, d_c, v_c = self._extract_single(image_gray_01[s : s + 16], max_keypoints)
                ks.append(k_c)
                ds.append(d_c)
                vs.append(v_c)
            return torch.cat(ks, dim=0), torch.cat(ds, dim=0), torch.cat(vs, dim=0)
        return self._extract_single(image_gray_01, max_keypoints)


def _normalize_keypoints(kpts: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    size = size.to(device=kpts.device, dtype=kpts.dtype)
    shift = size / 2.0
    scale = size.max(-1).values / 2.0
    return (kpts - shift[..., None, :]) / scale[..., None, None]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = x.unflatten(-1, (-1, 2))
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def _apply_rotary_emb(freqs: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (t * freqs[0]) + (_rotate_half(t) * freqs[1])


class _FourierPosEnc(nn.Module):
    def __init__(self, in_dim: int, dim: int) -> None:
        super().__init__()
        self.Wr = nn.Linear(in_dim, dim // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = F.linear(x.float(), self.Wr.weight.float())
        emb = torch.stack((torch.cos(proj), torch.sin(proj)), dim=0).unsqueeze(-3)
        return emb.repeat_interleave(2, dim=-1).to(dtype=x.dtype)


class _TokenConfidence(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.token = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())

    def forward(self, desc0: torch.Tensor, desc1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.token(desc0.detach()).squeeze(-1), self.token(desc1.detach()).squeeze(-1)


def _sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    if q.shape[-2] == 0 or k.shape[-2] == 0:
        return q.new_zeros((*q.shape[:-1], v.shape[-1]))
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out if mask is None else out.nan_to_num(0.0)


def _ffn_residual_fused(
    x: torch.Tensor,
    ctx_flat: torch.Tensor,
    ffn: nn.Sequential,
    wx: torch.Tensor,
    wctx_t: torch.Tensor,
    b_fused: torch.Tensor | None,
    w3_t: torch.Tensor | None = None,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    h = F.linear(x, wx, b_fused)
    h2 = h.view(-1, h.shape[-1])
    torch.addmm(h2, ctx_flat.reshape(-1, ctx_flat.shape[-1]), wctx_t, out=h2)
    ln = ffn[1]
    if (
        h.is_cuda
        and h.dtype == torch.float16
        and h.shape[-1] == 512
        and h.is_contiguous()
        and os.environ.get("ZM_LG_FUSED_CUDA", "1") != "0"
    ):
        from .t0_native.lg_sp_cuda import get_lg_sp_kernels, lg_ln512_gelu_inplace_fp16
        kerns = get_lg_sp_kernels(h.device)
        if kerns is not None:
            lg_ln512_gelu_inplace_fp16(kerns, h, ln.weight, ln.bias, float(ln.eps))
        else:
            h = F.layer_norm(h, ln.normalized_shape, ln.weight, ln.bias, ln.eps)
            F.gelu(h, out=h)
    else:
        h = F.layer_norm(h, ln.normalized_shape, ln.weight, ln.bias, ln.eps)
        F.gelu(h, out=h)
    if inplace and w3_t is not None and w3_t.device == x.device and w3_t.dtype == x.dtype and x.is_contiguous():
        b, n, c = x.shape
        x2 = x.view(b * n, c)
        if ffn[3].bias is not None:
            x2.add_(ffn[3].bias)
        torch.addmm(x2, h.view(b * n, -1), w3_t, out=x2)
        return x
    return x + F.linear(h, ffn[3].weight, ffn[3].bias)


def _ffn_residual(
    x: torch.Tensor,
    msg: torch.Tensor,
    ffn: nn.Sequential,
    w3_t: torch.Tensor | None = None,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    h = F.linear(torch.cat((x, msg), dim=-1), ffn[0].weight, ffn[0].bias)
    ln = ffn[1]
    if (
        h.is_cuda
        and h.dtype == torch.float16
        and h.shape[-1] == 512
        and h.is_contiguous()
        and os.environ.get("ZM_LG_FUSED_CUDA", "1") != "0"
    ):
        from .t0_native.lg_sp_cuda import get_lg_sp_kernels, lg_ln512_gelu_inplace_fp16
        kerns = get_lg_sp_kernels(h.device)
        if kerns is not None:
            lg_ln512_gelu_inplace_fp16(kerns, h, ln.weight, ln.bias, float(ln.eps))
        else:
            h = F.layer_norm(h, ln.normalized_shape, ln.weight, ln.bias, ln.eps)
            F.gelu(h, out=h)
    else:
        h = F.layer_norm(h, ln.normalized_shape, ln.weight, ln.bias, ln.eps)
        F.gelu(h, out=h)
    if inplace and w3_t is not None and w3_t.device == x.device and w3_t.dtype == x.dtype and x.is_contiguous():
        b, n, c = x.shape
        x2 = x.view(b * n, c)
        if ffn[3].bias is not None:
            x2.add_(ffn[3].bias)
        torch.addmm(x2, h.view(b * n, -1), w3_t, out=x2)
        return x
    return x + F.linear(h, ffn[3].weight, ffn[3].bias)


class _SelfBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.ffn = nn.Sequential(
            nn.Linear(2 * embed_dim, 2 * embed_dim),
            nn.LayerNorm(2 * embed_dim, elementwise_affine=True),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        self._qkv_packed = False
        self._ffn_w3_t: torch.Tensor | None = None
        self._ffn_wx: torch.Tensor | None = None
        self._ffn_wctx_t: torch.Tensor | None = None
        self._ffn_b_fused: torch.Tensor | None = None

    def pack_qkv_for_sdpa(self) -> None:
        if not self._qkv_packed:
            nh, hd = self.num_heads, self.head_dim
            c = nh * hd
            w = self.Wqkv.weight.detach().view(nh, hd, 3, c).permute(2, 0, 1, 3).reshape(3 * c, c).contiguous()
            self.Wqkv.weight = nn.Parameter(w, requires_grad=False)
            if self.Wqkv.bias is not None:
                b = self.Wqkv.bias.detach().view(nh, hd, 3).permute(2, 0, 1).reshape(3 * c).contiguous()
                self.Wqkv.bias = nn.Parameter(b, requires_grad=False)
            self._qkv_packed = True
        self._ffn_w3_t = self.ffn[3].weight.detach().t().contiguous()
        w0 = self.ffn[0].weight.detach()
        half_in = w0.shape[1] // 2
        wx = w0[:, :half_in].contiguous()
        wm = w0[:, half_in:].contiguous()
        wout = self.out_proj.weight.detach()
        self._ffn_wx = wx
        self._ffn_wctx_t = (wm @ wout).t().contiguous()
        b0 = self.ffn[0].bias.detach() if self.ffn[0].bias is not None else None
        bout = self.out_proj.bias.detach() if self.out_proj.bias is not None else None
        if bout is not None:
            bf = F.linear(bout, wm)
            self._ffn_b_fused = (b0 + bf).contiguous() if b0 is not None else bf.contiguous()
        else:
            self._ffn_b_fused = b0.contiguous() if b0 is not None else None

    def forward(
        self, x: torch.Tensor, encoding: torch.Tensor, mask: torch.Tensor | None, *, inplace: bool = False
    ) -> torch.Tensor:
        if self._qkv_packed:
            b_sz, n_tok, _ = x.shape
            qkv_lin = self.Wqkv(x)
            used_fused_rope = False
            if (
                qkv_lin.is_cuda
                and qkv_lin.dtype == torch.float16
                and encoding.dtype == torch.float16
                and os.environ.get("ZM_LG_FUSED_CUDA", "1") != "0"
            ):
                from .t0_native.lg_sp_cuda import get_lg_sp_kernels, lg_rope_qk_fp16
                kerns = get_lg_sp_kernels(qkv_lin.device)
                if kerns is not None:
                    q, k = lg_rope_qk_fp16(kerns, qkv_lin, encoding.contiguous(), self.num_heads, self.head_dim)
                    v = qkv_lin.view(b_sz, n_tok, 3, self.num_heads, self.head_dim)[:, :, 2].transpose(1, 2)
                    used_fused_rope = True
            if not used_fused_rope:
                qkv = (
                    qkv_lin
                    .view(b_sz, n_tok, 3, self.num_heads, self.head_dim)
                    .permute(2, 0, 3, 1, 4)
                )
                qk = _apply_rotary_emb(encoding.unsqueeze(1), qkv[:2])
                q, k, v = qk[0], qk[1], qkv[2]
        else:
            qkv = self.Wqkv(x).unflatten(-1, (self.num_heads, -1, 3)).transpose(1, 2)
            q = _apply_rotary_emb(encoding, qkv[..., 0])
            k = _apply_rotary_emb(encoding, qkv[..., 1])
            v = qkv[..., 2]
        ctx = _sdpa(q, k, v, mask)
        ctx_flat = ctx.transpose(1, 2).flatten(start_dim=-2)
        if (
            self._ffn_wx is not None
            and self._ffn_wctx_t is not None
            and self._ffn_wx.device == x.device
            and self._ffn_wx.dtype == x.dtype
        ):
            return _ffn_residual_fused(
                x, ctx_flat, self.ffn, self._ffn_wx, self._ffn_wctx_t, self._ffn_b_fused, self._ffn_w3_t, inplace=inplace
            )
        msg = self.out_proj(ctx_flat)
        return _ffn_residual(x, msg, self.ffn, self._ffn_w3_t, inplace=inplace)


_CrossMask = torch.Tensor | tuple[torch.Tensor | None, torch.Tensor | None] | None


def _key_bias(valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros_like(valid, dtype=dtype).masked_fill_(~valid, -torch.inf)[:, None, None, :]


class _CrossBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.to_qk = nn.Linear(embed_dim, embed_dim, bias=True)
        self.to_v = nn.Linear(embed_dim, embed_dim, bias=True)
        self.to_out = nn.Linear(embed_dim, embed_dim, bias=True)
        self.ffn = nn.Sequential(
            nn.Linear(2 * embed_dim, 2 * embed_dim),
            nn.LayerNorm(2 * embed_dim, elementwise_affine=True),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        self._fused_qkv_w: torch.Tensor | None = None
        self._fused_qkv_b: torch.Tensor | None = None
        self._ffn_w3_t: torch.Tensor | None = None
        self._ffn_wx: torch.Tensor | None = None
        self._ffn_wctx_t: torch.Tensor | None = None
        self._ffn_b_fused: torch.Tensor | None = None

    def pack_qkv_for_sdpa(self) -> None:
        self._fused_qkv_w = torch.cat((self.to_qk.weight.detach(), self.to_v.weight.detach()), dim=0).contiguous()
        if self.to_qk.bias is not None and self.to_v.bias is not None:
            self._fused_qkv_b = torch.cat((self.to_qk.bias.detach(), self.to_v.bias.detach()), dim=0).contiguous()
        else:
            self._fused_qkv_b = None
        self._ffn_w3_t = self.ffn[3].weight.detach().t().contiguous()
        w0 = self.ffn[0].weight.detach()
        half_in = w0.shape[1] // 2
        wx = w0[:, :half_in].contiguous()
        wm = w0[:, half_in:].contiguous()
        wout = self.to_out.weight.detach()
        self._ffn_wx = wx
        self._ffn_wctx_t = (wm @ wout).t().contiguous()
        b0 = self.ffn[0].bias.detach() if self.ffn[0].bias is not None else None
        bout = self.to_out.bias.detach() if self.to_out.bias is not None else None
        if bout is not None:
            bf = F.linear(bout, wm)
            self._ffn_b_fused = (b0 + bf).contiguous() if b0 is not None else bf.contiguous()
        else:
            self._ffn_b_fused = b0.contiguous() if b0 is not None else None

    def forward(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        mask: _CrossMask,
        *,
        inplace0: bool = False,
        inplace1: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._fused_qkv_w is not None and self._fused_qkv_w.device == x0.device and self._fused_qkv_w.dtype == x0.dtype:
            b0, n0, _ = x0.shape
            n1 = x1.shape[1]
            qk0, v0 = (
                F.linear(x0, self._fused_qkv_w, self._fused_qkv_b)
                .view(b0, n0, 2, self.heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            qk1, v1 = (
                F.linear(x1, self._fused_qkv_w, self._fused_qkv_b)
                .view(b0, n1, 2, self.heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
        else:
            qk0 = self.to_qk(x0).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            qk1 = self.to_qk(x1).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            v0 = self.to_v(x0).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            v1 = self.to_v(x1).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        if isinstance(mask, tuple):
            forward_mask, reverse_mask = mask
        else:
            forward_mask = mask
            reverse_mask = mask.transpose(-1, -2) if mask is not None else None
        m0 = _sdpa(qk0, qk1, v1, forward_mask)
        m1 = _sdpa(qk1, qk0, v0, reverse_mask)
        c0 = m0.transpose(1, 2).flatten(start_dim=-2)
        c1 = m1.transpose(1, 2).flatten(start_dim=-2)
        if (
            self._ffn_wx is not None
            and self._ffn_wctx_t is not None
            and self._ffn_wx.device == x0.device
            and self._ffn_wx.dtype == x0.dtype
        ):
            return (
                _ffn_residual_fused(
                    x0, c0, self.ffn, self._ffn_wx, self._ffn_wctx_t, self._ffn_b_fused, self._ffn_w3_t, inplace=inplace0
                ),
                _ffn_residual_fused(
                    x1, c1, self.ffn, self._ffn_wx, self._ffn_wctx_t, self._ffn_b_fused, self._ffn_w3_t, inplace=inplace1
                ),
            )
        m0 = self.to_out(c0)
        m1 = self.to_out(c1)
        return (
            _ffn_residual(x0, m0, self.ffn, self._ffn_w3_t, inplace=inplace0),
            _ffn_residual(x1, m1, self.ffn, self._ffn_w3_t, inplace=inplace1),
        )


class _TransformerLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.self_attn = _SelfBlock(embed_dim, num_heads)
        self.cross_attn = _CrossBlock(embed_dim, num_heads)

    def forward(
        self,
        desc0: torch.Tensor,
        desc1: torch.Tensor,
        enc0: torch.Tensor,
        enc1: torch.Tensor,
        mask0: torch.Tensor | None,
        mask1: torch.Tensor | None,
        cross_mask: _CrossMask,
        *,
        inplace: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        desc0 = self.self_attn(desc0, enc0, mask0, inplace=inplace)
        desc1 = self.self_attn(desc1, enc1, mask1, inplace=inplace)
        return self.cross_attn(desc0, desc1, cross_mask, inplace0=inplace, inplace1=inplace)


class _MatchAssignment(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.matchability = nn.Linear(dim, 1, bias=True)
        self.final_proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self,
        desc0: torch.Tensor,
        desc1: torch.Tensor,
        valid0: torch.Tensor | None,
        valid1: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            desc0.dtype == torch.float16
            and desc0.is_cuda
            and os.environ.get("ZM_LG_FP16_ASSIGN", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            scale = float(desc0.shape[-1]) ** -0.25
            md0 = self.final_proj(desc0) * scale
            md1 = self.final_proj(desc1) * scale
            sim = torch.bmm(md0, md1.transpose(1, 2)).float()
        else:
            md0 = self.final_proj(desc0).float()
            md1 = self.final_proj(desc1).float()
            scale = float(md0.shape[-1]) ** -0.25
            md0 = md0 * scale
            md1 = md1 * scale
            sim = torch.bmm(md0, md1.transpose(1, 2))
        if valid0 is not None and valid1 is not None:
            pair_ok = valid0[:, :, None] & valid1[:, None, :]
            sim.masked_fill_(~pair_ok, -1e4)
        else:
            pair_ok = None
        z0 = self.matchability(desc0).float()
        z1 = self.matchability(desc1).float()
        cert = F.logsigmoid(z0) + F.logsigmoid(z1).transpose(1, 2)
        scores = F.log_softmax(sim, dim=2)
        scores.add_(F.log_softmax(sim, dim=1))
        scores.add_(cert)
        if pair_ok is not None:
            scores.masked_fill_(~pair_ok, -1e4)
        return scores


    def match_mnn(
        self,
        desc0: torch.Tensor,
        desc1: torch.Tensor,
        valid0: torch.Tensor | None,
        valid1: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            desc0.dtype == torch.float16
            and desc0.is_cuda
            and os.environ.get("ZM_LG_FP16_ASSIGN", "1").strip().lower() not in ("0", "false", "no", "off")
            and os.environ.get("ZM_LG_FUSED_CUDA", "1") != "0"
        ):
            from .t0_native.lg_sp_cuda import get_lg_sp_kernels, lg_assign_mnn_fp16
            kerns = get_lg_sp_kernels(desc0.device)
            if kerns is not None:
                scale = float(desc0.shape[-1]) ** -0.25
                md0 = self.final_proj(desc0) * scale
                md1 = self.final_proj(desc1) * scale
                sim_h = torch.bmm(md0, md1.transpose(1, 2)).contiguous()
                z0_ls = F.logsigmoid(self.matchability(desc0).float()).squeeze(-1).contiguous()
                z1_ls = F.logsigmoid(self.matchability(desc1).float()).squeeze(-1).contiguous()
                v0_u8 = valid0.contiguous() if valid0 is not None else None
                v1_u8 = valid1.contiguous() if valid1 is not None else None
                return lg_assign_mnn_fp16(kerns, sim_h, z0_ls, z1_ls, v0_u8, v1_u8)
        scores = self.forward(desc0, desc1, valid0, valid1)
        max0 = scores.max(dim=2)
        max1 = scores.max(dim=1)
        return max0.values, max0.indices, max1.indices


def _lg_valid_spans(valid0: torch.Tensor, valid1: torch.Tensor) -> tuple[int, int, bool, bool]:
    # Retain original indices even for masks with holes. Read both bounds and SDPA flags together.
    def last_valid(mask: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(1, mask.size(1) + 1, device=mask.device, dtype=torch.int32)
        return positions.masked_fill(~mask.any(dim=0), 0).amax()

    end0, end1, full0, full1 = torch.stack((
        last_valid(valid0), last_valid(valid1), valid0.all().int(), valid1.all().int(),
    )).tolist()

    def aligned(end: int, width: int) -> int:
        return min(width, max(32, (end + 31) // 32 * 32))

    return aligned(end0, valid0.size(1)), aligned(end1, valid1.size(1)), bool(full0), bool(full1)


_LG_CONF_THRS: tuple[float, ...] = tuple(0.8 + 0.1 * math.exp(-4.0 * i / 9.0) for i in range(9))


class LightGlueNet(nn.Module):
    def __init__(
        self,
        input_dim: int = 256,
        descriptor_dim: int = 256,
        n_layers: int = 9,
        num_heads: int = 4,
        filter_threshold: float = 0.20,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.descriptor_dim = descriptor_dim
        self.n_layers = n_layers
        self.filter_threshold = filter_threshold

        self.input_proj: nn.Module = (
            nn.Linear(input_dim, descriptor_dim, bias=True)
            if input_dim != descriptor_dim
            else nn.Identity()
        )
        head_dim = descriptor_dim // num_heads
        self.posenc = _FourierPosEnc(2, head_dim)
        self.transformers = nn.ModuleList(
            [_TransformerLayer(descriptor_dim, num_heads) for _ in range(n_layers)]
        )
        self.log_assignment = nn.ModuleList([_MatchAssignment(descriptor_dim) for _ in range(n_layers)])
        self.token_confidence = nn.ModuleList(
            [_TokenConfidence(descriptor_dim) for _ in range(n_layers - 1)]
        )
        self._use_cudnn_sdp = False
        self._graph_enabled = False
        self._graph_pool = None
        self._graph_seen: dict[tuple, int] = {}
        self._graphs: OrderedDict[tuple, tuple] = OrderedDict()
        self._graph_max = max(0, int(os.environ.get("ZM_LG_GRAPH_MAX", "12")))

    def load_official_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        remapped: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            nk = k
            for i in range(self.n_layers):
                nk = nk.replace(f"self_attn.{i}", f"transformers.{i}.self_attn")
                nk = nk.replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn")
            if nk == "confidence_thresholds" or (nk.startswith("log_assignment.") and nk.endswith(".r")):
                continue
            remapped[nk] = v
        self.load_state_dict(remapped, strict=True, assign=True)

    def pack_fast_weights(self) -> None:
        for layer in self.transformers:
            layer.self_attn.pack_qkv_for_sdpa()
            layer.cross_attn.pack_qkv_for_sdpa()
        dev = next(self.parameters()).device
        self._use_cudnn_sdp = want_cudnn_sdp(dev)
        self._graphs.clear()
        self._graph_seen.clear()
        self._graph_pool = None
        raw = os.environ.get("ZM_LG_CUDAGRAPH", "0")
        want = raw.strip().lower() not in ("", "0", "false", "no", "off")
        self._graph_enabled = bool(
            want and dev.type == "cuda" and self._graph_max > 0 and is_high_vram(dev, 16.0)
        )

    def _match_static_impl(
        self,
        kpts0: torch.Tensor,
        desc0: torch.Tensor,
        valid0: torch.Tensor,
        size0: torch.Tensor,
        kpts1: torch.Tensor,
        desc1: torch.Tensor,
        valid1: torch.Tensor,
        size1: torch.Tensor,
        all_v0_b: bool,
        all_v1_b: bool,
        use_kb: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d0 = self.input_proj(desc0)
        d1 = self.input_proj(desc1)
        enc0 = self.posenc(_normalize_keypoints(kpts0, size0)).to(dtype=d0.dtype)
        enc1 = self.posenc(_normalize_keypoints(kpts1, size1)).to(dtype=d1.dtype)
        if use_kb and not (all_v0_b and all_v1_b):
            q_bias = None if all_v0_b else _key_bias(valid0, d0.dtype)
            g_bias = None if all_v1_b else _key_bias(valid1, d1.dtype)
            m0_4d: torch.Tensor | None = q_bias
            m1_4d: torch.Tensor | None = g_bias
            mc_4d: _CrossMask = (g_bias, q_bias)
        elif not (all_v0_b and all_v1_b):
            m0_4d = None if all_v0_b else (valid0[:, None, :, None] & valid0[:, None, None, :])
            m1_4d = None if all_v1_b else (valid1[:, None, :, None] & valid1[:, None, None, :])
            mc_4d = valid0[:, None, :, None] & valid1[:, None, None, :]
        else:
            m0_4d = None
            m1_4d = None
            mc_4d = None

        with sdpa_priority_ctx(self._use_cudnn_sdp):
            for index, layer in enumerate(self.transformers):
                # Layer 0 allocates owned buffers via inplace=False (does not mutate input desc0/desc1).
                d0, d1 = layer(d0, d1, enc0, enc1, m0_4d, m1_4d, mc_4d, inplace=(index > 0))

        max0_val, m0, m1 = self.log_assignment[-1].match_mnn(d0, d1, valid0, valid1)
        idx0 = torch.arange(m0.shape[1], device=m0.device)[None]
        mutual0 = idx0 == m1.gather(1, m0)
        mscores0 = torch.where(mutual0, max0_val.exp(), torch.zeros_like(max0_val))
        keep0 = mutual0 & valid0 & valid1.gather(1, m0) & (mscores0 > self.filter_threshold)
        m0_out = torch.where(keep0, m0, torch.full_like(m0, -1))
        ms_out = torch.where(keep0, mscores0, torch.zeros_like(mscores0))
        return m0_out, ms_out

    @torch.inference_mode()
    def prepare_gallery_prefix(
        self,
        kpts: torch.Tensor,
        desc: torch.Tensor,
        valid: torch.Tensor,
        size: torch.Tensor,
        *,
        all_v1: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        features = self.input_proj(desc)
        encoding = self.posenc(_normalize_keypoints(kpts, size)).to(dtype=features.dtype)
        fast = os.environ.get("ZM_LG_FAST_SDPA", "1").strip().lower() not in ("0", "false", "no", "off")
        all_valid = (all_v1 if all_v1 is not None else bool(valid.all())) if fast else False
        kb_all = os.environ.get("ZM_LG_KEY_BIAS_ALL", "1").strip().lower() not in ("0", "false", "no", "off")
        if all_valid:
            mask = None
        elif kb_all:
            mask = _key_bias(valid, features.dtype)
        else:
            mask = valid[:, None, :, None] & valid[:, None, None, :]
        with sdpa_priority_ctx(self._use_cudnn_sdp):
            out = self.transformers[0].self_attn(features, encoding, mask, inplace=False)
        return out, encoding, mask

    @torch.inference_mode()
    def match_batch(
        self,
        kpts0: torch.Tensor,
        desc0: torch.Tensor,
        valid0: torch.Tensor,
        size0: torch.Tensor,
        kpts1: torch.Tensor,
        desc1: torch.Tensor,
        valid1: torch.Tensor,
        size1: torch.Tensor,
        gallery_prefix: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        *,
        key_bias: bool = False,
        all_v0: bool | None = None,
        all_v1: bool | None = None,
        orig_n0: int | None = None,
        neg_exit_min_m: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        trim = (gallery_prefix is None and os.environ.get("ZM_LG_TRIM_PADDING", "0") == "1"
                and valid0.size(1) > 0 and valid1.size(1) > 0)
        if trim:
            original0, original1 = valid0, valid1
            n0, n1, full0, full1 = _lg_valid_spans(valid0, valid1)
            kpts0, desc0, valid0 = kpts0[:, :n0], desc0[:, :n0], valid0[:, :n0]
            kpts1, desc1, valid1 = kpts1[:, :n1], desc1[:, :n1], valid1[:, :n1]
        orig_b = kpts0.size(0)
        cur_n0 = valid0.size(1)
        out_n0 = int(orig_n0) if (orig_n0 is not None and not trim) else (original0.size(1) if trim else cur_n0)
        fast_sdpa = os.environ.get("ZM_LG_FAST_SDPA", "1").strip().lower() not in ("0", "false", "no", "off")
        kb_all = os.environ.get("ZM_LG_KEY_BIAS_ALL", "1").strip().lower() not in ("0", "false", "no", "off")
        if not fast_sdpa:
            all_v0_b = False
        elif trim:
            all_v0_b = bool(full0)
        elif all_v0 is not None:
            all_v0_b = bool(all_v0)
        else:
            all_v0_b = bool(valid0.all())
        use_kb = (key_bias or kb_all) and not trim
        if gallery_prefix is None:
            if not fast_sdpa:
                all_v1_b = False
            elif trim:
                all_v1_b = bool(full1)
            elif all_v1 is not None:
                all_v1_b = bool(all_v1)
            else:
                all_v1_b = bool(valid1.all())
        else:
            all_v1_b = gallery_prefix[2] is None

        use_neg_exit = (
            (not trim)
            and neg_exit_min_m is not None
            and self.n_layers == 9
            and orig_b >= 4
            and os.environ.get("ZM_LG_NEG_EXIT", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        orig_idx: torch.Tensor | None = None
        is_rot_vec: torch.Tensor | None = None
        rescue_exit_mode = False
        if use_neg_exit:
            if isinstance(neg_exit_min_m, torch.Tensor):
                is_rot_vec = neg_exit_min_m
            else:
                rescue_exit_mode = int(neg_exit_min_m) >= 8

        # Shared-pool exact-shape CUDAGraph for small batches (eliminates ~250 kernel dispatches/call).
        if (
            self._graph_enabled
            and gallery_prefix is None
            and not trim
            and not use_neg_exit
            and kpts0.is_cuda
            and orig_b <= 64
        ):
            n0_g, n1_g = int(valid0.size(1)), int(valid1.size(1))
            gkey = (orig_b, n0_g, n1_g, all_v0_b, all_v1_b, use_kb, desc0.dtype)
            entry = self._graphs.get(gkey)
            if entry is not None:
                self._graphs.move_to_end(gkey)
                graph, sk0, sd0, sv0, ss0, sk1, sd1, sv1, ss1, gm0, gms = entry
                sk0.copy_(kpts0)
                sd0.copy_(desc0)
                sv0.copy_(valid0)
                ss0.copy_(size0)
                sk1.copy_(kpts1)
                sd1.copy_(desc1)
                sv1.copy_(valid1)
                ss1.copy_(size1)
                graph.replay()
                m0_out = gm0.clone()
                ms_out = gms.clone()
                if m0_out.size(1) < out_n0:
                    pad_r = out_n0 - m0_out.size(1)
                    m0_out = F.pad(m0_out, (0, pad_r), value=-1)
                    ms_out = F.pad(ms_out, (0, pad_r), value=0.0)
                return m0_out, ms_out
            seen = self._graph_seen.get(gkey, 0) + 1
            self._graph_seen[gkey] = seen
            if (
                seen >= 2
                and len(self._graphs) < self._graph_max
                and (gpu_free_gib(kpts0.device) >= 3.5 or not is_high_vram(kpts0.device, 16.0))
            ):
                try:
                    if self._graph_pool is None:
                        self._graph_pool = torch.cuda.graph_pool_handle()
                    dev = kpts0.device
                    sk0 = kpts0.clone()
                    sd0 = desc0.clone()
                    sv0 = valid0.clone()
                    ss0 = size0.clone()
                    sk1 = kpts1.clone()
                    sd1 = desc1.clone()
                    sv1 = valid1.clone()
                    ss1 = size1.clone()
                    stream = torch.cuda.Stream(device=dev)
                    stream.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(stream):
                        _ = self._match_static_impl(
                            sk0, sd0, sv0, ss0, sk1, sd1, sv1, ss1, all_v0_b, all_v1_b, use_kb
                        )
                    torch.cuda.current_stream(dev).wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=self._graph_pool):
                        gm0, gms = self._match_static_impl(
                            sk0, sd0, sv0, ss0, sk1, sd1, sv1, ss1, all_v0_b, all_v1_b, use_kb
                        )
                    self._graphs[gkey] = (graph, sk0, sd0, sv0, ss0, sk1, sd1, sv1, ss1, gm0, gms)
                    graph.replay()
                    m0_out = gm0.clone()
                    ms_out = gms.clone()
                    if m0_out.size(1) < out_n0:
                        pad_r = out_n0 - m0_out.size(1)
                        m0_out = F.pad(m0_out, (0, pad_r), value=-1)
                        ms_out = F.pad(ms_out, (0, pad_r), value=0.0)
                    return m0_out, ms_out
                except Exception:
                    self._graph_enabled = False
                    self._graphs.clear()

        nk0 = _normalize_keypoints(kpts0, size0)
        d0 = self.input_proj(desc0)
        enc0 = self.posenc(nk0).to(dtype=d0.dtype)
        m0_4d = None if all_v0_b or use_kb else (valid0[:, None, :, None] & valid0[:, None, None, :])
        if gallery_prefix is None:
            d1 = self.input_proj(desc1)
            enc1 = self.posenc(_normalize_keypoints(kpts1, size1)).to(dtype=d1.dtype)
            m1_4d = None if all_v1_b or use_kb else (valid1[:, None, :, None] & valid1[:, None, None, :])
        else:
            d1, enc1, m1_4d = gallery_prefix
            repeats, remainder = divmod(d0.size(0), d1.size(0))
            if remainder or repeats < 1:
                raise ValueError("LightGlue view batch must be a multiple of gallery size")
            if repeats > 1:
                d1 = d1.repeat(repeats, 1, 1)
                enc1 = enc1.repeat(1, repeats, 1, 1, 1)
                valid1 = valid1.repeat(repeats, 1)
                if m1_4d is not None:
                    m1_4d = m1_4d.repeat(repeats, 1, 1, 1)
        mc_4d: _CrossMask = None
        if use_kb and not (all_v0_b and all_v1_b):
            # Mask invalid keys in every layer via 1D broadcast bias (enables Flash/MemEfficient SDPA).
            query_bias = None if all_v0_b else _key_bias(valid0, d0.dtype)
            if gallery_prefix is not None and m1_4d is not None and m1_4d.dtype != torch.bool:
                gallery_bias: torch.Tensor | None = m1_4d
            else:
                gallery_bias = None if all_v1_b else _key_bias(valid1, d1.dtype)
            m0_4d = query_bias
            m1_4d = gallery_bias
            mc_4d = (gallery_bias, query_bias)
        elif not (all_v0_b and all_v1_b):
            mc_4d = valid0[:, None, :, None] & valid1[:, None, None, :]

        with sdpa_priority_ctx(self._use_cudnn_sdp):
            for index, layer in enumerate(self.transformers):
                if index == 0 and gallery_prefix is not None:
                    d0 = layer.self_attn(d0, enc0, m0_4d, inplace=False)
                    # Do not mutate gallery_prefix[0] when repeats == 1.
                    d0, d1 = layer.cross_attn(d0, d1, mc_4d, inplace0=True, inplace1=False)
                else:
                    d0, d1 = layer(d0, d1, enc0, enc1, m0_4d, m1_4d, mc_4d, inplace=(index > 0))

                if use_neg_exit and index in (2, 4, 5) and d0.size(0) >= 4:
                    thr_i = _LG_CONF_THRS[index]
                    c0, c1 = self.token_confidence[index](d0, d1)
                    frac = (
                        ((c0 > thr_i) & valid0).sum(dim=1) + ((c1 > thr_i) & valid1).sum(dim=1)
                    ).float() / (valid0.sum(dim=1) + valid1.sum(dim=1)).clamp_min(1).float()
                    if is_rot_vec is not None:
                        f_thr_v = torch.where(
                            is_rot_vec,
                            torch.full_like(frac, 0.95),
                            torch.full_like(frac, 0.96 if index == 2 else 0.95),
                        )
                        cand = frac >= f_thr_v
                    else:
                        f_thr_s = 0.95 if (rescue_exit_mode or index > 2) else 0.96
                        cand = frac >= f_thr_s
                    ci = torch.nonzero(cand, as_tuple=False).squeeze(-1)
                    if ci.numel():
                        mx0_v, m0_i, m1_i = self.log_assignment[index].match_mnn(d0[ci], d1[ci], valid0[ci], valid1[ci])
                        idx0_i = torch.arange(m0_i.shape[1], device=m0_i.device)[None]
                        mut_i = idx0_i == m1_i.gather(1, m0_i)
                        ms_i = torch.where(mut_i, mx0_v.exp(), torch.zeros_like(mx0_v))
                        nm_i = (mut_i & valid0[ci] & valid1[ci].gather(1, m0_i) & (ms_i > self.filter_threshold)).sum(dim=1)
                        if is_rot_vec is not None:
                            lim_rot = 3 if index == 2 else (4 if index == 4 else 5)
                            lim_nrm = 1 if index == 2 else (2 if index == 4 else 3)
                            m_lim_v = torch.where(is_rot_vec[ci], lim_rot, lim_nrm)
                            drop_sub = nm_i < m_lim_v
                        else:
                            if rescue_exit_mode:
                                m_lim_s = 3 if index == 2 else (4 if index == 4 else 5)
                            else:
                                m_lim_s = 1 if index == 2 else (2 if index == 4 else 3)
                            drop_sub = nm_i < m_lim_s
                        cur_b = d0.size(0)
                        keep = torch.ones(cur_b, device=d0.device, dtype=torch.bool)
                        keep[ci] = ~drop_sub
                        ki = torch.nonzero(keep, as_tuple=False).squeeze(-1)
                        n_drop = cur_b - ki.numel()
                        if n_drop == cur_b:
                            return (
                                torch.full((orig_b, out_n0), -1, device=d0.device, dtype=torch.long),
                                torch.zeros((orig_b, out_n0), device=d0.device, dtype=torch.float32),
                            )
                        if n_drop >= 4 or (n_drop > 0 and n_drop * 4 >= cur_b):
                            if orig_idx is None:
                                orig_idx = ki
                            else:
                                orig_idx = orig_idx[ki]
                            d0 = d0[ki]
                            d1 = d1[ki]
                            enc0 = enc0[:, ki]
                            enc1 = enc1[:, ki]
                            valid0 = valid0[ki]
                            valid1 = valid1[ki]
                            if is_rot_vec is not None:
                                is_rot_vec = is_rot_vec[ki]
                            if m0_4d is not None:
                                m0_4d = m0_4d[ki]
                            if m1_4d is not None:
                                m1_4d = m1_4d[ki]
                            if isinstance(mc_4d, tuple):
                                mc_4d = (m1_4d, m0_4d)
                            elif mc_4d is not None:
                                mc_4d = mc_4d[ki]

        if trim:
            # Restore the assignment and reduction shapes, including fully masked rows.
            valid0, valid1 = original0, original1
            if n0 < valid0.size(1):
                d0 = F.pad(d0, (0, 0, 0, valid0.size(1) - n0))
            if n1 < valid1.size(1):
                d1 = F.pad(d1, (0, 0, 0, valid1.size(1) - n1))
        max0_val, m0, m1 = self.log_assignment[-1].match_mnn(d0, d1, valid0, valid1)
        idx0 = torch.arange(m0.shape[1], device=m0.device)[None]
        mutual0 = idx0 == m1.gather(1, m0)
        mscores0 = torch.where(mutual0, max0_val.exp(), torch.zeros_like(max0_val))
        keep0 = mutual0 & valid0 & valid1.gather(1, m0) & (mscores0 > self.filter_threshold)
        m0_out = torch.where(keep0, m0, torch.full_like(m0, -1))
        ms_out = torch.where(keep0, mscores0, torch.zeros_like(mscores0))
        if orig_idx is not None:
            m0_full = torch.full((orig_b, out_n0), -1, device=m0_out.device, dtype=m0_out.dtype)
            ms_full = torch.zeros((orig_b, out_n0), device=ms_out.device, dtype=ms_out.dtype)
            m0_full[orig_idx, : m0_out.size(1)] = m0_out
            ms_full[orig_idx, : ms_out.size(1)] = ms_out
            return m0_full, ms_full
        if m0_out.size(1) < out_n0:
            pad_r = out_n0 - m0_out.size(1)
            m0_out = F.pad(m0_out, (0, pad_r), value=-1)
            ms_out = F.pad(ms_out, (0, pad_r), value=0.0)
        return m0_out, ms_out


def _solve_local_geometry(
    src: np.ndarray,
    dst: np.ndarray,
    scores: np.ndarray,
    q_side: float,
    search_side: int,
) -> tuple[int, float, float, float, tuple[float, float] | None, float, np.ndarray | None]:
    if len(src) < 4:
        return 0, 0.0, 0.0, 999.0, None, 0.0, None

    q_center = np.array([q_side * 0.5, q_side * 0.5, 1.0], dtype=np.float64)
    n_inl = 0
    cov = 0.0
    reproj = 999.0
    est_scale = 0.0
    c: np.ndarray | None = None
    inl_scores_sum = 0.0
    best_mask: np.ndarray | None = None

    A, mask = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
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
            0.13 <= cand_scale <= 3.5
            and cand_n >= 4
            and _center_in_bounds(cand_c, search_side, search_side)
        ):
            src_inl = src[inl_mask]
            dst_inl = dst[inl_mask]
            cand_cov = _grid_coverage_4x4(src_inl, q_side)
            if cand_scale >= 0.25 or (cand_n >= 8 and cand_cov >= 0.25):
                n_inl = cand_n
                est_scale = cand_scale
                c = cand_c
                cov = cand_cov
                pred = src_inl @ A[:, :2].T + A[:, 2]
                reproj = float(np.linalg.norm(pred - dst_inl, axis=1).mean())
                inl_scores_sum = float(scores[inl_mask].sum())
                best_mask = inl_mask

    try_refine = n_inl >= 10 and cov >= 0.25 and len(src) >= 10
    try_rescue = (not try_refine) and n_inl >= 5 and len(src) >= 12
    if try_refine or try_rescue:
        A2, mask2 = cv2.estimateAffine2D(
            src,
            dst,
            method=_MAGSAC,
            ransacReprojThreshold=4.0,
            maxIters=1000,
            confidence=0.995,
        )
        if A2 is not None and mask2 is not None and np.all(np.isfinite(A2)):
            ok_aff, aff_scale = _affine_condition_ok(A2, 0.13, 3.5, max_aniso=2.2)
            inl2 = mask2.ravel().astype(bool)
            n2 = int(inl2.sum())
            c2 = A2 @ q_center
            if ok_aff and n2 >= 4 and _center_in_bounds(c2, search_side, search_side):
                src_inl2 = src[inl2]
                dst_inl2 = dst[inl2]
                cov2 = _grid_coverage_4x4(src_inl2, q_side)
                if aff_scale < 0.25 and not (n2 >= 8 and cov2 >= 0.25):
                    continue_aff = False
                else:
                    continue_aff = True
                pred2 = src_inl2 @ A2[:, :2].T + A2[:, 2]
                reproj2 = float(np.linalg.norm(pred2 - dst_inl2, axis=1).mean())
                if try_refine:
                    accept = (
                        continue_aff
                        and c is not None
                        and n2 >= n_inl
                        and cov2 >= 0.25
                        and math.hypot(float(c2[0] - c[0]), float(c2[1] - c[1]))
                        <= 0.35 * q_side * est_scale
                    )
                else:
                    accept = continue_aff and n2 >= max(9, n_inl + 3) and cov2 >= 0.3125 and reproj2 <= 3.0
                if accept:
                    c = c2
                    n_inl = n2
                    est_scale = aff_scale
                    cov = cov2
                    reproj = reproj2
                    inl_scores_sum = float(scores[inl2].sum())
                    best_mask = inl2

    if n_inl < 4 or c is None:
        return 0, 0.0, 0.0, 999.0, None, 0.0, None

    geo_score = inl_scores_sum * (0.45 + 0.55 * cov)
    return n_inl, geo_score, cov, reproj, (float(c[0]), float(c[1])), est_scale, best_mask


class LocalQueryBank:
    def __init__(
        self,
        kpts_views: torch.Tensor,
        desc_views: torch.Tensor,
        valid_views: torch.Tensor,
        q_res: int,
        deferred_gray: torch.Tensor | None = None,
        view_count: int = 1,
        view_batch_size: int = 64,
    ) -> None:
        self.deferred_gray = deferred_gray
        self.view_batch_size = view_batch_size
        self.ready: np.ndarray | None = None
        if deferred_gray is not None:
            first_points = kpts_views[:, 0].detach().cpu().numpy()
            first_valid_len = valid_views[:, 0].sum(dim=-1).detach().cpu().numpy().astype(np.int32)
            full_q_kpts = int(valid_views.size(-1))
            self.kpts_views_np = np.zeros((len(first_points), view_count, *first_points.shape[1:]), dtype=first_points.dtype)
            self.kpts_views_np[:, 0] = first_points
            self.valid_len_np = np.zeros((len(first_points), view_count), dtype=np.int32)
            self.valid_len_np[:, 0] = first_valid_len
            self.valid_all_np = np.zeros((len(first_points), view_count), dtype=np.bool_)
            self.valid_all_np[:, 0] = first_valid_len == full_q_kpts

            def reserve(first: torch.Tensor) -> torch.Tensor:
                slots = first.new_zeros((first.size(0), view_count, *first.shape[2:]))
                slots[:, 0].copy_(first[:, 0])
                return slots

            kpts_views = reserve(kpts_views)
            desc_views = reserve(desc_views)
            valid_views = reserve(valid_views)
            self.ready = np.zeros((kpts_views.size(0), view_count), dtype=np.bool_)
            self.ready[:, 0] = True
        else:
            self.kpts_views_np = kpts_views.detach().cpu().numpy()
            self.valid_len_np = valid_views.sum(dim=-1).detach().cpu().numpy().astype(np.int32)
            self.valid_all_np = self.valid_len_np == int(valid_views.size(-1))
        self.kpts_views = kpts_views
        self.desc_views = desc_views
        self.valid_views = valid_views
        self.q_res = q_res

    @torch.inference_mode()
    def to_device(self, device: torch.device) -> None:
        self.kpts_views = self.kpts_views.to(device=device, non_blocking=True)
        self.desc_views = self.desc_views.to(device=device, non_blocking=True)
        self.valid_views = self.valid_views.to(device=device, non_blocking=True)
        if self.deferred_gray is not None:
            self.deferred_gray = self.deferred_gray.to(device=device, non_blocking=True)


class LocalMatcher:
    def __init__(
        self,
        sp_path: str,
        lg_path: str,
        device: torch.device,
        q_res: int = 256,
        search_res: int = 448,
        q_kpts: int = 384,
        r_kpts: int = 768,
        context_mult: float = 2.4,
        filter_threshold: float = 0.20,
        sp_state: dict[str, torch.Tensor] | None = None,
        lg_state: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.device = device
        self.q_res = int(q_res)
        self.search_res = int(search_res)
        self.q_kpts = int(q_kpts)
        self.r_kpts = int(r_kpts)
        self.context_mult = float(context_mult)
        self.use_half = device.type == "cuda"

        if sp_state is None:
            sp_state = torch.load(sp_path, map_location=device, weights_only=True)
        with torch.device("meta"):
            sp = SuperPointNet()
        sp.load_state_dict(sp_state, strict=True, assign=True)
        want_sp_half = self.use_half and os.environ.get("ZM_SP_FP16", "1").strip() not in ("0", "false", "False")
        self.sp = sp.to(device=device, dtype=torch.float16 if want_sp_half else torch.float32).eval()
        self._sp_half = next(self.sp.parameters()).dtype == torch.float16
        use_sp_cl = (
            self._sp_half
            and device.type == "cuda"
            and bool(torch.backends.cudnn.enabled)
            and os.environ.get("ZM_SP_CHANNELS_LAST", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        if use_sp_cl:
            self.sp = self.sp.to(memory_format=torch.channels_last)
            self.sp.conv1a = self.sp.conv1a.to(memory_format=torch.contiguous_format)
            self.sp._use_cl = True
        self.sp.configure_cuda_graphs(device)
        n_rc = max(4, min(32 if os.name != "nt" else 8, int(os.cpu_count() or 8)))
        self._ransac_pool = ThreadPoolExecutor(max_workers=n_rc)
        self._decode_exec = ThreadPoolExecutor(max_workers=2)
        self._lg_chunk_bs = 64

        if lg_state is None:
            lg_state = torch.load(lg_path, map_location=device, weights_only=True)
        if any(k.endswith(".__g8") for k in lg_state):
            lg_state = _unpack_state_to_device(lg_state, device)
        with torch.device("meta"):
            lg = LightGlueNet(filter_threshold=filter_threshold)
        lg.load_official_state(lg_state)
        self.lg = lg.to(device=device, dtype=torch.float16 if self.use_half else torch.float32).eval()
        self.lg.pack_fast_weights()
        self._size0_base = torch.tensor([float(self.q_res), float(self.q_res)], device=device)
        self._size1_base = torch.tensor([float(self.search_res), float(self.search_res)], device=device)

    @torch.inference_mode()
    def to_device(self, device: torch.device) -> None:
        self.sp = self.sp.to(device=device)
        use_sp_cl = (
            self._sp_half
            and device.type == "cuda"
            and bool(torch.backends.cudnn.enabled)
            and os.environ.get("ZM_SP_CHANNELS_LAST", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        if use_sp_cl:
            self.sp = self.sp.to(memory_format=torch.channels_last)
            self.sp.conv1a = self.sp.conv1a.to(memory_format=torch.contiguous_format)
        self.sp._use_cl = use_sp_cl
        self.sp.configure_cuda_graphs(device)
        self.lg = self.lg.to(device=device)
        self.lg.pack_fast_weights()
        self.device = device
        self._size0_base = self._size0_base.to(device=device)
        self._size1_base = self._size1_base.to(device=device)

    @classmethod
    def resolve_paths(cls, models_dir: str) -> tuple[str, str] | None:
        sp_override = os.environ.get("ZM_SP_CKPT")
        sp_names = (sp_override,) if sp_override else ("superpoint_v1_fp16.pth", "superpoint_v1.pth")
        sp_path = None
        for name in sp_names:
            p = name if os.path.isabs(name) else os.path.join(models_dir, name)
            if os.path.isfile(p):
                sp_path = p
                break
        lg_override = os.environ.get("ZM_LG_CKPT")
        lg_names = (
            (lg_override,)
            if lg_override
            else ("superpoint_lightglue_fp16.pth", "superpoint_lightglue.pth")
        )
        lg_path = None
        for name in lg_names:
            p = name if os.path.isabs(name) else os.path.join(models_dir, name)
            if os.path.isfile(p):
                lg_path = p
                break
        if sp_path is None or lg_path is None:
            return None
        return sp_path, lg_path

    @classmethod
    def preload_cpu_states(
        cls, models_dir: str
    ) -> tuple[str, str, dict[str, torch.Tensor], dict[str, torch.Tensor]] | None:
        paths = cls.resolve_paths(models_dir)
        if paths is None:
            return None
        sp_path, lg_path = paths
        sp_state = load_state_cpu(sp_path)
        lg_state = load_state_cpu(lg_path)
        return sp_path, lg_path, sp_state, lg_state

    @classmethod
    def try_load(
        cls,
        models_dir: str,
        device: torch.device,
        q_res: int = 256,
        search_res: int = 448,
        preloaded: tuple[str, str, dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
    ) -> LocalMatcher | None:
        if preloaded is not None:
            sp_path, lg_path, sp_state, lg_state = preloaded
        else:
            paths = cls.resolve_paths(models_dir)
            if paths is None:
                return None
            sp_path, lg_path = paths
            sp_state = None
            lg_state = None
        thr_raw = os.environ.get("ZM_LG_THR")
        thr = float(thr_raw) if thr_raw else 0.20
        return cls(
            sp_path,
            lg_path,
            device,
            q_res=q_res,
            search_res=search_res,
            filter_threshold=thr,
            sp_state=sp_state,
            lg_state=lg_state,
        )

    @torch.inference_mode()
    def encode_queries(
        self, patch_imgs: Sequence[np.ndarray | None], batch_size: int = 64
    ) -> LocalQueryBank:
        n = len(patch_imgs)
        dtype = torch.float16 if self.use_half else torch.float32
        use_rot8 = os.environ.get("ZM_LG_ROT8", "1").strip() in ("1", "true", "True")
        use_rot5 = use_rot8 or (os.environ.get("ZM_LG_ROT5", "0").strip() in ("1", "true", "True"))
        n_views = 8 if use_rot8 else (5 if use_rot5 else 2)
        if n == 0:
            ek = torch.empty((0, n_views, self.q_kpts, 2), device=self.device, dtype=torch.float32)
            ed = torch.empty((0, n_views, self.q_kpts, 256), device=self.device, dtype=dtype)
            ev = torch.empty((0, n_views, self.q_kpts), device=self.device, dtype=torch.bool)
            return LocalQueryBank(ek, ed, ev, self.q_res)

        kv_list: list[torch.Tensor] = []
        dv_list: list[torch.Tensor] = []
        vv_list: list[torch.Tensor] = []
        deferred: list[torch.Tensor] = []
        lazy_views = os.environ.get("ZM_SP_LAZY_VIEWS", "1").strip().lower() not in ("0", "false", "no", "off")
        step = max(1, int(batch_size))
        for start in range(0, n, step):
            chunk = patch_imgs[start : start + step]
            batch = torch.cat([prep_patch_tensor(img, self.q_res, self.device) for img in chunk], dim=0)
            gray = _rgb_to_gray_01(batch)
            if lazy_views:
                deferred.append(gray.half() if self._sp_half else gray)
                views = (deferred[-1],)
            elif use_rot8:
                gf = gray.flip(-1)
                views = (
                    gray,
                    gf,
                    torch.rot90(gray, 1, (-2, -1)),
                    torch.rot90(gray, 2, (-2, -1)),
                    torch.rot90(gray, 3, (-2, -1)),
                    torch.rot90(gf, 1, (-2, -1)),
                    torch.rot90(gf, 2, (-2, -1)),
                    torch.rot90(gf, 3, (-2, -1)),
                )
            elif use_rot5:
                views = (
                    gray,
                    gray.flip(-1),
                    torch.rot90(gray, 1, (-2, -1)),
                    torch.rot90(gray, 2, (-2, -1)),
                    torch.rot90(gray, 3, (-2, -1)),
                )
            else:
                views = (gray, gray.flip(-1))
            vk, vd, vv = [], [], []
            for gv in views:
                gv_in = gv.half() if self._sp_half else gv
                kpts, desc, valid = self.sp.extract(gv_in, self.q_kpts)
                vk.append(kpts)
                vd.append(desc.half() if self.use_half else desc)
                vv.append(valid)
            kv_list.append(torch.stack(vk, dim=1))
            dv_list.append(torch.stack(vd, dim=1))
            vv_list.append(torch.stack(vv, dim=1))

        return LocalQueryBank(
            kpts_views=torch.cat(kv_list, dim=0).contiguous(),
            desc_views=torch.cat(dv_list, dim=0).contiguous(),
            valid_views=torch.cat(vv_list, dim=0).contiguous(),
            q_res=self.q_res,
            deferred_gray=torch.cat(deferred) if deferred else None,
            view_count=n_views,
            view_batch_size=step,
        )

    @torch.inference_mode()
    def _ensure_query_views(self, bank: LocalQueryBank, q_indices: Sequence[int], views: Sequence[int]) -> None:
        gray, ready = bank.deferred_gray, bank.ready
        if gray is None or ready is None or not any(views):
            return
        ids = np.unique(np.asarray(q_indices, dtype=np.int64))
        requested = np.asarray(tuple(dict.fromkeys(views)), dtype=np.int64)
        view_pos, query_pos = np.nonzero(~ready[np.ix_(ids, requested)].T)
        if not query_pos.size:
            return
        rows, slots = ids[query_pos], requested[view_pos]
        row_idx, slot_idx = torch.as_tensor(np.stack((rows, slots)), device=gray.device).unbind()
        step = bank.view_batch_size
        points = []
        valids_all = []
        for start in range(0, len(rows), step):
            part = slice(start, start + step)
            qi, vi = row_idx[part], slot_idx[part]
            source = gray.index_select(0, qi)
            chunk_views = slots[part]
            boundaries = [0, *(np.flatnonzero(np.diff(chunk_views)) + 1).tolist(), len(chunk_views)]
            fragments = []
            for left, right in zip(boundaries, boundaries[1:]):
                dv = _LG_VIEW_TO_DIHEDRAL[chunk_views[left]]
                batch = source[left:right]
                if dv >= 4:
                    batch = batch.flip(-1)
                if dv % 4:
                    batch = torch.rot90(batch, dv % 4, (-2, -1))
                fragments.append(batch)
            inputs = torch.cat(fragments, dim=0) if len(fragments) > 1 else fragments[0]
            kpts, desc, valid = self.sp.extract(inputs, self.q_kpts)
            bank.kpts_views[qi, vi] = kpts
            bank.desc_views[qi, vi] = desc.to(dtype=bank.desc_views.dtype)
            bank.valid_views[qi, vi] = valid
            points.append(kpts)
            valids_all.append(valid.sum(dim=-1))
        packed = torch.cat(points, dim=0) if len(points) > 1 else points[0]
        packed_len = (torch.cat(valids_all, dim=0) if len(valids_all) > 1 else valids_all[0]).cpu().numpy().astype(np.int32)
        bank.kpts_views_np[rows, slots] = packed.cpu().numpy()
        bank.valid_len_np[rows, slots] = packed_len
        bank.valid_all_np[rows, slots] = packed_len == int(bank.valid_views.size(-1))
        ready[rows, slots] = True
        if ready.all():
            bank.deferred_gray = None
            bank.ready = None

    def _decode_one(
        self,
        k_i: int,
        idx1: np.ndarray,
        msc_row: np.ndarray,
        qk_row: np.ndarray,
        rk_row: np.ndarray,
        tf_wide: SimilarityTransform,
        q_view_idx: int,
    ) -> LocalGeoResult:
        good = idx1 >= 0
        if int(good.sum()) < 4:
            return LocalGeoResult.empty()
        src = qk_row[good].astype(np.float32)
        dst = rk_row[idx1[good]].astype(np.float32)
        sc_v = msc_row[good].astype(np.float32)
        n_inl, g_sc, cov, reproj, c_px, est_sc, inl_m = _solve_local_geometry(
            src, dst, sc_v, float(self.q_res), self.search_res
        )
        if n_inl >= 4 and c_px is not None:
            u_c = (c_px[0] + 0.5) / float(self.search_res) - 0.5
            v_c = (c_px[1] + 0.5) / float(self.search_res) - 0.5
            u_v, v_v = dihedral_vec(u_c, v_c, tf_wide.view_idx)
            gx = tf_wide.cx + tf_wide.a * u_v - tf_wide.b * v_v
            gy = tf_wide.cy + tf_wide.b * u_v + tf_wide.a * v_v
            phys_scale = est_sc * (float(self.q_res) / float(self.search_res)) * tf_wide.scale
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
            return LocalGeoResult(
                inliers=n_inl,
                score=float(g_sc),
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
        return LocalGeoResult.empty()

    def _decode_matches(
        self,
        m0_np: np.ndarray,
        msc_np: np.ndarray,
        qk_np: np.ndarray,
        rk_np: np.ndarray,
        wide_tfs: Sequence[SimilarityTransform],
        q_view_idx: int = 0,
    ) -> list[LocalGeoResult]:
        n = len(wide_tfs)
        if n <= 1:
            return [
                self._decode_one(k_i, m0_np[k_i], msc_np[k_i], qk_np[k_i], rk_np[k_i], wide_tfs[k_i], q_view_idx)
                for k_i in range(n)
            ]
        return list(
            self._ransac_pool.map(
                lambda k_i: self._decode_one(
                    k_i, m0_np[k_i], msc_np[k_i], qk_np[k_i], rk_np[k_i], wide_tfs[k_i], q_view_idx
                ),
                range(n),
            )
        )

    @torch.inference_mode()
    def encode_gallery(self, r_gray: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_in = r_gray.half() if self._sp_half else r_gray
        rkpts, rdesc, rvalid = self.sp.extract(r_in, self.r_kpts)
        return rkpts, rdesc.half() if self.use_half else rdesc, rvalid

    @torch.inference_mode()
    def verify_gray_batch_async(
        self,
        r_gray: torch.Tensor,
        qbank: LocalQueryBank,
        q_indices: Sequence[int],
        wide_tfs: Sequence[SimilarityTransform],
        views: Sequence[int] | None = None,
        min_rot_inl: int = 0,
        *,
        rescue: bool = False,
    ) -> Future[list[LocalGeoResult]]:
        if len(q_indices) == 0 or (views is not None and len(views) == 0):
            fut0: Future[list[LocalGeoResult]] = Future()
            fut0.set_result([LocalGeoResult.empty() for _ in q_indices])
            return fut0
        return self.verify_gallery_batch_async(
            self.encode_gallery(r_gray), qbank, q_indices, wide_tfs, views, min_rot_inl, rescue=rescue
        )

    def _rotation_needs_replay(
        self,
        matches: torch.Tensor,
        scores: torch.Tensor,
        qk: np.ndarray,
        rk: np.ndarray,
        min_rot_inl: int,
    ) -> bool:
        # FP16 key bias is only a negative screen. Keep one inlier of margin
        # and replay the entire original batch, since regrouping changes scores.
        guard = min_rot_inl - 1
        idx = matches.cpu().numpy()
        possible = np.flatnonzero((idx >= 0).sum(axis=1) >= guard)
        if not possible.size:
            return False
        confidence = scores.cpu().numpy()
        for row in possible:
            view, pair = divmod(int(row), len(rk))
            good = idx[row] >= 0
            inliers = _solve_local_geometry(
                qk[view, pair, good].astype(np.float32),
                rk[pair, idx[row, good]].astype(np.float32),
                confidence[row, good].astype(np.float32),
                float(self.q_res), self.search_res,
            )[0]
            if inliers >= guard:
                return True
        return False

    @torch.inference_mode()
    def verify_gallery_batch_async(
        self,
        gallery: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        qbank: LocalQueryBank,
        q_indices: Sequence[int],
        wide_tfs: Sequence[SimilarityTransform],
        views: Sequence[int] | None = None,
        min_rot_inl: int = 0,
        *,
        rescue: bool = False,
    ) -> Future[list[LocalGeoResult]]:
        b = len(q_indices)
        n_views = qbank.kpts_views.shape[1]
        active_views = tuple(v for v in (range(n_views) if views is None else views) if 0 <= v < n_views)
        if not b or not active_views:
            fut_e: Future[list[LocalGeoResult]] = Future()
            fut_e.set_result([LocalGeoResult.empty() for _ in range(b)])
            return fut_e
        if qbank.deferred_gray is not None:
            self._ensure_query_views(qbank, q_indices, active_views)
        view_to_dihedral = _LG_VIEW_TO_DIHEDRAL
        size0_base = self._size0_base
        size1_base = self._size1_base
        rkpts, rdesc, rvalid = gallery
        q_idx_t = torch.tensor(q_indices, device=self.device, dtype=torch.long)
        q_idx_np = np.asarray(q_indices, dtype=np.int64)
        tfs_snap = list(wide_tfs)
        n_av = len(active_views)
        fast_sdpa = os.environ.get("ZM_LG_FAST_SDPA", "1").strip().lower() not in ("0", "false", "no", "off")
        trim_pad = os.environ.get("ZM_LG_TRIM_PADDING", "0") == "1"
        smart_trim = (not trim_pad) and os.environ.get("ZM_LG_SMART_TRIM", "1").strip().lower() not in ("0", "false", "no", "off")
        orig_n0 = int(qbank.valid_views.size(-1))
        orig_n1 = int(rvalid.size(1))
        if smart_trim and orig_n1 > 0:
            r_sums = rvalid.sum(dim=1)
            r_min, r_max = torch.stack((r_sums.amin(), r_sums.amax())).tolist()
            n1_eff = min(orig_n1, max(32, ((int(r_max) + 15) // 16) * 16))
            if n1_eff < orig_n1:
                rkpts = rkpts[:, :n1_eff]
                rdesc = rdesc[:, :n1_eff]
                rvalid = rvalid[:, :n1_eff]
            all_v1_once: bool | None = (int(r_min) == n1_eff) if fast_sdpa else False
        else:
            all_v1_once = (bool(rvalid.all()) if fast_sdpa else False) if not trim_pad else None
        q_val_all = qbank.valid_all_np[q_idx_np]
        q_val_len = qbank.valid_len_np[q_idx_np]
        if n_av == 1:
            v0 = active_views[0]
            qkpts = qbank.kpts_views[q_idx_t, v0]
            qdesc = qbank.desc_views[q_idx_t, v0]
            qvalid = qbank.valid_views[q_idx_t, v0]
            if smart_trim and orig_n0 > 0:
                ql0 = q_val_len[:, v0]
                n0_eff = min(orig_n0, max(32, ((int(ql0.max()) + 15) // 16) * 16))
                if n0_eff < orig_n0:
                    qkpts = qkpts[:, :n0_eff]
                    qdesc = qdesc[:, :n0_eff]
                    qvalid = qvalid[:, :n0_eff]
                all_v0_one: bool | None = (int(ql0.min()) == n0_eff) if fast_sdpa else False
            else:
                all_v0_one = bool(q_val_all[:, v0].all()) if (fast_sdpa and not trim_pad) else None
            neg_m_one = min_rot_inl if (min_rot_inl >= 8 and v0 >= 2) else 0
            m0, msc = self.lg.match_batch(
                qkpts,
                qdesc,
                qvalid,
                size0_base.expand(b, 2),
                rkpts,
                rdesc,
                rvalid,
                size1_base.expand(b, 2),
                all_v0=all_v0_one,
                all_v1=all_v1_once,
                orig_n0=orig_n0,
                neg_exit_min_m=neg_m_one,
            )
            qk_np = qbank.kpts_views_np[q_idx_np, v0]
            dv = view_to_dihedral[v0]
            if self.device.type == "cuda":
                pool_p = getattr(self, "_pin_pool", None)
                if pool_p is None:
                    pool_p = PinnedBufferPool()
                    self._pin_pool = pool_p
                m0_i32 = m0.to(torch.int32)
                m0_cpu, r_m0 = pool_p.copy_async(m0_i32)
                msc_cpu, r_msc = pool_p.copy_async(msc)
                rk_cpu, r_rk = pool_p.copy_async(rkpts)
                ev_lg = torch.cuda.Event()
                ev_lg.record()

                def _finish() -> list[LocalGeoResult]:
                    try:
                        ev_lg.synchronize()
                        out = self._decode_matches(
                            m0_cpu.numpy(), msc_cpu.numpy(), qk_np, rk_cpu.numpy(), tfs_snap, q_view_idx=dv
                        )
                    finally:
                        pool_p.release(r_m0)
                        pool_p.release(r_msc)
                        pool_p.release(r_rk)
                    if min_rot_inl > 0 and v0 >= 2:
                        out = [r if r.inliers >= min_rot_inl else LocalGeoResult.empty() for r in out]
                    return out

                return self._decode_exec.submit(_finish)
            rk_np = rkpts.cpu().numpy()
            m0_np = m0.cpu().numpy()
            msc_np = msc.cpu().numpy()

            def _finish() -> list[LocalGeoResult]:
                out = self._decode_matches(m0_np, msc_np, qk_np, rk_np, tfs_snap, q_view_idx=dv)
                if min_rot_inl > 0 and v0 >= 2:
                    out = [r if r.inliers >= min_rot_inl else LocalGeoResult.empty() for r in out]
                return out

            return self._decode_exec.submit(_finish)

        v_per_chunk = max(1, self._lg_chunk_bs // b)
        screen = (rescue and min_rot_inl >= 5 and self.use_half
                  and os.environ.get("ZM_LG_ROT_SCREEN", "0") == "1"
                  and not trim_pad)
        rescue_bias = rescue and not screen and os.environ.get("ZM_LG_RESCUE_BIAS", "0") == "1"
        qk_all_np = np.transpose(qbank.kpts_views_np[q_idx_np][:, active_views], (1, 0, 2, 3))
        rk_np_screen = rkpts.cpu().numpy() if screen else None
        gallery_prefix = None
        if not trim_pad and os.environ.get("ZM_LG_SHARE_PREFIX", "1").strip().lower() not in ("0", "false", "no", "off"):
            gallery_prefix = self.lg.prepare_gallery_prefix(
                rkpts, rdesc, rvalid, size1_base.expand(b, 2), all_v1=all_v1_once
            )
        m0_parts: list[torch.Tensor] = []
        msc_parts: list[torch.Tensor] = []
        for vs in range(0, n_av, v_per_chunk):
            sub_vs = active_views[vs : vs + v_per_chunk]
            nv = len(sub_vs)
            if smart_trim and orig_n0 > 0:
                ql_c = q_val_len[:, sub_vs]
                n0_c = min(orig_n0, max(32, ((int(ql_c.max()) + 15) // 16) * 16))
                all_v0_c: bool | None = (int(ql_c.min()) == n0_c) if fast_sdpa else False
            else:
                n0_c = orig_n0
                all_v0_c = bool(q_val_all[:, sub_vs].all()) if (fast_sdpa and not trim_pad) else None
            if nv == 1:
                v_id = sub_vs[0]
                qkv = qbank.kpts_views[q_idx_t, v_id]
                qdv = qbank.desc_views[q_idx_t, v_id]
                qvv = qbank.valid_views[q_idx_t, v_id]
                rkv, rdv, rvv = rkpts, rdesc, rvalid
            else:
                sub_v_t = torch.tensor(sub_vs, device=self.device, dtype=torch.long)
                qkv = qbank.kpts_views[q_idx_t[:, None], sub_v_t[None, :]].transpose(0, 1).reshape(nv * b, -1, 2)
                qdv = qbank.desc_views[q_idx_t[:, None], sub_v_t[None, :]].transpose(0, 1).reshape(nv * b, -1, 256)
                qvv = qbank.valid_views[q_idx_t[:, None], sub_v_t[None, :]].transpose(0, 1).reshape(nv * b, -1)
                if gallery_prefix is None:
                    rkv = rkpts.unsqueeze(0).expand(nv, -1, -1, -1).reshape(nv * b, rkpts.shape[1], 2)
                    rdv = rdesc.unsqueeze(0).expand(nv, -1, -1, -1).reshape(nv * b, rdesc.shape[1], 256)
                    rvv = rvalid.unsqueeze(0).expand(nv, -1, -1).reshape(nv * b, rvalid.shape[1])
                else:
                    rkv, rdv, rvv = rkpts, rdesc, rvalid
            if smart_trim and n0_c < qvv.size(1):
                qkv = qkv[:, :n0_c]
                qdv = qdv[:, :n0_c]
                qvv = qvv[:, :n0_c]
            args = (qkv, qdv, qvv, size0_base.expand(nv * b, 2),
                    rkv, rdv, rvv, size1_base.expand(nv * b, 2))
            screen_chunk = screen and gallery_prefix is None and min(sub_vs) >= 2
            if screen_chunk:
                neg_m_c: int | torch.Tensor | None = None
            elif min_rot_inl >= 8:
                rot_flags = [v >= 2 for v in sub_vs]
                if all(rot_flags):
                    neg_m_c = min_rot_inl
                elif not any(rot_flags):
                    neg_m_c = 0
                else:
                    neg_m_c = torch.tensor(rot_flags, device=self.device, dtype=torch.bool).repeat_interleave(b)
            else:
                neg_m_c = 0
            m0_c, msc_c = self.lg.match_batch(
                *args,
                gallery_prefix=gallery_prefix,
                key_bias=rescue_bias or screen_chunk,
                all_v0=all_v0_c,
                all_v1=all_v1_once,
                orig_n0=orig_n0,
                neg_exit_min_m=neg_m_c,
            )
            if screen_chunk:
                assert rk_np_screen is not None
                if self._rotation_needs_replay(m0_c, msc_c, qk_all_np[vs : vs + nv], rk_np_screen, min_rot_inl):
                    m0_c, msc_c = self.lg.match_batch(*args, all_v0=all_v0_c, all_v1=all_v1_once)
                else:
                    m0_c.fill_(-1)
                    msc_c.zero_()
            m0_parts.append(m0_c.reshape(nv, b, -1))
            msc_parts.append(msc_c.reshape(nv, b, -1))

        if self.device.type == "cuda":
            pool_p = getattr(self, "_pin_pool", None)
            if pool_p is None:
                pool_p = PinnedBufferPool()
                self._pin_pool = pool_p
            m0_all_t = torch.cat(m0_parts, dim=0).to(torch.int32)
            msc_all_t = torch.cat(msc_parts, dim=0)
            m0_all_cpu, r_m0a = pool_p.copy_async(m0_all_t)
            msc_all_cpu, r_msca = pool_p.copy_async(msc_all_t)
            if rk_np_screen is None:
                rk_all_cpu, r_rka = pool_p.copy_async(rkpts)
            else:
                rk_all_cpu, r_rka = None, None
            ev_lgm = torch.cuda.Event()
            ev_lgm.record()
        else:
            pool_p = None
            m0_all_cpu = None
            msc_all_cpu = None
            rk_all_cpu = None
            r_m0a = r_msca = r_rka = None
            ev_lgm = None
            m0_all_np_sync = torch.cat(m0_parts, dim=0).cpu().numpy()
            msc_all_np_sync = torch.cat(msc_parts, dim=0).cpu().numpy()
            rk_np_sync = rk_np_screen if rk_np_screen is not None else rkpts.cpu().numpy()

        def _finish_multi() -> list[LocalGeoResult]:
            if ev_lgm is not None:
                assert m0_all_cpu is not None and msc_all_cpu is not None and pool_p is not None
                try:
                    ev_lgm.synchronize()
                    m0_all_np = m0_all_cpu.numpy().copy()
                    msc_all_np = msc_all_cpu.numpy().copy()
                    rk_np = rk_all_cpu.numpy().copy() if rk_all_cpu is not None else rk_np_screen
                finally:
                    pool_p.release(r_m0a)
                    pool_p.release(r_msca)
                    pool_p.release(r_rka)
                assert rk_np is not None
            else:
                m0_all_np = m0_all_np_sync
                msc_all_np = msc_all_np_sync
                rk_np = rk_np_sync
            v0_m = active_views[0]
            orig_res = self._decode_matches(
                m0_all_np[0], msc_all_np[0], qk_all_np[0], rk_np, tfs_snap, q_view_idx=view_to_dihedral[v0_m]
            )
            if min_rot_inl > 0 and v0_m >= 2:
                orig_res = [r if r.inliers >= min_rot_inl else LocalGeoResult.empty() for r in orig_res]
            for vi in range(1, n_av):
                v_id = active_views[vi]
                min_needed = 12 if v_id == 1 else 10
                retry_pos = [k_i for k_i, r in enumerate(orig_res) if r.inliers < min_needed]
                if not retry_pos:
                    break
                active_pos = [k_i for k_i in retry_pos if int((m0_all_np[vi, k_i] >= 0).sum()) >= 4]
                if not active_pos:
                    continue
                v_res = self._decode_matches(
                    m0_all_np[vi, active_pos],
                    msc_all_np[vi, active_pos],
                    qk_all_np[vi, active_pos],
                    rk_np[active_pos],
                    [tfs_snap[k_i] for k_i in active_pos],
                    q_view_idx=view_to_dihedral[v_id],
                )
                for k_i, vr in zip(active_pos, v_res):
                    if min_rot_inl > 0 and v_id >= 2 and vr.inliers < min_rot_inl:
                        continue
                    if (vr.score, vr.inliers) > (orig_res[k_i].score, orig_res[k_i].inliers):
                        orig_res[k_i] = vr
            return orig_res

        return self._decode_exec.submit(_finish_multi)

    @torch.inference_mode()
    def verify_gray_batch(
        self,
        r_gray: torch.Tensor,
        qbank: LocalQueryBank,
        q_indices: Sequence[int],
        wide_tfs: Sequence[SimilarityTransform],
        views: Sequence[int] | None = None,
        min_rot_inl: int = 0,
        *,
        rescue: bool = False,
    ) -> list[LocalGeoResult]:
        return self.verify_gray_batch_async(
            r_gray, qbank, q_indices, wide_tfs, views=views, min_rot_inl=min_rot_inl, rescue=rescue
        ).result()

    @torch.inference_mode()
    def verify_for_image(
        self,
        img_gpu: torch.Tensor,
        qbank: LocalQueryBank,
        items: Sequence[tuple[int, SimilarityTransform]],
        batch_size: int = 16,
    ) -> dict[int, LocalGeoResult]:
        if not items:
            return {}

        step = max(1, int(batch_size))
        out: dict[int, LocalGeoResult] = {}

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

            r_gray = _rgb_to_gray_01(torch.cat(crops, dim=0))
            orig_res = self.verify_gray_batch(r_gray, qbank, q_indices, wide_tfs)
            for q_idx, res in zip(q_indices, orig_res):
                prev = out.get(q_idx)
                if prev is None or (res.score, res.inliers) > (prev.score, prev.inliers):
                    out[q_idx] = res

        return out
