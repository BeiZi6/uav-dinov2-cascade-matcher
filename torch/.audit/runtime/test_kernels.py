import os, sys, math
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "v17"))
os.environ.update(
    ZM_CUDNN="0",
    ZM_MODELS=os.path.join(ROOT, "v17", "models"),
    ZM_NVRTC_CACHE_DIR=os.path.join(ROOT, ".audit", "runtime", "native"),
    CUDA_DISABLE_PTX_JIT="1",
    CUDA_CACHE_DISABLE="1",
)
torch.backends.cudnn.enabled = False
dev = torch.device("cuda")
torch.manual_seed(42)

def bench(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

with torch.inference_mode():
    print("=== 1. WMMA CONV3X3 (smem weight-staged) ===")
    from zmatch.t0_native.conv3x3_nhwc_cuda import conv3x3_nhwc_cublas, pack_fast_weights
    from zmatch.local_geo import SuperPointNet, LightGlueNet, _simple_nms, _apply_rotary_emb
    sp = SuperPointNet().to(dev).half().eval()
    pack_fast_weights(sp)
    x1 = torch.randn((16, 384, 384, 64), device=dev, dtype=torch.float16)
    y_cb = conv3x3_nhwc_cublas(x1, sp.conv1b, pool=True, allow_wmma=False)
    y_wm = conv3x3_nhwc_cublas(x1, sp.conv1b, pool=True, allow_wmma=True)
    print(f"  conv1b+pool max_diff={(y_cb - y_wm).abs().max().item():.6f}  cublas={bench(lambda: conv3x3_nhwc_cublas(x1, sp.conv1b, pool=True, allow_wmma=False), iters=10):.2f}ms  wmma_v2={bench(lambda: conv3x3_nhwc_cublas(x1, sp.conv1b, pool=True, allow_wmma=True), iters=10):.2f}ms")
    x3 = torch.randn((16, 48, 48, 128), device=dev, dtype=torch.float16)
    y3_cb = conv3x3_nhwc_cublas(x3, sp.convPa, allow_wmma=False)
    y3_wm = conv3x3_nhwc_cublas(x3, sp.convPa, allow_wmma=True)
    print(f"  convPa(128->256) max_diff={(y3_cb - y3_wm).abs().max().item():.6f}  cublas={bench(lambda: conv3x3_nhwc_cublas(x3, sp.convPa, allow_wmma=False)):.2f}ms  wmma_v2={bench(lambda: conv3x3_nhwc_cublas(x3, sp.convPa, allow_wmma=True)):.2f}ms")

    print("\n=== 2. SUPERPOINT FUSED NMS r=4 + BORDER ===")
    from zmatch.t0_native.lg_sp_cuda import get_lg_sp_kernels, sp_nms_r4_border_fp32, lg_rope_qk_fp16, lg_ln512_gelu_inplace_fp16, lg_assign_mnn_fp16, dino_add_ln_fp16
    kerns_ls = get_lg_sp_kernels(dev)
    sc = torch.rand((16, 384, 384), device=dev, dtype=torch.float32)
    ref_nms = _simple_nms(sc, 4)
    ref_nms[:, :4] = -1.0; ref_nms[:, -4:] = -1.0; ref_nms[:, :, :4] = -1.0; ref_nms[:, :, -4:] = -1.0
    got_nms = sp_nms_r4_border_fp32(kerns_ls, sc, 4)
    print(f"  sp_nms max_diff={(ref_nms - got_nms).abs().max().item():.8f}  exact_eq={torch.equal(ref_nms, got_nms)}  ref={bench(lambda: _simple_nms(sc, 4)):.2f}ms  cuda={bench(lambda: sp_nms_r4_border_fp32(kerns_ls, sc, 4)):.2f}ms")

    print("\n=== 3. ELOFTR FUSED DUAL-SOFTMAX + MNN & ROPE2D ===")
    from zmatch.t0_native.eloftr_cuda import get_eloftr_kernels, eloftr_dual_softmax_mnn_fp16, rope2d_fp16
    from zmatch.eloftr_geo import _coarse_matches, RoPE2D
    kerns_el = get_eloftr_kernels(dev)
    sim = (torch.randn((64, 1024, 2304), device=dev, dtype=torch.float16) * 2.5)
    # Inject strong matches so MNN actually triggers many matches!
    for b in range(64):
        idx = torch.arange(100, 180, device=dev)
        sim[b, idx, idx * 2] = 12.0
    conf_ref = F.softmax(sim, dim=1, dtype=torch.float32).mul_(F.softmax(sim, dim=2, dtype=torch.float32))
    mv_ref, j_ref = _coarse_matches(conf_ref, (32, 32), (48, 48), 0.20, 2)
    b_r, i_r = torch.where(mv_ref)
    mc_ref = conf_ref[b_r, i_r, j_ref[b_r, i_r]]
    del conf_ref
    rv, j_got, cv = eloftr_dual_softmax_mnn_fp16(kerns_el, sim, (32, 32), (48, 48), 2)
    mv_got = (rv > 0.20) & (rv == cv.gather(1, j_got))
    b_g, i_g = torch.where(mv_got)
    mc_got = rv[b_g, i_g]
    same_mask = torch.equal(mv_ref, mv_got)
    same_j = torch.equal(j_ref[mv_ref], j_got[mv_got]) if same_mask else False
    mc_diff = (mc_ref - mc_got).abs().max().item() if same_mask and mc_ref.numel() else -1.0
    t_ref_ds = bench(lambda: _coarse_matches(F.softmax(sim, dim=1, dtype=torch.float32).mul_(F.softmax(sim, dim=2, dtype=torch.float32)), (32, 32), (48, 48), 0.20, 2), iters=6)
    t_got_ds = bench(lambda: eloftr_dual_softmax_mnn_fp16(kerns_el, sim, (32, 32), (48, 48), 2), iters=10)
    print(f"  dual_mnn n_ref={mv_ref.sum().item()} n_got={mv_got.sum().item()} same_mask={same_mask} same_j={same_j} mconf_diff={mc_diff:.2e}  ref={t_ref_ds:.2f}ms  cuda={t_got_ds:.2f}ms  speedup={t_ref_ds/t_got_ds:.2f}x")
    del sim

    rp = RoPE2D(256).to(dev).half()
    x_rp = torch.randn((64, 12, 12, 256), device=dev, dtype=torch.float16)
    os.environ["ZM_EL_COARSE_NHWC"] = "0"
    y_rp_ref = rp(x_rp)
    os.environ["ZM_EL_COARSE_NHWC"] = "1"
    y_rp_got = rp(x_rp)
    print(f"  rope2d max_diff={(y_rp_ref - y_rp_got).abs().max().item():.6f}")

    print("\n=== 4. LIGHTGLUE FUSED ROPE + LN512_GELU + ASSIGN_MNN ===")
    lg = LightGlueNet().to(dev).half().eval()
    lg.pack_fast_weights()
    sa = lg.transformers[0].self_attn
    d0 = torch.randn((64, 384, 256), device=dev, dtype=torch.float16)
    d1 = torch.randn((64, 768, 256), device=dev, dtype=torch.float16)
    e1 = torch.randn((2, 64, 1, 768, 64), device=dev, dtype=torch.float16)
    v0 = torch.ones((64, 384), device=dev, dtype=torch.bool); v0[:, 350:] = False
    v1 = torch.ones((64, 768), device=dev, dtype=torch.bool); v1[:, 700:] = False

    qkv_lin = sa.Wqkv(d1)
    qkv_p = qkv_lin.view(64, 768, 3, 4, 64).permute(2, 0, 3, 1, 4)
    qk_ref = _apply_rotary_emb(e1.unsqueeze(1), qkv_p[:2])
    q_got, k_got = lg_rope_qk_fp16(kerns_ls, qkv_lin, e1.contiguous(), 4, 64)
    print(f"  lg_rope q_diff={(qk_ref[0] - q_got).abs().max().item():.6f} k_diff={(qk_ref[1] - k_got).abs().max().item():.6f}  ref={bench(lambda: _apply_rotary_emb(e1.unsqueeze(1), qkv_p[:2])):.2f}ms  cuda={bench(lambda: lg_rope_qk_fp16(kerns_ls, qkv_lin, e1.contiguous(), 4, 64)):.2f}ms")

    h_in = torch.randn((64, 768, 512), device=dev, dtype=torch.float16)
    ln = sa.ffn[1]
    h_ref = F.gelu(F.layer_norm(h_in, (512,), ln.weight, ln.bias, ln.eps))
    h_got = h_in.clone()
    lg_ln512_gelu_inplace_fp16(kerns_ls, h_got, ln.weight, ln.bias, float(ln.eps))
    print(f"  lg_ln512_gelu max_diff={(h_ref - h_got).abs().max().item():.6f}  ref={bench(lambda: F.gelu(F.layer_norm(h_in, (512,), ln.weight, ln.bias, ln.eps))):.2f}ms  cuda={bench(lambda: lg_ln512_gelu_inplace_fp16(kerns_ls, h_got, ln.weight, ln.bias, float(ln.eps))):.2f}ms")

    asgn = lg.log_assignment[0]
    os.environ["ZM_LG_FUSED_CUDA"] = "0"
    sc_ref = asgn(d0, d1, v0, v1)
    m0v_r, m0i_r = sc_ref.max(dim=2).values, sc_ref.max(dim=2).indices
    m1i_r = sc_ref.max(dim=1).indices
    os.environ["ZM_LG_FUSED_CUDA"] = "1"
    m0v_g, m0i_g, m1i_g = asgn.match_mnn(d0, d1, v0, v1)
    m0_eq = (m0i_r[v0] == m0i_g[v0]).float().mean().item()
    m1_eq = (m1i_r[v1] == m1i_g[v1]).float().mean().item()
    print(f"  lg_assign val_diff={(m0v_r[v0] - m0v_g[v0]).abs().max().item():.2e} m0_eq={m0_eq:.6f} m1_eq={m1_eq:.6f}  ref={bench(lambda: asgn(d0, d1, v0, v1), iters=10):.2f}ms  cuda={bench(lambda: asgn.match_mnn(d0, d1, v0, v1), iters=10):.2f}ms")

    # Full LightGlue layer timing: old vs new!
    e0 = torch.randn((2, 64, 1, 384, 64), device=dev, dtype=torch.float16)
    lyr = lg.transformers[0]
    os.environ["ZM_LG_FUSED_CUDA"] = "0"
    t_lyr_old = bench(lambda: lyr(d0, d1, e0, e1, None, None, None, inplace=False), iters=8)
    os.environ["ZM_LG_FUSED_CUDA"] = "1"
    t_lyr_new = bench(lambda: lyr(d0, d1, e0, e1, None, None, None, inplace=False), iters=8)
    print(f"  FULL LG LAYER: old={t_lyr_old:.2f}ms  new={t_lyr_new:.2f}ms  speedup={t_lyr_old/t_lyr_new:.2f}x  (x9 saves {9*(t_lyr_old-t_lyr_new):.1f}ms/call)")

    print("\n=== 5. DINOV2 FUSED ADD+LN (B=64, N=681, C=768) ===")
    x_d = torch.randn((64 * 681, 768), device=dev, dtype=torch.float16)
    a_d = torch.randn((64 * 681, 768), device=dev, dtype=torch.float16)
    pw_f = torch.randn((768, 768), device=dev, dtype=torch.float16) * 0.02
    pw_t = pw_f.t().contiguous()
    pb_f = torch.randn(768, device=dev, dtype=torch.float16) * 0.01
    nw = torch.ones(768, device=dev, dtype=torch.float16)
    nb = torch.zeros(768, device=dev, dtype=torch.float16)
    x_ref = x_d.clone()
    x_ref.add_(pb_f); torch.addmm(x_ref, a_d, pw_t, out=x_ref)
    h_ref_d = F.layer_norm(x_ref, (768,), nw, nb, 1e-6)
    x_got = x_d.clone()
    p_d = F.linear(a_d, pw_f, pb_f)
    h_got_d = dino_add_ln_fp16(kerns_ls, x_got, p_d, nw, nb, 1e-6)
    print(f"  dino_add_ln x_diff={(x_ref - x_got).abs().max().item():.5f} h_diff={(h_ref_d - h_got_d).abs().max().item():.5f}")
    t_old_d = bench(lambda: (x_ref.add_(pb_f), torch.addmm(x_ref, a_d, pw_t, out=x_ref), F.layer_norm(x_ref, (768,), nw, nb, 1e-6)), iters=10)
    t_new_d = bench(lambda: dino_add_ln_fp16(kerns_ls, x_got, F.linear(a_d, pw_f, pb_f), nw, nb, 1e-6, h_out=h_got_d), iters=10)
    print(f"  dino proj+add+ln: old={t_old_d:.2f}ms  new={t_new_d:.2f}ms  speedup={t_old_d/t_new_d:.2f}x")
