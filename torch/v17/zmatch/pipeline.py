from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
import multiprocessing as mp
from multiprocessing.pool import ApplyResult
import os
import sys
import threading
import time

import cv2
import numpy as np

from .cpu_verify import AffinityForkPool, _extract_h_geom, clear_fork_state, init_fork_state, worker_init
from .fusion import fuse_and_decide, save_dump, write_predictions
from .io_utils import _detect_avail_mb, clear_rgb_cache, read_rgb, sanitize_rgb
from .sift_geo import build_sift_jobs, sift_verify_image
from .types import (
    Config,
    Dataset,
    FinalDecision,
    ImageMeta,
    ScanResult,
    SiftResult,
    SimilarityTransform,
)


def _pool_warmup() -> None:
    cv2.setNumThreads(1)


def run_pipeline(cfg: Config) -> int:
    full_cfg = cfg
    t_start = time.time()

    def log(*args: object) -> None:
        print(f"[{time.time() - t_start:7.1f}s]", *args, flush=True)

    cv2.setNumThreads(1)
    full_dataset = Dataset.load(cfg.inp)
    log(
        f"{full_dataset.num_images} images, {full_dataset.num_patches} patches, "
        f"threads={cfg.io_threads}, sift_procs={cfg.sift_procs}"
    )

    def _read_patches():
        if full_dataset.num_patches < 32:
            return [read_rgb(p) for p in full_dataset.patch_paths]
        n_pw = max(2, min(32 if os.name != "nt" else 8, int(os.cpu_count() or cfg.io_threads)))
        with ThreadPoolExecutor(max_workers=n_pw) as p_pool:
            return list(p_pool.map(read_rgb, full_dataset.patch_paths))

    full_patch_imgs = None
    _pre_io_thr: threading.Thread | None = None
    _pre_io_patches: list[list[np.ndarray | None]] = []
    use_tier0 = os.environ.get("ZM_TIER0", "1").strip().lower() not in ("0", "false", "no", "off")
    use_t0_gpu = os.environ.get("ZM_T0_GPU_JPEG", "1").strip().lower() not in ("0", "false", "no", "off")
    use_t0c_aff = os.environ.get("ZM_T0C_AFFINE", "0").strip().lower() not in ("0", "false", "no", "off")
    default_cpu_fork = "0" if (use_t0_gpu and not use_t0c_aff) else "1"
    cpu_mp_pool = None
    pre_q_prep = None
    if (
        os.name != "nt"
        and hasattr(os, "fork")
        and not ("torch" in sys.modules and sys.modules["torch"].cuda.is_initialized())
        and use_tier0
        and not cfg.scan_cache
        and full_dataset.num_patches > 0
        and full_dataset.num_images > 0
        and os.environ.get("ZM_CPU_FORK", default_cpu_fork).strip().lower() not in ("0", "false", "no", "off")
    ):
        full_patch_imgs = _read_patches()
        pre_q_prep = init_fork_state(full_patch_imgs)
        use_aff_pool = os.environ.get("ZM_FORK_AFFINITY", "0").strip().lower() not in ("0", "false", "no", "off")
        fork_cap = max(4, int(os.environ.get("ZM_CPU_FORK_MAX", "112" if use_aff_pool else "96")))
        n_cpus = int(os.cpu_count() or cfg.io_threads)
        mp_w = max(4, min(fork_cap, n_cpus))
        if not os.environ.get("ZM_FORK_CACHE_MB"):
            if use_aff_pool:
                avail_mb = _detect_avail_mb()
                per_w = max(136, min(256, int(avail_mb * 0.35 / max(1, mp_w))))
                os.environ["ZM_FORK_CACHE_MB"] = str(per_w)
            else:
                os.environ["ZM_FORK_CACHE_MB"] = "96" if mp_w >= 112 else ("128" if mp_w >= 64 else "256")
        if use_aff_pool:
            cpu_mp_pool = AffinityForkPool(processes=mp_w)
            log(f"[cpu-fork] started {mp_w} affinity worker processes (cache={os.environ['ZM_FORK_CACHE_MB']}MB/w)")
        else:
            cpu_mp_pool = mp.get_context("fork").Pool(processes=mp_w, initializer=worker_init)
            log(f"[cpu-fork] started {mp_w} pre-CUDA worker processes")
    elif full_dataset.num_patches > 0:
        # Overlap query patch decode + async kernel page-cache prefetch of model weights & gallery JPEGs with `import torch`.
        def _pre_torch_io() -> None:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
                def _advise(path: str) -> None:
                    try:
                        fd = os.open(path, os.O_RDONLY)
                        try:
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                        finally:
                            os.close(fd)
                    except OSError:
                        pass

                if os.path.isdir(cfg.models):
                    try:
                        for fn in sorted(os.listdir(cfg.models)):
                            if fn.endswith(".pth"):
                                _advise(os.path.join(cfg.models, fn))
                    except OSError:
                        pass
                img_paths_adv = [im.path for im in full_dataset.images]
                if img_paths_adv:
                    def _advise_gallery() -> None:
                        for p_im in img_paths_adv:
                            _advise(p_im)
                    threading.Thread(target=_advise_gallery, daemon=True).start()
            _pre_io_patches.append(_read_patches())

        _pre_io_thr = threading.Thread(target=_pre_torch_io, daemon=True)
        _pre_io_thr.start()

    try:
        import torch

        cudnn_want = os.environ.get("ZM_CUDNN", "0").strip().lower() not in ("0", "false", "no", "off")
        torch.backends.cudnn.enabled = bool(cudnn_want and torch.backends.cudnn.is_available())
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            cudnn_sdp_want = os.environ.get("ZM_CUDNN_SDP", "0").strip().lower() not in ("0", "false", "no", "off")
            torch.backends.cuda.enable_cudnn_sdp(bool(torch.backends.cudnn.enabled and cudnn_sdp_want))
        torch.set_num_threads(max(1, min(4, cfg.io_threads)))

        from .aligned_verify import AlignedQueryBank
        from .backbone import GPU_IMG_CACHE, DinoBackbone, gpu_total_gib, host_total_gib, is_high_vram, maybe_empty_cache
        from .t0_native.gpu_cache import prune_presync_cache, release_presync_cache
        from .dense_geo import (
            run_pass2_zoom_verify,
            run_selective_roma,
            run_stage15_fast_lock,
            run_stage2a_semantic,
            run_stage2b_geometric,
            run_stage2b_global_peak_rescue,
            run_stage2b_semantic_rescue,
            run_stage2b_tail_rescue,
            run_stage2c_anomaly_peak_rescue,
            run_stage2c_template_peak_rescue_gpu,
            run_tier1_lg_fasttrack,
            verify_no_repeat_cublas_fft,
        )
        from .dense_scanner import (
            resolve_dense_stage1_paths,
            scan_gallery_dense_tokens_fast_v2,
            scan_gallery_dense_two_stage,
        )
        from .fast_cascade import (
            build_scan_result_from_tier0,
            run_tier0_cascade,
            run_tier0c_dual_lock,
            score_tier0b_warps_with_dino,
        )
        from .scanner import choose_scan_level, scan_gallery
        from .warp_verify import run_stage2c_template_peak_rescue, run_stage2c_warp_verify

        cuda_dev = torch.device("cuda")

        ckpt2_name = cfg.ckpt2
        if ckpt2_name is None:
            auto2 = os.path.join(cfg.models, "dinov2_active2_fp16.pth")
            if os.path.isfile(auto2):
                ckpt2_name = "dinov2_active2_fp16.pth"
        elif ckpt2_name.strip().lower() in ("none", "off", "0"):
            ckpt2_name = None
        ckpt2_stage1 = os.environ.get("ZM_CKPT2_STAGE1", "0").strip() in ("1", "true", "True")
        bb2_reuse = os.environ.get("ZM_BB2_REUSE", "1").strip().lower() not in ("0", "false", "no", "off")
        backbone_cache: DinoBackbone | None = None
        bb2_cache: DinoBackbone | None = None
        cached_local_matcher = None
        cached_eloftr_matcher = None
        cpu_state_bb1: dict[str, torch.Tensor] | None = None
        cpu_state_bb2: dict[str, torch.Tensor] | None = None
        cpu_state_lg = None
        cpu_state_el = None
        shared_tile_tok_cache: dict[object, tuple[list[tuple[float, float, float]], torch.Tensor]] = {}
        shared_region_tok_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        preload_thrs: list[threading.Thread] = []
        preload_ev_bb1 = threading.Event()
        preload_ev_bb2 = threading.Event()
        preload_ev_lg = threading.Event()
        preload_ev_el = threading.Event()
        gpu_mat_started = False
        gpu_mat_ev_bb1 = threading.Event()
        gpu_mat_ev_bb2 = threading.Event()
        gpu_mat_ev_lg = threading.Event()
        gpu_mat_ev_el = threading.Event()
        preload_started = False
        preload_err: list[Exception] = []

        t_stage = [time.time()]

        def log_stage(name: str) -> None:
            now = time.time()
            log(f"[timing] {name} dt={now - t_stage[0]:.1f}s total={now - t_start:.1f}s")
            t_stage[0] = now

        keep_bb2_gpu = True

        def _check_preload_err() -> None:
            if preload_err:
                err_p = preload_err.pop(0)
                raise err_p

        def _wait_bb1() -> None:
            if preload_started:
                preload_ev_bb1.wait()
            if gpu_mat_started:
                gpu_mat_ev_bb1.wait()
            _check_preload_err()

        def _wait_bb2() -> None:
            if preload_started:
                preload_ev_bb2.wait()
            if gpu_mat_started:
                gpu_mat_ev_bb2.wait()
            _check_preload_err()

        def _wait_lg() -> None:
            if preload_started:
                preload_ev_lg.wait()
            if gpu_mat_started:
                gpu_mat_ev_lg.wait()
            _check_preload_err()

        def _wait_el() -> None:
            if preload_started:
                preload_ev_el.wait()
            if gpu_mat_started:
                gpu_mat_ev_el.wait()
            _check_preload_err()

        def _start_gpu_materialize() -> None:
            nonlocal gpu_mat_started
            if gpu_mat_started or not preload_started:
                return
            if use_t0_gpu:
                if not is_high_vram(cuda_dev):
                    return
            if os.environ.get("ZM_PRELOAD_GPU_OVERLAP", "1").strip().lower() in ("0", "false", "no", "off"):
                return
            gpu_mat_started = True
            want_m = os.environ.get("ZM_PRELOAD_MATCHERS", "1").strip().lower() not in ("0", "false", "no", "off")

            def _gpu_mat_worker() -> None:
                nonlocal backbone_cache, bb2_cache, cached_local_matcher, cached_eloftr_matcher
                nonlocal cpu_state_bb1, cpu_state_bb2, cpu_state_lg, cpu_state_el
                try:
                    preload_ev_bb1.wait()
                    if not preload_err and backbone_cache is None and cpu_state_bb1 is not None:
                        st1 = cpu_state_bb1
                        cpu_state_bb1 = None
                        bb1_loc = DinoBackbone(cfg.models, layers=cfg.layers, ckpt=cfg.ckpt, preloaded_state=st1)
                        del st1
                        backbone_cache = bb1_loc
                        log(
                            f"backbone={os.path.basename(bb1_loc.ckpt_path)} "
                            f"dim={bb1_loc.embed_dim} reg={bb1_loc.num_register_tokens} "
                            f"layers={list(bb1_loc.layers)}"
                        )
                except Exception as exc:
                    preload_err.append(exc)
                finally:
                    gpu_mat_ev_bb1.set()

                try:
                    preload_ev_bb2.wait()
                    if not preload_err and ckpt2_name and bb2_reuse and bb2_cache is None and cpu_state_bb2 is not None:
                        st2 = cpu_state_bb2
                        cpu_state_bb2 = None
                        bb2_loc = DinoBackbone(cfg.models, layers=None, ckpt=ckpt2_name, preloaded_state=st2)
                        del st2
                        bb2_cache = bb2_loc
                        log(
                            f"backbone2(cached)={os.path.basename(bb2_loc.ckpt_path)} "
                            f"dim={bb2_loc.embed_dim} reg={bb2_loc.num_register_tokens}"
                        )
                except Exception as exc:
                    preload_err.append(exc)
                finally:
                    gpu_mat_ev_bb2.set()

                try:
                    preload_ev_lg.wait()
                    if not preload_err and want_m and cached_local_matcher is None and cpu_state_lg is not None and full_cfg.local_k > 0:
                        from .local_geo import LocalMatcher

                        st_l = cpu_state_lg
                        cpu_state_lg = None
                        lm_loc = LocalMatcher.try_load(cfg.models, cuda_dev, search_res=full_cfg.local_res, preloaded=st_l)
                        del st_l
                        if lm_loc is not None:
                            cached_local_matcher = lm_loc
                            log(f"local_matcher(preloaded) res={full_cfg.local_res}")
                except Exception as exc:
                    preload_err.append(exc)
                finally:
                    gpu_mat_ev_lg.set()

                try:
                    preload_ev_el.wait()
                    if not preload_err and want_m and cached_eloftr_matcher is None and cpu_state_el is not None and full_cfg.eloftr_k > 0:
                        from .eloftr_geo import ELoFTRMatcher

                        st_e = cpu_state_el
                        cpu_state_el = None
                        em_loc = ELoFTRMatcher.try_load(cfg.models, cuda_dev, search_res=full_cfg.eloftr_res, preloaded=st_e)
                        del st_e
                        if em_loc is not None:
                            cached_eloftr_matcher = em_loc
                            log(f"eloftr_matcher(preloaded) res={full_cfg.eloftr_res}")
                except Exception as exc:
                    preload_err.append(exc)
                finally:
                    gpu_mat_ev_el.set()

            t_gm = threading.Thread(target=_gpu_mat_worker, daemon=True)
            preload_thrs.append(t_gm)
            t_gm.start()

        def _start_async_preload() -> None:
            nonlocal preload_started
            if preload_started or backbone_cache is not None:
                return
            default_async = "1"
            if os.environ.get("ZM_ASYNC_PRELOAD", default_async).strip().lower() in ("0", "false", "no", "off"):
                return
            preload_started = True
            cpu_stage = os.environ.get("ZM_PRELOAD_CPU_STAGE", "1").strip().lower() not in ("0", "false", "no", "off")
            want_m = os.environ.get("ZM_PRELOAD_MATCHERS", "1").strip().lower() not in ("0", "false", "no", "off")

            def _worker_bb1() -> None:
                nonlocal backbone_cache, cpu_state_bb1
                try:
                    if cpu_stage:
                        _, cpu_state_bb1 = DinoBackbone.preload_cpu_state(cfg.models, ckpt=cfg.ckpt)
                    else:
                        bb1_loc = DinoBackbone(cfg.models, layers=cfg.layers, ckpt=cfg.ckpt)
                        backbone_cache = bb1_loc
                        log(
                            f"backbone={os.path.basename(bb1_loc.ckpt_path)} "
                            f"dim={bb1_loc.embed_dim} reg={bb1_loc.num_register_tokens} "
                            f"layers={list(bb1_loc.layers)}"
                        )
                except Exception as exc:
                    preload_err.append(exc)
                finally:
                    preload_ev_bb1.set()

            def _worker_bb2() -> None:
                nonlocal bb2_cache, cpu_state_bb2
                try:
                    if ckpt2_name and bb2_reuse and bb2_cache is None:
                        if cpu_stage:
                            _, cpu_state_bb2 = DinoBackbone.preload_cpu_state(cfg.models, ckpt=ckpt2_name)
                        else:
                            bb2_loc = DinoBackbone(cfg.models, layers=None, ckpt=ckpt2_name)
                            bb2_cache = bb2_loc
                            log(
                                f"backbone2(cached)={os.path.basename(bb2_loc.ckpt_path)} "
                                f"dim={bb2_loc.embed_dim} reg={bb2_loc.num_register_tokens}"
                            )
                except Exception as exc:
                    preload_err.append(exc)
                finally:
                    preload_ev_bb2.set()

            def _worker_matchers() -> None:
                nonlocal cached_local_matcher, cached_eloftr_matcher, cpu_state_lg, cpu_state_el
                try:
                    if want_m and cached_local_matcher is None and full_cfg.local_k > 0:
                        from .local_geo import LocalMatcher

                        if cpu_stage:
                            cpu_state_lg = LocalMatcher.preload_cpu_states(cfg.models)
                        else:
                            lm_loc = LocalMatcher.try_load(cfg.models, cuda_dev, search_res=full_cfg.local_res)
                            if lm_loc is not None:
                                cached_local_matcher = lm_loc
                                log(f"local_matcher(preloaded) res={full_cfg.local_res}")
                except Exception as exc:
                    preload_err.append(exc)
                finally:
                    preload_ev_lg.set()

                try:
                    if not preload_err and want_m and cached_eloftr_matcher is None and full_cfg.eloftr_k > 0:
                        from .eloftr_geo import ELoFTRMatcher

                        if cpu_stage:
                            cpu_state_el = ELoFTRMatcher.preload_cpu_state(cfg.models)
                        else:
                            em_loc = ELoFTRMatcher.try_load(cfg.models, cuda_dev, search_res=full_cfg.eloftr_res)
                            if em_loc is not None:
                                cached_eloftr_matcher = em_loc
                                log(f"eloftr_matcher(preloaded) res={full_cfg.eloftr_res}")
                except Exception as exc:
                    preload_err.append(exc)
                finally:
                    preload_ev_el.set()

            if cfg.models not in sys.path:
                sys.path.insert(0, cfg.models)
            for fn_w in (_worker_bb1, _worker_bb2, _worker_matchers):
                t_w = threading.Thread(target=fn_w, daemon=True)
                preload_thrs.append(t_w)
                t_w.start()

        def _get_bb1() -> DinoBackbone:
            nonlocal backbone_cache, cpu_state_bb1
            _wait_bb1()
            if backbone_cache is None:
                st1 = cpu_state_bb1
                cpu_state_bb1 = None
                backbone_cache = DinoBackbone(cfg.models, layers=cfg.layers, ckpt=cfg.ckpt, preloaded_state=st1)
                del st1
                log(
                    f"backbone={os.path.basename(backbone_cache.ckpt_path)} "
                    f"dim={backbone_cache.embed_dim} reg={backbone_cache.num_register_tokens} "
                    f"layers={list(backbone_cache.layers)}"
                )
            return backbone_cache

        def _take_local_matcher():
            nonlocal cached_local_matcher, cpu_state_lg
            _wait_lg()
            if cached_local_matcher is not None:
                m_out = cached_local_matcher
                cached_local_matcher = None
                return m_out
            if cpu_state_lg is not None:
                from .local_geo import LocalMatcher

                st_l = cpu_state_lg
                cpu_state_lg = None
                m_out = LocalMatcher.try_load(cfg.models, cuda_dev, search_res=full_cfg.local_res, preloaded=st_l)
                del st_l
                if m_out is not None:
                    log(f"local_matcher(preloaded) res={full_cfg.local_res}")
                return m_out
            return None

        def _take_eloftr_matcher():
            nonlocal cached_eloftr_matcher, cpu_state_el
            _wait_el()
            if cached_eloftr_matcher is not None:
                m_out = cached_eloftr_matcher
                cached_eloftr_matcher = None
                return m_out
            if cpu_state_el is not None:
                from .eloftr_geo import ELoFTRMatcher

                st_e = cpu_state_el
                cpu_state_el = None
                m_out = ELoFTRMatcher.try_load(cfg.models, cuda_dev, search_res=full_cfg.eloftr_res, preloaded=st_e)
                del st_e
                if m_out is not None:
                    log(f"eloftr_matcher(preloaded) res={full_cfg.eloftr_res}")
                return m_out
            return None

        def _run_neural_subset(
            dataset: Dataset,
            patch_imgs: list[np.ndarray | None],
            pre_scan: ScanResult | None = None,
            use_dense_s1: bool = False,
            allow_fast_lock: bool = True,
            allow_scan_dump: bool = False,
            sub_cfg: Config | None = None,
            tier1_mode: bool = False,
            t0_ver_pairs: dict[tuple[int, int], dict[str, object]] | None = None,
            pre_burst_locked: dict[int, list[int]] | None = None,
            reuse_matchers_out: bool = False,
            pre_qb1: AlignedQueryBank | None = None,
            pre_qb2: AlignedQueryBank | None = None,
            t2_smalls8: list[np.ndarray | None] | None = None,
            t2_s0_cal: np.ndarray | None = None,
        ) -> tuple[
            dict[str, FinalDecision],
            dict[str, np.ndarray],
            dict[tuple[int, int], object],
            dict[tuple[int, int], object],
            dict[tuple[int, int], object],
            dict[tuple[int, int], object],
        ]:
            nonlocal bb2_cache, cached_local_matcher, cached_eloftr_matcher
            cfg = sub_cfg if sub_cfg is not None else full_cfg
            backbone = _get_bb1()
            use_fork = hasattr(os, "fork") and not torch.cuda.is_initialized()
            mp_ctx = mp.get_context("fork" if use_fork else "spawn")
            sift_pool = (
                mp_ctx.Pool(processes=max(1, cfg.sift_procs), initializer=_pool_warmup)
                if cfg.sift_k > 0 and dataset.num_images > 0 and dataset.num_patches > 0
                else None
            )
            pool_closed = False
            gpu_bundle = None
            qb2_cache: dict[int, AlignedQueryBank] = {}
            tile_tok_cache = shared_tile_tok_cache
            if pre_qb2 is not None:
                qb2_cache[int(pre_qb2.align_res)] = pre_qb2

            def _get_bb2(need_qb_res: int | None = None) -> tuple[DinoBackbone | None, AlignedQueryBank | None]:
                nonlocal bb2_cache, cpu_state_bb2
                if not ckpt2_name:
                    return None, None
                if not bb2_reuse:
                    bb2_tmp = DinoBackbone(cfg.models, layers=None, ckpt=ckpt2_name)
                    return bb2_tmp, None
                if bb2_cache is None:
                    _wait_bb2()
                if bb2_cache is None:
                    st2 = cpu_state_bb2
                    cpu_state_bb2 = None
                    bb2_cache = DinoBackbone(cfg.models, layers=None, ckpt=ckpt2_name, preloaded_state=st2)
                    del st2
                    log(
                        f"backbone2(cached)={os.path.basename(bb2_cache.ckpt_path)} "
                        f"dim={bb2_cache.embed_dim} reg={bb2_cache.num_register_tokens}"
                    )
                elif backbone.device.type == "cuda":
                    bb2_cache.net.to(backbone.device)
                qb2_out: AlignedQueryBank | None = None
                if need_qb_res is not None and need_qb_res > 0:
                    res_k = int(need_qb_res)
                    qb2_out = qb2_cache.get(res_k)
                    if qb2_out is None:
                        qb2_out = AlignedQueryBank(bb2_cache, patch_imgs, res_k, min(cfg.batch_size, 128))
                        qb2_cache[res_k] = qb2_out
                    elif backbone.device.type == "cuda":
                        qb2_out.to_device(backbone.device)
                return bb2_cache, qb2_out

            def _park_bb2(bb2_obj: DinoBackbone | None) -> None:
                if bb2_obj is None:
                    return
                if not bb2_reuse:
                    del bb2_obj
                    maybe_empty_cache(backbone.device)
                    return
                if backbone.device.type == "cuda" and not keep_bb2_gpu:
                    cpu_dev = torch.device("cpu")
                    bb2_obj.net.to(cpu_dev)
                    for qb2_v in qb2_cache.values():
                        qb2_v.to_device(cpu_dev)
                    maybe_empty_cache(backbone.device)

            try:
                if pre_scan is not None:
                    scan = pre_scan
                elif cfg.scan_cache:
                    scan = ScanResult.load_npz(cfg.scan_cache)
                    if scan.cal_score.shape != (dataset.num_patches, dataset.num_images):
                        raise ValueError(
                            f"Scan cache shape {scan.cal_score.shape} does not match dataset "
                            f"({dataset.num_patches}, {dataset.num_images})"
                        )
                    log("loaded scan cache", cfg.scan_cache)
                else:
                    if use_dense_s1:
                        scan = scan_gallery_dense_tokens_fast_v2(
                            backbone, dataset, patch_imgs, cfg, log, smalls8=t2_smalls8, s0_cal=t2_s0_cal
                        )
                        log("dense token scan done")
                    else:
                        dense_s1 = resolve_dense_stage1_paths(cfg.models)
                        if dense_s1 is not None:
                            scan = scan_gallery_dense_two_stage(
                                backbone, dataset, patch_imgs, cfg, log, dense_s1[0], dense_s1[1]
                            )
                            log("scan done")
                        else:
                            b1_budget = cfg.scan_budget_s * 0.50 if (ckpt2_name and ckpt2_stage1) else cfg.scan_budget_s
                            level = choose_scan_level(backbone, dataset, cfg, log, budget_s=b1_budget)
                            wres_log = [r for _, r in level.pairs()]
                            log(
                                f"use r={wres_log} wins={list(level.wins)} step={level.step:.3f} "
                                f"peaks={cfg.peaks_per_image} csls={cfg.csls_alpha:.2f} "
                                f"k={cfg.top_k} align_k={cfg.align_k}"
                            )
                            scan = scan_gallery(backbone, dataset, patch_imgs, level, cfg, log)
                            log("scan done")
                    if ckpt2_name and ckpt2_stage1:
                        backbone2, _ = _get_bb2(None)
                        assert backbone2 is not None
                        log(
                            f"backbone2={os.path.basename(backbone2.ckpt_path)} "
                            f"dim={backbone2.embed_dim} reg={backbone2.num_register_tokens}"
                        )
                        rem_budget = max(180.0, cfg.scan_budget_s - (time.time() - t_start))
                        raw_wres2 = (os.environ.get("ZM_WIN_RES2") or "").strip()
                        raw_res2 = (os.environ.get("ZM_RES2") or "").strip()
                        if raw_wres2 or raw_res2:
                            from .types import ScanLevel

                            wins2 = level.wins
                            if raw_wres2:
                                w2 = tuple(max(14, round(int(v) / 14) * 14) for v in raw_wres2.split(",") if v.strip())
                                if len(w2) == len(wins2):
                                    level2 = ScanLevel(max(w2), wins2, level.step, win_res=w2)
                                else:
                                    r2 = max(14, round(int(raw_res2 or "168") / 14) * 14)
                                    level2 = ScanLevel(r2, wins2, level.step)
                            else:
                                r2 = max(14, round(int(raw_res2) / 14) * 14)
                                level2 = ScanLevel(r2, wins2, level.step)
                        else:
                            level2 = choose_scan_level(backbone2, dataset, cfg, log, budget_s=rem_budget)
                        wres2_log = [r for _, r in level2.pairs()]
                        log(f"backbone2 use r={wres2_log} wins={list(level2.wins)} step={level2.step:.3f}")
                        cfg2 = cfg
                        if backbone2.embed_dim >= 1024 and cfg.batch_size > 320:
                            from dataclasses import replace

                            cfg2 = replace(cfg, batch_size=320)
                        scan2 = scan_gallery(backbone2, dataset, patch_imgs, level2, cfg2, log)
                        _park_bb2(backbone2)
                        backbone2 = None
                        scan = scan.fuse_with(scan2, w1=0.55, w2=0.45)
                        log("ensemble scan fused")
                    if allow_scan_dump and cfg.dump_path:
                        scan_dump = cfg.dump_path + ".scan.npz"
                        dump_parent = os.path.dirname(scan_dump)
                        if dump_parent:
                            os.makedirs(dump_parent, exist_ok=True)
                        scan.save_npz(scan_dump)

                if dataset.num_images > 0:
                    order = np.argsort(-scan.cal_score, axis=1, kind="stable")
                    raw_u_k = min(4, max(0, cfg.top_k // 8))
                    if dataset.num_images > cfg.top_k and raw_u_k > 0:
                        raw_ord = np.argsort(-scan.raw_score, axis=1, kind="stable")
                        keep_cal = cfg.top_k - raw_u_k
                        for i in range(dataset.num_patches):
                            row = order[i]
                            head = list(row[:keep_cal])
                            seen_u = set(head)
                            added_raw: list[int] = []
                            for jj in raw_ord[i, : max(cfg.top_k, 32)]:
                                jj_i = int(jj)
                                if jj_i not in seen_u:
                                    added_raw.append(jj_i)
                                    seen_u.add(jj_i)
                                    if len(added_raw) >= raw_u_k:
                                        break
                            if added_raw:
                                rest = [int(jj) for jj in row[keep_cal:] if int(jj) not in seen_u]
                                order[i] = np.asarray(head + added_raw + rest, dtype=order.dtype)
                    if pre_burst_locked:
                        for qi_b, grp_b in pre_burst_locked.items():
                            if 0 <= qi_b < dataset.num_patches and grp_b:
                                row_b = order[qi_b]
                                head_b: list[int] = []
                                seen_b: set[int] = set()
                                for jj_b in grp_b:
                                    ji_b = int(jj_b)
                                    if 0 <= ji_b < dataset.num_images and ji_b not in seen_b:
                                        seen_b.add(ji_b)
                                        head_b.append(ji_b)
                                rest_b = [int(jj) for jj in row_b if int(jj) not in seen_b]
                                order[qi_b] = np.asarray(head_b + rest_b, dtype=order.dtype)
                else:
                    order = np.zeros((dataset.num_patches, 0), dtype=np.int64)

                maybe_empty_cache(backbone.device)
                log_stage("stage1_scan")

                singleton_locked: dict[int, list[int]] = {}
                burst_locked: dict[int, list[int]] = dict(pre_burst_locked) if pre_burst_locked else {}
                pre_local_map: dict[tuple[int, int], object] = {}
                pre_crop_cache_t1: dict[tuple[int, int, float, float, float, float, int, bool], torch.Tensor] = {}
                pre_sp_cache_t1: dict[tuple[int, int, float, float, float, float, int, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                fast_locked_warps: dict[tuple[int, int], object] = {}
                pre_lgfast_warps: dict[tuple[int, int], tuple[object, object]] = {}
                pre_aligned_qbank: AlignedQueryBank | None = pre_qb1
                pre_local_matcher = _take_local_matcher()
                pre_local_qbank = None
                pre_eloftr_matcher = None
                use_fast_lock = allow_fast_lock and (
                    os.environ.get("ZM_FAST_LOCK", "1").strip().lower() not in ("0", "false", "no", "off")
                )
                t1_allow_flips = os.environ.get("ZM_T1_ALLOW_FLIPS", "0").strip().lower() not in ("0", "false", "no", "off")
                allow_flips_cur = (not tier1_mode) or t1_allow_flips
                if use_fast_lock and dataset.num_patches > 0 and dataset.num_images > 0 and cfg.local_k > 0:
                    singleton_locked, burst_locked, pre_local_map, pre_local_matcher, pre_local_qbank = run_stage15_fast_lock(
                        backbone.device,
                        dataset,
                        patch_imgs,
                        scan,
                        order,
                        cfg,
                        t_start,
                        log,
                        pre_local_matcher=pre_local_matcher,
                    )
                    log_stage("stage15_fast_lock")
                elif (
                    tier1_mode
                    and dataset.num_patches >= int(os.environ.get("ZM_T1_LGFAST_MIN_Q", "1"))
                    and dataset.num_images > 0
                    and cfg.local_k > 0
                    and os.environ.get("ZM_T1_LGFAST", "0").strip().lower() not in ("0", "false", "no", "off")
                ):
                    lgf_burst_cands: dict[int, list[int]] = {}
                    want_lgf_burst = os.environ.get("ZM_T1_LGFAST_BURST", "1").strip().lower() not in ("0", "false", "no", "off")
                    fast_cands, pre_local_map, pre_local_matcher, pre_local_qbank = run_tier1_lg_fasttrack(
                        backbone.device,
                        dataset,
                        patch_imgs,
                        scan,
                        order,
                        cfg,
                        t_start,
                        log,
                        skip_queries=set(burst_locked.keys()),
                        pre_local_matcher=pre_local_matcher,
                        burst_cands_out=lgf_burst_cands if want_lgf_burst else None,
                        pre_crop_cache_out=pre_crop_cache_t1,
                        pre_sp_cache_out=pre_sp_cache_t1,
                    )
                    if want_lgf_burst and lgf_burst_cands:
                        for qi_b, grp_b in lgf_burst_cands.items():
                            if qi_b not in burst_locked and qi_b not in singleton_locked:
                                burst_locked[qi_b] = grp_b
                    if fast_cands:
                        wp_f: dict[int, list[int]] = defaultdict(list)
                        for qi_f, (j0_f, _) in fast_cands.items():
                            wp_f[j0_f].append(qi_f)
                        if pre_aligned_qbank is None:
                            pre_aligned_qbank = AlignedQueryBank(backbone, patch_imgs, cfg.align_res, min(cfg.batch_size, 128))
                        bb2_f, qb2_f = _get_bb2(cfg.align_res) if ckpt2_name else (None, None)
                        wmap_f = run_stage2c_warp_verify(
                            backbone,
                            bb2_f,
                            pre_aligned_qbank,
                            dataset,
                            patch_imgs,
                            wp_f,
                            pre_local_map,
                            {},
                            {},
                            cfg,
                            t_start,
                            log,
                            qbank2=qb2_f,
                        )
                        _park_bb2(bb2_f)
                        lgf_hp = float(os.environ.get("ZM_T1_LGFAST_HP", "0.85"))
                        lgf_dd = float(os.environ.get("ZM_T1_LGFAST_DD", "0.82"))
                        lgf_l1 = float(os.environ.get("ZM_T1_LGFAST_L1", "999.0"))
                        lgf_mb = float(os.environ.get("ZM_T1_LGFAST_MB", "0.55"))
                        lgf_fft = os.environ.get("ZM_T1_LGFAST_FFT", "0").strip().lower() not in ("0", "false", "no", "off")
                        lgf_smart = os.environ.get("ZM_T1_LGFAST_SMART", "1").strip().lower() not in ("0", "false", "no", "off")
                        lgf_zoom = os.environ.get("ZM_T1_LGFAST_ZOOM", "1").strip().lower() not in ("0", "false", "no", "off")
                        strict_hp = max(0.85, lgf_hp)
                        strict_dd = max(0.82, lgf_dd)
                        fft_chk_by_j: dict[int, list[tuple[int, np.ndarray, tuple[float, float], float]]] = defaultdict(list)
                        fft_pending: dict[int, tuple[int, object]] = {}
                        zoom_cands_f: list[tuple[int, int, object, object, float]] = []
                        for qi_f, (j0_f, lr_f) in fast_cands.items():
                            wf = wmap_f.get((qi_f, j0_f))
                            if wf is None:
                                continue
                            pre_lgfast_warps[(qi_f, j0_f)] = (wf, lr_f)
                            we_f = max(float(wf.ecc_hp), float(wf.direct_hp) if wf.direct_valid else 0.0)
                            if (
                                wf.valid_mask >= 0.80
                                and wf.min_blk_hp >= lgf_mb
                                and float(wf.raw_l1) <= lgf_l1
                                and we_f >= strict_hp
                                and wf.dino_diag >= strict_dd
                            ):
                                singleton_locked[qi_f] = [j0_f]
                                fast_locked_warps[(qi_f, j0_f)] = wf
                            elif lgf_smart and wf.valid_mask >= 0.80 and wf.min_blk_hp >= 0.48 and we_f >= 0.80 and wf.dino_diag >= 0.78:
                                # Zero untested burst sibling guard across entire Tier-1 gallery
                                raw_row_f = scan.raw_score[qi_f]
                                raw0_f = float(raw_row_f[j0_f])
                                sib_risk = False
                                for jj_chk in range(dataset.num_images):
                                    if jj_chk == j0_f:
                                        continue
                                    lr_chk = pre_local_map.get((qi_f, jj_chk))
                                    if lr_chk is not None:
                                        if lr_chk.inliers > 4:
                                            sib_risk = True
                                            break
                                    elif float(raw_row_f[jj_chk]) >= raw0_f - 0.10:
                                        sib_risk = True
                                        break
                                if not sib_risk:
                                    sc_wf = float(wf.scale)
                                    if wf.center is not None and 280.0 <= sc_wf <= 500.0:
                                        arr_lf = sanitize_rgb(patch_imgs[qi_f], fallback_size=128)
                                        if arr_lf.shape[0] != 128 or arr_lf.shape[1] != 128:
                                            arr_lf = cv2.resize(
                                                arr_lf,
                                                (128, 128),
                                                interpolation=cv2.INTER_AREA if max(arr_lf.shape[0], arr_lf.shape[1]) > 128 else cv2.INTER_CUBIC,
                                            )
                                        fft_chk_by_j[j0_f].append((qi_f, arr_lf, wf.center, sc_wf))
                                        fft_pending[qi_f] = (j0_f, wf)
                                    elif we_f >= 0.88 and wf.dino_diag >= 0.85 and wf.min_blk_hp >= 0.60:
                                        singleton_locked[qi_f] = [j0_f]
                                        fast_locked_warps[(qi_f, j0_f)] = wf
                            elif (
                                lgf_fft
                                and wf.valid_mask >= 0.80
                                and wf.min_blk_hp >= 0.45
                                and we_f >= lgf_hp
                                and wf.dino_diag >= lgf_dd
                                and wf.center is not None
                            ):
                                arr_lf = sanitize_rgb(patch_imgs[qi_f], fallback_size=128)
                                if arr_lf.shape[0] != 128 or arr_lf.shape[1] != 128:
                                    arr_lf = cv2.resize(
                                        arr_lf,
                                        (128, 128),
                                        interpolation=cv2.INTER_AREA if max(arr_lf.shape[0], arr_lf.shape[1]) > 128 else cv2.INTER_CUBIC,
                                    )
                                fft_chk_by_j[j0_f].append((qi_f, arr_lf, wf.center, float(wf.scale)))
                                fft_pending[qi_f] = (j0_f, wf)
                            if lgf_zoom and qi_f not in singleton_locked:
                                zoom_cands_f.append((qi_f, j0_f, lr_f, wf, we_f))
                        for j0_f, q_lst_f in fft_chk_by_j.items():
                            im_lf = dataset.images[j0_f]
                            ok_map = verify_no_repeat_cublas_fft(
                                im_lf.path, im_lf.width, im_lf.height, q_lst_f, backbone.device
                            )
                            for qi_f, _, _, _ in q_lst_f:
                                if ok_map.get(qi_f, False):
                                    j_ok, w_ok = fft_pending[qi_f]
                                    singleton_locked[qi_f] = [j_ok]
                                    fast_locked_warps[(qi_f, j_ok)] = w_ok
                        zoom_locked_cnt = 0
                        if lgf_zoom and zoom_cands_f:
                            for qi_f, j0_f, lr_f, wf, we_f in zoom_cands_f:
                                if qi_f in singleton_locked or qi_f in burst_locked:
                                    continue
                                # If FFT rejected a high-ECC (>=0.85) candidate (potential repeat texture),
                                # do not lock it past Stage-2A/2B because tpl13 only runs for ecc<0.85.
                                if qi_f in fft_pending and we_f >= 0.85:
                                    continue
                                if not (
                                    wf.valid_mask >= 0.75
                                    and lr_f.inliers >= 28
                                    and lr_f.coverage >= 0.45
                                    and (
                                        (we_f >= 0.65 and wf.dino_diag >= 0.65 and wf.min_blk_hp >= 0.35)
                                        or (wf.dino_diag >= 0.75 and we_f >= 0.55)
                                        or (we_f >= 0.75 and wf.dino_diag >= 0.58)
                                    )
                                ):
                                    continue
                                raw_row_f = scan.raw_score[qi_f]
                                raw0_f = float(raw_row_f[j0_f])
                                sib_risk_z = False
                                for jj_chk in range(dataset.num_images):
                                    if jj_chk == j0_f:
                                        continue
                                    lr_chk = pre_local_map.get((qi_f, jj_chk))
                                    if lr_chk is not None:
                                        if lr_chk.inliers > 6:
                                            sib_risk_z = True
                                            break
                                    elif float(raw_row_f[jj_chk]) >= raw0_f - 0.10:
                                        sib_risk_z = True
                                        break
                                if not sib_risk_z:
                                    burst_locked[qi_f] = [j0_f]
                                    zoom_locked_cnt += 1
                        if singleton_locked or zoom_locked_cnt or (want_lgf_burst and lgf_burst_cands):
                            log(
                                f"[tier1-lgfast] certified {len(singleton_locked)}/{len(fast_cands)} singletons "
                                f"+ {zoom_locked_cnt} zoom-locked + {len(lgf_burst_cands)} burst-locked queries directly past Stage-2A/2B"
                            )
                    log_stage("tier1_lgfast")
                all_locked_qs = set(singleton_locked.keys()) | set(burst_locked.keys())

                sift_futs: list[tuple[int, ApplyResult[list[tuple[int, SiftResult]]]]] = []
                if sift_pool is not None:
                    sift_jobs = build_sift_jobs(dataset, scan, order, cfg)
                    if all_locked_qs:
                        sift_jobs = {
                            j: [item for item in lst if item[0] not in all_locked_qs]
                            for j, lst in sift_jobs.items()
                        }
                        sift_jobs = {j: lst for j, lst in sift_jobs.items() if lst}
                    sift_futs = [
                        (j, sift_pool.apply_async(sift_verify_image, (dataset.images[j].path, lst)))
                        for j, lst in sorted(sift_jobs.items(), key=lambda kv: (-len(kv[1]), kv[0]))
                    ]
                    sift_pool.close()

                offloaded_local = False
                if (
                    pre_local_matcher is not None
                    and pre_local_qbank is not None
                    and dataset.num_patches > len(all_locked_qs)
                    and dataset.num_images > 0
                    and backbone.device.type == "cuda"
                    and not keep_bb2_gpu
                ):
                    pre_local_matcher.to_device(torch.device("cpu"))
                    pre_local_qbank.to_device(torch.device("cpu"))
                    offloaded_local = True
                    maybe_empty_cache(backbone.device)

                backbone2_s2 = None
                qb2_s2 = None
                if (
                    ckpt2_name
                    and cfg.align_k > 0
                    and dataset.num_patches > len(all_locked_qs)
                    and dataset.num_images > 0
                ):
                    backbone2_s2, qb2_s2 = _get_bb2(cfg.align_res)
                    if backbone2_s2 is not None:
                        log(
                            f"stage2a dual-align backbone2={os.path.basename(backbone2_s2.ckpt_path)} "
                            f"dim={backbone2_s2.embed_dim} reg={backbone2_s2.num_register_tokens}"
                        )

                s2a_b2_ov = int(os.environ.get("ZM_T1_S2A_B2_K", "4")) if tier1_mode else None
                dense_map, aligned_map, aligned_qbank = run_stage2a_semantic(
                    backbone,
                    backbone2_s2,
                    dataset,
                    patch_imgs,
                    scan,
                    order,
                    cfg,
                    t_start,
                    log,
                    skip_queries=all_locked_qs,
                    qbank2=qb2_s2,
                    s2a_b2_k_override=s2a_b2_ov,
                    pre_aligned_qbank=pre_aligned_qbank,
                    region_tok_cache=shared_region_tok_cache,
                )
                _park_bb2(backbone2_s2)
                backbone2_s2 = None
                qb2_s2 = None
                log_stage("stage2a_semantic")
                if offloaded_local and pre_local_matcher is not None and pre_local_qbank is not None:
                    pre_local_matcher.to_device(backbone.device)
                    pre_local_qbank.to_device(backbone.device)

                sift_map: dict[tuple[int, int], SiftResult] = {}
                pending_sift: list[tuple[int, ApplyResult[list[tuple[int, SiftResult]]]]] = []
                for j, fut in sift_futs:
                    if fut.ready():
                        try:
                            for q_idx, sres in fut.get(timeout=0.0):
                                sift_map[(q_idx, j)] = sres
                        except Exception as exc:
                            log("sift failed", dataset.images[j].file_name, repr(exc))
                    else:
                        pending_sift.append((j, fut))

                local_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                eloftr_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                roma_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                n_near_map: dict[int, int] = {}
                if dataset.num_patches > 0 and dataset.num_images > 0:
                    _, prelim_diag = fuse_and_decide(
                        dataset, scan, order, dense_map, aligned_map, sift_map, cfg
                    )
                    prelim_sc = prelim_diag["final_sc"]
                    k_eff_p = min(cfg.top_k, dataset.num_images)
                    for i in range(dataset.num_patches):
                        if i in all_locked_qs:
                            continue
                        ranked_t = np.argsort(-prelim_sc[i], kind="stable")
                        al_vals = [
                            aligned_map[(i, int(order[i, int(t_idx)]))].composite_score()
                            for t_idx in ranked_t[:k_eff_p]
                            if (i, int(order[i, int(t_idx)])) in aligned_map
                        ]
                        n_near = 0
                        if al_vals:
                            max_al = max(al_vals)
                            if max_al >= 0.60:
                                n_near = sum(1 for v in al_vals if v >= max_al - 0.12 and v >= 0.60)
                        if n_near < 14 and len(ranked_t) > 0:
                            max_ps = float(prelim_sc[i, int(ranked_t[0])])
                            n_near_ps = sum(
                                1 for t_idx in ranked_t[:k_eff_p] if float(prelim_sc[i, int(t_idx)]) >= max_ps - 0.35
                            )
                            if n_near_ps > n_near:
                                n_near = n_near_ps
                        n_near_map[i] = n_near
                        loc_k_i = min(k_eff_p, max(cfg.local_k, min(48, n_near + 4))) if n_near >= 14 else cfg.local_k
                        elo_k_i = min(k_eff_p, max(cfg.eloftr_k, min(36, n_near + 2))) if n_near >= 14 else cfg.eloftr_k
                        stop_k = max(loc_k_i, elo_k_i, cfg.roma_k)
                        for pr, t_idx in enumerate(ranked_t):
                            if pr >= stop_k:
                                break
                            j = int(order[i, int(t_idx)])
                            if pr < loc_k_i:
                                local_jobs[j].append((i, pr))
                            if pr < elo_k_i:
                                eloftr_jobs[j].append((i, pr))
                            if pr < cfg.roma_k:
                                roma_jobs[j].append((i, pr))

                if pre_eloftr_matcher is None and (eloftr_jobs or bool(burst_locked)):
                    pre_eloftr_matcher = _take_eloftr_matcher()
                local_map, eloftr_map, roma_map, gpu_bundle = run_stage2b_geometric(
                    backbone.device,
                    dataset,
                    patch_imgs,
                    scan,
                    local_jobs,
                    eloftr_jobs,
                    roma_jobs,
                    dense_map,
                    aligned_map,
                    aligned_qbank,
                    cfg,
                    t_start,
                    log,
                    pre_local_matcher=pre_local_matcher,
                    pre_local_qbank=pre_local_qbank,
                    pre_local_map=pre_local_map,
                    force_load_eloftr=bool(burst_locked),
                    allow_flips=allow_flips_cur,
                    pre_eloftr_matcher=pre_eloftr_matcher,
                    pre_crop_cache=pre_crop_cache_t1 if pre_crop_cache_t1 else None,
                    pre_sp_cache=pre_sp_cache_t1 if pre_sp_cache_t1 else None,
                )
                pre_crop_cache_t1.clear()
                pre_sp_cache_t1.clear()
                log("gpu verification done")
                log_stage("stage2b_geo")

                deferred_tail_meta = None
                tpl13_acc_pairs = set()

                def _promote_tail_hits(deep_chk: dict[int, list[int]], k_eff_d: int) -> int:
                    if prelim_sc is None:
                        return 0
                    n_prom_d = 0
                    for i_d, d_js in deep_chk.items():
                        hits_d: list[tuple[int, int]] = []
                        for jj in d_js:
                            li = local_map[(i_d, jj)].inliers if (i_d, jj) in local_map else 0
                            ei = eloftr_map[(i_d, jj)].inliers if (i_d, jj) in eloftr_map else 0
                            if li >= 10 or ei >= 18:
                                hits_d.append((li * 3 + ei, jj))
                        if not hits_d:
                            continue
                        hits_d.sort(reverse=True)
                        row_head = list(order[i_d, :k_eff_d])
                        in_head = set(int(x) for x in row_head)
                        victims = [
                            (
                                (
                                    (local_map[(i_d, int(row_head[t_v]))].inliers if (i_d, int(row_head[t_v])) in local_map else 0) * 3
                                    + (eloftr_map[(i_d, int(row_head[t_v]))].inliers if (i_d, int(row_head[t_v])) in eloftr_map else 0)
                                ),
                                float(prelim_sc[i_d, t_v]),
                                t_v,
                            )
                            for t_v in range(min(4, k_eff_d), k_eff_d)
                        ]
                        victims.sort()
                        v_ptr = 0
                        for hit_sc, jj in hits_d:
                            if jj in in_head or v_ptr >= len(victims):
                                continue
                            vic_sc, _, slot_t = victims[v_ptr]
                            if hit_sc <= vic_sc:
                                break
                            pos_arr = np.where(order[i_d] == jj)[0]
                            if len(pos_arr) == 0:
                                continue
                            pos_j = int(pos_arr[0])
                            if pos_j < k_eff_d:
                                continue
                            v_ptr += 1
                            old_j = int(order[i_d, slot_t])
                            order[i_d, slot_t] = jj
                            order[i_d, pos_j] = old_j
                            in_head.add(jj)
                            n_prom_d += 1
                    if n_prom_d > 0:
                        log(f"[stage2b-tail] promoted {n_prom_d} deep-tail (rk>={k_eff_d}) verified hits into top-{k_eff_d}")
                    return n_prom_d


                if dataset.num_patches > 0 and dataset.num_images > 0 and time.time() - t_start < cfg.align_deadline_s():
                    k_eff_t = min(cfg.top_k, dataset.num_images)
                    deep_tail_k = min(max(k_eff_t, int(os.environ.get("ZM_TAIL_K", "64"))), dataset.num_images)
                    base_k = min(cfg.local_k, cfg.eloftr_k)
                    if (not tier1_mode) and deep_tail_k > base_k:
                        max_lg_q: dict[int, int] = defaultdict(int)
                        max_el_q: dict[int, int] = defaultdict(int)
                        for (qi, _), lr in local_map.items():
                            if lr.inliers > max_lg_q[qi]:
                                max_lg_q[qi] = lr.inliers
                        for (qi, _), er in eloftr_map.items():
                            if er.inliers > max_el_q[qi]:
                                max_el_q[qi] = er.inliers
                        tail_cands = [
                            (max_lg_q.get(i, 0), max_el_q.get(i, 0), i)
                            for i in range(dataset.num_patches)
                            if i not in all_locked_qs and max_lg_q.get(i, 0) < 14 and max_el_q.get(i, 0) < 28
                        ]
                        tail_cands.sort()
                        tail_qs = [i for _, _, i in tail_cands[:35]]
                        burst_ovf_qs = [
                            i
                            for i in range(dataset.num_patches)
                            if i not in all_locked_qs and i not in tail_qs and n_near_map.get(i, 0) >= 28
                        ][:15]
                        if tail_qs or burst_ovf_qs:
                            tail_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                            deep_checked: dict[int, list[int]] = defaultdict(list)
                            for i in tail_qs:
                                ranked_t = np.argsort(-prelim_sc[i], kind="stable")
                                for pr, t_idx in enumerate(ranked_t):
                                    if pr < base_k:
                                        continue
                                    if pr >= k_eff_t:
                                        break
                                    j = int(order[i, int(t_idx)])
                                    if (i, j) not in local_map or (i, j) not in eloftr_map:
                                        tail_jobs[j].append((i, pr))
                                for ext_r in range(k_eff_t, deep_tail_k):
                                    j = int(order[i, ext_r])
                                    if (i, j) not in local_map or (i, j) not in eloftr_map:
                                        tail_jobs[j].append((i, ext_r))
                                        deep_checked[i].append(j)
                            if (
                                tail_jobs and use_dense_s1 and keep_bb2_gpu and gpu_bundle is not None
                                and cfg.warp_k > 0 and cfg.roma_cascade_k == 0
                                and aligned_qbank is not None
                                and time.time() - t_start < 0.75 * cfg.align_deadline_s()
                                and os.environ.get("ZM_DEFER_TAIL", "0") == "1"
                            ):
                                planned = sum(map(len, tail_jobs.values()))
                                log(f"[stage2b-tail] deferring {len(tail_qs)} Tier-2 queries, planned={planned}")
                                deferred_tail_meta = (k_eff_t, tail_qs, tail_jobs, deep_checked)
                                tail_jobs = defaultdict(list)
                                deep_checked = defaultdict(list)
                            for i in burst_ovf_qs:
                                for ext_r in range(k_eff_t, deep_tail_k):
                                    j = int(order[i, ext_r])
                                    if (i, j) not in local_map:
                                        tail_jobs[j].append((i, max(50, ext_r)))
                                        deep_checked[i].append(j)
                            if tail_jobs:
                                run_stage2b_tail_rescue(
                                    backbone.device,
                                    dataset,
                                    scan,
                                    tail_jobs,
                                    dense_map,
                                    gpu_bundle,
                                    local_map,
                                    eloftr_map,
                                    cfg,
                                    t_start,
                                    log,
                                )
                                _promote_tail_hits(deep_checked, k_eff_t)
                    if (
                        time.time() - t_start < cfg.align_deadline_s()
                        and os.environ.get("ZM_SEM_RESCUE", "1").strip().lower() not in ("0", "false", "no", "off")
                    ):
                        k_sem = min(10, k_eff_t)
                        sem_cands: list[tuple[float, int, int, int]] = []
                        for i in range(dataset.num_patches):
                            if i in all_locked_qs:
                                continue
                            best_al = -9.0
                            row_al: list[tuple[float, int, int]] = []
                            for t_idx in range(k_eff_t):
                                j = int(order[i, t_idx])
                                al_v = aligned_map.get((i, j))
                                if al_v is not None:
                                    ac = al_v.composite_score()
                                    if ac > best_al:
                                        best_al = ac
                                    row_al.append((ac, j, t_idx))
                            if best_al <= 0.35:
                                continue
                            row_al.sort(key=lambda x: -x[0])
                            sem_skip_s = os.environ.get("ZM_SEM_SKIP_SOLVED", "0").strip().lower() not in ("0", "false", "no", "off")
                            j_al0 = row_al[0][1]
                            al0_solved = sem_skip_s and (
                                (local_map[(i, j_al0)].inliers if (i, j_al0) in local_map else 0) >= 32
                                or (eloftr_map[(i, j_al0)].inliers if (i, j_al0) in eloftr_map else 0) >= 60
                            )
                            for pr, (ac, j, _) in enumerate(row_al[:k_sem]):
                                if ac < best_al - (0.03 if al0_solved else 0.08):
                                    break
                                li = local_map[(i, j)].inliers if (i, j) in local_map else 0
                                ei = eloftr_map[(i, j)].inliers if (i, j) in eloftr_map else 0
                                if li < 10 and ei < 18:
                                    sem_cands.append((best_al - ac, i, j, pr))
                        if sem_cands:
                            sem_cands.sort()
                            sem_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                            for _, qi, jj, pr in sem_cands[:350]:
                                sem_jobs[jj].append((qi, pr))
                            run_stage2b_semantic_rescue(
                                backbone.device,
                                dataset,
                                scan,
                                sem_jobs,
                                dense_map,
                                gpu_bundle,
                                local_map,
                                eloftr_map,
                                cfg,
                                t_start,
                                log,
                                allow_flips=allow_flips_cur,
                            )
                    if (
                        aligned_qbank is not None
                        and time.time() - t_start < cfg.align_deadline_s()
                        and os.environ.get("ZM_GLOBAL_RESCUE", "1").strip().lower() not in ("0", "false", "no", "off")
                    ):
                        max_lg_g: dict[int, int] = {}
                        max_el_g: dict[int, int] = {}
                        for (qi, _), lr in local_map.items():
                            if lr.inliers > max_lg_g.get(qi, 0):
                                max_lg_g[qi] = lr.inliers
                        for (qi, _), er in eloftr_map.items():
                            if er.inliers > max_el_g.get(qi, 0):
                                max_el_g[qi] = er.inliers
                        glob_cands: list[tuple[int, int, int]] = []
                        for i in range(dataset.num_patches):
                            if i in all_locked_qs:
                                continue
                            ml = max_lg_g.get(i, 0)
                            me = max_el_g.get(i, 0)
                            if ml < 10 and me < 16:
                                glob_cands.append((ml, me, i))
                        glob_cands.sort()
                        global_jobs: dict[int, list[int]] = defaultdict(list)
                        n_gpairs = 0
                        for _, _, qi in glob_cands[:50]:
                            row_js: list[int] = [int(order[qi, t_i]) for t_i in range(min(4, k_eff_t))]
                            al_pairs = [
                                (aligned_map[(qi, int(order[qi, t_i]))].composite_score(), int(order[qi, t_i]))
                                for t_i in range(k_eff_t)
                                if (qi, int(order[qi, t_i])) in aligned_map
                            ]
                            al_pairs.sort(key=lambda x: -x[0])
                            for _, j_al in al_pairs[:2]:
                                if j_al not in row_js:
                                    row_js.append(j_al)
                            for jj in row_js[:4]:
                                li = local_map[(qi, jj)].inliers if (qi, jj) in local_map else 0
                                ei = eloftr_map[(qi, jj)].inliers if (qi, jj) in eloftr_map else 0
                                if li < 10 and ei < 16 and n_gpairs < 200:
                                    global_jobs[jj].append(qi)
                                    n_gpairs += 1
                        if global_jobs:
                            run_stage2b_global_peak_rescue(
                                backbone,
                                aligned_qbank,
                                dataset,
                                scan,
                                global_jobs,
                                gpu_bundle,
                                local_map,
                                eloftr_map,
                                cfg,
                                t_start,
                                log,
                                allow_flips=allow_flips_cur,
                                tile_tok_cache=tile_tok_cache,
                            )

                sift_skipped = 0
                sift_deadline = cfg.sift_deadline_s()
                for j, fut in pending_sift:
                    elapsed = time.time() - t_start
                    if elapsed >= sift_deadline:
                        if not fut.ready():
                            sift_skipped += 1
                            continue
                        timeout = 0.0
                    else:
                        timeout = max(1.0, sift_deadline - elapsed)
                    try:
                        for q_idx, sres in fut.get(timeout=timeout):
                            sift_map[(q_idx, j)] = sres
                    except mp.TimeoutError:
                        sift_skipped += 1
                        log("sift timeout", dataset.images[j].file_name)
                    except Exception as exc:
                        log("sift failed", dataset.images[j].file_name, repr(exc))
                if sift_skipped:
                    log(f"sift budget guard skipped {sift_skipped} pending images")

                if sift_pool is not None:
                    if sift_skipped > 0:
                        sift_pool.terminate()
                    sift_pool.join()
                    pool_closed = True
                log("sift verification done")
                log_stage("stage2b_rescues_and_sift")

                decisions, diag = fuse_and_decide(
                    dataset,
                    scan,
                    order,
                    dense_map,
                    aligned_map,
                    sift_map,
                    cfg,
                    local_map=local_map,
                    eloftr_map=eloftr_map,
                    roma_map=roma_map,
                )

                if (cfg.pass2_k > 0 or bool(burst_locked)) and time.time() - t_start < cfg.roma_deadline_s():
                    k_eff = min(cfg.top_k, dataset.num_images)
                    p2_k = min(cfg.pass2_k, k_eff)
                    final_sc = diag["final_sc"]
                    lg_by_q: dict[int, list[tuple[int, int]]] = defaultdict(list)
                    for (qi, ji), lr in local_map.items():
                        if lr.inliers > 0:
                            lg_by_q[qi].append((lr.inliers, ji))
                    el_by_q: dict[int, list[tuple[int, int]]] = defaultdict(list)
                    for (qi, ji), er in eloftr_map.items():
                        if er.inliers > 0:
                            el_by_q[qi].append((er.inliers, ji))
                    el_thr = max(32, int(round(cfg.pass2_early_inl * 1.45)))
                    top_pairs: dict[int, list[tuple[int, SimilarityTransform, bool]]] = defaultdict(list)
                    p2_skipped = 0

                    def _tf_from_geo(gres: object, fallback_v: int) -> tuple[SimilarityTransform, bool]:
                        cx_g, cy_g = gres.center
                        s_ab = math.hypot(float(gres.a), float(gres.b))
                        if 16.0 <= s_ab <= 1800.0:
                            return (
                                SimilarityTransform(
                                    float(cx_g), float(cy_g), float(gres.a), float(gres.b), int(gres.view_idx)
                                ),
                                True,
                            )
                        s_e = max(64.0, min(1400.0, float(gres.scale)))
                        return SimilarityTransform(float(cx_g), float(cy_g), s_e, 0.0, fallback_v), False

                    for i, grp in burst_locked.items():
                        for j in grp:
                            lres = local_map.get((i, j))
                            v0 = int(scan.peaks_view[i, j, 0])
                            if lres is not None and lres.inliers >= 8 and lres.center is not None and lres.scale > 0.0:
                                tf, al_ok = _tf_from_geo(lres, v0)
                                al_ok = al_ok and (lres.inliers >= 12)
                            elif t0_ver_pairs and (i, j) in t0_ver_pairs and t0_ver_pairs[(i, j)].get("center") is not None:
                                rv_t0 = t0_ver_pairs[(i, j)]
                                cx_t0, cy_t0 = rv_t0["center"]
                                sc_t0 = max(64.0, float(rv_t0.get("scale", 384.0)))
                                hp_t0 = max(
                                    float(rv_t0.get("ecc_hp", 0.0)),
                                    float(rv_t0.get("direct_hp", 0.0)) if bool(rv_t0.get("direct_valid", False)) else 0.0,
                                )
                                v_t0 = v0
                                h_t0 = rv_t0.get("h_mat")
                                if h_t0 is not None:
                                    hg_t0 = _extract_h_geom(h_t0)
                                    if hg_t0 is not None and not hg_t0[4]:
                                        v_t0 = (0, 3, 2, 1)[int(round(hg_t0[3] / 90.0)) % 4]
                                tf, al_ok = SimilarityTransform(float(cx_t0), float(cy_t0), sc_t0, 0.0, v_t0), (hp_t0 >= 0.65)
                            else:
                                cx0, cy0, s0 = map(float, scan.peaks_xy_s[i, j, 0])
                                tf, al_ok = SimilarityTransform(cx0, cy0, max(s0, 64.0), 0.0, v0), False
                            top_pairs[j].append((i, tf, al_ok))

                    for i in range(dataset.num_patches):
                        if i in all_locked_qs:
                            if i in singleton_locked:
                                p2_skipped += 1
                            continue
                        if p2_k <= 0:
                            continue
                        sc_row = np.nan_to_num(final_sc[i], nan=-1e9, posinf=1e9, neginf=-1e9)
                        ord_p2 = np.argsort(-sc_row, kind="mergesort")
                        top_t = ord_p2[:p2_k]
                        if cfg.pass2_early_inl > 0 and len(top_t) > 0:
                            j_top0 = int(order[i, int(top_t[0])])
                            l_top0 = local_map.get((i, j_top0))
                            e_top0 = eloftr_map.get((i, j_top0))
                            l_sec = max((inl for inl, jj in lg_by_q.get(i, ()) if jj != j_top0), default=0)
                            e_sec = max((inl for inl, jj in el_by_q.get(i, ()) if jj != j_top0), default=0)
                            lg_ok = (
                                l_top0 is not None
                                and l_top0.inliers >= cfg.pass2_early_inl
                                and l_top0.coverage >= 0.42
                                and l_sec <= 8
                                and e_sec <= 12
                            )
                            el_ok = (
                                e_top0 is not None
                                and e_top0.inliers >= el_thr
                                and e_top0.coverage >= 0.45
                                and l_sec <= 8
                                and e_sec <= 12
                            )
                            if lg_ok or el_ok:
                                p2_skipped += 1
                                continue
                        strong_geo_js = {jj for inl, jj in lg_by_q.get(i, ()) if inl >= 20} | {
                            jj for inl, jj in el_by_q.get(i, ()) if inl >= 40
                        }
                        if len(strong_geo_js) >= 4:
                            burst_cap = int(os.environ.get("ZM_P2_BURST_CAP", "12"))
                            p2_k_i = min(k_eff, max(p2_k, min(burst_cap, len(strong_geo_js))))
                            top_t = ord_p2[:p2_k_i]
                        for t in top_t:
                            j = int(order[i, int(t)])
                            dres = dense_map.get((i, j))
                            rres = roma_map.get((i, j))
                            lres = local_map.get((i, j))
                            eres = eloftr_map.get((i, j))
                            sres = sift_map.get((i, j))
                            v0 = (
                                dres.transform.view_idx
                                if (dres is not None and dres.transform is not None)
                                else int(scan.peaks_view[i, j, 0])
                            )
                            if rres is not None and rres.inliers >= 12 and rres.center is not None and rres.scale > 0.0:
                                tf, al_ok = _tf_from_geo(rres, v0)
                            elif lres is not None and lres.inliers >= 8 and lres.center is not None and lres.scale > 0.0:
                                tf, al_ok = _tf_from_geo(lres, v0)
                                al_ok = al_ok and (lres.inliers >= 12)
                            elif eres is not None and eres.inliers >= 14 and eres.center is not None and eres.scale > 0.0:
                                tf, al_ok = _tf_from_geo(eres, v0)
                            elif sres is not None and sres.inliers >= 8 and sres.center is not None and sres.scale > 0.0:
                                s_e = max(64.0, min(1400.0, float(sres.scale)))
                                tf, al_ok = SimilarityTransform(sres.center[0], sres.center[1], s_e, 0.0, v0), False
                            elif dres is not None and dres.transform is not None and dres.inliers >= 6:
                                tf, al_ok = dres.transform, False
                            else:
                                cx0, cy0, s0 = map(float, scan.peaks_xy_s[i, j, 0])
                                tf, al_ok = SimilarityTransform(cx0, cy0, max(s0, 64.0), 0.0, v0), False
                            top_pairs[j].append((i, tf, al_ok))

                    if p2_skipped:
                        log(f"[pass2_zoom] early-exit skipped {p2_skipped}/{dataset.num_patches} confident queries")
                    if top_pairs:
                        run_pass2_zoom_verify(
                            backbone,
                            dataset,
                            top_pairs,
                            gpu_bundle,
                            aligned_map,
                            local_map,
                            eloftr_map,
                            roma_map,
                            cfg,
                            t_start,
                            log,
                            allow_flips=allow_flips_cur,
                            burst_qs=set(burst_locked.keys()) if burst_locked else None,
                        )
                        decisions, diag = fuse_and_decide(
                            dataset,
                            scan,
                            order,
                            dense_map,
                            aligned_map,
                            sift_map,
                            cfg,
                            local_map=local_map,
                            eloftr_map=eloftr_map,
                            roma_map=roma_map,
                        )
                log_stage("pass2_zoom")

                run_pre_roma = (
                    cfg.roma_cascade_k > 0
                    and (not tier1_mode)
                    and (not use_dense_s1)
                    and dataset.num_patches > 0
                    and dataset.num_images > 0
                )
                if run_pre_roma:
                    if gpu_bundle is not None:
                        gpu_bundle.close()
                        gpu_bundle = None
                    maybe_empty_cache(backbone.device)
                    k_eff = min(cfg.top_k, dataset.num_images)
                    rk_c = min(cfg.roma_cascade_k, k_eff)
                    fsc = diag["final_sc"]
                    hard_scores: list[tuple[float, int, list[int]]] = []
                    v27_acc = os.environ.get("ZM_V27_ACC", "1").strip().lower() not in ("0", "false", "no", "off")
                    deep_roma_k = (
                        min(k_eff, int(os.environ.get("ZM_ROMA_DEEP_K", "40")))
                        if v27_acc
                        else rk_c
                    )
                    al_top_roma: dict[int, int] = {}
                    for (qi, ji), ares in aligned_map.items():
                        ac = ares.composite_score()
                        prev_j = al_top_roma.get(qi)
                        if prev_j is None or ac > aligned_map[(qi, prev_j)].composite_score():
                            al_top_roma[qi] = ji
                    for i in range(dataset.num_patches):
                        if i in all_locked_qs:
                            continue
                        sc_row = np.nan_to_num(fsc[i], nan=-1e9, posinf=1e9, neginf=-1e9)
                        ranked_t = np.argsort(-sc_row, kind="mergesort")
                        top_t = ranked_t[:rk_c]
                        if len(top_t) == 0:
                            continue
                        j0 = int(order[i, int(top_t[0])])
                        l0 = local_map.get((i, j0))
                        e0 = eloftr_map.get((i, j0))
                        lg_inl = l0.inliers if l0 is not None else 0
                        el_inl = e0.inliers if e0 is not None else 0
                        margin = float(sc_row[top_t[0]] - sc_row[top_t[1]]) if len(top_t) >= 2 else 9.0
                        very_weak = v27_acc and (lg_inl < 16 and el_inl < 32)
                        weak_geo = lg_inl < 20 and el_inl < 55
                        tight_tie = (margin < 0.65) and (lg_inl < 32 and el_inl < 75)
                        sem_disagree = (al_top_roma.get(i, j0) != j0) and (lg_inl < 24 and el_inl < 55)
                        if weak_geo or tight_tie or sem_disagree:
                            use_t = ranked_t[:deep_roma_k] if very_weak else top_t
                            priority = (0.0 if weak_geo else 1.0) + min(margin, 2.0) * 0.1 + min(lg_inl, 50) * 0.002
                            hard_scores.append((priority, i, [int(order[i, int(t)]) for t in use_t]))
                    hard_scores.sort(key=lambda x: x[0])
                    chosen_hard = hard_scores[: cfg.roma_cascade_max_q]
                    if chosen_hard:
                        cascade_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                        for _, qi, js in chosen_hard:
                            for pr, jj in enumerate(js):
                                cascade_jobs[jj].append((qi, pr))
                        run_selective_roma(
                            backbone.device,
                            dataset,
                            patch_imgs,
                            scan,
                            cascade_jobs,
                            dense_map,
                            roma_map,
                            cfg,
                            t_start,
                            log,
                            allow_flips=allow_flips_cur,
                        )
                        decisions, diag = fuse_and_decide(
                            dataset,
                            scan,
                            order,
                            dense_map,
                            aligned_map,
                            sift_map,
                            cfg,
                            local_map=local_map,
                            eloftr_map=eloftr_map,
                            roma_map=roma_map,
                        )
                else:
                    if gpu_bundle is not None and not keep_bb2_gpu:
                        gpu_bundle.close()
                        gpu_bundle = None
                        maybe_empty_cache(backbone.device)
                log_stage("roma_cascade")

                warp_map: dict[tuple[int, int], object] = {}
                if cfg.warp_k > 0 and dataset.num_patches > 0 and dataset.num_images > 0 and time.time() - t_start < cfg.dense_deadline_s():
                    k_eff = min(cfg.top_k, dataset.num_images)
                    wk = min(cfg.warp_k, k_eff)
                    explicit_wk = bool((os.environ.get("ZM_WARP_K") or "").strip())
                    max_wk = min(wk if explicit_wk else max(wk, 48), k_eff)
                    fsc = diag["final_sc"]
                    warp_pairs: dict[int, list[int]] = defaultdict(list)
                    smart_2c = os.environ.get("ZM_SMART_2C", "1").strip().lower() not in ("0", "false", "no", "off")
                    for i in range(dataset.num_patches):
                        if i in singleton_locked:
                            for jj in singleton_locked[i]:
                                if (i, jj) not in fast_locked_warps:
                                    warp_pairs[jj].append(i)
                            continue
                        if i in burst_locked:
                            bl_js = burst_locked[i]
                            if len(bl_js) == 1:
                                jj_only = bl_js[0]
                                cached_w = pre_lgfast_warps.get((i, jj_only))
                                if (
                                    cached_w is not None
                                    and local_map.get((i, jj_only)) is cached_w[1]
                                    and not ((i, jj_only) in eloftr_map and eloftr_map[(i, jj_only)].inliers >= 4)
                                    and not ((i, jj_only) in roma_map and roma_map[(i, jj_only)].inliers >= 4)
                                ):
                                    fast_locked_warps[(i, jj_only)] = cached_w[0]
                                    continue
                            for jj in bl_js:
                                warp_pairs[jj].append(i)
                            continue
                        sc_row = np.nan_to_num(fsc[i], nan=-1e9, posinf=1e9, neginf=-1e9)
                        ranked_t = np.argsort(-sc_row, kind="mergesort")
                        if smart_2c:
                            chosen_js = [int(order[i, int(t)]) for t in ranked_t[: min(4, k_eff)]]
                            seen_j = set(chosen_js)
                            geo_verified: list[tuple[int, int]] = []
                            for t in ranked_t:
                                jj = int(order[i, int(t)])
                                if jj in seen_j:
                                    continue
                                lr_j = local_map.get((i, jj))
                                er_j = eloftr_map.get((i, jj))
                                rr_j = roma_map.get((i, jj))
                                li = lr_j.inliers if lr_j is not None else 0
                                ei = er_j.inliers if er_j is not None else 0
                                ri = rr_j.inliers if rr_j is not None else 0
                                if li >= 12 or ei >= 20 or ri >= 24:
                                    geo_verified.append((li * 3 + ei + ri, jj))
                            geo_verified.sort(reverse=True)
                            for _, jj in geo_verified:
                                if len(chosen_js) >= max_wk:
                                    break
                                seen_j.add(jj)
                                chosen_js.append(jj)
                            for extra_map in (local_map, eloftr_map, roma_map):
                                best_e = sorted(
                                    [(r.score, jj) for (qi, jj), r in extra_map.items() if qi == i and r.inliers >= 6],
                                    reverse=True,
                                )[:2]
                                for _, jj in best_e:
                                    if jj not in seen_j and len(chosen_js) < max_wk:
                                        seen_j.add(jj)
                                        chosen_js.append(jj)
                        else:
                            chosen_js = [int(order[i, int(t)]) for t in ranked_t[:wk]]
                            seen_j = set(chosen_js)
                            for extra_map in (local_map, eloftr_map, roma_map):
                                best_e = sorted(
                                    [(r.score, jj) for (qi, jj), r in extra_map.items() if qi == i and r.inliers >= 6],
                                    reverse=True,
                                )[:2]
                                for _, jj in best_e:
                                    if jj not in seen_j:
                                        seen_j.add(jj)
                                        chosen_js.append(jj)
                        valid_js = [
                            jj
                            for jj in chosen_js
                            if (
                                ((i, jj) in local_map and local_map[(i, jj)].inliers >= 4)
                                or ((i, jj) in eloftr_map and eloftr_map[(i, jj)].inliers >= 4)
                                or ((i, jj) in roma_map and roma_map[(i, jj)].inliers >= 4)
                            )
                        ]
                        if len(valid_js) == 1:
                            jj_only = valid_js[0]
                            cached_w = pre_lgfast_warps.get((i, jj_only))
                            if (
                                cached_w is not None
                                and local_map.get((i, jj_only)) is cached_w[1]
                                and not ((i, jj_only) in eloftr_map and eloftr_map[(i, jj_only)].inliers >= 4)
                                and not ((i, jj_only) in roma_map and roma_map[(i, jj_only)].inliers >= 4)
                            ):
                                fast_locked_warps[(i, jj_only)] = cached_w[0]
                                continue
                        for jj in valid_js:
                            warp_pairs[jj].append(i)
                    t0_ver_filtered = (
                        {k_t: v_t for k_t, v_t in t0_ver_pairs.items() if k_t[0] not in singleton_locked}
                        if t0_ver_pairs
                        else None
                    )
                    backbone2_w = None
                    qb2_w = None
                    w_res_need = aligned_qbank.align_res if aligned_qbank is not None else cfg.align_res
                    if (warp_pairs or t0_ver_filtered) and ckpt2_name and time.time() - t_start < cfg.dense_deadline_s():
                        backbone2_w, qb2_w = _get_bb2(w_res_need)
                    warp_map = (
                        run_stage2c_warp_verify(
                            backbone,
                            backbone2_w,
                            aligned_qbank,
                            dataset,
                            patch_imgs,
                            warp_pairs,
                            local_map,
                            eloftr_map,
                            roma_map,
                            cfg,
                            t_start,
                            log,
                            qbank2=qb2_w,
                            burst_qs=set(burst_locked),
                        )
                        if warp_pairs
                        else {}
                    )
                    if fast_locked_warps:
                        for fk_k, fk_v in fast_locked_warps.items():
                            if fk_k not in warp_map:
                                warp_map[fk_k] = fk_v
                    if t0_ver_filtered:
                        n_t0_w = score_tier0b_warps_with_dino(
                            backbone,
                            backbone2_w,
                            aligned_qbank,
                            qb2_w,
                            t0_ver_filtered,
                            warp_map,
                        )
                        if n_t0_w > 0:
                            log(f"[tier1-t0warp] injected {n_t0_w} Dual-DINOv2 verified Tier-0B warps into Stage-2C")
                    _park_bb2(backbone2_w)
                    backbone2_w = None
                    qb2_w = None
                    log_stage("stage2c_warp")
                    if singleton_locked or burst_locked:
                        all_fl = {**singleton_locked, **burst_locked}
                        weak_fl = [
                            (
                                qi,
                                js[0],
                                max(
                                    (
                                        max(
                                            warp_map[(qi, jj)].ecc_hp,
                                            warp_map[(qi, jj)].direct_hp if warp_map[(qi, jj)].direct_valid else 0.0,
                                        )
                                        for jj in js
                                        if (qi, jj) in warp_map
                                    ),
                                    default=-1.0,
                                ),
                            )
                            for qi, js in all_fl.items()
                            if max(
                                (
                                    max(
                                        warp_map[(qi, jj)].ecc_hp,
                                        warp_map[(qi, jj)].direct_hp if warp_map[(qi, jj)].direct_valid else 0.0,
                                    )
                                    for jj in js
                                    if (qi, jj) in warp_map
                                ),
                                default=-1.0,
                            )
                            < 0.65
                        ]
                        if weak_fl:
                            log(f"[fast-lock-unlock] {len(weak_fl)} locked queries had warp_ecc<0.65: {weak_fl[:8]}")
                            if time.time() - t_start < cfg.align_deadline_s():
                                weak_q_set = {qi for qi, _, _ in weak_fl}
                                skip_rec = set(range(dataset.num_patches)) - weak_q_set
                                backbone2_rec, qb2_rec = (
                                    _get_bb2(cfg.align_res)
                                    if (ckpt2_name and cfg.align_k > 0)
                                    else (None, None)
                                )
                                d_rec, a_rec, _ = run_stage2a_semantic(
                                    backbone,
                                    backbone2_rec,
                                    dataset,
                                    patch_imgs,
                                    scan,
                                    order,
                                    cfg,
                                    t_start,
                                    log,
                                    skip_queries=skip_rec,
                                    qbank2=qb2_rec,
                                    pre_aligned_qbank=aligned_qbank,
                                    region_tok_cache=shared_region_tok_cache,
                                )
                                _park_bb2(backbone2_rec)
                                backbone2_rec = None
                                qb2_rec = None
                                for k_pair, v_d in d_rec.items():
                                    prev_d = dense_map.get(k_pair)
                                    if prev_d is None or (v_d.score, v_d.inliers) > (prev_d.score, prev_d.inliers):
                                        dense_map[k_pair] = v_d
                                for k_pair, v_a in a_rec.items():
                                    prev_a = aligned_map.get(k_pair)
                                    if prev_a is None or v_a.composite_score() > prev_a.composite_score():
                                        aligned_map[k_pair] = v_a

                                _, rec_pre_diag = fuse_and_decide(
                                    dataset, scan, order, dense_map, aligned_map, sift_map, cfg
                                )
                                rec_pre_sc = rec_pre_diag["final_sc"]
                                k_eff_r = min(cfg.top_k, dataset.num_images)
                                rec_lg_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                                rec_el_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                                rec_rm_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                                for qi in sorted(weak_q_set):
                                    r_ord = np.argsort(-rec_pre_sc[qi], kind="stable")
                                    stop_r = max(cfg.local_k, cfg.eloftr_k, cfg.roma_k)
                                    for pr, t_idx in enumerate(r_ord[: min(stop_r, k_eff_r)]):
                                        jj = int(order[qi, int(t_idx)])
                                        if pr < cfg.local_k:
                                            rec_lg_jobs[jj].append((qi, pr))
                                        if pr < cfg.eloftr_k:
                                            rec_el_jobs[jj].append((qi, pr))
                                        if pr < cfg.roma_k:
                                            rec_rm_jobs[jj].append((qi, pr))
                                lg_r, el_r, rm_r, rec_bundle = run_stage2b_geometric(
                                    backbone.device,
                                    dataset,
                                    patch_imgs,
                                    scan,
                                    rec_lg_jobs,
                                    rec_el_jobs,
                                    rec_rm_jobs,
                                    dense_map,
                                    aligned_map,
                                    aligned_qbank,
                                    cfg,
                                    t_start,
                                    log,
                                )
                                rec_bundle.close()
                                del rec_bundle
                                maybe_empty_cache(backbone.device)
                                for k_pair, v_l in lg_r.items():
                                    prev_l = local_map.get(k_pair)
                                    if prev_l is None or (v_l.score, v_l.inliers) > (prev_l.score, prev_l.inliers):
                                        local_map[k_pair] = v_l
                                for k_pair, v_e in el_r.items():
                                    prev_e = eloftr_map.get(k_pair)
                                    if prev_e is None or (v_e.score, v_e.inliers) > (prev_e.score, prev_e.inliers):
                                        eloftr_map[k_pair] = v_e
                                for k_pair, v_r in rm_r.items():
                                    prev_r = roma_map.get(k_pair)
                                    if prev_r is None or (v_r.score, v_r.inliers) > (prev_r.score, prev_r.inliers):
                                        roma_map[k_pair] = v_r

                                if cfg.roma_cascade_k > 0 and time.time() - t_start < cfg.roma_deadline_s():
                                    _, rec_d2 = fuse_and_decide(
                                        dataset,
                                        scan,
                                        order,
                                        dense_map,
                                        aligned_map,
                                        sift_map,
                                        cfg,
                                        local_map=local_map,
                                        eloftr_map=eloftr_map,
                                        roma_map=roma_map,
                                    )
                                    rec_fsc = rec_d2["final_sc"]
                                    rec_roma_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                                    rk_rec = min(cfg.roma_cascade_k, k_eff_r)
                                    for qi in sorted(weak_q_set):
                                        r_sc = np.nan_to_num(rec_fsc[qi], nan=-1e9, posinf=1e9, neginf=-1e9)
                                        r_top = np.argsort(-r_sc, kind="mergesort")[:rk_rec]
                                        if len(r_top) == 0:
                                            continue
                                        j0 = int(order[qi, int(r_top[0])])
                                        l0_i = local_map[(qi, j0)].inliers if (qi, j0) in local_map else 0
                                        e0_i = eloftr_map[(qi, j0)].inliers if (qi, j0) in eloftr_map else 0
                                        if l0_i < 20 and e0_i < 55:
                                            for pr, t_idx in enumerate(r_top):
                                                rec_roma_jobs[int(order[qi, int(t_idx)])].append((qi, pr))
                                    if rec_roma_jobs:
                                        run_selective_roma(
                                            backbone.device,
                                            dataset,
                                            patch_imgs,
                                            scan,
                                            rec_roma_jobs,
                                            dense_map,
                                            roma_map,
                                            cfg,
                                            t_start,
                                            log,
                                        )

                                rec_warp_pairs: dict[int, list[int]] = defaultdict(list)
                                for qi in sorted(weak_q_set):
                                    for t_idx in range(k_eff_r):
                                        jj = int(order[qi, t_idx])
                                        if (
                                            ((qi, jj) in local_map and local_map[(qi, jj)].inliers >= 4)
                                            or ((qi, jj) in eloftr_map and eloftr_map[(qi, jj)].inliers >= 4)
                                            or ((qi, jj) in roma_map and roma_map[(qi, jj)].inliers >= 4)
                                        ):
                                            rec_warp_pairs[jj].append(qi)
                                if rec_warp_pairs and time.time() - t_start < cfg.dense_deadline_s():
                                    backbone2_rw, qb2_rw = (
                                        _get_bb2(w_res_need)
                                        if ckpt2_name
                                        else (None, None)
                                    )
                                    rec_wmap = run_stage2c_warp_verify(
                                        backbone,
                                        backbone2_rw,
                                        aligned_qbank,
                                        dataset,
                                        patch_imgs,
                                        rec_warp_pairs,
                                        local_map,
                                        eloftr_map,
                                        roma_map,
                                        cfg,
                                        t_start,
                                        log,
                                        qbank2=qb2_rw,
                                    )
                                    _park_bb2(backbone2_rw)
                                    backbone2_rw = None
                                    qb2_rw = None
                                    warp_map.update(rec_wmap)
                            log_stage("fast_lock_unlock")
                    decisions, diag = fuse_and_decide(
                        dataset,
                        scan,
                        order,
                        dense_map,
                        aligned_map,
                        sift_map,
                        cfg,
                        local_map=local_map,
                        eloftr_map=eloftr_map,
                        roma_map=roma_map,
                        warp_map=warp_map,
                    )
                    if (
                        aligned_qbank is not None
                        and time.time() - t_start < cfg.dense_deadline_s()
                        and os.environ.get("ZM_ANOM_RESCUE", "1").strip().lower() not in ("0", "false", "no", "off")
                    ):
                        img_id_to_idx = {im.image_id: im.index for im in dataset.images}
                        rescue_wide_k = 8 if tier1_mode else max(5, int(os.environ.get("ZM_RESCUE_WIDE_K", "12")))
                        rescue_s1_k = 4 if tier1_mode else max(0, int(os.environ.get("ZM_RESCUE_S1_K", "10")))
                        rescue_wide_thr = float(os.environ.get("ZM_RESCUE_WIDE_THR", "0.78"))
                        rescue_cap = 10 if tier1_mode else max(5, int(os.environ.get("ZM_RESCUE_CAP", "16")))
                        use_tpl_nogeo = os.environ.get("ZM_TPL_NOGEO", "1").strip().lower() not in ("0", "false", "no", "off")

                        def _rescue_js(qi_r: int, dec_r: object, j_top_r: int, w_eff_r: float) -> list[int]:
                            base_js = [
                                img_id_to_idx[iid]
                                for iid in dec_r.ranking[:5]
                                if iid in img_id_to_idx
                            ]
                            if j_top_r not in base_js:
                                base_js = [j_top_r] + base_js[:4]
                            if w_eff_r >= rescue_wide_thr or (rescue_wide_k <= 5 and rescue_s1_k <= 0):
                                return base_js
                            out_js = list(base_js)
                            seen_r = set(out_js)
                            for iid in dec_r.ranking[:rescue_wide_k]:
                                jj_r = img_id_to_idx.get(iid)
                                if jj_r is not None and jj_r not in seen_r:
                                    out_js.append(jj_r)
                                    seen_r.add(jj_r)
                                    if len(out_js) >= rescue_cap:
                                        return out_js
                            s1_lim = min(rescue_s1_k, int(order.shape[1])) if order.ndim == 2 else 0
                            for r_idx in range(s1_lim):
                                jj_r = int(order[qi_r, r_idx])
                                if jj_r not in seen_r:
                                    out_js.append(jj_r)
                                    seen_r.add(jj_r)
                                    if len(out_js) >= rescue_cap:
                                        return out_js
                            return out_js

                        flagged_cands: list[tuple[float, int, int, tuple[float, float] | None, float, list[int], bool]] = []
                        for i, patch_rel in enumerate(dataset.patches):
                            dec_i = decisions.get(patch_rel)
                            if dec_i is None:
                                continue
                            j_top = img_id_to_idx.get(dec_i.top_image_id)
                            if j_top is None:
                                continue
                            w_top = warp_map.get((i, j_top))
                            w_top_eff = (
                                max(float(w_top.ecc_hp), float(w_top.direct_hp) if w_top.direct_valid else 0.0)
                                if (w_top is not None and w_top.joint_inl >= 4)
                                else -1.0
                            )
                            if w_top is None or w_top_eff < 0.85:
                                ecc_val = w_top_eff
                                top5_js = _rescue_js(i, dec_i, j_top, w_top_eff)
                                is_nogeo = bool(
                                    use_tpl_nogeo
                                    and (
                                        w_top is None
                                        or w_top.joint_inl < 10
                                        or (w_top_eff < 0.35 and w_top.dino_diag < 0.55)
                                    )
                                )
                                c_old = w_top.center if (w_top is not None and w_top.center is not None) else dec_i.center
                                s_old = max(128.0, float(w_top.scale)) if (w_top is not None and w_top.scale > 0.0) else 384.0
                                flagged_cands.append((ecc_val, i, j_top, c_old, s_old, top5_js, is_nogeo))
                        if flagged_cands:
                            flagged_cands.sort(key=lambda x: x[0])
                            flagged_top = flagged_cands[:40]
                            tpl_jobs: dict[int, list[tuple[int, int, tuple[float, float] | None, float, float]]] = defaultdict(list)
                            j_top_by_q: dict[int, int] = {}
                            nogeo_qs: set[int] = set()
                            for _, qi, j_top, c_old, s_old, top5_js, is_ng in flagged_top:
                                j_top_by_q[qi] = j_top
                                if is_ng:
                                    nogeo_qs.add(qi)
                                    if use_dense_s1:
                                        # Check all fusion candidates when the initial geometry failed.
                                        top5_js = list(dict.fromkeys([*top5_js, *map(int, order[qi, :cfg.top_k])]))
                                for jj in top5_js:
                                    ow_jj = warp_map.get((qi, jj))
                                    ow_ecc = (
                                        max(float(ow_jj.ecc_hp), float(ow_jj.direct_hp) if ow_jj.direct_valid else 0.0)
                                        if ow_jj is not None
                                        else -1.0
                                    )
                                    tpl_jobs[jj].append((qi, j_top, c_old, s_old, ow_ecc))
                            n_tpl_pairs = sum(len(v) for v in tpl_jobs.values())
                            if tpl_jobs and time.time() - t_start < cfg.dense_deadline_s():
                                backbone2_tp, qb2_tp = (
                                    _get_bb2(w_res_need)
                                    if ckpt2_name
                                    else (None, None)
                                )
                                use_cublas_tpl = (
                                    backbone.device.type == "cuda"
                                    and os.environ.get("ZM_TPL13_CUBLAS_FFT", "1").strip().lower() not in ("0", "false", "no", "off")
                                )
                                tpl_fn = run_stage2c_template_peak_rescue_gpu if use_cublas_tpl else run_stage2c_template_peak_rescue
                                tpl_warp = tpl_fn(
                                    backbone,
                                    backbone2_tp,
                                    aligned_qbank,
                                    dataset,
                                    patch_imgs,
                                    tpl_jobs,
                                    cfg,
                                    t_start,
                                    log,
                                    qbank2=qb2_tp,
                                    nogeo_qs=nogeo_qs if nogeo_qs else None,
                                    allow_flips=allow_flips_cur,
                                )
                                _park_bb2(backbone2_tp)
                                backbone2_tp = None
                                qb2_tp = None
                                n_tpl_acc = 0
                                for (qi, jj), nw in tpl_warp.items():
                                    is_ng_top = bool(use_tpl_nogeo and qi in nogeo_qs)
                                    min_dd_t = 0.42 if is_ng_top else 0.48
                                    min_best_t = 0.55 if is_ng_top else 0.68
                                    if nw.valid_mask < 0.50 or nw.dino_diag < min_dd_t:
                                        continue
                                    nw_best = max(nw.ecc_hp, nw.direct_hp if nw.direct_valid else 0.0)
                                    if nw_best < min_best_t:
                                        continue
                                    ow = warp_map.get((qi, jj))
                                    if ow is not None:
                                        ow_best = max(ow.ecc_hp, ow.direct_hp if ow.direct_valid else 0.0)
                                        accept_tpl = (
                                            (nw_best >= ow_best + 0.05 and nw.dino_diag >= ow.dino_diag - 0.02)
                                            or (nw.dino_diag >= ow.dino_diag + 0.06 and nw_best >= ow_best + 0.02)
                                        )
                                    elif is_ng_top:
                                        accept_tpl = True
                                    else:
                                        w_top_cur = warp_map.get((qi, j_top_by_q.get(qi, -1)))
                                        ref_ecc = (
                                            max(w_top_cur.ecc_hp, w_top_cur.direct_hp if w_top_cur.direct_valid else 0.0)
                                            if w_top_cur is not None
                                            else 0.0
                                        )
                                        ref_dd = w_top_cur.dino_diag if w_top_cur is not None else 0.0
                                        accept_tpl = (
                                            nw_best >= max(0.72, ref_ecc + 0.05)
                                            and nw.dino_diag >= max(0.50, ref_dd - 0.02)
                                        )
                                    if accept_tpl:
                                        warp_map[(qi, jj)] = nw
                                        tpl13_acc_pairs.add((qi, jj))
                                        n_tpl_acc += 1
                                if n_tpl_acc > 0:
                                    log(f"[stage2c-tpl13] accepted {n_tpl_acc}/{len(tpl_warp)} verified 1/3-scale template peaks")
                                    decisions, diag = fuse_and_decide(
                                        dataset,
                                        scan,
                                        order,
                                        dense_map,
                                        aligned_map,
                                        sift_map,
                                        cfg,
                                        local_map=local_map,
                                        eloftr_map=eloftr_map,
                                        roma_map=roma_map,
                                        warp_map=warp_map,
                                    )
                            log_stage("stage2c_tpl13")

                            still_hard: list[tuple[float, int, list[int]]] = []
                            for _, qi, _, _, _, _, _ in flagged_top:
                                dec_i = decisions.get(dataset.patches[qi])
                                if dec_i is None:
                                    continue
                                j_top = img_id_to_idx.get(dec_i.top_image_id)
                                if j_top is None:
                                    continue
                                w_top = warp_map.get((qi, j_top))
                                w_eff = (
                                    max(float(w_top.ecc_hp), float(w_top.direct_hp) if w_top.direct_valid else 0.0)
                                    if (w_top is not None and w_top.joint_inl >= 4)
                                    else -1.0
                                )
                                w_eff_2 = max(
                                    (
                                        max(float(wv_o.ecc_hp), float(wv_o.direct_hp) if wv_o.direct_valid else 0.0)
                                        for (wi_o, wj_o), wv_o in warp_map.items()
                                        if wi_o == qi and wj_o != j_top and wv_o is not None
                                    ),
                                    default=0.0,
                                )
                                w_dd_2 = max(
                                    (
                                        float(wv_o.dino_diag)
                                        for (wi_o, wj_o), wv_o in warp_map.items()
                                        if wi_o == qi and wj_o != j_top and wv_o is not None
                                    ),
                                    default=0.0,
                                )
                                use_csw = os.environ.get("ZM_CLEAN_SEM_WIN", "1").strip().lower() not in ("0", "false", "no", "off")
                                clean_sem_win = (
                                    use_csw
                                    and w_top is not None
                                    and (qi, j_top) in tpl13_acc_pairs
                                    and w_eff >= 0.55
                                    and float(w_top.dino_diag) >= 0.45
                                    and float(w_top.valid_mask) >= 0.50
                                    and int(w_top.joint_inl) >= 20
                                    and w_eff_2 < w_eff - 0.15
                                    and w_dd_2 <= float(w_top.dino_diag) - 0.10
                                )
                                if (w_top is None or w_eff < 0.78) and not clean_sem_win:
                                    t5_js = _rescue_js(qi, dec_i, j_top, w_eff)
                                    still_hard.append((w_eff, qi, t5_js))
                            still_hard.sort(key=lambda x: x[0])
                            hard_top = still_hard[:16]

                            if hard_top and time.time() - t_start < cfg.dense_deadline_s():
                                anom_jobs: dict[int, list[tuple[int, tuple[float, float] | None, float]]] = defaultdict(list)
                                post_roma_jobs: dict[int, list[tuple[int, int]]] = defaultdict(list)
                                hard_pair_set: set[tuple[int, int]] = set()
                                for _, qi, t5_js in hard_top:
                                    for pr, jj in enumerate(t5_js):
                                        ow_jj = warp_map.get((qi, jj))
                                        ow_eff = (
                                            max(float(ow_jj.ecc_hp), float(ow_jj.direct_hp) if ow_jj.direct_valid else 0.0)
                                            if (ow_jj is not None and ow_jj.joint_inl >= 4)
                                            else -1.0
                                        )
                                        if ow_eff >= 0.78:
                                            continue
                                        hard_pair_set.add((qi, jj))
                                        old_c_jj = (
                                            ow_jj.center
                                            if (ow_jj is not None and ow_jj.center is not None and ow_eff >= 0.35)
                                            else None
                                        )
                                        old_s_jj = (
                                            max(128.0, float(ow_jj.scale))
                                            if (ow_jj is not None and ow_jj.scale > 0.0 and ow_eff >= 0.35)
                                            else 0.0
                                        )
                                        anom_jobs[jj].append((qi, old_c_jj, old_s_jj))
                                        rm_prev = roma_map.get((qi, jj))
                                        if (not tier1_mode) and cfg.roma_cascade_k > 0 and (rm_prev is None or rm_prev.inliers < 20):
                                            post_roma_jobs[jj].append((qi, pr))
                                if rescue_wide_k > 5 or rescue_s1_k > 0:
                                    log(
                                        f"[rescue-wide] tpl_pairs={n_tpl_pairs} "
                                        f"anom_pairs={sum(len(v) for v in anom_jobs.values())} "
                                        f"post_roma_pairs={sum(len(v) for v in post_roma_jobs.values())} "
                                        f"nogeo_qs={len(nogeo_qs)}"
                                    )

                                cand_lg: dict[tuple[int, int], object] = {}
                                cand_el: dict[tuple[int, int], object] = {}
                                if anom_jobs and time.time() - t_start < cfg.dense_deadline_s():
                                    max_lg_an: dict[int, int] = {}
                                    max_el_an: dict[int, int] = {}
                                    for (qi_m, _), lr_m in local_map.items():
                                        if lr_m.inliers > max_lg_an.get(qi_m, 0):
                                            max_lg_an[qi_m] = lr_m.inliers
                                    for (qi_m, _), er_m in eloftr_map.items():
                                        if er_m.inliers > max_el_an.get(qi_m, 0):
                                            max_el_an[qi_m] = er_m.inliers
                                    anom_flip_qs = {
                                        qi_f
                                        for lst_f in anom_jobs.values()
                                        for qi_f, _, _ in lst_f
                                        if max_lg_an.get(qi_f, 0) < 16 and max_el_an.get(qi_f, 0) < 32
                                    }
                                    cand_lg, cand_el = run_stage2c_anomaly_peak_rescue(
                                        backbone,
                                        aligned_qbank,
                                        dataset,
                                        patch_imgs,
                                        scan,
                                        anom_jobs,
                                        cfg,
                                        t_start,
                                        log,
                                        allow_flips=allow_flips_cur,
                                        pre_bundle=gpu_bundle,
                                        flip_qs=anom_flip_qs,
                                        tile_tok_cache=tile_tok_cache,
                                        store_tile_cache=tier1_mode,
                                    )

                                anom_solved_pairs: set[tuple[int, int]] = set()
                                for (qi_a, jj_a), lr_a in cand_lg.items():
                                    if lr_a.inliers >= 20:
                                        anom_solved_pairs.add((qi_a, jj_a))
                                for (qi_a, jj_a), er_a in cand_el.items():
                                    if er_a.inliers >= 40:
                                        anom_solved_pairs.add((qi_a, jj_a))
                                if anom_solved_pairs and post_roma_jobs:
                                    post_roma_jobs = {
                                        jj_p: [(qi_p, pr_p) for qi_p, pr_p in lst_p if (qi_p, jj_p) not in anom_solved_pairs]
                                        for jj_p, lst_p in post_roma_jobs.items()
                                    }
                                    post_roma_jobs = {jj_p: lst_p for jj_p, lst_p in post_roma_jobs.items() if lst_p}

                                roma_new_pairs: set[tuple[int, int]] = set()
                                if post_roma_jobs and time.time() - t_start < cfg.roma_deadline_s():
                                    if gpu_bundle is not None:
                                        gpu_bundle.close()
                                        gpu_bundle = None
                                        maybe_empty_cache(backbone.device)
                                    pre_rm_inl = {
                                        (qi, jj): (roma_map[(qi, jj)].inliers if (qi, jj) in roma_map else 0)
                                        for jj, lst in post_roma_jobs.items()
                                        for qi, _ in lst
                                    }
                                    run_selective_roma(
                                        backbone.device,
                                        dataset,
                                        patch_imgs,
                                        scan,
                                        post_roma_jobs,
                                        dense_map,
                                        roma_map,
                                        cfg,
                                        t_start,
                                        log,
                                        allow_flips=allow_flips_cur,
                                    )
                                    for (qi, jj), prev_ri in pre_rm_inl.items():
                                        cur_rm = roma_map.get((qi, jj))
                                        if cur_rm is not None and cur_rm.inliers >= 16 and cur_rm.inliers > prev_ri:
                                            roma_new_pairs.add((qi, jj))

                                anom_wpairs: dict[int, list[int]] = defaultdict(list)
                                for qi, jj in sorted(hard_pair_set):
                                    li_c = cand_lg[(qi, jj)].inliers if (qi, jj) in cand_lg else 0
                                    ei_c = cand_el[(qi, jj)].inliers if (qi, jj) in cand_el else 0
                                    ri_new = (qi, jj) in roma_new_pairs
                                    if li_c >= 6 or ei_c >= 12 or ri_new:
                                        anom_wpairs[jj].append(qi)
                                if anom_wpairs and time.time() - t_start < cfg.dense_deadline_s():
                                    eff_lg = dict(cand_lg)
                                    eff_el = dict(cand_el)
                                    for qi, jj in roma_new_pairs:
                                        if (qi, jj) not in eff_lg and (qi, jj) in local_map:
                                            eff_lg[(qi, jj)] = local_map[(qi, jj)]
                                        if (qi, jj) not in eff_el and (qi, jj) in eloftr_map:
                                            eff_el[(qi, jj)] = eloftr_map[(qi, jj)]
                                    backbone2_an, qb2_an = (
                                        _get_bb2(w_res_need)
                                        if ckpt2_name
                                        else (None, None)
                                    )
                                    cand_warp = run_stage2c_warp_verify(
                                        backbone,
                                        backbone2_an,
                                        aligned_qbank,
                                        dataset,
                                        patch_imgs,
                                        anom_wpairs,
                                        eff_lg,
                                        eff_el,
                                        roma_map,
                                        cfg,
                                        t_start,
                                        log,
                                        qbank2=qb2_an,
                                    )
                                    _park_bb2(backbone2_an)
                                    backbone2_an = None
                                    qb2_an = None
                                    n_anom_acc = 0
                                    for (qi, jj), nw in cand_warp.items():
                                        if nw.joint_inl < 10 or nw.valid_mask < 0.45:
                                            continue
                                        nw_best = max(nw.ecc_hp, nw.direct_hp if nw.direct_valid else 0.0)
                                        ow = warp_map.get((qi, jj))
                                        if ow is None:
                                            accept_an = (nw_best >= 0.50 and nw.dino_diag >= 0.42) or (
                                                nw.dino_diag >= 0.55 and nw.joint_inl >= 14
                                            )
                                        else:
                                            ow_best = max(ow.ecc_hp, ow.direct_hp if ow.direct_valid else 0.0)
                                            better_ecc = (nw_best >= ow_best + 0.08) and (nw.dino_diag >= ow.dino_diag - 0.02)
                                            better_sem = (
                                                (nw.dino_diag >= ow.dino_diag + 0.06)
                                                and (nw_best >= ow_best - 0.02)
                                                and (nw.joint_inl >= 14)
                                            )
                                            accept_an = better_ecc or better_sem
                                        if accept_an:
                                            warp_map[(qi, jj)] = nw
                                            if (qi, jj) in cand_lg:
                                                prev_l = local_map.get((qi, jj))
                                                if prev_l is None or (cand_lg[(qi, jj)].score, cand_lg[(qi, jj)].inliers) > (
                                                    prev_l.score,
                                                    prev_l.inliers,
                                                ):
                                                    local_map[(qi, jj)] = cand_lg[(qi, jj)]
                                            if (qi, jj) in cand_el:
                                                prev_e = eloftr_map.get((qi, jj))
                                                if prev_e is None or (cand_el[(qi, jj)].score, cand_el[(qi, jj)].inliers) > (
                                                    prev_e.score,
                                                    prev_e.inliers,
                                                ):
                                                    eloftr_map[(qi, jj)] = cand_el[(qi, jj)]
                                            n_anom_acc += 1
                                    if n_anom_acc > 0:
                                        log(f"[stage2c-anom] accepted {n_anom_acc}/{len(cand_warp)} verified alternative peaks")
                                        decisions, diag = fuse_and_decide(
                                            dataset,
                                            scan,
                                            order,
                                            dense_map,
                                            aligned_map,
                                            sift_map,
                                            cfg,
                                            local_map=local_map,
                                            eloftr_map=eloftr_map,
                                            roma_map=roma_map,
                                            warp_map=warp_map,
                                        )
                            log_stage("stage2c_anom_roma")
                elif fast_locked_warps:
                    warp_map.update(fast_locked_warps)
                if deferred_tail_meta is not None and prelim_sc is not None:
                    deferred_img_ids = {im.image_id: idx for idx, im in enumerate(dataset.images)}
                    k_eff_dt, deferred_queries, original_jobs, original_deep = deferred_tail_meta
                    tail_qs_dt: set[int] = set()
                    alternatives: dict[int, list[tuple[int, float]]] = defaultdict(list)
                    for (qi, jj), warp in warp_map.items():
                        if warp is not None and warp.joint_inl >= 4:
                            strength = max(float(warp.ecc_hp), float(warp.direct_hp) if warp.direct_valid else 0.0)
                            alternatives[qi].append((jj, strength))
                    for i_dt in deferred_queries:
                        if i_dt in all_locked_qs:
                            continue
                        dec_dt = decisions.get(dataset.patches[i_dt])
                        j_top_dt = deferred_img_ids.get(dec_dt.top_image_id) if dec_dt is not None else None
                        w_top_dt = warp_map.get((i_dt, j_top_dt)) if j_top_dt is not None else None
                        w_eff_dt = (
                            max(float(w_top_dt.ecc_hp), float(w_top_dt.direct_hp) if w_top_dt.direct_valid else 0.0)
                            if (w_top_dt is not None and w_top_dt.joint_inl >= 4)
                            else -1.0
                        )
                        runner_up = max((score for jj, score in alternatives[i_dt] if jj != j_top_dt), default=-1.0)
                        if (
                            w_top_dt is not None
                            and j_top_dt is not None
                            and float(w_top_dt.valid_mask) >= 0.50 and w_top_dt.joint_inl >= 8
                            and runner_up < w_eff_dt - 0.025
                            and (
                                (i_dt, j_top_dt) in tpl13_acc_pairs
                                or (w_eff_dt >= 0.68 and float(w_top_dt.dino_diag) >= 0.45)
                            )
                        ):
                            continue
                        tail_qs_dt.add(i_dt)
                    pending = sum(qi in tail_qs_dt for jobs in original_jobs.values() for qi, _ in jobs)
                    log(f"[stage2b-tail] skipped={planned - pending} fallback={pending} unresolved={len(tail_qs_dt)}")
                    if not tail_qs_dt:
                        log("[stage2b-tail] deferred skipped all queries (solved by global/tpl13)")
                    elif time.time() - t_start < cfg.dense_deadline_s():
                        tail_jobs_dt = {}
                        for j_dt, jobs_dt in original_jobs.items():
                            remaining = [(qi, rank) for qi, rank in jobs_dt if qi in tail_qs_dt]
                            if remaining:
                                tail_jobs_dt[j_dt] = remaining
                        deep_checked_dt = {i: js for i, js in original_deep.items() if i in tail_qs_dt}
                        if tail_jobs_dt:
                            run_stage2b_tail_rescue(
                                backbone.device,
                                dataset,
                                scan,
                                tail_jobs_dt,
                                dense_map,
                                gpu_bundle,
                                local_map,
                                eloftr_map,
                                cfg,
                                t_start,
                                log,
                                deadline_s=cfg.dense_deadline_s(),
                            )
                            _promote_tail_hits(deep_checked_dt, k_eff_dt)
                            dt_wpairs: dict[int, list[int]] = defaultdict(list)
                            for j_dt, lst_dt in tail_jobs_dt.items():
                                for qi_dt, _ in lst_dt:
                                    if (qi_dt, j_dt) in warp_map:
                                        continue
                                    li_dt = local_map[(qi_dt, j_dt)].inliers if (qi_dt, j_dt) in local_map else 0
                                    ei_dt = eloftr_map[(qi_dt, j_dt)].inliers if (qi_dt, j_dt) in eloftr_map else 0
                                    if li_dt >= 6 or ei_dt >= 12:
                                        dt_wpairs[j_dt].append(qi_dt)
                            if dt_wpairs and time.time() - t_start < cfg.dense_deadline_s():
                                bb2_dt, qb2_dt = _get_bb2(aligned_qbank.align_res if aligned_qbank is not None else cfg.align_res) if ckpt2_name else (None, None)
                                dt_wmap = run_stage2c_warp_verify(
                                    backbone,
                                    bb2_dt,
                                    aligned_qbank,
                                    dataset,
                                    patch_imgs,
                                    dt_wpairs,
                                    local_map,
                                    eloftr_map,
                                    roma_map,
                                    cfg,
                                    t_start,
                                    log,
                                    qbank2=qb2_dt,
                                )
                                _park_bb2(bb2_dt)
                                warp_map.update(dt_wmap)
                            decisions, diag = fuse_and_decide(
                                dataset,
                                scan,
                                order,
                                dense_map,
                                aligned_map,
                                sift_map,
                                cfg,
                                local_map=local_map,
                                eloftr_map=eloftr_map,
                                roma_map=roma_map,
                                warp_map=warp_map,
                            )
                    else:
                        log(f"[stage2b-tail] deadline reached with {len(tail_qs_dt)} unresolved queries")
                    log_stage("stage2b_tail_deferred")
                return decisions, diag, warp_map, local_map, eloftr_map, roma_map
            finally:
                can_reuse_out = bool(reuse_matchers_out and keep_bb2_gpu)
                if gpu_bundle is not None:
                    if can_reuse_out:
                        if gpu_bundle.local_matcher is not None:
                            cached_local_matcher = gpu_bundle.local_matcher
                            gpu_bundle.local_matcher = None
                        if gpu_bundle.eloftr_matcher is not None:
                            cached_eloftr_matcher = gpu_bundle.eloftr_matcher
                            gpu_bundle.eloftr_matcher = None
                        elif pre_eloftr_matcher is not None:
                            cached_eloftr_matcher = pre_eloftr_matcher
                    elif pre_eloftr_matcher is not None and gpu_bundle.eloftr_matcher is not pre_eloftr_matcher:
                        if hasattr(pre_eloftr_matcher, "_decode_exec"):
                            pre_eloftr_matcher._decode_exec.shutdown(wait=False)
                        if hasattr(pre_eloftr_matcher, "_ransac_pool"):
                            pre_eloftr_matcher._ransac_pool.shutdown(wait=False)
                    gpu_bundle.close()
                    gpu_bundle = None
                else:
                    if can_reuse_out and pre_local_matcher is not None:
                        cached_local_matcher = pre_local_matcher
                    elif pre_local_matcher is not None:
                        if hasattr(pre_local_matcher, "_decode_exec"):
                            pre_local_matcher._decode_exec.shutdown(wait=False)
                        if hasattr(pre_local_matcher, "_ransac_pool"):
                            pre_local_matcher._ransac_pool.shutdown(wait=False)
                    if can_reuse_out and pre_eloftr_matcher is not None:
                        cached_eloftr_matcher = pre_eloftr_matcher
                    elif pre_eloftr_matcher is not None:
                        if hasattr(pre_eloftr_matcher, "_decode_exec"):
                            pre_eloftr_matcher._decode_exec.shutdown(wait=False)
                        if hasattr(pre_eloftr_matcher, "_ransac_pool"):
                            pre_eloftr_matcher._ransac_pool.shutdown(wait=False)
                qb2_cache.clear()
                if not can_reuse_out:
                    tile_tok_cache.clear()
                if sift_pool is not None and not pool_closed:
                    sift_pool.terminate()
                    sift_pool.join()

        preload_on_t0a = os.environ.get("ZM_PRELOAD_ON_T0A_DONE", "0").strip().lower() not in ("0", "false", "no", "off")
        if use_tier0 and not cfg.scan_cache and full_dataset.num_patches and full_dataset.num_images:
            if not preload_on_t0a:
                _start_async_preload()
            if use_t0_gpu:
                from .t0_native.gjpeg_rgb_cuda import get_gjpeg_kernels
                from .t0_native.tier0b_gpu import get_tier0b_kernels
                from .t0_native.zncc_cuda import get_zncc_kernels
                from .t0_native.eloftr_cuda import get_eloftr_kernels
                from .t0_native.conv3x3_nhwc_cuda import get_nhwc_kernels
                from .t0_native.d384_cuda import get_d384_kernels
                torch.cuda.init()
                loaders = (get_gjpeg_kernels, get_tier0b_kernels, get_zncc_kernels,
                           get_eloftr_kernels, get_nhwc_kernels, get_d384_kernels)
                with ThreadPoolExecutor(max_workers=len(loaders)) as warm:
                    futures = [warm.submit(loader, cuda_dev) for loader in loaders]
                    if _pre_io_thr is not None:
                        _pre_io_thr.join()
                        _pre_io_thr = None
                        if _pre_io_patches:
                            full_patch_imgs = _pre_io_patches.pop(0)
                    if full_patch_imgs is None:
                        full_patch_imgs = _read_patches()
                    for future in futures:
                        future.result()
        if _pre_io_thr is not None:
            _pre_io_thr.join()
            _pre_io_thr = None
            if _pre_io_patches:
                full_patch_imgs = _pre_io_patches.pop(0)
        if full_patch_imgs is None:
            full_patch_imgs = _read_patches()

        if not use_tier0 or cfg.scan_cache or full_dataset.num_patches == 0 or full_dataset.num_images == 0:
            decisions, diag, _, _, _, _ = _run_neural_subset(
                full_dataset,
                full_patch_imgs,
                pre_scan=None,
                use_dense_s1=False,
                allow_fast_lock=True,
                allow_scan_dump=True,
            )
        else:
            def _on_tier0a_done() -> None:
                if preload_on_t0a:
                    _start_async_preload()
                if is_high_vram(cuda_dev):
                    _start_gpu_materialize()

            t0_res = run_tier0_cascade(
                full_dataset,
                full_patch_imgs,
                cfg,
                cuda_dev,
                t_start,
                log,
                on_tier0a_done=_on_tier0a_done,
                on_tier0a2_done=_start_gpu_materialize,
                cpu_mp_pool=cpu_mp_pool,
                pre_q_prep=pre_q_prep,
            )
            log_stage("tier0_cascade")
            final_decisions: dict[str, FinalDecision] = dict(t0_res.locked_decisions)
            diag: dict[str, np.ndarray] = {}

            def _close_cpu_mp_pool(allow_async: bool = False) -> None:
                nonlocal cpu_mp_pool
                if cpu_mp_pool is not None:
                    if allow_async and os.environ.get("ZM_FAST_EXIT_ACTIVE") == "1" and hasattr(cpu_mp_pool, "close_async"):
                        cpu_mp_pool.close_async()
                    else:
                        cpu_mp_pool.terminate()
                        cpu_mp_pool.join()
                    cpu_mp_pool = None
                    clear_fork_state()

            if not t0_res.unlocked_indices:
                _close_cpu_mp_pool(allow_async=True)
                decisions = final_decisions
                diag = {
                    "tier0_locked": np.ones((full_dataset.num_patches,), dtype=np.uint8),
                }
            elif (
                t0_res.aborted
                or t0_res.s0_scores is None
                or t0_res.s0_cal is None
                or t0_res.s0_peaks_xy_s is None
                or t0_res.s0_peaks_sc is None
            ):
                _close_cpu_mp_pool(allow_async=(host_total_gib() >= 16.0))
                decisions, diag, _, _, _, _ = _run_neural_subset(
                    full_dataset,
                    full_patch_imgs,
                    pre_scan=None,
                    use_dense_s1=False,
                    allow_fast_lock=True,
                    allow_scan_dump=True,
                )
            else:
                rem_unlocked = list(t0_res.unlocked_indices)
                narrowed_cands: dict[int, list[int]] = {}
                t0c_qbanks: dict[str, object] = {}
                use_tier0c = os.environ.get("ZM_TIER0C", "1").strip().lower() not in ("0", "false", "no", "off")
                use_t0c_aff_now = os.environ.get("ZM_T0C_AFFINE", "1").strip().lower() not in ("0", "false", "no", "off")
                if not (use_tier0c and use_t0c_aff_now):
                    _close_cpu_mp_pool(allow_async=(host_total_gib() >= 16.0))
                if use_tier0c and rem_unlocked and t0_res.unlocked_ver_res and t0_res.unlocked_meta:
                    bb1_c = _get_bb1()
                    bb2_c: DinoBackbone | None = None
                    if ckpt2_name:
                        if bb2_reuse:
                            _wait_bb2()
                        if bb2_cache is None and bb2_reuse:
                            st2_c = cpu_state_bb2
                            cpu_state_bb2 = None
                            bb2_cache = DinoBackbone(cfg.models, layers=None, ckpt=ckpt2_name, preloaded_state=st2_c)
                            del st2_c
                            log(
                                f"backbone2(cached)={os.path.basename(bb2_cache.ckpt_path)} "
                                f"dim={bb2_cache.embed_dim} reg={bb2_cache.num_register_tokens}"
                            )
                        if bb2_cache is not None:
                            if bb1_c.device.type == "cuda":
                                bb2_cache.net.to(bb1_c.device)
                            bb2_c = bb2_cache
                        else:
                            bb2_c = DinoBackbone(cfg.models, layers=None, ckpt=ckpt2_name)

                    t0c_locked, rem_unlocked, narrowed_cands = run_tier0c_dual_lock(
                        bb1_c,
                        bb2_c,
                        full_dataset,
                        full_patch_imgs,
                        t0_res,
                        full_cfg,
                        log,
                        cpu_mp_pool=cpu_mp_pool,
                        on_affine_done=lambda: _close_cpu_mp_pool(allow_async=(host_total_gib() >= 16.0)),
                        qbanks_out=t0c_qbanks,
                    )
                    final_decisions.update(t0c_locked)
                    if bb2_c is not None and not bb2_reuse:
                        del bb2_c
                        maybe_empty_cache(bb1_c.device)
                    elif bb2_c is not None and bb1_c.device.type == "cuda" and not keep_bb2_gpu:
                        bb2_c.net.to(torch.device("cpu"))
                        maybe_empty_cache(bb1_c.device)
                    log_stage("tier0c_dual_lock")

                _close_cpu_mp_pool(allow_async=(host_total_gib() >= 16.0))

                t1_min_s0 = float(os.environ.get("ZM_T1_MIN_S0", "0.48"))
                t1_qs = [i for i in rem_unlocked if float(t0_res.s0_scores[i].max()) >= t1_min_s0]
                t1_set = set(t1_qs)
                q_hard = [i for i in rem_unlocked if i not in t1_set]

                if t1_qs:
                    ni_full = full_dataset.num_images
                    t1_top_k = min(full_cfg.top_k, max(8, int(os.environ.get("ZM_T1_TOP_K", "28"))))
                    k_cal_u = min(t1_top_k, ni_full)
                    k_raw_u = min(int(os.environ.get("ZM_T1_RAW_K", "14")), ni_full)
                    t1_band_cap = min(full_cfg.top_k, max(t1_top_k, int(os.environ.get("ZM_T1_BAND_CAP", "38"))), ni_full)
                    sub_img_set: set[int] = set()
                    max_q_cands = 0
                    for qi in t1_qs:
                        if qi in narrowed_cands:
                            q_set = set(narrowed_cands[qi])
                        else:
                            ord_c = np.argsort(-t0_res.s0_cal[qi], kind="stable")
                            ord_r = np.argsort(-t0_res.s0_scores[qi], kind="stable")
                            s_top_q = float(t0_res.s0_scores[qi, int(ord_r[0])])
                            q_set = {int(x) for x in ord_c[:k_cal_u]}
                            q_set.update(int(x) for x in ord_r[:k_raw_u])
                            if s_top_q >= 0.80:
                                band_thr = max(0.70, s_top_q - 0.12)
                                for jj_b in ord_r[:t1_band_cap]:
                                    if float(t0_res.s0_scores[qi, int(jj_b)]) >= band_thr:
                                        q_set.add(int(jj_b))
                                    else:
                                        break
                        if len(q_set) > max_q_cands:
                            max_q_cands = len(q_set)
                        sub_img_set.update(q_set)
                    sub_img_indices = sorted(sub_img_set)
                    prune_presync_cache({full_dataset.images[j].path for j in sub_img_indices})
                    orig_j_to_loc = {orig_j: loc_j for loc_j, orig_j in enumerate(sub_img_indices)}
                    pre_burst_local: dict[int, list[int]] = {}
                    for loc_i, orig_i in enumerate(t1_qs):
                        if orig_i in narrowed_cands:
                            loc_js = [orig_j_to_loc[jj] for jj in narrowed_cands[orig_i] if jj in orig_j_to_loc]
                            if loc_js:
                                pre_burst_local[loc_i] = loc_js
                    sub_images_t1 = tuple(
                        ImageMeta(
                            index=loc_j,
                            image_id=full_dataset.images[orig_j].image_id,
                            file_name=full_dataset.images[orig_j].file_name,
                            path=full_dataset.images[orig_j].path,
                            width=full_dataset.images[orig_j].width,
                            height=full_dataset.images[orig_j].height,
                        )
                        for loc_j, orig_j in enumerate(sub_img_indices)
                    )
                    sub_ds_t1 = Dataset(
                        images=sub_images_t1,
                        patches=tuple(full_dataset.patches[qi] for qi in t1_qs),
                        patch_paths=tuple(full_dataset.patch_paths[qi] for qi in t1_qs),
                        queries=(),
                    )
                    sub_patch_imgs_t1 = [full_patch_imgs[qi] for qi in t1_qs]
                    t1_scan = build_scan_result_from_tier0(
                        t0_res.s0_scores,
                        t0_res.s0_cal,
                        t0_res.s0_peaks_xy_s,
                        t0_res.s0_peaks_sc,
                        t1_qs,
                        sub_img_indices,
                        max(1, full_cfg.peaks_per_image),
                    )
                    has_full_t1 = len(pre_burst_local) < len(t1_qs)
                    base_k_t1 = t1_top_k if has_full_t1 else max(6, max_q_cands)
                    t1_no_inflate = os.environ.get("ZM_T1_NO_INFLATE", "0").strip().lower() not in ("0", "false", "no", "off")
                    t1_eff_k = min(
                        full_cfg.top_k,
                        base_k_t1 if (t1_no_inflate and has_full_t1) else max(base_k_t1, min(t1_band_cap, max_q_cands)),
                        len(sub_img_indices),
                    )
                    t1_ak = int(os.environ.get("ZM_T1_ALIGN_K", "22"))
                    t1_lk = int(os.environ.get("ZM_T1_LOCAL_K", "22"))
                    t1_ek = int(os.environ.get("ZM_T1_ELOFTR_K", "16"))
                    t1_pk = int(os.environ.get("ZM_T1_PASS2_K", "8"))
                    cfg_t1 = replace(
                        full_cfg,
                        top_k=max(1, t1_eff_k),
                        align_k=min(full_cfg.align_k, max(1, min(t1_eff_k, t1_ak))),
                        local_k=min(full_cfg.local_k, max(1, min(t1_eff_k, t1_lk))),
                        eloftr_k=min(full_cfg.eloftr_k, max(1, min(t1_eff_k, t1_ek))),
                        eloftr_early_inl=min(full_cfg.eloftr_early_inl, 24) if full_cfg.eloftr_early_inl > 0 else 0,
                        pass2_k=min(full_cfg.pass2_k, max(1, min(t1_eff_k, t1_pk))),
                        pass2_early_inl=min(full_cfg.pass2_early_inl, 24) if full_cfg.pass2_early_inl > 0 else 0,
                        roma_cascade_k=min(full_cfg.roma_cascade_k, max(1, min(t1_eff_k, 8))),
                        warp_k=min(full_cfg.warp_k, max(1, min(t1_eff_k, 28))),
                        w_scan_raw=float(os.environ.get("ZM_T1_WSCANRAW", "0.30")),
                        w_scan_z=float(os.environ.get("ZM_T1_WSCANZ", "0.18")),
                        w_scan_snr=float(os.environ.get("ZM_T1_WSCANSNR", "0.12")),
                    )
                    log(
                        f"[tier1] targeted neural verify on {len(t1_qs)} queries "
                        f"(burst_narrow={len(pre_burst_local)}) x "
                        f"{len(sub_img_indices)}/{ni_full} gallery imgs (k={cfg_t1.top_k})"
                    )
                    t0_ver_local: dict[tuple[int, int], dict[str, object]] = {}
                    if t0_res.unlocked_ver_res:
                        for loc_i, orig_i in enumerate(t1_qs):
                            for orig_j, loc_j in orig_j_to_loc.items():
                                r_v = t0_res.unlocked_ver_res.get((orig_i, orig_j))
                                if r_v is not None:
                                    t0_ver_local[(loc_i, loc_j)] = r_v
                    pre_t1_qb1 = None
                    pre_t1_qb2 = None
                    if t0c_qbanks and "u_qs" in t0c_qbanks:
                        u_idx_map = {orig_q: idx_u for idx_u, orig_q in enumerate(t0c_qbanks["u_qs"])}
                        if all(qi in u_idx_map for qi in t1_qs):
                            sub_u_idx = [u_idx_map[qi] for qi in t1_qs]
                            qb1_c = t0c_qbanks.get("qb1")
                            qb2_c = t0c_qbanks.get("qb2")
                            if qb1_c is not None and int(qb1_c.align_res) == int(cfg_t1.align_res):
                                pre_t1_qb1 = qb1_c.subset(sub_u_idx)
                            if qb2_c is not None and int(qb2_c.align_res) == int(cfg_t1.align_res):
                                pre_t1_qb2 = qb2_c.subset(sub_u_idx)
                    t1_dec, _, t1_warp, t1_lg, t1_el, t1_rm = _run_neural_subset(
                        sub_ds_t1,
                        sub_patch_imgs_t1,
                        pre_scan=t1_scan,
                        use_dense_s1=False,
                        allow_fast_lock=False,
                        allow_scan_dump=False,
                        sub_cfg=cfg_t1,
                        tier1_mode=True,
                        t0_ver_pairs=t0_ver_local if t0_ver_local else None,
                        pre_burst_locked=pre_burst_local if pre_burst_local else None,
                        reuse_matchers_out=True,
                        pre_qb1=pre_t1_qb1,
                        pre_qb2=pre_t1_qb2,
                    )
                    del pre_t1_qb1, pre_t1_qb2
                    iid_to_loc_j = {im.image_id: im.index for im in sub_images_t1}
                    n_t1_cert = 0
                    for loc_i, orig_i in enumerate(t1_qs):
                        patch_rel = full_dataset.patches[orig_i]
                        dec = t1_dec.get(patch_rel)
                        if dec is None:
                            q_hard.append(orig_i)
                            continue
                        j_top_loc = iid_to_loc_j.get(dec.top_image_id)
                        if j_top_loc is None:
                            q_hard.append(orig_i)
                            continue
                        w_top = t1_warp.get((loc_i, j_top_loc))
                        l_top = t1_lg.get((loc_i, j_top_loc))
                        e_top = t1_el.get((loc_i, j_top_loc))
                        r_top = t1_rm.get((loc_i, j_top_loc))
                        w_eff = (
                            max(float(w_top.ecc_hp), float(w_top.direct_hp) if w_top.direct_valid else 0.0)
                            if w_top is not None
                            else 0.0
                        )
                        w_dd = float(w_top.dino_diag) if w_top is not None else 0.0
                        w_vm = float(w_top.valid_mask) if w_top is not None else 0.0
                        w_inl = int(w_top.joint_inl) if w_top is not None else 0
                        lg_inl = int(l_top.inliers) if l_top is not None else 0
                        el_inl = int(e_top.inliers) if e_top is not None else 0
                        rm_inl = int(r_top.inliers) if r_top is not None else 0
                        w_eff_2nd = 0.0
                        for (wi, wj), wv_o in t1_warp.items():
                            if wi == loc_i and wj != j_top_loc and wv_o is not None:
                                we_o = max(
                                    float(wv_o.ecc_hp),
                                    float(wv_o.direct_hp) if wv_o.direct_valid else 0.0,
                                )
                                if we_o > w_eff_2nd:
                                    w_eff_2nd = we_o
                        close_ambig = bool(w_eff < 0.78 and w_eff_2nd >= w_eff - 0.025 and w_dd < 0.62)
                        certified = (
                            not close_ambig
                            and w_top is not None
                            and w_vm >= 0.45
                            and (
                                (w_eff >= 0.68 and w_dd >= 0.44 and w_inl >= 8)
                                or (w_eff >= 0.52 and w_dd >= 0.52 and w_inl >= 10)
                                or (w_dd >= 0.58 and (w_inl >= 14 or lg_inl >= 16 or el_inl >= 30 or rm_inl >= 24))
                                or (w_dd >= 0.70 and w_inl >= 10)
                                or (w_eff >= 0.80 and w_dd >= 0.36 and w_inl >= 6)
                            )
                        )
                        if certified:
                            ranking = list(dec.ranking)
                            if len(ranking) < min(cfg.rank_out, ni_full):
                                seen_r = set(ranking)
                                ord_fill = np.argsort(-t0_res.s0_cal[orig_i], kind="stable")
                                for jj_f in ord_fill[: min(ni_full, cfg.rank_out + 16)]:
                                    iid_f = full_dataset.images[int(jj_f)].image_id
                                    if iid_f not in seen_r:
                                        seen_r.add(iid_f)
                                        ranking.append(iid_f)
                                        if len(ranking) >= cfg.rank_out:
                                            break
                            final_decisions[patch_rel] = FinalDecision(
                                ranking=ranking,
                                top_image_id=dec.top_image_id,
                                score=dec.score,
                                center=dec.center,
                            )
                            n_t1_cert += 1
                        else:
                            log(
                                f"[tier1-esc] pi={orig_i} top_iid={dec.top_image_id} "
                                f"w_eff={w_eff:.3f} w_dd={w_dd:.3f} w_vm={w_vm:.2f} "
                                f"inl=({w_inl},{lg_inl},{el_inl},{rm_inl})"
                            )
                            q_hard.append(orig_i)
                    log(f"[tier1] certified {n_t1_cert}/{len(t1_qs)} queries, escalating {len(q_hard)} to tier2")
                    log_stage("tier1_targeted")

                release_presync_cache(cuda_dev)
                if q_hard:
                    if cuda_dev.type == "cuda" and torch.cuda.is_initialized():
                        tot_g = gpu_total_gib(cuda_dev)
                        alloc_g = float(torch.cuda.memory_allocated(cuda_dev)) / float(1024 ** 3)
                        if tot_g > 0.0 and (tot_g - alloc_g - 2.0) < 6.0:
                            shared_region_tok_cache.clear()
                            GPU_IMG_CACHE.clear()
                            if tot_g < 16.0:
                                # On <=8-12 GiB GPUs, park secondary models to CPU before full-gallery dense_s1
                                # to avoid VRAM spillover (online 24 GiB RTX 4090 keeps everything resident).
                                if bb2_cache is not None and bb2_cache.device.type == "cuda":
                                    bb2_cache.net.to("cpu")
                                    bb2_cache.device = torch.device("cpu")
                                cached_local_matcher = None
                                cached_eloftr_matcher = None
                            torch.cuda.empty_cache()
                            alloc_g2 = float(torch.cuda.memory_allocated(cuda_dev)) / float(1024 ** 3)
                            if (tot_g - alloc_g2 - 2.0) < 5.0:
                                shared_tile_tok_cache.clear()
                                torch.cuda.empty_cache()
                    q_hard = sorted(set(q_hard))
                    dense_max_q = int(os.environ.get("ZM_TIER2_DENSE_MAX_Q", "64"))
                    use_dense_s1 = 1 <= len(q_hard) <= dense_max_q
                    log(
                        f"[tier2] full-gallery fallback on {len(q_hard)}/{full_dataset.num_patches} queries "
                        f"(dense_s1={use_dense_s1})"
                    )
                    sub_ds_t2 = Dataset(
                        images=full_dataset.images,
                        patches=tuple(full_dataset.patches[qi] for qi in q_hard),
                        patch_paths=tuple(full_dataset.patch_paths[qi] for qi in q_hard),
                        queries=(),
                    )
                    sub_patch_imgs_t2 = [full_patch_imgs[qi] for qi in q_hard]
                    t2_s0_cal = (
                        t0_res.s0_cal[np.asarray(q_hard, dtype=np.int64)]
                        if t0_res.s0_cal is not None
                        else None
                    )
                    cfg_t2: Config | None = None
                    if use_dense_s1 and os.environ.get("ZM_T2_FAST_CFG", "0").strip().lower() not in ("0", "false", "no", "off"):
                        t2_tk = min(full_cfg.top_k, max(12, int(os.environ.get("ZM_T2_TOP_K", "24"))), full_dataset.num_images)
                        t2_ak = min(full_cfg.align_k, max(8, min(t2_tk, int(os.environ.get("ZM_T2_ALIGN_K", "20")))))
                        t2_lk = min(full_cfg.local_k, max(8, min(t2_tk, int(os.environ.get("ZM_T2_LOCAL_K", "20")))))
                        t2_ek = min(full_cfg.eloftr_k, max(6, min(t2_tk, int(os.environ.get("ZM_T2_ELOFTR_K", "14")))))
                        cfg_t2 = replace(
                            full_cfg,
                            top_k=t2_tk,
                            align_k=t2_ak,
                            local_k=t2_lk,
                            eloftr_k=t2_ek,
                            warp_k=min(full_cfg.warp_k, t2_tk),
                        )
                    t2_align_res = int(cfg_t2.align_res if cfg_t2 is not None else full_cfg.align_res)
                    pre_t2_qb1 = None
                    pre_t2_qb2 = None
                    if t0c_qbanks and "u_qs" in t0c_qbanks:
                        u_idx_map2 = {orig_q: idx_u for idx_u, orig_q in enumerate(t0c_qbanks["u_qs"])}
                        if all(qi in u_idx_map2 for qi in q_hard):
                            sub_u2 = [u_idx_map2[qi] for qi in q_hard]
                            qb1_c2 = t0c_qbanks.get("qb1")
                            qb2_c2 = t0c_qbanks.get("qb2")
                            if qb1_c2 is not None and int(qb1_c2.align_res) == t2_align_res:
                                pre_t2_qb1 = qb1_c2.subset(sub_u2)
                            if qb2_c2 is not None and int(qb2_c2.align_res) == t2_align_res:
                                pre_t2_qb2 = qb2_c2.subset(sub_u2)
                    t0c_qbanks.clear()
                    t2_allow_fl = (not use_dense_s1) or (len(q_hard) >= int(os.environ.get("ZM_T2_S15_MIN_Q", "1")))
                    t2_dec, _, _, _, _, _ = _run_neural_subset(
                        sub_ds_t2,
                        sub_patch_imgs_t2,
                        pre_scan=None,
                        use_dense_s1=use_dense_s1,
                        allow_fast_lock=t2_allow_fl,
                        allow_scan_dump=False,
                        sub_cfg=cfg_t2,
                        pre_qb1=pre_t2_qb1,
                        pre_qb2=pre_t2_qb2,
                        t2_smalls8=t0_res.smalls8,
                        t2_s0_cal=t2_s0_cal,
                    )
                    del pre_t2_qb1, pre_t2_qb2
                    final_decisions.update(t2_dec)
                    log_stage("tier2_fallback")
                else:
                    t0c_qbanks.clear()
                t0_res.smalls8 = None

                decisions = final_decisions
                locked_mask = np.zeros((full_dataset.num_patches,), dtype=np.uint8)
                unlocked_set = set(t0_res.unlocked_indices)
                for qi in range(full_dataset.num_patches):
                    if qi not in unlocked_set:
                        locked_mask[qi] = 1
                diag = {"tier0_locked": locked_mask}

        n_out = write_predictions(full_dataset, decisions, cfg.out)
        if cfg.dump_path and diag:
            save_dump(cfg.dump_path, diag)
        log_stage("write_out")
        if os.environ.get("ZM_LOG_CUDA_PEAK") == "1" and torch.cuda.is_initialized():
            log(f"[cuda-peak] allocated={torch.cuda.max_memory_allocated()} reserved={torch.cuda.max_memory_reserved()}")
        log("done", n_out)
        return n_out
    finally:
        if "cuda_dev" in locals():
            release_presync_cache(cuda_dev)
        if cpu_mp_pool is not None:
            cpu_mp_pool.terminate()
            cpu_mp_pool.join()
            cpu_mp_pool = None
            clear_fork_state()
        if os.environ.get("ZM_FAST_EXIT_ACTIVE") != "1":
            if "preload_thrs" in locals():
                for t_p in preload_thrs:
                    t_p.join()
            if "cached_local_matcher" in locals() and cached_local_matcher is not None:
                if hasattr(cached_local_matcher, "_decode_exec"):
                    cached_local_matcher._decode_exec.shutdown(wait=False)
                if hasattr(cached_local_matcher, "_ransac_pool"):
                    cached_local_matcher._ransac_pool.shutdown(wait=False)
            if "cached_eloftr_matcher" in locals() and cached_eloftr_matcher is not None:
                if hasattr(cached_eloftr_matcher, "_decode_exec"):
                    cached_eloftr_matcher._decode_exec.shutdown(wait=False)
                if hasattr(cached_eloftr_matcher, "_ransac_pool"):
                    cached_eloftr_matcher._ransac_pool.shutdown(wait=False)
            if "shared_region_tok_cache" in locals():
                shared_region_tok_cache.clear()
            if "GPU_IMG_CACHE" in locals():
                GPU_IMG_CACHE.clear()
            clear_rgb_cache()
