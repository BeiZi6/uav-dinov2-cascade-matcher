# `tools/v54_pack/` — Zero-Docker v54 Packaging, Boot-Overlap & Bloat Audit

No local Docker daemon required. Directly assembles verified `linux/amd64` `docker save` archives from:
- Base image: `assets/slim.tar` (`python:3.11-slim`, merged & stripped 4 -> 1 layer)
- Dependencies: `assets/wheels/` (`torch 2.6.0+cu124`, `cublas 12.4`, `opencv-python-headless 4.10`, `numpy 2.2.6`, etc.) + 8 verified ELF stubs in `assets/stubs/`
- Application: any clean git commit of `v17/` (with optional `--overlay-zmatch` / `--overlay-run`) + 5 canonical `02-fpn` FP16 `.pth` weights (SHA-256 verified against online `1.0000` hashes; auto-sources `dinov2_active{,2}_fp16.pth` from `assets/parts/l4full.part*` when `v17/models/` holds mismatched copies).

## Quick Commands

### 1. Dry-run lint + canonical weight SHA-256 verification (fast, ~10s)
```powershell
python tools/v54_pack/build_v54_release.py --source-dir v17 --boot-mode prerun --dry-run
```

### 2. Build ready-to-submit `.tar.gz` (smallest upload, `~1.24 GB`, 3 layers; defaults to `--post-sleep 60` + PID-1 fast-stop `/etc/bash.bashrc`)
```powershell
python tools/v54_pack/build_v54_release.py `
  --source-dir v17 `
  --boot-mode prerun `
  --post-sleep 60 `
  --archive-format tar.gz `
  --tag lattice-pair:torch `
  --out dist/torch
```

### 3. Build fastest-`docker-load` hybrid `.tar` (`~1.30 GB`, -67% gunzip CPU, zero weight decompression; optional `--cudnn-mode conv-heur` `+104 MB` gz3)
```powershell
python tools/v54_pack/build_v54_release.py `
  --source-dir v17 `
  --boot-mode prerun `
  --post-sleep 60 `
  --nvrtc-mode auto `
  --cudnn-mode off `
  --archive-format hybrid-tar `
  --tag lattice-pair:torch-hybrid `
  --out dist/torch-hybrid
```

### 4. Standalone Torch 2.6.0+cu124 API lint & archive verifier
```powershell
python tools/v54_pack/torch26_lint.py v17
python tools/v54_pack/build_v54_release.py --verify-only dist/torch.tar.gz
```

## Files
- `build_v54_release.py` — Deterministic zero-Docker `linux/amd64` release builder & post-build verifier (`<out>.manifest.json`).
- `torch26_lint.py` — Wheel-backed Torch 2.6.0+cu124 AST & container-safety linter.
- `preload.bashrc` — PID-1 (`$$ = 1`) fast-stop (`trap 'exit 0' TERM; set +o emacs +o vi`) + `ZM_BOOT_MODE=stop|warm|prerun` hook.
- `audit_bloat.py` & `BLOAT_AUDIT.md` — Layer-by-layer MB/fatbin/ELF/compression audit.
- `BOOT_OVERLAP.md` — Startup/import/weight-load measurements & atomic handoff architecture.
- `test_pack_unit.py`, `test_boot_handoff.py`, `test_release_builder.py` — Automated verification suites for Units P-1, P-2, P-3.
