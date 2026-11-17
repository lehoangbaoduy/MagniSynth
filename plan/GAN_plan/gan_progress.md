# MagniGAN — Implementation Plan & Progress

**This document is updated continuously as work proceeds.** It reflects current, accurate status.
Spec: [gan_magnification_PRD.md](./gan_magnification_PRD.md). Process: [gan_master_prompt.md](./gan_master_prompt.md).
Earlier history: [magnification_images_prep_progress.md](../magnification_images_prep_plan/magnification_images_prep_progress.md) (pipeline) and [upload_features_progress.md](../magnification_images_prep_plan/upload_features_progress.md) (uploads).
Branch: `feature/gan` (one commit per phase).

---

## Status at a glance

Legend: `[x]` done and verified · `[~]` partly done (what remains is noted) · `[ ]` not started · **(S)** = a step only the stakeholder can do.

| Phase (PRD §12) | Unit / spec | Status |
|---|---|---|
| 0 — Groundwork | GAN-0 (no gated code) | [~] In progress |
| 1 — MagniSynth bundle | GAN-1 / MAGNI-DOM-015 | [ ] |
| 2 — Model core and baselines (CPU) | GAN-2 / MAGNI-DOM-016 | [ ] |
| 3 — Pre-training data | GAN-3 / MAGNI-DOM-017 | [ ] |
| 4 — Training on OSC | GAN-4 / MAGNI-DOM-018 | [ ] code; OSC runs **(S)** |
| 5 — Evaluation and report | GAN-5 / MAGNI-DOM-019 | [ ] code; real numbers need phase 4 runs **(S)** |
| 6 — Generate page | GAN-6 / MAGNI-DOM-020 | [ ] |
| 7 — Final model | GAN-7 | [ ] **(S)** training run; demo after |

Each unit with gated code goes through the harness-os pipeline:
1. Constitution
2. Specification
3. Test Suite (RED observed by the gate)
4. Generate Code
5. Code Review (QA/QC plus security)

It is then traced and recorded.

Phase 6 depends only on phase 2, so it can run in parallel with phases 3–5 (PRD §12).

**Open actions:** see the step list of the current phase.

---

## Exit criteria (Definition of Done)

The feature is complete when **all** of the following are checked:
- [ ] 1. Every PRD §12 per-phase acceptance item passes (listed under each phase below).
- [ ] 2. Every PRD §10 edge-case row has a test or a recorded verification (list below).
- [ ] 3. Every PRD §2 goal is demonstrated:
  - goals 1–4 by code plus the stakeholder's OSC runs;
  - goal 5 by a Playwright run of the Generate page;
  - goal 6 by tests and Playwright;
  - goal 7 by a config-only test that adds `(20,40)`.
- [ ] 4. **GAN-NFR1** is shown: nothing under `generated/` is ever seen by discovery, the review queue, labels or `export_dataset`.
- [ ] 5. **GAN-NFR2** is shown: leakage assertions pass for patches, normalisation and degradation calibration.
- [ ] 6. **Optional dependency:** the full suite passes in a clean venv **without** PyTorch, and `requirements.txt` / `deploy/Dockerfile` are unchanged.
- [ ] 7. The full suite passes (baseline 2026-11-17: **1268 passed, 1 skipped**, 108 s). SAST (bandit over `magniprep/` + `magnigan/`) and SCA (pip-audit incl. `requirements-gan.txt`) show no unaddressed HIGH findings. *Re-check after every phase.*
- [ ] 8. **§11 ablation** and the GAN-FR32 success criteria are evaluated on real OSC results and written in the report **(S runs)**.
- [ ] 9. Docs are complete: `osc_runbook.md`, `data_sources.md`, a pointer in the main progress log, and `.gitignore` / `.dockerignore` entries.

### §10 edge cases (each is required)
| # | Edge case | Phase | Verification |
|---|---|---|---|
| E1 | Alignment refinement fails or the residual exceeds the threshold → excluded and listed | 1 | test |
| E2 | Transition with < 10 clean pairs (5x→10x = 8) → own metrics plus small-n warning | 1, 5 | test |
| E3 | Only one specimen has pairs for a transition → report says so, no random-split fallback | 1, 5 | test |
| E4a | Import is RGB/RGBA or 16-bit → converted with a warning; original kept; recorded | 6 | test + Playwright |
| E4b | Import too big / not an image / other depth / multi-page → 413/400/415 | 6 | test + DAST |
| E5 | Import smaller than one FOV box → Generate disabled, with explanation | 6 | test + Playwright |
| E6 | No installed model for the input magnification → empty target list with message | 6 | test + Playwright |
| E7 | ×4 chain → two ×2 steps; intermediate kept; sidecar records both | 6 | test |
| E8 | Job cancelled / app stopped → no partial output visible; temp swept | 6 | test |
| E9 | Two tabs press Generate → 409 with the running job id; page attaches | 6 | test + Playwright |
| E10 | Model card missing or hash mismatch → model not listed, reason on stderr | 2, 6 | test |
| E11 | OSC job hits time limit → checkpoint on signal, auto-resubmit | 4 | test (signal) + **(S)** live |
| E12 | Corrupted/partial checkpoint → `--resume auto` uses the previous valid one | 4 | test |
| E13 | New specimen added → re-export → folds include it; old cards keep their folds | 1 | test |
| E14 | 40x data arrives → add `(20,40)` in config only | 1, 6 | test |

---

## Design decisions (made during implementation)

| # | Decision | Why |
|---|---|---|
| D1 | `export_dataset` rows gain `run_id`, `reviewed_run_id` and `decision_stale` (additive, backward-compatible). The bundle uses `decision_stale` for GAN-FR2. | The export did not carry what is needed to tell a stale accept from a current one. Re-reading manifests in `magnigan` would duplicate the join that GAN-FR1 says to build on. |

---

## Phase 0 — Groundwork (no gated code)

Steps:
- [x] 0.1 Branch `feature/gan` created from `main` (`3d54080`).
- [x] 0.2 Baseline suite: **1268 passed, 1 skipped** (107.8 s, Python 3.12.16, `.venv` built by uv, no pip inside).
- [x] 0.3 `requirements-gan.txt`: torch 2.15.0, torchvision 0.29.2, lpips 0.1.4, tensorboard 2.21.0, layered on `requirements-dev.txt`. Pins carry no `+cpu`/`+cu128` suffix; the wheel index picks the build (CPU locally, `cu128` on OSC via `settings.sh`).
- [x] 0.4 Local CPU PyTorch installed into `.venv` (`torch 2.15.0+cpu`, 8 threads). `torch.load`'s `weights_only` default is `None` in this version, so the code must always pass `weights_only=True` explicitly (master prompt).
- [x] 0.5 `.gitignore`: `generated/`, `models/`, `runs/`, `gan_data/`. `.dockerignore`: the same plus `magnigan` and `requirements-gan.txt`, so the Fly image never contains GAN code (the app then shows "Generation not installed", GAN-FR49/50). `tests/test_deploy_config.py` + `tests/test_sync_scripts.py` still pass (17).
- [x] 0.6 `plan/GAN_plan/data_sources.md`: Real-ESRGAN **BSD-3-Clause** and CAMELYON17 **CC0** are allowed in the published recipe. RealSR has **no licence stated** and DRealSR's repo returned 404, so L2 is opt-in and unpublished (`enable_l2 = false`). Rivenson's figshare page refused automated access (403). **(S)** Open it in a browser if you want that data checked.
- [~] 0.7 `plan/GAN_plan/osc/settings.sh` (account PJS0401, `CLUSTER=cardinal|ascend`, paths, batch defaults, signal lead time) and `plan/GAN_plan/osc/env_setup.sh` (venv, versions, storage report and suggestion) are written. `bash -n` passes; both cluster settings and the unknown-cluster refusal were tested locally. **(S)** Run it on OSC and paste the output here. Module names and partitions are marked VERIFY.
- [x] 0.8 `magnigan/**/*.py` added to `gatedGlobs` in `.claude/harness.config.json`. While the checksum mismatched, the gate correctly refused every write. The stakeholder ran `harness reconcile-config` on 2026-11-17, and the change is committed separately.
- [x] 0.9 Pointer added at the end of `magnification_images_prep_progress.md`.
- [x] 0.10 Clean scratch venv from `requirements-dev.txt` only (torch absent): **1268 passed, 1 skipped**. Repeat in every phase that touches the app.

Acceptance (PRD §12): **(S)** the environment builds on OSC; licences recorded; `pytest` still green without torch.

---

## Phase 1 — MagniSynth bundle (MAGNI-DOM-015)

Files:
- `magniprep/export_dataset.py`: D1 fields.
- `magnigan/__init__.py`
- `magnigan/config.py`: TOML loading into frozen dataclasses, transitions.
- `magnigan/bundle.py`: selection, writing, `stats.json`, CLI `python -m magnigan.bundle`.
- `magnigan/align.py`: phase correlation + ECC, warp HR onto the LR grid.
- `magnigan/normalise.py`: per-pair intensity mapping.
- `magnigan/splits.py`: leave-one-specimen-out, validation by spatial region, leakage assertion.
- `magnigan/config/bundle.toml`
- Tests: `tests/test_gan_bundle.py`, `tests/test_gan_align.py`, `tests/test_gan_splits.py`, `tests/test_export_dataset.py` (extended).

Steps (tests first for each): GAN-FR1–8, E1–E3, E13, E14. Real-data check on a **scratch copy** of the 2026-11-17 backup.

Acceptance (PRD §12):
- [ ] Bundle built from the backup.
- [ ] `stats.json` shows per-transition and per-specimen counts plus alignment residuals.
- [ ] Leakage tests pass.

## Phase 2 — Model core and baselines, CPU (MAGNI-DOM-016)

Files:
- `magnigan/models/rrdbnet.py`, `magnigan/models/discriminator.py`, `magnigan/models/srvgg.py`
- `magnigan/weights.py`: download with checksum, 3→1 adapter, `weights_only=True`.
- `magnigan/tiling.py`: Hann-blended tiles.
- `magnigan/infer.py`
- `magnigan/model_card.py`: card schema, hash check.
- `magnigan/metrics.py`: shift-tolerant PSNR/SSIM, LPIPS.
- `magnigan/baselines.py`
- `magnigan/evaluate.py` (baseline mode)
- Tests: `tests/test_gan_models.py`, `tests/test_gan_weights.py`, `tests/test_gan_tiling.py`, `tests/test_gan_metrics.py`, `tests/test_gan_model_card.py`

Acceptance (PRD §12):
- [ ] Adapter parity test.
- [ ] Seam-free tiling test.
- [ ] First baseline report (methods 1–3) on our pairs.

## Phase 3 — Pre-training data (MAGNI-DOM-017)

Files:
- `magnigan/degrade.py`: calibration and synthetic degradation.
- `magnigan/pretrain_data.py`: CAMELYON17 one slide at a time, tiling, filters, grayscale; optional RealSR/DRealSR.
- `magnigan/shards.py`
- `magnigan/config/pretrain.toml`
- Tests: `tests/test_gan_degrade.py`, `tests/test_gan_pretrain_data.py`, `tests/test_gan_shards.py`

Local tests use synthetic stand-ins only; no CAMELYON17 download locally.

Acceptance (PRD §12):
- [ ] Calibration JSON.
- [ ] **(S)** Sharded L1 set on OSC.
- [ ] Visual check of synthetic LR vs real LR in the report.

## Phase 4 — Training (MAGNI-DOM-018)

Files:
- `magnigan/losses.py`
- `magnigan/datasets.py`: patch sampling, augmentation.
- `magnigan/train.py`: stages, EMA, AMP, checkpoint/resume, signals, logging.
- `magnigan/config/*.toml`
- `plan/GAN_plan/osc/*.sbatch`
- `plan/GAN_plan/osc_runbook.md`
- Tests: `tests/test_gan_losses.py`, `tests/test_gan_train.py` (tiny CPU smoke run, kill/resume, corrupt checkpoint)

Acceptance (PRD §12):
- [ ] Checkpoint/resume tested locally by killing a smoke run; **(S)** on OSC by killing a job.
- [ ] **(S)** Model cards for ×2 and ×4 in both folds.

## Phase 5 — Evaluation and report (MAGNI-DOM-019)

Files:
- `magnigan/evaluate.py` (all methods, FID/KID, ablation, ×4 direct vs chain)
- `magnigan/report.py`
- `magnigan/review_kit.py`: kit plus `review-score`.
- Tests: `tests/test_gan_evaluate.py`, `tests/test_gan_review_kit.py`

Acceptance (PRD §12):
- [ ] Report and blind-review kit delivered.
- [ ] **(S)** GAN-FR32 evaluated on real runs.

## Phase 6 — Generate page (MAGNI-DOM-020)

Files:
- `magniprep/generate_store.py`
- `magniprep/generate_import.py`
- `magniprep/generate_jobs.py`
- `magniprep/generate_routes.py`
- `magniprep/review_ui_generate.py`
- `magniprep/review_app.py` (wiring, `--generated-root`, `--models-root`)
- `magniprep/hosted.py` (disabled paths)
- `magnigan/backend.py` (Generator interface, GAN-NFR7)
- Tests: `tests/test_generate_store.py`, `tests/test_generate_import.py`, `tests/test_generate_jobs.py`, `tests/test_generate_endpoints.py`, `tests/test_generate_dast.py`, `tests/test_generate_fuzz.py`

Acceptance (PRD §12):
- [ ] All §8 routes tested.
- [ ] 503 when not installed.
- [ ] Hosted refusal.
- [ ] CPU timing measured against GAN-NFR3.
- [ ] Playwright run.

## Phase 7 — Final model **(S)**
- [ ] Final training run on all specimens with the chosen recipe; installed in `models/`.
- [ ] Card complete; demo on a stand-alone imported image.

---

## Log
- **2026-11-17.** PRD approved, master prompt adapted (`gan_master_prompt.md`), branch created, baseline recorded, D1 found while reading `export_dataset`.
