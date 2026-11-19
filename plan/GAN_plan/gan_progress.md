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
| 1 — MagniSynth bundle | GAN-1 / MAGNI-DOM-015 | [x] **Done** (workflow run 14 completed; review approved, all MEDIUM fixed) |
| 2 — Model core and baselines (CPU) | GAN-2 / MAGNI-DOM-016 | [x] **Done** (workflow run 15; review approved, all MEDIUM fixed) |
| 3 — Pre-training data | GAN-3 / MAGNI-DOM-017 | [x] **Done** locally (workflow run 16; review approved, all MEDIUM fixed); OSC shard build **(S)** |
| 4 — Training on OSC | GAN-4 / MAGNI-DOM-018 | [~] Code, tests, OSC jobs and runbook **done and reviewed** (workflow run 17); OSC runs **(S)**; `env_setup.sh` ran on OSC 2026-11-19 (A100 80 GB, CUDA OK, storage moved to project space); compute budget $467 is the limiting factor |
| 5 — Evaluation and report | GAN-5 / MAGNI-DOM-019 | [x] Code **done and reviewed** (workflow run 18); real GAN numbers and blind review need phase 4 runs and raters **(S)** |
| 6 — Generate page | GAN-6 / MAGNI-DOM-020 | [x] **Done** (workflow run 19; reviews approved, all findings fixed). The full model misses GAN-NFR3 on CPU (about 55 min per output); a fast model is needed **(S)** |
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
| D2 | Alignment refinement starts from the human-reviewed placement (identity), not from phase correlation, and a correction is applied only if it raises the match score by `min_ncc_gain`. Otherwise the reviewed placement is kept. | First real-data run (2026-11-17 backup): affine ECC from a phase-correlation start wandered to shifts of 100–550 LR px and scales of 0.77–1.4 on 25/47 x2 and 36/45 x4 candidates, while the kept pairs' NCC did not improve (median 0.695 → 0.693). |
| D3 | The score and the ECC input are a **band-pass** (Gaussian σ 4 minus σ 32, LR px) applied identically to LR and reduced HR. Refinement is **translation-only by default** (affine is opt-in, `motion = "affine"`). A correction beyond the limits (16 LR px, ±2% scale, 1°) is **declined**: the pair is judged on its reviewed placement, kept if that passes the structural floor `min_ncc_after = 0.3`, else rejected with the limit as the reason. | Probes on real pairs (scripts kept in the session scratchpad, not the repo). Blurred-intensity NCC rewarded big warps that matched illumination fall-off (e.g. 0.83 → 0.94 at 181 px). The (4, 32) band-pass separated good pairs (0.40–0.77 at identity) from mismatched ones (−0.06–0.25). The progress log already records a broad NCC plateau with a second peak ~100 px away (PROG:472), so a modest gain at a big shift is not evidence. One genuine 10–14 px residual (a manual anchor) motivated the 16 px limit. |
| D4 | Two OpenCV 5.0 calls modify float32 inputs **in place**: `phaseCorrelate` (multiplies by the window) and `findTransformECC` (blurs template/input). `magnigan.align` always passes copies. | Found when the LR silently changed under refinement (12,268 pixels differed). The input-untouched test pins it. |
| D6 | Validation is chosen **per transition**, and a training pair that shares any image above the specimen's lowest magnification with a validation pair moves to `Fold.dropped` (listed, never silently lost). | Review M2: `crop_box` positions are in each parent image's own pixels, and a 10x tile can be the HR of one pair and the LR of another. Cost on real data: in the x2 fold testing on Honeybee, Hydrilla's training side becomes 4 train / 2 val / 6 dropped. Stakeholder confirmed "drop" on 2026-11-17. |
| D7 | L0 weights are pinned trust-on-first-use. The first download that is a **loadable** checkpoint writes `gan_data/weights/weights.lock.json`; later uses must match it. The lock's URL must equal the registry URL. Redirects are HTTPS-only. | The official SHA-256s are not published with the release assets. Pinned on 2026-11-17: x2plus `49fafd45…6abb`, x4plus `4fa0d389…82f1`. |
| D8 | RGB→gray adaptation: the input conv is summed over RGB (respecting pixel-unshuffle channel order `c*4+j`); the output conv uses BT.601 luma weights (and the pixel-shuffle order for SRVGG). The discriminator's first conv is summed. | It gives exact parity with the RGB model's luminance on gray input (tests). The official checkpoints load strictly after adaptation. |
| D9 | Tiling: evenly spaced tile starts (every overlap ≥ the configured one), centred complementary cosine blend zones, crop origins snapped to the model's unshuffle grid, `overlap ≤ tile/3`. Defaults: tile 192, overlap 24, context 16 LR px. | A flush-only last tile produced overlaps of almost a whole tile; odd crop origins put the x2 model on a different 2×2 phase (review M1: up to 255 grey levels of difference). |
| D10 | A model card's `fold` decides where it is scored: `none` (L0) on every fold, `test=X` only on X's held-out specimen. | Review M5: a model trained for `test=A` has seen B's pairs. |
| D11 | Pre-training shards hold **HR patches only**; the LR is synthesised on the fly during training from the calibrated degradation. | Every epoch sees a fresh degradation, and storage is halved. |
| D12 | CAMELYON17 patches are taken at level 0 reduced ×2 (~0.48 µm/px), 256 px. Default recipe: 10 slides (patients 000/020/040/060/080, nodes 0–1), ≤ 4000 patches per slide, ≤ 40,000 in total. The optional real-zoom layer L2 (RealSR/DRealSR) is **not implemented**. | The pixel size is a prior choice, not measured against our microscope (open; revisit if L1 does not help in the ablation). L2's licences are unclear and the published recipe excludes it (data_sources.md). |
| D13 | Degradation calibration is **alignment-free**: σ and gain come from the radially averaged power-spectrum ratio P_LR/P_HR (Gaussian MTF fit); noise comes from Immerkær's estimator on the flattest quarter of LR pixels. | First real run (pixel-domain least squares) pinned σ at its 4 px limit for nearly every pair: it booked residual misregistration as blur. A shift changes only the phase, not the power spectrum (test: σ recovered under 2–5 px shifts). |
| D14 | Batches are assembled in-process from a `numpy` Generator seeded per step (`[seed, step]`), with no DataLoader workers. | It makes resume bit-identical (tested); the data are small (whole bundle and shards in memory). Revisit if GPU utilisation on OSC shows the sampler is the bottleneck. |
| D15 | Augmentation is linear and unclipped (flips, 90° turns, gain 0.9–1.1, bias ±0.05). The PRD's gamma jitter is left out. | Gamma would break the exact "LR = area-reduce(HR)" pairing (tested); unclipped values slightly outside [0, 1] are harmless for training. |
| D16 | One stage file serves x2 and x4: `--set scale=4` also sets `arch.scale`. Stage defaults (lr, steps, loss weights 1/1/0.1, EMA 0.999) follow Real-ESRGAN and are **starting points, not tuned**. | Avoids duplicated configs that drift apart. |
| D17 | Perceptual criteria (LPIPS, FID/KID) are measured against the HR **mapped to the LR's exposure** (`lpips_norm`, FID reals), like `psnr_norm`. Raw-target PSNR/SSIM/LPIPS are still reported. FID/KID are withheld (None) below 20 patches per group (`--fid-min-patches`). | Exposure differs between captures (GAN-FR5); a normalised model cannot know the other capture's exposure, so a raw target would score brightness, not detail (review M1). A 2048-d covariance from a few patches is noise (review M2). |
| D18 | The PRD's `magnigan.evaluate report` / `review-score` subcommands are separate modules: `python -m magnigan.report` and `python -m magnigan.review_kit build\|score`. The blind-review trial set depends only on the seed (all raters judge the same fields); each rater gets their own order and sides. Fields are the most textured of 8 random valid positions. The real patch is shown exposure-matched; no label is burned in. | Keeps `evaluate.py` small. A shared trial set is what Cohen's κ needs (R11). Empty background fields cannot be judged. Brightness or a label would give the answer away. |
| D19 | The Generate page reads the camera frame (default 5120×3840, PRD §5.2) from the server, and the server re-checks every box: one definition of "one field of view". The comparison shows JPEG views at native resolution; downloads are lossless. Imports and generations keep their originals; deletes go to the shared trash. | The box the page draws must be the box the server accepts. Native-resolution views make zooming show the model's own pixels. |
| D20 | Labels are ASCII ("GAN-generated - <model>"): OpenCV's Hershey fonts cannot draw "·". | Burned-in text must render identically everywhere. |
| D5 | The full suite takes ~128 s, over the gate's 120 s cap for its own re-run of a bare `pytest`. Units therefore run their **module** tests bare (gate-observed), and the full suite runs via `.venv/bin/python -m pytest` for verification. | The gate would otherwise record a spurious RED (exit 124) on every full run (documented imprecision, enforce-gate.sh). |

---

## Phase 0 — Groundwork (no gated code)

Steps:
- [x] 0.1 Branch `feature/gan` created from `main` (`3d54080`).
- [x] 0.2 Baseline suite: **1268 passed, 1 skipped** (107.8 s, Python 3.12.16, `.venv` built by uv, no pip inside).
- [x] 0.3 `requirements-gan.txt`: torch 2.15.0, torchvision 0.29.2, lpips 0.1.4, tensorboard 2.21.0, layered on `requirements-dev.txt`. Pins carry no `+cpu`/`+cu128` suffix; the wheel index picks the build (CPU locally, `cu128` on OSC via `settings.sh`).
- [x] 0.4 Local CPU PyTorch installed into `.venv` (`torch 2.15.0+cpu`, 8 threads). `torch.load`'s `weights_only` default is `None` in this version, so the code must always pass `weights_only=True` explicitly (master prompt).
- [x] 0.5 `.gitignore`: `generated/`, `models/`, `runs/`, `gan_data/`. `.dockerignore`: the same plus `magnigan` and `requirements-gan.txt`, so the Fly image never contains GAN code (the app then shows "Generation not installed", GAN-FR49/50). `tests/test_deploy_config.py` + `tests/test_sync_scripts.py` still pass (17).
- [x] 0.6 `plan/GAN_plan/data_sources.md`: Real-ESRGAN **BSD-3-Clause** and CAMELYON17 **CC0** are allowed in the published recipe. RealSR has **no licence stated** and DRealSR's repo returned 404, so L2 is opt-in and unpublished (`enable_l2 = false`). Rivenson's figshare page refused automated access (403). **(S)** Open it in a browser if you want that data checked.
- [~] 0.7 `plan/GAN_plan/osc/settings.sh` (account PJS0401, `CLUSTER=cardinal|ascend`, paths, batch defaults, signal lead time) and `plan/GAN_plan/osc/env_setup.sh` (venv, versions, storage report and suggestion) are written. `bash -n` passes; both cluster settings and the unknown-cluster refusal were tested locally. **2026-11-19 OSC run (stakeholder):** the venv installed and torch reports a CUDA 13.2 build. CUDA is available on an NVIDIA A100-SXM4-80GB (79.3 GiB, i.e. Ascend). Project space `/fs/ess/PJS0401` exists with a 500 GB quota shared by the project (7.8 GB used). Scratch `/fs/scratch/PJS0401` exists. The project's remaining compute budget is **$467.11**, shared by 11 users. `settings.sh` now puts `GAN_DATA`/`GAN_RUNS` under `/fs/ess/PJS0401/$USER/magnisynth-gan`. Full output: `python/3.12` loads (`/apps/python/3.12`, Python 3.12.4) and torch is 2.15.0+cu132 / torchvision 0.29.2+cu132 (the cu132 build came from PyPI and works with the node's driver). The repo was cloned to `~/hle5/MagniSynth`, so `GAN_REPO` now follows the location of `settings.sh` (otherwise every job's `cd` would have failed). Still VERIFY: per-cluster CPU counts.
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
- [x] Bundle built from the backup (scratch copy; export 143 pairs, 113 accepted).
- [x] `stats.json` shows per-transition and per-specimen counts plus alignment residuals (every excluded pair carries its reason and alignment metrics).
- [x] Leakage tests pass (`tests/test_gan_splits.py`, and `assert_no_leakage` runs on every fold inside `build_bundle`).

**Real-data result (2026-11-17 backup, final D3 settings):**

| Bundle | Pairs | By transition and specimen | Folds (train / val / test) |
|---|---|---|---|
| x2 | 31 | 10x→20x: Honeybee 16, Hydrilla 9; 5x→10x: Honeybee 3, Hydrilla 3 | test=Honeybee 4/2/19 (+6 dropped, D6); test=Hydrilla 10/4/12 (+5 dropped); final 14/6 (+11 dropped) |
| x4 | 24 | 5x→20x: Honeybee 17, Hydrilla 7 | test=Honeybee 6/1/17; test=Hydrilla 14/3/7; final 20/4 (none dropped) |

- Every kept pair has band-pass NCC ≥ 0.33. Every alignment-rejected pair has ≤ 0.25 at its reviewed placement.
- x2: 11 pairs got a translation correction (max 13.3 LR px), and 20 kept their reviewed placement.
- x4: 10 pairs got a correction, 14 kept identity, and 10 of those had an out-of-limit correction declined.
- Build time: x2 1 m 44 s; x4 about the same. Size: x2 ~330 MB, x4 ~120 MB.
- Warning raised: 5x→10x has only 6 pairs (E2).

**Finding for the stakeholder:** 16 (x2) and 21 (x4) **human-accepted** pairs show essentially no structural agreement between crop and high-mag image (band-pass NCC −0.06 … 0.25). They are most likely wrong placements that looked plausible in the review overlay. They are excluded, and their keys and metrics are in each bundle's `stats.json`. Re-reviewing them in the app could recover training pairs.

Edge cases covered: E1 (alignment rejection with reason and metrics), E2 (small-n warning), E3 (single-specimen transition: no folds, warning), E13 (third specimen adds a fold), E14 (`(20,40)` by config only).

**Pipeline:**
- Spec `MAGNI-DOM-015` (id 55), workflow run 14, risk medium (`gated-path`).
- RED was observed by the gate before each module was written (and again before the D2, D3 and review fixes).
- Decisions 206 (implement), 208 (review).

**Code review** (`ecc:code-reviewer`, independent): **APPROVE with changes; 0 CRITICAL, 0 HIGH, 4 MEDIUM, 8 LOW.** Fixed test-first (RED observed, 18 failing):
- **M1, crafted export.** A crafted `pair_key` or path could write or read outside the folders. Now `pair_key` must be 64-hex (`invalid_pair_key`), and paths are resolved and contained (`unsafe_path`).
- **M2, validation frames and overlap.** Validation mixed coordinate frames across transitions and shared images with training. Fixed by D6.
- **M3, config types.** The TOML now has type and range checks; a bare string `exclude_quality_flags` no longer silently splits into characters.
- **M4, affine mode.** The limit check now runs per stage, so a declined affine stage never discards an in-limit translation.
- **L1, L2, L4, L5.** Unknown scale refused; hashes taken from the decoded bytes and returned instead of mutating an argument; named constants; trivial wrapper removed. Weak tests are now pinned.

**Not changed, with reasons:**
- **L3:** the full-resolution float32 coverage arrays peak at ~78 MB, which is acceptable.
- **L7:** a meanstd gain cap is not needed, because a near-flat HR fails the structural floor first.
- **L8:** the rename window is a few microseconds; a stray `.tmp-*` after SIGKILL is harmless.

**Security:** bandit clean (`magnigan/`, `export_dataset.py`); pip-audit clean (`requirements-gan.txt`, dev and runtime included).

**Tests:** phase modules **101 passed, 1 skipped**; full suite **1354 passed, 1 skipped** (run via `python -m pytest`, D5). Files: align 234, bundle 280, config 165, splits 131, normalise 75 lines.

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

Additional file: `magnigan/l0.py` (installs a public checkpoint as a gray model with a card; `python -m magnigan.l0`).

Acceptance (PRD §12):
- [x] Adapter parity test: exact luminance parity for RRDBNet x2/x4, SRVGG x2/x4 and the discriminator; real checkpoints load strictly.
- [x] Seam-free tiling test: tiled output equals whole-image output (≤ 1 grey level) for x2, x4 and SRVGG, including at an odd crop origin with a strongly non-linear model; blend weights sum to 1 for every tile ≤ 24, overlap ≤ tile/3 and length < 90.
- [x] First baseline report (methods 1–3) on our pairs.

**First baseline report** (real bundles, scratch copy; held-out specimen only; 4 patches per pair; PSNR/SSIM with ±2 px tolerance; per-pair intensity maps not applied yet — Phase 5 reports both):

| Fold (test =) | Transition | Pairs | Bicubic PSNR / SSIM | Lanczos PSNR / SSIM | L0 PSNR / SSIM |
|---|---|---|---|---|---|
| Honeybee | 10x→20x | 16 | 23.88 / 0.446 | 23.88 / 0.445 | **25.01 / 0.525** |
| Honeybee | 5x→10x (small n) | 3 | 18.58 / 0.500 | 18.58 / 0.500 | 18.58 / **0.563** |
| Hydrilla | 10x→20x | 9 | 20.02 / 0.166 | 19.99 / 0.164 | **22.39 / 0.257** |
| Hydrilla | 5x→10x (small n) | 3 | 16.16 / 0.129 | 16.12 / 0.126 | 15.77 / **0.153** |
| Honeybee | 5x→20x (x4) | 17 | 19.69 / 0.442 | 19.69 / 0.441 | 19.67 / **0.455** |
| Hydrilla | 5x→20x (x4) | 7 | **17.54 / 0.165** | 17.47 / 0.160 | 17.14 / 0.123 |

L0 (public weights, no training) clearly beats the classical baselines on x2 10x→20x. It is roughly level on x4 and worse for Hydrilla x4: the domain gap that layers L1 and FT are meant to close. Runtime: the x2 evaluation took 4 m 45 s on 8 CPU cores; x4 was similar.

**Pipeline:**
- Spec `MAGNI-DOM-016` (id 56), workflow run 15, risk medium.
- RED was observed by the gate before each module and before the review fixes.
- Decisions 228 (implement), review recorded.

**Code review** (`ecc:code-reviewer`): **APPROVE with changes; 0 CRITICAL, 0 HIGH, 8 MEDIUM, 8 LOW.** The safety paths were confirmed: one `torch.load`, with `weights_only=True`; hash checked before unpickling; containment. Fixed test-first:
- **M1, tile grid phase:** crop origins snap to the model's unshuffle grid (D9).
- **M2, blend bound:** `overlap ≤ tile/3`, with an exhaustive test.
- **M3, malformed cards:** a non-dict arch or an unreadable card is skipped, not a crash.
- **M4, hash then load:** the same bytes are hashed and loaded.
- **M5, fold-aware scoring:** D10.
- **M6, wrong-scale model:** refused up front.
- **M7, memory:** float32 accumulator and in-place conversion (~315 MB for a 10240×7680 output, documented).
- **M8, downloads:** HTTPS-only redirects, a non-loadable download is never pinned, and the lock URL must match (D7).
- **L1, L2, L4–L7:** fixed.

**Accepted, with reasons:**
- **L3:** the SSIM border bias is identical for every method, so comparisons stay fair.
- **LPIPS:** its internal `torch.load` is safe on the pinned torch 2.15.
- **L8:** a documentation note only.

**Tests:** phase **109 passed, 1 skipped** (the LPIPS network test); full suite **1463 passed, 2 skipped**; a clean venv **without PyTorch 1370 passed, 9 skipped** (optional dependency intact); bandit clean.



## Phase 3 — Pre-training data (MAGNI-DOM-017)

Files:
- `magnigan/degrade.py`: calibration and synthetic degradation.
- `magnigan/pretrain_data.py`: CAMELYON17 one slide at a time, tiling, filters, grayscale; optional RealSR/DRealSR.
- `magnigan/shards.py`
- `magnigan/config/pretrain.toml`
- Tests: `tests/test_gan_degrade.py`, `tests/test_gan_pretrain_data.py`, `tests/test_gan_shards.py`

Local tests use synthetic stand-ins only; no CAMELYON17 download locally.

Acceptance (PRD §12):
- [x] **Calibration JSON:** `python -m magnigan.degrade calibrate BUNDLE OUT.json --fold <name|final>`, leakage-checked. Real backup, final fold:

  | Transition | Pairs | σ (LR px, q10 / q50 / q90) | Noise (grey levels, q10 / q50 / q90) |
  |---|---|---|---|
  | 10x→20x | 15 | 0.51 / 0.68 / 0.71 | 1.37 / 1.50 / 5.45 |
  | 5x→10x | 5 | 0.21 / 0.64 / 0.70 | 1.12 / 1.20 / 8.38 |
  | 5x→20x | 24 | 0.02 / 0.73 / 0.78 | 1.07 / 1.29 / 8.82 |

  Calibration took 22 s (x2) and 8 s (x4).
- [ ] **(S)** Sharded L1 set on OSC: `python -m magnigan.pretrain_data build $GAN_DATA/l1_shards`.
- [x] **Visual and quantitative check:** `python -m magnigan.degrade preview`, using each pair's own fitted parameters. The synthetic LR beats plain area reduction in **11/12** pairs on spectrum log-RMSE (0.06–0.28 vs 0.40–0.94) and in **11/12** on NCC. The exception is x4 `034d099d`, a weak pair (NCC 0.59).

**Real-format check without a local multi-GB download:**
- A real slide (`patient_001_node_1`) was opened through an HTTP range-reading file object (scratch script).
- Level 0 is 210,579 × 94,968 RGB, JPEG, 512 px tiles, photometric RGB.
- The production tile path decoded tissue tiles with correct H&E colours; 85 MB was fetched.
- CAMELYON17 `license.txt` read at the source says CC0. `checksums.md5` covers 1000 slides.

**Pipeline:**
- Spec `MAGNI-DOM-017` (id 58), workflow run 16, risk medium.
- RED was observed before each module, before D13 and before the review fixes.
- Implement decision 252; review recorded.
- The gate daemon's project mount came up empty after a restart (the same WSL fault as before). The stakeholder recreated `harness_gate_daemon` from `~/projects/harness_os/db`.

**Code review** (`ecc:code-reviewer`): **APPROVE with changes; 0 CRITICAL, 0 HIGH, 7 MEDIUM, 7 LOW.** The calibration maths (Hann normalisation, MTF fit, Immerkær constant), tile indexing, leakage guard and shard safety were verified. Fixed test-first:
- **M1, failing slide:** recorded as rejected with its reason; the build continues.
- **M2, rejected slides:** skipped on rerun unless `--retry-rejected`; a success clears the rejection.
- **M3, changed settings on resume:** a resume with changed patch-defining settings is refused.
- **M4, unconverged fits:** flagged per pair and excluded from the synthesis ranges.
- **M5, exposure:** deliberately not synthesised (documented); `from_calibration` requires the training fold.
- **M6, config keys:** every pretrain key is explicit.
- **M7, untrusted geometry:** bounds on TIFF tiles, size and compression.
- **L1, L2, L3, L5, L6, L7:** fixed.

**Accepted, with reasons:**
- **L4:** the byte cap is checked per slide and can overshoot by one slide. There is no build lock, since it is a single-user OSC job. No fsync.

After the fixes, the real recalibration converged on **44/44** fits.

**Tests:** phase **47 passed**; full suite **1510 passed, 2 skipped**; no-torch **1398 passed, 10 skipped**; bandit 0 issues; pip-audit clean (incl. `imagecodecs==2026.10.10`).

## Phase 4 — Training (MAGNI-DOM-018)

Files:
- `magnigan/losses.py`
- `magnigan/datasets.py`: patch sampling, augmentation.
- `magnigan/train.py`: stages, EMA, AMP, checkpoint/resume, signals, logging.
- `magnigan/config/*.toml`
- `plan/GAN_plan/osc/*.sbatch`
- `plan/GAN_plan/osc_runbook.md`
- Tests: `tests/test_gan_losses.py`, `tests/test_gan_train.py` (tiny CPU smoke run, kill/resume, corrupt checkpoint)

Files as listed, plus `magnigan/train_config.py`, `magnigan/checkpoint.py`, `plan/GAN_plan/osc/{submit.sh,_job_env.sh,gpu_check,pretrain_data,train,evaluate}.sbatch`.

Acceptance (PRD §12):
- [x] **Checkpoint/resume tested locally:**
  - An interrupted CPU smoke run (stop at step 4, resume to 6) ends with **bit-identical** EMA weights to an uninterrupted run.
  - A stop request checkpoints and exits; the next run continues.
  - A corrupted newest checkpoint falls back to the previous one (E12).
- [ ] **(S)** Same on OSC by killing a job. The `train.sbatch` signal forwarding and self-resubmission are syntax-checked only (no SLURM locally).
- [ ] **(S)** Model cards for x2 and x4 in both folds (`python -m magnigan.train export`). The export path is tested: the card loads with `load_generator`.

**Code review** (`ecc:code-reviewer`): **WARNING; 0 CRITICAL, 1 HIGH, 8 MEDIUM, 10 LOW.** Fixed test-first (RED observed):
- **H1, perceptual features:** the VGG features were post-ReLU, because torchvision uses in-place ReLU. They are now stored as clones, so the loss is pre-activation as in Real-ESRGAN; a test uses an in-place-ReLU body.
- **M1, runbook:** a "start of every session" step sources `settings.sh` and activates the venv.
- **M2, cancel:** a TERM/scancel no longer resubmits.
- **M3, signals:** handlers are installed before the slow setup.
- **M4, GPU determinism:** documented as statistically equivalent, not bitwise.
- **M5, feature losses:** one VGG pass is shared; the contextual loss runs in fp32.
- **M7, shard validation:** labelled in-sample.
- **M8, sizes:** an LR/HR/mask size check.
- **L4, L6, L8:** fixed.

**Accepted, with reasons:**
- **M6:** single-threaded sampling and in-RAM shards (D14); revisit if GPU utilisation is low.
- **L1, L2:** pruning by file and no fsync; the sha256 sidecar catches it.
- **L5:** duplicate log lines after a resume; dedupe by step.
- **L7:** D is not frozen during the G step; this costs compute only.
- **L9:** the scripts run from the repo root (documented).
- **L10:** no LR decay in the pre-training stages, as an intentional starting point.

**Tests:** phase **29 passed**; full suite **1539 passed, 2 skipped**; no-torch **1404 passed, 13 skipped**; bandit 0 issues.

## Phase 5 — Evaluation and report (MAGNI-DOM-019)

Files:
- `magnigan/evaluate.py` (all methods, FID/KID, ablation, ×4 direct vs chain)
- `magnigan/report.py`
- `magnigan/review_kit.py`: kit plus `review-score`.
- Tests: `tests/test_gan_evaluate.py`, `tests/test_gan_review_kit.py`

Built (all files exist; `fid.py` added, `report.py` and `review_kit.py` new):
- `evaluate.py`: `chain:NAME` (a ×2 model applied twice on a ×4 bundle, for "×4 direct vs chain"); `psnr_norm`/`ssim_norm`/`lpips_norm` against the exposure-matched HR; optional FID/KID (`--fid`, Inception-v3 via torchvision; D17).
- `fid.py`: Fréchet distance; unbiased KID (cubic kernel, 50 subsets).
- `report.py`: Markdown + HTML (everything escaped). It contains metrics per fold and the mean across folds, the GAN-FR32 table (pass/fail/unknown; a missing metric is never a pass, a definite loss is a fail), the PRD §11 ablation verdict (unknown unless every fold evaluated both models), the small-sample warning (< 10 pairs), failure cases (lowest-PSNR patches), calibration quantiles, the last validation of each training run, and the blind-review result.
- `review_kit.py`: one kit per rater (`index.html`, `images/`, `answers_template.csv`, `answer_key/key.json`, kept apart). Scoring gives accuracy with a 95% Wilson interval per rater and per transition, plus Cohen's κ on shared items.

**Not yet in the report:** fixed visual comparison grids (GAN-FR34) — the evaluation does not save images yet. Add them when the first trained models exist, so the grid shows something worth looking at.

**Real-data smoke (scratch copy, not results):**
- **Report:** a baseline evaluation (bicubic and Lanczos) of the ×2 bundle rendered end to end. Exposure matching raised bicubic PSNR from 21.95 to 24.86 dB (10x→20x, mean of both folds), which shows how much of the raw error is exposure.
- **Review kit:** two-rater kits built with L0 on real held-out pairs; scoring ran on synthetic answers. As expected, L0 output looks visibly smoother than the real captures.

**Review (independent code-reviewer):** 0 CRITICAL/HIGH. All points were fixed test-first:
- M1: exposure-matched target for FID and LPIPS.
- M2: minimum patch count for FID.
- M3: the ablation needs every fold.
- M4: unique trial items; unusable pairs dropped up front.
- L5: a definite loss is a fail.
- L6: a used kit folder is refused.
- L7: images are read once per pair.
- L8: errors name the missing file.
- L9: non-finite rows are skipped.

**Tests:** phase **32 passed**; full suite **1564 passed, 2 skipped**; no-torch **1420 passed, 15 skipped**; bandit 0 issues.

Acceptance (PRD §12):
- [x] Report and blind-review kit delivered (code; verified on real pairs).
- [ ] **(S)** GAN-FR32 evaluated on real runs (needs phase 4 models), and the blind review with ≥ 2 raters.

## Phase 6 — Generate page (MAGNI-DOM-020)

Files:
- `magniprep/generate_store.py`: the `generated/` tree, ids, atomic writes, trash, labelled downloads.
- `magniprep/generate_import.py`: upload stack plus gray8 conversion with a warning.
- `magniprep/generate_jobs.py`: one job at a time, progress/ETA, cancel.
- `magniprep/generate_routes.py`: §8 logic without HTTP; lazy backend; 503 when not installed.
- `magniprep/review_ui_generate.py`: the screen, the FOV box, the compare viewer, history.
- `magniprep/review_app.py`: wiring, `--generated-root`, `--models-root`.
- `magniprep/hosted.py`: `GENERATE_PATHS` is disabled in hosted mode.
- `magnigan/backend.py`: `TorchBackend`, the Generator interface (GAN-NFR7).
- Tests: `tests/test_generate_{store,import,jobs,routes,fuzz}.py`, `tests/test_review_app_generate.py` (HTTP, including hosted, 503 and Origin), `tests/test_gan_backend.py`.

**Built:**
- **Entry points:** a "Generate…" button on every object image below 40x, and "Generate from a file…" on the landing screen (upload; RGB/RGBA/16-bit converted with a visible warning, the original kept).
- **Choosing:** the target and model are picked from the installed model cards ("x2 twice" is offered for ×4 when a ×2 model covers both hops). The FOV box is exactly frame/s, dragged or moved with the arrow keys, clamped, with x/y kept in sync; the server checks the same frame and refuses boxes outside the image.
- **Running:** a background job with tiles, elapsed time, ETA and Cancel; a second start gets 409 with the running job id.
- **Comparing:** input region, bicubic and GAN output side by side at native resolution, with synchronised zoom and pan; the GAN panel always carries a "GAN-generated · synthetic" badge.
- **Downloads:** TIFF/PNG with a burned-in "GAN-generated - <model>" label by default, or a clean copy. Both embed the synthetic description (model, weights SHA-256, commit). The stored `output.tif`/`preview.png` are marked inside the file too. File names start with `GAN_`.
- **History:** per object (and for imports): view, download, and delete to trash.
- **Not built:** the optional real high-mag panel in the comparison (GAN-FR46 "optionally"). It needs the registration geometry of the object's pairs; left for later.

**Measured (real, on the stakeholder-class 8-core CPU, WSL2):**
- The full L0 Real-ESRGAN ×2 (RRDB, 23 blocks) runs at about **17 s per 192 px tile** (19 tiles in 331 s before a cancel; a 2-tile run took 38 s).
- One 5120×3840 output is 192 tiles, so roughly **55 min**. This **misses GAN-NFR3's 5-minute target by about 10×**. Per the PRD, the fast model (SRVGGNetCompact) must become the default for local CPU use. No fast model has been trained yet; that is part of phase 4/7 on OSC (S). The fast target (≤ 1 min) is not measured yet.

**Browser check (Playwright, scratch copy of one object, L0 model):**
- Setup screen: box size, clamping and keyboard moves.
- A real full-size job: progress and ETA; the 409 rule over HTTP; Cancel stopped it after the tile in flight.
- A completed small-frame generation: three panels, the badge, synchronised zoom, downloads, history.
- View from the object page; two-step delete to trash.
- RGB import with the warning and the magnification read from the file name.
- No console errors. The data root was unchanged afterwards (GAN-NFR1).

**Review:** independent code review and security review, 0 CRITICAL/HIGH. All points were fixed test-first:
- A broken PyTorch/CUDA install now counts as "not installed": the backend loads once under a lock and reports 503 with the reason.
- A damaged `meta.json` gives a 500 with a message and can still be deleted.
- Import conversion and the TIFF page count run inside the decode slot.
- Job errors show a plain message (details go to the terminal); messages written for the page pass through.
- A non-gray8 object image fails with a clear message, and the region is re-checked against the box.
- Imports can be deleted. The frame is sent to the page. Stored outputs are marked synthetic. The listing order is stable (ms timestamps plus id).
- UI: View always switches screen; polling uses a token so it cannot leak; the Start state is kept; pointercancel is handled.
- Stale `.tmp` items are swept.

**Tests:** full suite **1647 passed, 2 skipped**; no-torch **1498 passed, 16 skipped** (`magniprep.review_app` imports no `magnigan`/`torch`); bandit: no medium or high issues.

Acceptance (PRD §12):
- [x] All §8 routes tested (service plus real HTTP).
- [x] 503 when not installed (no backend, no models, or a broken install).
- [x] Hosted refusal (403 on every generate path).
- [x] CPU timing measured against GAN-NFR3: **missed** with the full model (about 55 min, target 5 min). Fast model pending (S, OSC).
- [x] Playwright run.

## Phase 7 — Final model **(S)**
- [ ] Final training run on all specimens with the chosen recipe; installed in `models/`.
- [ ] Card complete; demo on a stand-alone imported image.

---

## Open questions for the stakeholder
*(none open)*

### Answered
1. **D6 trade-off** (2026-11-17): **drop** training pairs that share an image with a validation pair (leak-safe). This is the current behaviour; no change.
2. **Accepted pairs that fail the structural check** (2026-11-17): **exclude** them (16 x2, 21 x4; listed in each bundle's `stats.json`). This is the current behaviour; no change.

## Log
- **2026-11-17.** PRD approved, master prompt adapted (`gan_master_prompt.md`), branch created, baseline recorded, D1 found while reading `export_dataset`.
- **2026-11-17.** Phase 0 committed. The stakeholder ran `harness reconcile-config` after `magnigan/**/*.py` was gated.
- **2026-11-17.** Phase 1 built and reviewed. Real-data checks drove D2, D3 and D4; the review drove D6 and the M1–M4 fixes.
- **2026-11-17.** The stakeholder confirmed D6 (drop) and the exclusion of structurally failing accepts. Phase 2 built, reviewed and fixed. Public weights pinned (D7); first baseline report recorded.
- **2026-11-18.** Phase 3 built. The real calibration failure drove D13 (alignment-free calibration); real CAMELYON17 format and licence were verified at the source; review fixes M1–M7.
- **2026-11-18.** Phase 4 built (training, OSC jobs, runbook); review H1 (post-ReLU VGG features) and M1–M8 fixed. OSC runs and `env_setup.sh` output are pending (S).
- **2026-11-18.** Phase 5 built (evaluation, report, blind-review kit). The review's M1 (exposure-matched perceptual target) drove D17; D18 recorded.
- **2026-11-18.** Phase 6 built (Generate page) and verified in a browser on a scratch copy. The CPU timing showed that the full model misses GAN-NFR3 by about 10×, so a fast model is needed. D19 and D20 recorded.
- **2026-11-19.** `feature/gan` pushed by the stakeholder; `env_setup.sh` ran on OSC (A100-SXM4-80GB, CUDA available). Data and runs moved to project space. The remaining project budget is $467.11, so check charge rates before the L1 pre-training job.
- **2026-11-19.** `gpu_check` job 8669167 ran on Ascend `a0332` (A100-PCIE-40GB), commit c8f8f45. Driver 580.95.05 reports CUDA 13.0; torch reports a 2.15.0+cu132 build with CUDA available and bf16 supported. The job was submitted with the old fixed `CLUSTER=cardinal` default but ran on Ascend, so `settings.sh` now detects the cluster (`SLURM_CLUSTER_NAME` / Slurm `ClusterName`). `gpu_check` now also runs a real conv forward/backward under bf16 autocast, because the torch build is newer than the driver. Its time limit is now 15 min.
