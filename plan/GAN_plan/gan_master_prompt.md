# Master prompt — GAN Magnification Synthesis (MagniGAN)

Adapted on 2026-11-17 from the stakeholder's standard master prompt (first used for another project, then for the upload feature) to this feature. The process is unchanged; only the names, sections and "don't miss" list are specific to this feature.

---

I want to implement **MagniGAN**, the GAN magnification-synthesis stage of MagniSynth. It has three parts:

- **Training stack** (new `magnigan/` package). Single-channel Real-ESRGAN (×2 for 5x→10x and 10x→20x, direct ×4 for 5x→20x). Layered pre-training: public weights → synthetic pairs from CAMELYON17 histology → optional real-zoom pairs → fine-tuning on MagniSynth's human-accepted registered pairs. SLURM jobs for OSC (Cardinal H100 / Ascend A100, project PJS0401).
- **Evaluation stack.** Leave-one-specimen-out, baselines, ablation, a blind expert review kit, and a report.
- **Generate page** in the existing local review app. Import or pick a low-mag image → view → drag a high-mag-sized box → Generate (background job, CPU) → side-by-side compare → download, marked as synthetic → history per object.

The full PRD is at `plan/GAN_plan/gan_magnification_PRD.md` — read it in full before doing anything else. It is the source of truth for every requirement below. This prompt sets the *process*, not the spec. The pipeline PRD (`magnification_images_prep_plan.md`) and the upload PRD (`upload_features_PRD.md`) still govern everything this feature does not change.

## Step 1 — Implementation plan
Create a spec-kit style implementation plan and write it to `plan/GAN_plan/gan_progress.md`.

- **Phases:** base the phase structure directly on PRD §12 (Phasing). Don't invent a different phase breakdown.
- **Tests:** base test coverage directly on PRD §11 (evaluation plan), the per-phase acceptance column of §12, and the edge-case table in §10. Treat every row of §10 as a required task, not optional polish.
- **Definition of done:** the §12 acceptance items, the goals in §2, and GAN-NFR1 / GAN-NFR2 ("no silent synthetic data", "no leakage") are what "complete" means. Use them as the plan's exit criteria.
- **File paths:** every step names the exact files it creates or edits (constitution CONST-AI-001).
- **Who does what:** mark every step that only the stakeholder can do. These are:
  - running jobs on OSC;
  - `harness reconcile-config`;
  - expert blind review;
  - anything outward-facing.

  They are not "done" until the stakeholder reports back.

## Step 2 — Implement the plan
Work through the plan phase by phase. For each step:
1. Implement it.
2. Run a verification loop and confirm the output matches expectations.
3. If it doesn't, debug and iterate before moving on — don't proceed on a failing or unverified step.
4. Record progress in `gan_progress.md`, and note every design decision made during implementation. This matters most where the PRD left a detail open:
   - exact alignment thresholds;
   - degradation-kernel family;
   - shard format;
   - loss weights changed from the defaults;
   - tile and overlap sizes;
   - JSON field names of the new routes, sidecars and model cards;
   - exact UI wording.

**Never report a training or evaluation number that did not come from a real run.** Local CPU smoke runs (tiny models, a few steps) prove the code works, not the model quality. Label them as smoke runs.

## Backend work
Before implementing any backend logic, write its execution scripts or tests first (TDD: a failing test observed by a bare `pytest` run, then the code). Run them after every significant change, not just at the end of a phase. This applies especially to:

- **pair selection** from `export_dataset` output: accepted, not stale, not padded, not `low_correlation`; every exclusion listed with a reason (GAN-FR2, GAN-FR4);
- **alignment refinement**: recovers a known synthetic shift and scale to sub-pixel accuracy; LR is never resampled; rejection thresholds (GAN-FR3);
- **leave-one-specimen-out splits and leakage**: no test-specimen pixel in training, normalisation or degradation calibration (GAN-FR6, GAN-FR11, GAN-NFR2);
- **degradation calibration**: recovers a known kernel and noise level on synthetic data (GAN-FR11);
- **the 3→1-channel weight adapter**: parity with the RGB model's luminance (GAN-FR22);
- **tiled inference**: tiled output equals whole-image output within tolerance; no seams; bounded memory (GAN-FR48);
- **checkpoint/resume**: atomic writes, resume after a simulated kill gives the same next step, a corrupted checkpoint is skipped (GAN-FR26);
- **model cards**: a missing card or a hash mismatch means the model is not listed (GAN-FR29);
- **the generated store**: outside the data root; ids confined; never discovered by `discovery.py` (GAN-FR40, GAN-NFR1);
- **import conversion**: RGB/RGBA/16-bit converted with a recorded warning, everything else refused as uploads are (GAN-FR41);
- **the single-job rule, cancel, and atomic output** (GAN-FR45).

Real-data checks run only on scratch copies, never on the live `output/` / `reviews/`, and never in place on the read-only backup at `~/magnisynth-backups/20261117-114924/`. Never download CAMELYON17 or other multi-GB datasets locally. Tests use small synthetic stand-ins; the real downloads run on OSC.

## Frontend / full-stack work
Use the Playwright MCP server for any frontend or full-stack change. Actually look at what's rendering — don't infer correctness from the code alone. This matters in particular for:

- **the Generate page**: import (pick or upload), magnification default, conversion warning, target/model choice, the FOV box (exact size, clamped, numeric fields in sync), progress and Cancel (GAN-FR41–45);
- **the side-by-side viewer**: synchronised zoom/pan, the always-visible "GAN-generated" badge, the optional real capture (GAN-FR46);
- **downloads**: burned-in label on by default, the clean variant, `GAN_` names, embedded metadata (GAN-FR47);
- **the per-object generation history**: view, download, delete to trash (GAN-FR47);
- **"Generation not installed"** when PyTorch or the models are missing, and the routes being absent in hosted mode (GAN-FR49, GAN-FR50);
- **the 360 px layout**.

Server-supplied text (file names, model names, warnings) must render via `textContent`, never `innerHTML`.

## Harness-os pipeline
Use the harness-os MCP server and follow its pipeline for every unit of work: Constitution → Specification → Test Suite → Generate Code → Code Review. Don't skip stages or generate code before its Test Suite stage exists. Gate mechanics from the earlier progress logs apply:

- run tests as a bare `pytest …`: no `cd &&` prefix, no pipe;
- call `workflow_status` right after RED is observed;
- reset the cwd with a standalone `cd` after publishing any Artifact.

`magnigan/**/*.py` must be added to `gatedGlobs` in `.claude/harness.config.json` (Phase 0). That changes a checksummed file (CONST-CORE-004), so the stakeholder must run `harness reconcile-config` right after. Ask for it and wait; do not work around it.

## Code review
During the Code Review stage, review the uncommitted changes against both the plan (`gan_progress.md`) and the PRD (`gan_magnification_PRD.md`) with the discipline of an experienced QA/QC engineer. Explicitly check correctness, performance and security before considering the step done — don't just check that it runs. For ML code, correctness includes:

- train/test leakage;
- the HR/LR scale factor and coordinate pairing (off-by-one between LR (x, y) and HR (s·x, s·y));
- the dtype and value range (uint8 ↔ float [0, 1]) on every boundary;
- determinism under the recorded seed.

For security, use these as needed:
- **SAST:** `bandit` over `magniprep/` and `magnigan/`.
- **SCA:** `pip-audit` over `requirements*.txt`, including `requirements-gan.txt`. Run both with `uvx` so they never become project dependencies.
- **Unsafe deserialisation:** every `torch.load` uses `weights_only=True`, and every checkpoint is verified against its model-card SHA-256 before loading. Pickled weights from the internet are code.
- **Fuzzing:** property-based tests (Hypothesis) on the FOV-box parser, generation/import ids, the import request parser, and the conversion path.
- **DAST:** a scripted probe of a running scratch server for the new routes. Cover:
  - path traversal in ids;
  - oversized, stalled and wrong-`Content-Type` imports;
  - a foreign `Origin`;
  - hosted mode returning 403 for every `/api/generate/*` route;
  - the 409 on a second concurrent job.

## Don't miss these — easy to under-implement in this spec
- **GAN-NFR1:** generated images never enter the data root, a manifest, the review queue, labels or `export_dataset`. Test that `discovery.py` and `export_dataset` never see anything under `generated/`, even when a file there contains "10x" in its name.
- **GAN-NFR2 leakage includes calibration and normalisation**, not just the training patches.
- **The LR is never resampled in the training data.** HR is warped onto the native LR grid (R2).
- **Optional dependency (GAN-FR49):** the existing suite passes with PyTorch **uninstalled**, and `requirements.txt` / `deploy/Dockerfile` do not change. Check it in a clean venv at least once per phase that touches the app.
- **Hosted mode:** every `/api/generate/*` route is in `HOSTED_DISABLED_PATHS` (GAN-FR50).
- **Synthetic marking is three-layered:** visible badge and burned-in label (default on), embedded metadata, and `GAN_` file names, plus `"synthetic": true` in every sidecar (GAN-FR47).
- **×4 chain mode** keeps and records the intermediate ×2 image (§10).
- **5x→10x has only 8 clean pairs;** report its metrics separately with the small-n warning. Never pool them away silently.
- **Checkpoint on SIGTERM/SIGUSR1** before the SLURM limit, and chain jobs with `--dependency=afterany` (GAN-FR26, GAN-FR56).
- **Storage budget (GAN-FR59):** slides are processed one at a time and deleted; the default plan is ≤ 200 GB and fits the 500 GB home directory.
- **Licences (GAN-FR60):** results will be published. A source with unclear terms stays out of the published recipe. Keep the BibTeX in `data_sources.md`.
- **Model card hash check before load** (GAN-FR29), and `weights_only=True` everywhere.
- **No fabricated results:** training, evaluation and blind-review numbers come only from the stakeholder's real OSC runs and raters.
- **Docs:** `osc_runbook.md`, `data_sources.md`, a pointer in the main progress log, and `.gitignore` / `.dockerignore` entries for `generated/` and `models/`.
- **Outward-facing steps:** pushing the branch, opening PRs, anything on Fly. Get explicit stakeholder go-ahead first.

Update `gan_progress.md` as you go. It should always reflect current, accurate status, not just a snapshot from when the plan was created.
