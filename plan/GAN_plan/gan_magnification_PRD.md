# GAN Magnification Synthesis (MagniGAN) — PRD

**Status:** Ready for implementation approval (2026-11-17). Four rounds of structured Q&A are answered (§13.1, §14). The OSC project is PJS0401. The only item still open is its storage quota (§14), which Phase 0 measures; the design fits in 500 GB regardless (GAN-FR59).
**Author:** Claude Code, with the stakeholder (Duy Le), after a repository review, a survey of public datasets, and a pull of the live review data from the Fly volume.
**Scope:** Train a GAN that generates a higher-magnification brightfield image from a lower-magnification one (5x→10x, 10x→20x, 5x→20x). Pre-train it on outside data, then fine-tune it on MagniSynth's registered pairs. Expose it in the existing review app as an **Import → View → Generate** page.
**Related documents:** [magnification_images_prep_plan.md](../magnification_images_prep_plan/magnification_images_prep_plan.md) (pipeline PRD, which produces the training pairs), [upload_features_PRD.md](../magnification_images_prep_plan/upload_features_PRD.md) (object folders and uploads, reused by the Import step), [hosting_runbook.md](../hosting_runbook.md) (Fly.io).

Section 13 separates three kinds of input: **stakeholder decisions**, **repository and external facts**, and **the author's recommendations**, which the stakeholder can veto. Nothing is assumed silently.

---

## 1. Problem

The pipeline PRD was written as the data-preparation stage for "a future magnification-synthesis ML model" ([prep plan](../magnification_images_prep_plan/magnification_images_prep_plan.md) header; registration handoff §1 and §18). That stage is now finished:
- The pipeline registers each high-mag image inside its low-mag parent and writes a native-resolution crop.
- Humans have reviewed the results.
- `magniprep.export_dataset` can package the pairs.

The model itself does not exist yet. The supervising professor has asked for a **GAN**.

The obstacle is data. Every pair comes from **two specimens**: a honeybee worker leg and a Hydrilla verticillata leaf. Each has a single 5x frame. Training a GAN only on those pairs would memorise those two specimens. The stakeholder's teammates are capturing more specimens, but slowly. The plan is therefore to **pre-train on outside data, then fine-tune on our pairs**.

## 2. Goals and non-goals

### Goals
1. A **×2 generator** (one model for both 5x→10x and 10x→20x) and a **direct ×4 generator** (5x→20x). Also evaluate **×4 by applying the ×2 model twice**, and compare it with direct ×4.
2. A **layered pre-training** pipeline:
   - start from public Real-ESRGAN weights;
   - then train on synthetic pairs made from brightfield histology slides;
   - optionally add real optical-zoom photo pairs;
   - then fine-tune on MagniSynth pairs.
3. An **honest evaluation**:
   - train on one specimen and test on the other ("leave one specimen out");
   - compare against baselines;
   - run a blind expert visual review.
4. **Training on the Ohio Supercomputer Center (OSC)** via SLURM job scripts. Training must resume from checkpoints and must not need a GPU on the stakeholder's own machine.
5. A **Generate page** in the existing local review app:
   - import a low-mag image or pick one from an object;
   - view it;
   - drag a box the size of a real high-mag field of view;
   - click Generate;
   - compare input, bicubic and GAN output side by side;
   - download the result;
   - find the result again later, grouped by object.
6. Every generated image is **unmistakably marked as synthetic**.
7. The design leaves room for **20x→40x** once 40x data exists. Nothing is hard-coded to 5/10/20.

### Non-goals
- Any non-GAN generator (diffusion, flow models, and so on). The stakeholder requires a GAN. Non-GAN models appear only as **evaluation baselines**: bicubic, Lanczos, and the same network trained without the adversarial loss.
- Generating on the hosted Fly app. Fly has no GPU, and the page is local only (§13.1 item 7). The design keeps the inference backend swappable so a GPU host can be added later (GAN-NFR7).
- Generating the **whole** low-mag image at the target magnification. The user always picks a region the size of one high-mag field of view (§13.1 item 8).
- Using generated images as input to registration, review, labels or `export_dataset`. Generated images never enter the data root (GAN-FR40).
- Fixed numeric quality targets. Success means beating the baselines plus the blind expert review (§13.1 item 11).
- Colour (RGB) models. All MagniSynth data is 8-bit grayscale (§4).
- Multi-GPU (DDP) training. One A100 or H100 is enough for these model sizes (§13.3 R6).

## 3. Users

| User | Where | Needs |
|---|---|---|
| **Owner / researcher** (Duy Le) | Local machine, OSC | Export the data, run training jobs, read the evaluation reports, use the Generate page. |
| **Professor / domain expert** | Report, blind-review kit, a demo of the local app | Judge whether the generated images are plausible and useful. |
| **Teammates capturing specimens** | Review app (local or hosted) | Add new specimens through the existing upload flow. The pipeline turns them into more fine-tuning pairs, and training is simply re-run (GAN-FR8). |

## 4. Current state (repository evidence)

- **Images.** All levels are 8-bit single-channel at 5120×3840 (`imaging.load_grayscale`; checked on the sample files). Formats are `.bmp .tif .tiff .jpg .jpeg .png`.
- **Geometry.** Scale = low/high. A 5x→10x or 10x→20x crop is 2560×1920 and maps onto a 5120×3840 high-mag image, so it is exactly ×2. A 5x→20x crop is 1280×960, so it is exactly ×4. Crops are native pixel slices with no resampling (`cropper.py`, plan FR5).
- **Registration accuracy is limited.**
  - Matching is translation-only, with **no sub-pixel refinement**. The progress doc (Unit C) says this was deliberately not implemented.
  - The confidence ratio **does not separate correct matches from wrong ones** on real data.
  - Human review is therefore the only trustworthy filter.
  - Manual anchors (Units H and Q) are human clicks or drags, so they carry a few pixels of error.
- **Padded crops.** Out-of-frame and out-of-bounds pairs get crops padded with 255 (Unit U). The manifest marks them with `intended_box`, and `export_dataset` marks them with `is_padded`.
- **Live review data.** It was pulled from the Fly volume on 2026-11-17 with `plan/backup_fly.sh` into `~/magnisynth-backups/20261117-114924/`:

  | | |
  |---|---|
  | Decision lines | 247 |
  | Manifests | 6 (2 objects × 3 level pairs) |
  | Crops | 143 |
  | Size of `output/` | 452 MB |

  Clean pairs (latest decision `accept`, `reviewed_run_id` equal to the record's `run_id`, not padded):

  | Transition | Scale | Honeybee | Hydrilla | Total |
  |---|---|---|---|---|
  | 5x→10x | ×2 | 5 | 3 | **8** |
  | 10x→20x | ×2 | 31 | 9 | **40** |
  | 5x→20x | ×4 | 38 | 14 | **52** |

  **Totals:** ×2 has 48 pairs and ×4 has 52. Accepted padded pairs (14 in all) are excluded by default (GAN-FR4). The local `output/` folder in the repo is empty: results live on the volume and in the backup.
- **Export.** `python -m magniprep.export_dataset OUTPUT_ROOT INPUT_ROOT DECISIONS DEST --license X` already writes:
  - `raw/`
  - `crops/`
  - `pairs.jsonl`, with fields `pair_key, sample, low_mag, high_mag, scale, crop_path, crop_box, intended_box, is_padded, decision, reviewer_type, correlation, quality_flag`, and others
  - an HF-style `README.md`

  MagniGAN's data stage **builds on this export rather than re-reading manifests** (GAN-FR1).
- **App.** Standard-library `ThreadingHTTPServer`. HTML, CSS and JS are inline strings spliced into one page (`review_app.py`, `review_ui_setup.py`, `review_ui_object.py`). Security pieces it already has:
  - Host/Origin guards
  - a JSON-only body limit of 10 KB
  - streaming octet-stream uploads with header checks (`uploads.py`, `image_header.py`)
  - a `DecodeLimiter` that caps concurrent full decodes
  - a cache root and trash root that must sit outside the data root (`ensure_outside_data_root`)
  - a list of routes disabled in hosted mode (`hosted.HOSTED_DISABLED_PATHS`)
- **Discovery hazard.** `discovery.py` treats **any** image file under an object whose name contains `5x/10x/20x/40x` as a real capture. A generated "10x" image saved inside an object folder would silently become training data and registration input. Hence GAN-FR40.
- **Dependencies.** `requirements.txt` is CPU-only image tooling and builds the Fly Docker image. There is no PyTorch anywhere.
- **Local hardware.** WSL2, no NVIDIA GPU visible, 15 GB RAM, 8 cores.
- **Harness.** `.claude/harness.config.json` gates `magniprep/**/*.py` with spec prefix `MAGNI` and runs `pytest` for Python files. The new `magnigan/**/*.py` should be added to the gated globs in Phase 0.

## 5. Concepts

### 5.1 Transition and scale
A **transition** is `(from_mag, to_mag)`, for example `(5, 10)`. Its **scale** is `to/from`, an integer ≥2. A model is trained for one scale; a ×2 model serves every transition with scale 2. The supported transitions come from config: `{(5,10), (10,20), (5,20)}` today, with `(20,40)` reserved.

### 5.2 Field of view (FOV) box
For a transition of scale *s*, the high-mag camera frame (W×H = 5120×3840) covers a **(W/s)×(H/s)** box in the low-mag image:
- 2560×1920 for ×2;
- 1280×960 for ×4.

The Generate page always works on exactly one FOV box. The output is one camera-sized image, the same shape as a real capture.

### 5.3 Training pair and patch
- A **training pair** is (LR = the native low-mag crop, HR = the high-mag image), refined to sub-pixel alignment (GAN-FR3).
- A **patch** is an LR window at (x, y) of size p, matched to the HR window at (s·x, s·y) of size s·p.

### 5.4 Pre-training layers

| Layer | Source | Pair type | Purpose |
|---|---|---|---|
| **L0** | Public Real-ESRGAN weights (`RealESRGAN_x2plus`, `RealESRGAN_x4plus`) | — | Generic natural-image SR prior. Cheap. |
| **L1** | Brightfield H&E histology (CAMELYON17, CC0), converted to grayscale | **Synthetic**: HR = native level-0 patch; LR = HR degraded with blur, noise and resampling calibrated on our real pairs (GAN-FR11) | Microscopy texture and optics prior. |
| **L2** (optional) | RealSR / DRealSR | **Real** optical-zoom pairs (photos) | Real "different optics, same scene" degradation. Used in the ablation (§11). |
| **FT** | MagniSynth clean pairs | **Real** registered cross-objective pairs | The target domain. |

### 5.5 Generated artifact
A **generation** is one output image plus a JSON sidecar recording:
- what produced it: model id, checkpoint SHA-256, git commit;
- what it was made from: input SHA-256, object/image, FOV box, transition;
- when it was made.

The sidecar always includes `"synthetic": true`. Generations live in a **generated store** outside the data root (GAN-FR40).

## 6. Functional requirements

### 6.1 Training data from MagniSynth (`magnigan.data`)
- **GAN-FR1 — Export.** Take an `export_dataset` output folder and build a **training bundle**:
  - `bundle/pairs.jsonl`
  - `bundle/lr/`
  - `bundle/hr/`
  - `bundle/stats.json`

  Paths inside the bundle are relative, so the bundle can be copied to OSC as a single folder.
- **GAN-FR2 — Selection.** Include a pair only if:
  - its latest decision is `accept`;
  - the decision is not stale (`reviewed_run_id == run_id`, the same rule as `labels.collect_labels`);
  - `is_padded` is false;
  - `quality_flag` is not `low_correlation`.

  Every excluded pair is listed in `stats.json` with its reason. Nothing is dropped silently.
- **GAN-FR3 — Alignment refinement.** For each pair:
  1. Upscale LR to HR size with bicubic interpolation.
  2. Estimate the residual transform against HR with sub-pixel phase correlation, then ECC with a translation and small-scale model (scale clamped to ±2%; Unit M and the SIFT scale hypothesis suggest ~1% is possible).
  3. Warp the **HR** onto the LR grid. The LR is never resampled; it stays the native capture.
  4. Record the residual, the post-alignment NCC, and the estimated scale.

  Reject a pair if its post-alignment NCC or residual crosses a configured threshold (GAN-NFR6), and report it. Optionally, also refine each patch locally within ±k px.
- **GAN-FR4 — Padded pairs.** Excluded by default. Config can include their **unpadded part** only, with a mask, so padding is never learned.
- **GAN-FR5 — Intensity normalisation.** Per pair, match the HR's mean and standard deviation (or histogram) to the LR, so the model learns structure, not exposure differences between objectives. The mapping is stored, so evaluation can report results both with and without it.
- **GAN-FR6 — Splits.**
  - **Leave one specimen out:** fold A trains on Honeybee and tests on Hydrilla; fold B is the reverse.
  - **Validation** inside the training specimen comes from a held-out set of **whole pairs** chosen by spatial region, never patches of a training pair, to avoid leakage.
  - A **final model** trains on all specimens, but only after the evaluation in §11.
  - Splits are deterministic and written to the bundle.
- **GAN-FR7 — Scales.** One bundle serves ×2, which takes 5→10 and 10→20 together, tagged by transition. A separate bundle serves ×4 (5→20). Bundle stats report pair and patch counts per transition and per specimen.
- **GAN-FR8 — Re-runnable.** When teammates add specimens, the steps are: pipeline → review → `export_dataset` → bundle → fine-tune. No code change is needed. New specimens automatically join the leave-one-specimen-out folds.

### 6.2 Pre-training data (`magnigan.pretrain_data`)
- **GAN-FR10 — Histology source (L1).**
  - Download a **configured subset** of CAMELYON17 whole-slide images from the AWS open-data bucket (no account needed). The default is a few tens of slides, not the full multi-TB set.
  - Tile level-0 regions into HR patches.
  - Drop background and blurry tiles (tissue fraction and Laplacian variance thresholds).
  - Convert to grayscale with luminance weighting.
  - Downloads are a **separate, resumable step** that caches to OSC project storage. OSC compute nodes have internet (§13.1 item 16), so it can run as a normal batch job. Later jobs read only the cache, so a re-run never downloads again.
- **GAN-FR11 — Calibrated degradation.**
  - Estimate the blur kernel and noise level of real 5x→10x and 10x→20x by least squares between each clean pair's aligned HR (downsampled) and its LR.
  - Synthetic LR = HR ⊛ randomly drawn kernel from the estimated family + noise + downsampling ×s, with Real-ESRGAN-style randomisation **around** the calibrated values (not its full camera/JPEG range).
  - Save the calibration as a versioned JSON, used both in training and in the report.
  - Calibration uses only the training specimen of each fold (GAN-NFR2).
- **GAN-FR12 — Real-zoom source (L2, optional).** Download RealSR and/or DRealSR and convert them to grayscale. Licence and terms are checked in Phase 0 (GAN-FR60).
- **GAN-FR13 — Sharded storage.** Pre-training patches go into shard files (for example `.npz` or WebDataset `.tar`) so a GPU node reads them fast. Each shard is checksummed and recorded in a manifest.

### 6.3 Model and training (`magnigan.models`, `magnigan.train`)
- **GAN-FR20 — Generator.** RRDBNet as in Real-ESRGAN (23 RRDB blocks, 64 features), with **single-channel input and output**.
  - The ×2 model uses pixel-unshuffle input, like `RealESRGAN_x2plus`.
  - A configured smaller variant (for example 6 blocks, or SRVGGNetCompact) serves as the "fast" CPU model (GAN-NFR3). It is trained with the same GAN recipe.
- **GAN-FR21 — Discriminator.** U-Net discriminator with spectral normalisation, as in Real-ESRGAN.
- **GAN-FR22 — Loading public weights (L0).** Load the official 3-channel weights into the 1-channel network:
  - the first convolution's weights are summed over the input channels;
  - the last convolution's are averaged over the output channels.

  Verify on a grayscale test image that the adapted model matches the RGB model's luminance output within tolerance.
- **GAN-FR23 — Losses.**
  - **Pixel:** L1.
  - **Perceptual:** VGG19 features, with the gray channel replicated to 3.
  - **Adversarial:** as in Real-ESRGAN.
  - **Default weights:** 1 / 1 / 0.1.
  - **Misalignment-tolerant option:** contextual/CoBi loss (*Zoom to Learn*), usable instead of or alongside L1 for FT, and ablated (§11).
- **GAN-FR24 — Stages.** Each stage is a config file:
  1. **PSNR stage:** L1 only, the "Net" model.
  2. **GAN stage:** initialised from stage 1.
  3. **Fine-tune:** lower learning rate, EMA of generator weights, optional freezing of the first N blocks.
- **GAN-FR25 — Augmentation (FT).** Flips, 90° rotations, small brightness/contrast/gamma jitter. **No** geometric warps that would break the pairing.
- **GAN-FR26 — Checkpoint and resume.**
  - Save generator, discriminator, EMA, optimisers, schedulers, AMP scaler, RNG states, step and config every N steps, and when SIGTERM/SIGUSR1 arrives before the SLURM time limit.
  - `--resume auto` continues from the newest valid checkpoint.
  - Checkpoints are written atomically (temp file + `os.replace`).
- **GAN-FR27 — Logging.** Scalars (losses, learning rate, validation metrics) go to CSV/JSONL, plus TensorBoard. Fixed validation crops are saved as image grids every N steps.
- **GAN-FR28 — Reproducibility.** Seeds are set for Python, NumPy and Torch. Every run directory records its config, git commit, pip freeze, GPU name, and data bundle checksum.
- **GAN-FR29 — Model card.** Every exported model writes `model_card.json`:
  - scale and transitions
  - architecture
  - training layers used (L0/L1/L2/FT)
  - fold
  - evaluation metrics
  - commit
  - checkpoint SHA-256
  - `"intended_use": "research; generated images are synthetic"`

  The app reads only models that have a card.

### 6.4 Evaluation (`magnigan.evaluate`)
- **GAN-FR30 — Methods compared.** Every method runs on the held-out specimen of each fold:
  1. bicubic
  2. Lanczos
  3. L0 only (public weights, no training)
  4. L0 + FT without the GAN loss (the "Net" model)
  5. L0 + FT with GAN
  6. L0 + L1 + FT with GAN
  7. (optional) L0 + L1 + L2 + FT with GAN
  8. ×4 only: direct ×4, compared with ×2 applied twice
- **GAN-FR31 — Metrics.**
  - PSNR and SSIM, computed after allowing a ±2 px shift so that residual misalignment is not punished.
  - LPIPS.
  - FID/KID over patches.
  - Optional per-pair NCC to the real HR.

  Every metric is reported per transition, per fold, and as the mean across folds, with per-pair values in CSV.
- **GAN-FR32 — Success criteria** (§13.1 item 11). On the held-out specimen, the GAN model must **beat bicubic and the no-GAN model on LPIPS and FID/KID** without a large PSNR/SSIM loss against the no-GAN model. "Large" is defined in the report, not ahead of time.
- **GAN-FR33 — Blind expert review kit.**
  - Build a self-contained folder: randomised real/generated pairs from the held-out specimen, an `index.html` showing two images per trial ("which is the real 10x?" plus an optional 1–5 realism score), and a separate answer key.
  - Answers are entered into a CSV template.
  - `magnigan.evaluate review-score` computes accuracy (50% means indistinguishable) and confidence intervals.
- **GAN-FR34 — Report.** `magnigan.evaluate report` writes one Markdown and HTML report containing:
  - the metrics tables
  - the ablation (§11)
  - fixed visual comparison grids
  - failure cases (largest errors)
  - the degradation calibration
  - training curves
  - the blind-review result

### 6.5 Generate page (local review app)
- **GAN-FR40 — Generated store.**
  - Generations and imported stand-alone inputs live under `<generated_root>`, a new `--generated-root` flag. The default is `generated/`, beside `output/`.
  - The folder **must be outside the data root**, checked with the existing `ensure_outside_data_root`.
  - Layout: `generated/<object-name or _imports>/<generation-id>/{input.json, output.tif, preview.png, bicubic.png, meta.json}`.
  - "Save into object folders" (§13.1 item 9) is met by **grouping by object name** in this parallel tree, never by writing inside the object folder (§4, discovery hazard).
- **GAN-FR41 — Import.** Two ways in:
  - **(a)** Pick an image of an existing object (any level below the highest supported target).
  - **(b)** Upload a stand-alone file to `_imports`, reusing the upload stack: streaming octet-stream, header check, 64 MiB / 50 MP limits, decode limiter.

  **Conversion with a warning** (§13.1 item 18). Inputs that are not 8-bit grayscale are converted, never refused:
  - **RGB/RGBA:** luminance (`cv2.cvtColor` BGR→GRAY, ITU-R BT.601 weights). Alpha is dropped.
  - **16-bit:** linear rescale of the image's own min–max range to 0–255.
  - **Other bit depths or multi-page files:** refused with 415, as today.

  The original file is kept unchanged as `input.<ext>`. The converted image is stored as `input_gray8.png` and is what the model sees. The page shows a visible warning naming the conversion (for example "Converted from RGB to grayscale: the model was trained on grayscale images"), and the conversion is recorded in `input.json` and in every generation's sidecar. Existing-object images (a) are always 8-bit gray already (the pipeline enforces it).

  The user states the input magnification. It defaults to the filename's magnification token (via `discovery.find_magnification_token`), and the user can change it.
- **GAN-FR42 — View.** The imported image appears in a zoomable viewer, reusing the full-resolution viewer and thumbnail endpoints where possible.
- **GAN-FR43 — Choose target and model.**
  - The user picks a target magnification. Only transitions that have at least one installed model are offered.
  - For ×4 the user picks **direct ×4** or **×2 twice**, if both exist.
  - The model list shows each model card's name, layers and held-out metrics.
- **GAN-FR44 — FOV box.**
  - A draggable box of exactly W/s × H/s low-mag pixels (§5.2) is overlaid on the image.
  - It is clamped inside the image, because the model never invents content beyond the captured field.
  - Numeric x/y fields are kept in sync with the drag.
- **GAN-FR45 — Generate.**
  - Clicking Generate starts a **background job**.
  - **Only one job runs at a time.** A second request gets 409 with the running job's id.
  - The page polls the job status for progress (tiles done / total, elapsed time, estimated time left) and offers **Cancel**.
  - The job reads the region, runs tiled inference (GAN-FR48), and writes the output, preview, bicubic image and sidecar atomically.
- **GAN-FR46 — Compare.**
  - Show the input region, bicubic ×s and the GAN output **side by side**, with synchronised zoom and pan.
  - Optionally show the real high-mag capture as well, when the input belongs to an object whose real high-mag image covers that box.
  - A **"GAN-generated"** badge is always visible on the GAN panel.
- **GAN-FR47 — Download and history.**
  - Download the output as 8-bit TIFF or PNG. **By default it carries a burned-in corner label** "GAN-generated · <model>" (§13.1 item 19). A "clean (metadata-marked)" variant is also offered as an explicit second choice.
  - Every file embeds synthetic-marking metadata: TIFF `ImageDescription` / PNG `tEXt` with model id and checkpoint hash.
  - File names start with `GAN_`.
  - Each object's page lists its past generations (thumbnail, model, box, date) with view, download and delete. Delete moves the item to trash, reusing `object_trash`.
- **GAN-FR48 — Tiled inference.**
  - Split the input into overlapping tiles (default 192 px LR with 24 px overlap).
  - Blend in output space with a cosine (Hann) window, so no seams appear.
  - Use the GPU automatically if present, else CPU with `torch.set_num_threads(cores)`.
  - Peak memory stays bounded by the tile size, not the image size.
- **GAN-FR49 — Optional dependency.**
  - The app imports `magnigan` lazily.
  - If PyTorch or `magnigan` is missing, or no model card is found, the Generate entry shows "Generation not installed" with setup instructions, and every `/api/generate/*` route returns 503.
  - Nothing else in the app changes, and the existing test suite passes without PyTorch.
- **GAN-FR50 — Local only.** All `/api/generate/*` routes and the Generate screen are added to the routes disabled in hosted mode (`hosted.HOSTED_DISABLED_PATHS`), because the Fly app has no GPU (§13.1 item 7).

### 6.6 OSC operations (`plan/GAN_plan/osc/`)
- **GAN-FR55 — Environment.** A script creates a conda or venv environment on OSC from `requirements-gan.txt`, using OSC's CUDA module. It prints the versions of Torch, CUDA and the GPU.

  It also prints the **storage picture**, because the quota is not yet known (§14):
  - `quota -s` (home, fixed at 500 GB and 1,000,000 files per user);
  - whether project space (`/fs/ess/PJS0401`) and scratch (`/fs/scratch/PJS0401`) exist and how full they are;
  - `OSCusage` for the project.

  It recommends where to put the cache, runs and checkpoints.
- **GAN-FR59 — Storage budget.** The default data plan must fit in **≤ 200 GB** in total, so it runs even if only the 500 GB home directory is available:
  - **Slides:** CAMELYON17 slides are processed **one at a time**: download → tile → write shards → delete the slide. Peak extra space is one slide (a few GB), not the dataset.
  - **L1 shards:** a target of ≤ 150 GB, set by a config cap on patch count.
  - **Checkpoints:** keep the last 3 plus the best per run. Each RRDB generator is about 70 MB.
  - **Bundles:** MagniSynth bundles are a few GB.

  File counts stay low (shards, not loose patches), to respect the 1,000,000-file home limit. If project or scratch space turns out to be larger, the caps are raised in config only.
- **GAN-FR56 — Job scripts.** SLURM `sbatch` templates for:
  - `download` (a CPU batch job; compute nodes have internet)
  - `prepare` (CPU)
  - `pretrain`
  - `finetune`
  - `evaluate`

  The stakeholder has access to **both Cardinal (H100) and Ascend (A100)** (§13.1 item 16), so each GPU template comes in two variants selected by a `CLUSTER=cardinal|ascend` setting. The settings are GPU request syntax, partition, CUDA module, and the default batch size for 94 GB vs 40/80 GB. The account is **`--account=PJS0401`** (§13.1 item 22), set once in a shared settings file. Other placeholders: wall time and paths. Jobs that resume chain themselves with `--dependency=afterany` until the configured step count is reached.
- **GAN-FR57 — Data movement.** A documented flow:
  1. The bundle and pre-training shards go to OSC scratch/project storage via `rsync` (or Globus).
  2. Trained `model_card.json` + weights come back to the local `models/` folder (git-ignored).

  A checksum is verified at each end.
- **GAN-FR58 — Runbook.** `plan/GAN_plan/osc_runbook.md` gives the step-by-step commands, expected wall times, and how to read the logs and reports.

### 6.7 Licensing and provenance
- **GAN-FR60 — Licence check (Phase 0).** Record the licence and citation for every outside source in `plan/GAN_plan/data_sources.md`:
  - Real-ESRGAN code and weights
  - CAMELYON17 (CC0, confirmed in §13.2)
  - RealSR, DRealSR

  **Results will be published** (§13.1 item 17). So every source used for a published model or figure must allow publishing results and derived model weights with attribution. A source whose terms forbid that, or are unclear after Phase 0, is dropped from the published recipe (it may still be used in an unpublished ablation, labelled as such). `data_sources.md` also holds the BibTeX entry each source asks to be cited with, so the paper's references come from it.
- **GAN-FR61 — Provenance.** Every bundle, shard set, run and model card names its sources and their versions/checksums.

## 7. Non-functional requirements

### 7.1 Quality and honesty
- **GAN-NFR1 — No silent synthetic data.** Generated images never enter the data root, a manifest, the review queue, labels, or `export_dataset` (GAN-FR40). This is tested.
- **GAN-NFR2 — No leakage.** No patch of a test-specimen image is used in training, normalisation or calibration of the fold it is evaluated in. This is checked by an assertion in the evaluation code.

### 7.2 Performance
- **GAN-NFR3 — Local CPU generation** (§13.1 item 12).
  - **Target:** one ×2 output (5120×3840) in **≤ 5 min** with the full model on the stakeholder's 8-core machine.
  - **Fast model:** **≤ 1 min**.
  - Progress is shown throughout.
  - Measured timings go into the report. If the full model misses its target, the fast model is the default.
- **GAN-NFR4 — Memory.** Local generation peaks at ≤ 4 GB RAM by default (tile size is configurable).
- **GAN-NFR5 — Training.** One fine-tune run fits a single GPU with ≥ 40 GB and finishes within one 24-hour job, or resumes cleanly across jobs. Pre-training L1 is budgeted at ≤ 3 GPU-days (an estimate, to be confirmed in Phase 3).

### 7.3 Configuration
- **GAN-NFR6 — Explicit config.** Every tunable is explicit config, following plan NFR7 "no hidden defaults". This covers thresholds, patch sizes, loss weights, tile sizes and paths.
  - Training/evaluation config files are TOML, read with the standard-library `tomllib`, so no new parser dependency is needed.
  - App settings are a frozen dataclass, like `UploadConfig`.

### 7.4 Engineering
- **GAN-NFR7 — Swappable backend.** The app calls a `Generator` interface (`load(model_card)`, `run(region, progress, cancel)`). Moving to a GPU host later (§13.1 item 12) is a new implementation of that interface, not an app rewrite.
- **GAN-NFR8 — Isolation.**
  - All GAN code lives in a new package `magnigan/`.
  - Heavy dependencies go in `requirements-gan.txt` (torch, torchvision, lpips, and so on), pinned.
  - `requirements.txt` and the Fly Docker image do **not** change (§13.1 item 13).
  - `magniprep` must not import `magnigan` at module import time.
- **GAN-NFR9 — Tests.**
  - Unit tests for alignment refinement, patch pairing, splits/leakage, degradation calibration, the weight adapter, tiling and blending (seam test), and model-card validation.
  - Tests that need PyTorch use `pytest.importorskip("torch")` and run on CPU with tiny models.
  - App tests cover the generate routes in both states (installed or not), hosted-mode refusal, the outside-data-root check, and the single-job rule.
- **GAN-NFR10 — Conventions.** Follow the existing ones:
  - frozen dataclasses
  - logic kept out of the HTTP layer (a new `generate_routes.py`, like `object_routes.py`)
  - `textContent`-only rendering
  - atomic writes
  - comments citing GAN-FR IDs
  - one commit per phase on a feature branch

## 8. Interface (HTTP, local app only)

| Method | Path | Body / query | Response |
|---|---|---|---|
| GET | `/api/generate/models` | — | `[{model_id, scale, transitions, layers, metrics, fast}]`, or 503 if not installed |
| POST | `/api/generate/import` | octet-stream; query `filename`, `mag` | 201 `{import_id, width, height, mag}` (same validation as `/api/upload`) |
| POST | `/api/generate/start` | JSON `{source: {object, path} \| {import_id}, from_mag, to_mag, model_id, mode: "direct"\|"chain", box: {x, y}}` | 202 `{job_id}`; 409 if busy; 400 if the box is invalid |
| GET | `/api/generate/status` | `?job_id=` | `{state, tiles_done, tiles_total, elapsed_s, eta_s, error?}` |
| POST | `/api/generate/cancel` | JSON `{job_id}` | `{ok}` |
| GET | `/api/generate/list` | `?object=` (or `_imports`) | list of generations |
| GET | `/images/generated` | `?id=&kind=output\|preview\|bicubic\|input&width=/full=` | JPEG view (same width rules as `/images/raw`) |
| GET | `/api/generate/download` | `?id=&format=tif\|png&clean=0\|1` | attachment |
| POST | `/api/generate/delete` | JSON `{id}` | `{ok}` (moves the item to trash) |

All routes:
- keep the Host/Origin guards and the JSON 10 KB limit (imports use octet-stream, as `/api/upload` does);
- use the `DecodeLimiter` for full decodes;
- refuse ids that do not resolve inside `generated_root`.

## 9. Storage layout

```
<project>/
  output/  reviews/  cache/  trash/        (existing)
  generated/                                (new, outside the data root, git-ignored)
    <object name>/<generation-id>/{input.json, output.tif, preview.png, bicubic.png, meta.json}
    _imports/<import-id>/{input.<ext>, input.json}
  models/                                   (new, git-ignored)
    <model-id>/{generator_ema.pt, model_card.json}
magnigan/                                   (new package)
  data.py  align.py  pretrain_data.py  degrade.py  models/  losses.py  train.py
  evaluate.py  infer.py  tiling.py  model_card.py  config/*.toml
plan/GAN_plan/
  gan_magnification_PRD.md (this)  gan_progress.md  data_sources.md  osc_runbook.md  osc/*.sbatch
requirements-gan.txt
```

On OSC, bundles, shards, runs and checkpoints live under the project's scratch or project directory (paths come from config).

## 10. Edge cases

| Case | Behaviour |
|---|---|
| A pair whose alignment refinement fails or exceeds the residual threshold | Excluded and listed in `stats.json` with metrics (GAN-FR3). |
| A transition with too few clean pairs (5x→10x has 8) | Still trained jointly in the ×2 model. Evaluation reports its own metrics and warns when n < 10. |
| Only one specimen has pairs for a transition | Leave-one-specimen-out cannot run for it. The report states this rather than falling back to a random split. |
| Imported image is RGB/RGBA or 16-bit | Converted to 8-bit gray with a visible warning; original kept; conversion recorded (GAN-FR41). |
| Imported image is too big, not an image, or another bit depth / multi-page | 413/400/415 with the same messages as uploads. |
| Imported image is smaller than one FOV box | Generate is disabled, with an explanation. |
| Input magnification has no installed model for any target | The target list is empty: "no model for 5x→…". |
| User chooses ×4 "chain" | The 1280×960 box goes through the ×2 model to 2560×1920, then through the ×2 model again to 5120×3840. The intermediate image is kept, and the sidecar records both steps. |
| Job cancelled or app stopped mid-job | Partial output is discarded (only `os.replace` makes it visible). The temp file is removed on the next maintenance pass. |
| Two browser tabs press Generate | The second gets 409 with the running job id, and the page attaches to it. |
| The model card is missing or its hash doesn't match the weights | The model is not listed. The reason is logged to stderr. |
| OSC job hits its time limit | Checkpoint on signal, then automatic resubmit via dependency (GAN-FR26/56). |
| Corrupted or partial checkpoint | `--resume auto` skips it and uses the previous valid one (validated by a load check and a size/hash sidecar). |
| New specimen added later | Re-export → new bundle → folds now include it (GAN-FR8). Old model cards keep their fold definitions. |
| 40x data arrives | Add `(20,40)` to the configured transitions. It is ×2, so the ×2 model can be fine-tuned on it with no code change. |

## 11. Acceptance criteria and evaluation plan

**Ablation** (evidence that outside data helps). For each fold and transition, report GAN-FR31 metrics for methods 3–7 of GAN-FR30.

The pre-training hypothesis is **supported** if L0+L1+FT beats L0+FT on LPIPS and FID/KID in both folds. Otherwise the report says so plainly, and L1 is dropped from the final recipe.

Per-phase acceptance is listed in §12.

## 12. Phasing (by dependency)

Each phase ends with tests passing and one commit on `feature/gan`.

| Phase | Content | Acceptance |
|---|---|---|
| **0. Groundwork** | `requirements-gan.txt`; `data_sources.md` (licences, GAN-FR60); OSC environment script; harness gate for `magnigan/`; check whether the Rivenson brightfield 40×→100× data can be downloaded; record the exact OSC cluster/GPU/account | Environment builds on OSC; licences recorded; `pytest` still green without torch |
| **1. MagniSynth bundle** | GAN-FR1–8: build on `export_dataset`, alignment refinement, normalisation, splits, stats | Bundle built from the 2026-11-17 backup; `stats.json` shows per-transition and per-specimen counts and alignment residuals; leakage tests pass |
| **2. Model core and baselines (CPU)** | GAN-FR20–23, 48 (tiling), weight adapter, bicubic/Lanczos/L0 evaluation (GAN-FR30 methods 1–3, GAN-FR31) | Adapter parity test; seam-free tiling test; first baseline report on our pairs |
| **3. Pre-training data** | GAN-FR10–13 (L1, optional L2), degradation calibration | Calibration JSON; sharded L1 set on OSC; visual check: synthetic LR resembles real LR (shown in the report) |
| **4. Training on OSC** | GAN-FR24–29, 55–58; the stakeholder runs the jobs | Checkpoint/resume tested by killing a job; model cards produced for ×2 and ×4 in both folds |
| **5. Evaluation and report** | GAN-FR30–34, ablation (§11), ×4 direct vs chain | Report + blind-review kit delivered; success criteria (GAN-FR32) evaluated |
| **6. Generate page** | GAN-FR40–50, §8 | All §8 routes tested; works without torch (503); hosted refusal; CPU timing measured against GAN-NFR3 |
| **7. Final model** | Train on all specimens with the chosen recipe; install in `models/` | Model card complete; demo on a stand-alone imported image |

Phase 6 depends only on Phase 2 (any model card works, even L0 alone), so it can run in parallel with Phases 3–5.

## 13. Decisions

### 13.1 Stakeholder decisions (Q&A, 2026-11-17)
1. **GAN is required** (professor's direction). Non-GAN models are baselines only.
2. **Pre-training on outside data, then fine-tuning on ours.** Teammates add specimens slowly.
3. **Transitions:** a ×2 model (5→10 + 10→20), direct ×4 (5→20), ×4 by chaining ×2 twice, and 40x later.
4. **Architecture:** Real-ESRGAN.
5. **Pre-training:** layered (L0 → L1 → optional L2 → FT).
6. **Deliverable:** a page in the app, not a CLI: import a low-mag image → view it → Generate → generated high-mag image.
7. **Hosting:** a new page in the existing app, **local**.
8. **Output scope:** the user picks a region (one high-mag FOV).
9. **Generated images:** marked as synthetic, side-by-side viewer, downloadable, saved per object.
10. **Compute:** OSC GPUs. The stakeholder recalls "A100 or A80, about 100 GB VRAM", which matches **Cardinal (H100 94 GB)**; Ascend has A100 40/80 GB (§13.2). The stakeholder will clone the repo on OSC once the code is ready.
11. **Success:** beat the baselines, plus blind expert visual review.
12. **Local inference:** design for CPU now. A GPU host may come later if the project is approved and funded.
13. **Code layout:** new `magnigan/` package with separate requirements.
14. **No fixed deadline;** plan in phases, quality first.
15. **Data:** pull the current results from the Fly volume. Done 2026-11-17 via `plan/backup_fly.sh` (§4). The raw-image copy of one uploaded object, "test", failed; it is not needed for training.

Follow-up round (2026-11-17, answers to the first draft's §14):

16. **OSC access:** both **Cardinal (H100)** and **Ascend (A100)**. Compute nodes **have internet**.
17. **Results will be published.** Licences must allow publication (GAN-FR60).
18. **Non-gray imports:** convert to 8-bit gray **with a warning** (GAN-FR41).
19. **Downloads:** burned-in "GAN-generated" label **on by default** (GAN-FR47).
20. **Blind review:** use the author's recommendation (§13.3 R11).
21. **Padded pairs:** **off**. The 14 accepted padded pairs are not used for training (GAN-FR4 stays at its default, and the config switch remains only for later experiments).
22. **OSC project code:** **PJS0401**. Storage quota unknown; the design fits in 500 GB (GAN-FR59), and Phase 0 measures the real quota (GAN-FR55).

### 13.2 Repository and external facts this design relies on
- Image format, sizes and FOV ratios (§4).
- Registration limits: no sub-pixel step, and confidence does not separate good from bad matches. Human accept is the filter.
- The discovery hazard for generated files inside the data root.
- `export_dataset` row schema, including `is_padded` and `quality_flag`.
- **OSC:**
  - Cardinal: GPU nodes with 4× H100 94 GB.
  - Ascend: A100 80 GB, with 40 GB nodes added later.
  - Both are SLURM; Cardinal has PBS compatibility disabled.
- **CAMELYON17:** CC0, in AWS open data `s3://camelyon-dataset`, readable with `--no-sign-request`.
- **Public datasets:** no public dataset of **real** brightfield cross-objective pairs at 5x/10x/20x was found. The closest real brightfield objective-to-objective set is Rivenson et al. 2017 (40×/0.95 NA → 100×/1.4 NA, lung tissue); whether it can be downloaded is unconfirmed (Phase 0). BioSR and SR-CACO-2 are fluorescence and are rejected as primary sources because the modality differs.
- **Library compatibility:** the `basicsr` package breaks against current torchvision (`functional_tensor` was removed). See §13.3 R1.

### 13.3 Author's recommendations (open to veto)
- **R1.** Re-implement RRDBNet, the U-Net discriminator and the training loop in `magnigan` (a few hundred lines) instead of depending on `basicsr`/`realesrgan`, which is unmaintained against current torchvision. Official weights are still loaded (GAN-FR22).
- **R2.** HR is warped onto the native LR grid, never the reverse (GAN-FR3), so the model's input statistics match what it sees at inference.
- **R3.** Use the CoBi/contextual loss as the FT option, chosen by the ablation rather than assumed.
- **R4.** Use leave-one-specimen-out as the only reported test split. Random patch splits are not reported, because they overstate quality.
- **R5.** Store generations in a parallel `generated/<object>/` tree, not inside object folders (GAN-FR40). This is how "save into object folders" is met safely.
- **R6.** Single-GPU training with AMP (bf16); no DDP.
- **R7.** Use TOML configs (standard-library `tomllib`) to avoid a YAML dependency.
- **R8.** Offer a fast model (GAN-FR20) so local CPU generation is usable from day one.
- **R9.** Downloads carry a burned-in "GAN-generated" label by default; a clean, metadata-marked copy is one click away. (Accepted, §13.1 item 19.)
- **R10.** Ask teammates to prioritise **new specimens** over more tiles of the existing two. Each new specimen improves generalisation more than any outside dataset.
- **R11.** Blind review design (accepted, §13.1 item 20):
  - **Raters:** at least **2**, the professor plus one other person familiar with microscopy, each working independently.
  - **Trials:** **40 per transition** (5x→10x, 10x→20x, 5x→20x direct), all from the held-out specimen of each fold. Each trial pairs a real capture with the final GAN model's output for the same field.
  - **Order:** left/right position and trial order randomised with a fixed seed per rater.
  - **Answers:** "which is real" plus a 1–5 realism score.
  - **Scoring:** accuracy with a 95% binomial confidence interval per rater and per transition, plus agreement between raters (Cohen's κ). An accuracy interval that includes 50% means the raters could not tell the images apart.
  - **Size limit:** 5x→10x has only 8 clean pairs, so its 40 trials reuse pairs through different sub-regions. The report states this.

## 14. Open questions

### Answered (2026-11-17)
| # | Question | Answer |
|---|---|---|
| 1 | OSC cluster and internet | Both Cardinal (H100) and Ascend (A100); compute nodes have internet (§13.1 item 16). |
| 2 | Will results be published? | Yes (§13.1 item 17, GAN-FR60). |
| 3 | RGB / 16-bit imports | Convert to 8-bit gray with a warning (GAN-FR41). |
| 4 | Burned-in label | On by default (GAN-FR47). |
| 5 | Blind review size | Author's recommendation: ≥2 raters, 40 trials per transition (R11). |
| 6 | Padded pairs | Off (GAN-FR4). |

### Still open (needed in Phase 0, not blocking)
1. **OSC storage quota** on project and scratch for PJS0401. Not blocking: the default plan fits in 200 GB (GAN-FR59), and the Phase 0 environment script reports the real numbers (GAN-FR55).
2. **Venue for publication** (journal, conference, thesis). Optional, but some venues have data or code availability rules worth knowing early.

## 15. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| **Hallucinated detail.** A GAN invents plausible structure that isn't in the specimen. | Misleading scientific images | Synthetic marking everywhere (GAN-FR47, NFR1); no-GAN baseline always shown; blind review; failure-case gallery in the report |
| **Overfitting to two specimens** | Poor generalisation | Pre-training layers; leave-one-specimen-out evaluation; strong augmentation; EMA; new specimens (R10) |
| **Pair misalignment** | Blurry or doubled output | Sub-pixel refinement and rejection (GAN-FR3); misalignment-tolerant loss (R3); shift-tolerant metrics |
| **Domain gap.** H&E histology in gray vs insect leg / plant leaf brightfield. | Pre-training may not transfer | Calibrated degradation (GAN-FR11); the ablation measures whether L1 helps and drops it if it doesn't |
| **Objective differences.** Depth of field, illumination and contrast differ between objectives. | The model learns exposure shifts | Intensity normalisation (GAN-FR5); reported with and without it |
| **Very few 5x→10x pairs (8)** | Weak evidence for that transition | Joint ×2 training with 10x→20x; per-transition reporting with a small-n warning |
| **CPU too slow locally** | Poor demo experience | Fast model (R8); tiling; GPU-host interface (GAN-NFR7) |
| **Library rot** (basicsr/torchvision) | Broken installs | Own implementation (R1); pinned `requirements-gan.txt` |
| **OSC queue waits and time limits** | Slow iteration | Checkpoint/resume plus job chaining; short PSNR-stage runs for quick checks |
| **Licence restrictions on outside data** (results will be published) | A pre-training layer cannot appear in the paper | Phase 0 licence audit (GAN-FR60); CAMELYON17 is CC0; any unclear source is kept out of the published recipe |
| **Grayscale conversion of imported colour/16-bit images** | Generated output looks wrong for inputs unlike the training data | Visible warning and recorded conversion (GAN-FR41); originals kept unchanged |
| **Data loss.** Review data lives on the Fly volume. | Bundle cannot be rebuilt | Bundles are built from a dated backup; keep running `plan/backup_fly.sh` |

## Sources

- Real-ESRGAN (code and weights): https://github.com/xinntao/Real-ESRGAN
- CAMELYON on AWS open data: https://registry.opendata.aws/camelyon/ · CAMELYON17 data page: https://camelyon17.grand-challenge.org/Data/
- RealSR: https://github.com/csjcai/RealSR · DRealSR: https://physics.paperswithcode.com/dataset/drealsr
- Zoom to Learn, Learn to Zoom (SR-RAW, CoBi loss): https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhang_Zoom_to_Learn_Learn_to_Zoom_CVPR_2019_paper.pdf
- Rivenson et al., Deep learning microscopy (Optica 2017), figshare collection: https://opticapublishing.figshare.com/collections/Deep_learning_microscopy/3917017
- OSC clusters: https://www.osc.edu/node/6414 (Cardinal) · https://www.osc.edu/node/6637 (Ascend)
- BioSR (fluorescence, rejected as primary source): https://figshare.com/articles/dataset/BioSR/13264793
