# Magnification Images Prep — Implementation Plan

**Status:** Approved for implementation after repository investigation and stakeholder Q&A (2026-09-17).
**Author:** Claude Code, in collaboration with Duy Le (kmktag904@gmail.com).
**Scope:** Automated data-preparation stage that produces cropped low-magnification ↔ high-magnification image pairs for a future (not-yet-built) magnification-synthesis ML model. This plan does **not** cover the ML model itself.

---

## 0. How This Plan Was Produced

This is a Spec-Kit-style plan. Before writing it, the repository (`MATLAB files/`, `magnification images/`) was inspected directly, and every architectural decision below was either (a) confirmed by repository evidence, (b) explicitly decided by the stakeholder in a structured Q&A, or (c) an author's recommendation explicitly flagged as such. Section 12 separates these three categories exhaustively. No behavior is silently assumed.

---

## 1. Problem Definition

### Current workflow

A single interactive MATLAB script (`MATLAB files/crop_images_from_point_v3 1 1.m`) lets an operator crop the region of a low-magnification image that corresponds to one high-magnification image, one pair at a time:

1. Operator picks a save folder and manually selects one low-mag file and one high-mag file via OS file dialogs.
2. Operator clicks one anchor point on the high-mag image, then clicks the same physical point on the low-mag image.
3. The script computes a crop box in the low-mag image from that single point correspondence and a hardcoded magnification ratio, and writes the crop plus a copy of the high-mag original to disk.
4. Nothing is recorded except the two output image files — no coordinates, no log, no linkage back to which pair was processed.

This does not scale: the project has (today) 15–41 high-mag images per low-mag image per sample, across two samples, with more samples expected. Every image pair requires a human to sit at MATLAB, manually locate and click two points, per pair, with zero persisted record of what was done.

### Desired automated workflow

Given a sample's full collection of images across magnification levels (5x/10x/20x/40x), automatically:

1. Discover which images belong to which sample and magnification level, tolerating inconsistent real-world folder/file naming.
2. For every required magnification pair, **automatically locate** (no human click) the region of the lower-magnification image that corresponds to each higher-magnification image, using image-content registration.
3. Crop the lower-magnification image to that region at native (non-resampled) pixel resolution, matching the MATLAB reference's pixel-exact behavior.
4. Persist every result — coordinates, confidence, pass/fail status — in a machine-readable manifest, and flag anything the automated matcher is not confident about for human review rather than silently emitting a wrong crop.
5. Do this at the scale of many samples, unattended, in a single batch run.

### Relationship between magnification levels

Confirmed from repository evidence (see §2) and stakeholder answers:

- 5x, 10x, 20x, and (eventually) 40x images of the same sample are all captured at the **same fixed sensor resolution** (5120×3840 px in every example seen). Magnification does not change stored pixel dimensions — it changes the physical field of view captured at that pixel count, so pixel density scales linearly with magnification.
- The physical-space relationship between two magnification levels `low` and `high` is a pure **scale** (`ratio = low_mag / high_mag`, e.g. 20/40 = 0.5) plus a **translation** (where in the low-mag frame the high-mag capture sits). Per stakeholder confirmation, there is **no rotation/skew** between captures at different magnifications, and the nominal magnification ratio is **trusted as exact**, not solved for.
- Correspondence between individual images at adjacent levels (e.g. *which* 10x image sits inside *which* region of the one 5x image) is **not encoded anywhere** — not in filenames, not in embedded metadata (verified: TIFF EXIF contains only camera model, exposure time, capture datetime, and a unique-ID hash; no stage X/Y coordinates exist in any file). It must be recovered from image content.
- Capture order (recoverable from ascending TIFF `DateTimeOriginal` timestamps, which was verified to match ascending filename numbers exactly on both samples' 20x sets) reflects a **simple raster ("carriage-return") stage scan**, per stakeholder confirmation — not serpentine, and not guaranteed complete (files can be missing, renamed, or excluded). This is usable only as a **soft** positional prior, never a hard constraint.

### Why the cropping step is required

The eventual ML model's training pairs are `(low-mag crop, high-mag image)`, where the crop must show *exactly* the same physical region as the high-mag image, at the low-mag image's native pixel density. Without correct cropping, training pairs would be spatially misaligned and the model would learn nothing useful. This stage exists purely to produce those aligned pairs at scale, without a human manually clicking through every one.

---

## 2. Existing System Analysis

### MATLAB script: `MATLAB files/crop_images_from_point_v3 1 1.m`

Single function, `select_anchor_script`, no other files, no dependencies beyond MATLAB's Image Processing Toolbox-free base functions (`imread`, `imwrite`, `ginput`, `uigetfile`, `uigetdir`).

**Inputs:** two image files selected interactively (`*.jpg;*.png;*.tif;*.bmp`), one designated the "zoomed-out" (low-mag, variable name `img20`) and one the "zoomed-in" (high-mag, `img40`). Variable and filename literals (`img20`, `img40`, `x20`, `x40`, hardcoded `scale = 20/40`) hardcode this to the 20x↔40x pair specifically — the script has never been run against any other pair in this codebase.

**Core formulas** (lines 77–98):
```matlab
scale = 20 / 40;                        % 0.5, hardcoded
[h40, w40, ~] = size(img40);
crop_w = round(w40 * scale);
crop_h = round(h40 * scale);
x_min = round(x20 - (x40 * scale));
y_min = round(y20 - (y40 * scale));
x_max = x_min + crop_w - 1;
y_max = y_min + crop_h - 1;
final_cropped20 = img20(y_min:y_max, x_min:x_max, :);
```
This is a single-point affine solve: the clicked anchor in the high-mag image, expressed in low-mag-equivalent coordinates (`x40*scale`, `y40*scale`), is forced to coincide with the clicked anchor in the low-mag image (`x20`, `y20`). The crop box is then the scaled high-mag frame footprint, positioned so that alignment holds. There is no averaging over multiple points, no rotation term, no independent x/y scale — one point and one scalar ratio fully determine the box.

**Magnification's effect on crop size/location:** crop size is exactly `high-mag image size × (low_mag/high_mag)`. Crop location is derived purely from the one clicked point pair; there is no other way to control it (no auto-detection, no grid assumption in code).

**Resizing/scaling:** none. `img20(y_min:y_max, x_min:x_max, :)` is a raw pixel-index slice. The crop is saved at its native (scaled-down) size — never resampled to match the high-mag image's pixel dimensions.

**Coordinate handling:** MATLAB uses 1-based, inclusive-range indexing, and `round()` is round-half-away-from-zero. `ginput` returns sub-pixel float coordinates in image-axes units at whatever the displayed figure's zoom level is.

**File association:** none automated — purely by what the operator manually picks in two sequential file dialogs each run. The script does not know or record which high-mag file was paired with which low-mag file beyond what's derivable from the output filename.

**Assumptions made by the script:**
- Two images capture the *same* physical sample region hierarchy at a known, exact magnification ratio.
- No rotation/skew between the two captures.
- The clicked anchor point is accurate (no correction for human click error — a single misclick fully determines the output).
- Both images are large enough, and the physical region shown by the high-mag image lies entirely within the low-mag image's field of view.

**Outputs:** two files per run, into a single operator-chosen folder: `{low_name}to{high_name}_cropped{low_ext}` (the crop, keeping the low-mag image's original extension) and `{high_name}_original{high_ext}` (an unmodified copy of the high-mag image). No manifest, log, or coordinate record of any kind is written.

**Edge cases / limitations found in the code:**
- If the computed crop box falls even partially outside the low-mag image bounds, the entire operation **aborts** with a warning dialog — no clamping, cropping-to-bounds, or partial output.
- No handling for missing files, duplicate filenames, unreadable images, or mismatched image formats.
- No batch capability whatsoever — every image pair requires a full manual run (file picks + two clicks).
- `persistent` variables (`last_save_path`, `last_path20`, `last_path40`) only cache the *starting directory* for the next file dialog, not the selected file itself — every run still requires manually reselecting both files even if reusing the same low-mag image across many high-mag images.

**Ambiguous / requiring interpretation:** the script's variable names (`img20`, `x40`, `scale = 20/40`) are literal, but the underlying algorithm — translate-and-scale from one anchor point, using an exact known magnification ratio, no rotation — generalizes cleanly to any two-level pair. This plan treats that generalization as the algorithmic *reference behavior* to preserve (coordinate math, rounding, boundary handling, output semantics), while replacing the *anchor acquisition* method (manual click → automatic registration), per stakeholder decision (§12).

---

## 3. Requirements

### Functional requirements

- FR1: Discover samples and their per-magnification image sets from a root directory, tolerating varying folder-naming conventions (e.g. `10x images/` vs `10x/`, low-mag file at sample root vs in a subfolder).
- FR2: For each requested magnification pair within a sample, automatically determine the region of the lower-magnification image that corresponds to each higher-magnification image — no manual click required.
- FR3: Support both adjacent pairs (5→10, 10→20, 20→40) and skip-level pairs (5→20, 5→40, 10→40), resolving skip-level pairs by **composing (chaining)** adjacent-level transforms where the intermediate level's image is available, falling back to direct registration as a cross-check or when an intermediate level is missing (§12, stakeholder-confirmed).
- FR4: Compute a confidence score for every automated match, using the ratio between the best correlation peak and the next-best peak outside a suppression radius (not raw peak score alone) — stakeholder-confirmed as the primary signal.
- FR5: Crop the lower-magnification image at the computed box, at native pixel size, using MATLAB-compatible rounding (round-half-away-from-zero) on the final integer crop box, even though the search step may use sub-pixel-accurate registration internally.
- FR6: When confidence is below a configurable threshold, or the computed crop box falls outside the low-mag image's bounds, **skip that pair and log it** for manual review — never emit a silent, low-confidence, or out-of-bounds crop into the output set.
- FR7: Write every result — matched, skipped, or failed — to a structured, machine-readable manifest per sample, including source file paths, computed coordinates, scale, confidence score, and status.
- FR8: Use capture order (derived from filename numbering, cross-checked against embedded capture timestamps where available) as a **soft** positional prior only — narrowing/ranking the search space, never overriding image-content evidence.
- FR9: Exclude images whose filenames carry a leading `!` marker (confirmed by stakeholder to denote rejected/retake captures) from processing, but record them explicitly as excluded in the manifest rather than silently dropping them.
- FR10: Treat the numeric suffix in a filename as a *hint*, not a unique key — confirmed duplicate-looking numbers (e.g. `20x_30.bpm.bmp` vs `20x_30.jpg`) can refer to genuinely different captures; uniqueness must be keyed on full file path/identity, not filename number.
- FR11: Run as an unattended, headless batch process across an arbitrary number of samples in one invocation — no interactive UI required for the automated path.
- FR12: Support 40x-involving pairs in the implementation now, even though no real 40x data exists yet in this repository, per stakeholder decision.

### Non-functional requirements

- NFR1 — **Reproducibility/Determinism:** identical inputs and configuration must always produce identical outputs and manifest entries (no non-seeded randomness in the matching pipeline).
- NFR2 — **Accuracy with an honest ceiling:** since no ground-truth MATLAB output exists in this repository to validate against, accuracy claims are bounded by what §9/§10's validation strategy can actually measure (synthetic ground truth + human spot-check) — this limitation must stay visible in tooling output (e.g. every manifest entry carries its confidence score), not hidden behind a false sense of certainty.
- NFR3 — **Performance at scale:** stakeholder expects eventual large-scale, many-sample datasets. Matching must use a coarse-to-fine (image-pyramid) search rather than brute-force full-resolution correlation, and must parallelize across independent image pairs.
- NFR4 — **Maintainability:** modules under ~400 lines, one clear responsibility each (§8), matching the general coding-style rules already in force for this environment.
- NFR5 — **Logging/observability:** every pipeline run produces a human-readable summary report (counts matched/skipped/failed, confidence distribution) in addition to the machine-readable manifest.
- NFR6 — **Input validation:** all discovered files are validated (readable, expected bit depth/channels, non-zero size) before being handed to the matcher; malformed input fails that item, not the whole run.
- NFR7 — **No hidden defaults:** every tunable (confidence threshold, pyramid levels, suppression radius, soft-prior weighting) is an explicit, documented configuration value — never a magic number buried in code.

---

## 4. Input / Output Specification

### Input directory structure

Confirmed tolerant discovery (per stakeholder decision, §12) — the two real samples already disagree on structure:

```
magnification images/
├── <Sample A>/
│   ├── 5x.bmp                      # low-mag image at sample root
│   ├── 10x images/                 # magnification folder, verbose name
│   │   ├── 10x_1.bmp
│   │   ├── 10x_!1.bmp              # "!" prefix → excluded (FR9)
│   │   └── ...
│   └── 20x images/
│       ├── 20x-1.tif
│       ├── 20x_30.jpg
│       └── ...
├── <Sample B>/
│   ├── 5x.tif
│   ├── 10x/                        # magnification folder, terse name
│   │   └── 10x-1.tif ...
│   └── 20x/
│       └── 20x-1.tif ...
```

Discovery must locate, per sample directory: the image(s) at each present magnification level, using fuzzy folder-name matching (any folder or root-level file whose name contains a supported magnification token: `5x`, `10x`, `20x`, `40x`) and accepting any of the observed extensions (`.bmp`, `.tif`/`.tiff`, `.jpg`/`.jpeg`, `.png`). A sample is any top-level directory under the input root containing at least one recognized magnification level.

### Supported magnifications

`5x`, `10x`, `20x`, `40x` — fixed set, extensible in config if new levels appear later.

### Expected file naming

No naming convention is *required* of input files beyond containing a recognizable magnification token; the pipeline must not assume numeric suffixes are unique or meaningful beyond use as a soft ordering hint (FR8, FR10).

### Image formats

Observed in repo: 8-bit single-channel (grayscale) BMP, TIFF (Deflate-compressed), and JPEG (baseline, 1 component). All sample images inspected are grayscale, 5120×3840. The pipeline must support all four formats listed above on input; 16-bit or multi-channel input is out of scope unless encountered (flag and fail loudly, do not silently downcast).

### Output directory structure (author's recommendation, stakeholder-approved as "new structured layout")

```
output/
└── <sample>/
    └── <low>x_to_<high>x/
        ├── manifest.json           # one record per attempted pair (see §7)
        ├── manifest_summary.csv    # flat table view of the same data, for quick inspection
        ├── crops/
        │   └── <high_stem>__crop_from_<low_stem>.<low_ext>
        └── review/                 # symlinks or copies of low-confidence/failed pairs' inputs, for human triage
```

### Output naming convention

`<high_stem>__crop_from_<low_stem>.<low_ext>` — keeps the low-mag image's native extension (matching MATLAB's behavior of preserving the low-mag format), and makes both source images identifiable from the crop's filename alone without needing the manifest. The original high-mag image is **not** copied (unlike MATLAB's `_original` output) — since the pipeline works from the existing dataset in place rather than a single operator-chosen destination folder, copying every unmodified high-mag file would multiply storage for no benefit; the manifest links each crop to its source high-mag path instead.

### Metadata generated alongside crops

Per-pair manifest record (JSON), see §7 for full schema: source paths, sample, magnification pair, computed crop box (pixel coordinates, low-mag frame), scale used, confidence score, registration method used (chained vs. direct), status (`matched` / `skipped_low_confidence` / `skipped_out_of_bounds` / `excluded_input` / `error`), and a free-text reason for any non-`matched` status.

---

## 5. Cropping / Registration Algorithm

### Step-by-step

1. **Discovery** (per §4): enumerate samples, magnification levels present, valid images (excluding `!`-prefixed files per FR9), and their capture order proxy (filename numeric hint, cross-checked against embedded TIFF `DateTimeOriginal` where present).

2. **Pair resolution**: for each sample, for each requested magnification pair `(low, high)`:
   - If `(low, high)` is adjacent, register directly (step 4).
   - If `(low, high)` is skip-level (e.g. 5→20), and the intermediate level (10x) image set is available for that sample, **chain**: register `high→intermediate` and `intermediate→low` (or the relevant sub-chain for 5→40 via 10x and 20x), then **compose the translations** (accounting for the compounding scale factors at each hop) into a single low-frame crop box for `high`. If any intermediate registration in the chain is itself low-confidence, propagate that (the chained result's confidence is bounded by the weakest link, not just multiplied blindly — document the exact combination rule as a tunable in config, default: minimum of hop confidences).
   - If the intermediate level is missing for that sample, fall back to **direct** registration at the full skip-level ratio (e.g. 0.125 for 5→40).
   - When both chained and direct results are available for the same pair, compute both and flag a disagreement beyond a configurable pixel tolerance as low-confidence for manual review (cross-check, per stakeholder's "chain + fallback" decision).

3. **Positional prior (soft seed, optional, off by default in the first implementation):** using the raster-scan order confirmed by the stakeholder (simple carriage-return raster, not serpentine), estimate a rough expected tile position for each high-mag image from its position in the ordered sequence and an estimated grid width (inferred from when captures "jump back" — detectable as a large lateral registration reset between consecutive registered tiles, refined online as more of the sequence is registered). This prior, when enabled, narrows the correlation search window and disambiguates ties in repetitive texture; it is **never** used to accept a registration that content-matching itself scores as low-confidence (per stakeholder's explicit "soft seed" decision). It ships **disabled by default**: the grid-width inference heuristic is untested against real multi-row datasets (§12), it is purely additive to the confidence-metric safety mechanism (§5 step 4c), and a wrong prior can only reduce recall, never correctness, so there is nothing lost by validating it separately before turning it on.

4. **Registration core** (per pair, translation-only, fixed known scale — per stakeholder confirmation). The scale reduction happens **inside** the pyramid search, not as a pre-decimation step — downsampling the high-mag template to its final low-mag-equivalent size *before* searching would throw away exactly the high-frequency detail that makes correlation discriminative (worst case: a 5→40 template collapsed to ~640×480 of heavily decimated content searched against a 5120×3840 parent, which is the most repetitive-texture-prone setup possible). Instead:
   a. Build a downsampled image pyramid of **both** the low-mag parent and the high-mag template, at matched effective pixel density per level (i.e. level `k` of the low-mag pyramid is compared against level `k` of the high-mag pyramid pre-scaled by the known `scale = low_mag/high_mag`), choosing the coarsest starting level such that the template still retains a few hundred pixels per side of real content — never decimating the template all the way to its final crop size before any correlation has run.
   b. Coarse localization: run normalized cross-correlation (`cv2.matchTemplate`, `TM_CCOEFF_NORMED`) at that coarse pyramid level to find an approximate search window, then refine the window at each successively finer pyramid level, ending at full resolution — this keeps the search tractable at the large-dataset scale the stakeholder expects (NFR3) without sacrificing the texture detail the confidence metric depends on.
   c. Confidence scoring at the finest pyramid level actually searched: locate the best correlation peak and the next-best peak **outside a suppression radius** around the first (radius configurable, default proportional to template size); confidence = `peak1 / peak2`. Low peak-to-second-peak ratio (repetitive texture, no distinctive content) → low confidence, regardless of how high the raw peak score is. This directly targets the "confident wrong peak" failure mode of repetitive microscopy texture.
   d. Sub-pixel refinement: around the coarse peak, run `skimage.registration.phase_cross_correlation` (or equivalent FFT-based estimator) for a sub-pixel-accurate translation estimate — used only to refine search precision internally.

5. **Final crop-box computation** (mirrors MATLAB's formula exactly, generalized to any pair, with the refined sub-pixel anchor rounded at the end rather than mid-computation):
   ```
   scale = low_mag / high_mag
   crop_w = matlab_round(w_high * scale)
   crop_h = matlab_round(h_high * scale)
   x_min = matlab_round(anchor_x_low - anchor_x_high * scale)
   y_min = matlab_round(anchor_y_low - anchor_y_high * scale)
   x_max = x_min + crop_w - 1
   y_max = y_min + crop_h - 1
   ```
   where `matlab_round` is an explicit round-half-away-from-zero implementation (Python's builtin `round()` is banker's-rounding and **must not** be used directly — this is a documented, deliberate deviation guard, not an oversight). Indexing for the actual pixel slice is 0-based, half-open (`img[y_min:y_max+1, x_min:x_max+1]`), the correct Python translation of MATLAB's 1-based inclusive `y_min:y_max`.

6. **Boundary validation**: if the computed box is not fully within the low-mag image bounds, the pair is **not** aborted-and-lost (unlike single-pair MATLAB usage) — it is recorded in the manifest with status `skipped_out_of_bounds` and the computed (invalid) box for diagnostic purposes, and processing continues with the rest of the batch (per FR6 and the stakeholder's general "skip + log for manual review" failure-handling decision, extended consistently to this failure mode).

7. **Crop execution**: pixel-index slice of the low-mag image (no resampling — matches MATLAB and the stakeholder's "native size, no resize" decision), written to the output path in the low-mag image's native format/extension.

8. **Manifest write**: one record per attempted pair, regardless of outcome (§7).

### How magnification ratios are applied

Exactly as in MATLAB — `scale = low_mag/high_mag`, trusted exact (no per-image scale solving), applied uniformly to width, height, and the anchor-translation formula. This is the one piece of the reference algorithm preserved completely unchanged.

### How rounding is handled

See step 5 — MATLAB-compatible round-half-away-from-zero, applied once, at the very end, to the final integer crop box only. All intermediate registration math (coarse search, sub-pixel refinement) is done in floating point.

---

## 6. Data Validation

| Condition | Handling |
|---|---|
| Missing magnification level for a sample | Skip pairs requiring it; log at sample level in the run summary (not a fatal error for the rest of the sample). |
| Duplicate-looking filenames (same numeric suffix, different format/content) | Never deduplicated by filename number alone (FR10); both processed independently, keyed by full path. |
| `!`-prefixed filenames | Excluded from processing entirely; recorded as `excluded_input` in the manifest (FR9). |
| Unreadable / corrupt image file | That file (and any pair requiring it) recorded as `error` with the underlying exception message; does not halt the batch. |
| Unexpected bit depth/channel count (not 8-bit grayscale) | Fail loudly for that file with an explicit "unsupported format" error — do not silently convert/downcast, since that would silently change registration accuracy. |
| Unsupported file extension | Ignored during discovery (not an error), consistent with fuzzy/tolerant discovery. |
| Out-of-bounds computed crop | `skipped_out_of_bounds`, logged with the invalid box for diagnosis (§5 step 6). |
| Low registration confidence | `skipped_low_confidence`, logged with the actual score and threshold used. |
| Inconsistent magnification relationship (e.g. a "20x" image whose content clearly doesn't fit any region of its sample's 5x image at all, even at best correlation) | Same as low confidence — the peak-to-second-peak metric should naturally score this poorly; no special-cased detection needed beyond the standard confidence gate. |
| Missing correspondence entirely (a high-mag image with literally no matching low-mag image in its sample, e.g. wrong sample folder) | Same low-confidence path; additionally, if best-peak absolute correlation is below a hard floor (separate from the ratio metric), flag distinctly as `no_plausible_match` for clearer human triage. |

---

## 7. Error Handling

- **Fatal (halts the whole run):** input root directory does not exist; output root cannot be created/written; configuration file fails schema validation.
- **Sample-level (halts that sample, continues others):** sample directory contains no recognized magnification levels at all.
- **Pair-level (recorded, batch continues):** every condition in §6's table — these are expected, routine outcomes of automated registration on a real dataset, not exceptional program errors.
- **Logging:** structured (JSON-lines) debug log per run for full traceability, plus a human-readable end-of-run summary (counts by status, worst/best confidence scores, list of samples needing review) satisfying NFR5.
- **Manifest as source of truth:** every pair-level outcome, success or failure, is a manifest record (§4, §8) — the manifest is the audit trail; nothing about registration outcomes lives only in a log line.

Manifest record schema (JSON, one object per attempted pair). `low_image`/`high_image` are paths **relative to the input root** passed to the CLI, so a manifest consumer can resolve them without knowing the absolute filesystem layout the pipeline ran on:

```json
{
  "sample": "Honeybee worker leg - composite",
  "low_mag": 20, "high_mag": 40,
  "low_image": "Honeybee worker leg - composite/20x images/20x-7.tif",
  "high_image": "Honeybee worker leg - composite/40x images/40x_3.jpg",
  "pair_kind": "adjacent",            // adjacent | skip_level_chained | skip_level_direct
  "status": "matched",                // matched | skipped_low_confidence | skipped_out_of_bounds | excluded_input | no_plausible_match | error
  "crop_box": {"x_min": 1203, "y_min": 88, "x_max": 3762, "y_max": 2007},
  "scale": 0.5,
  "confidence": 0.87,
  "confidence_threshold_used": 0.6,
  "registration_method": "pyramid_ncc+phase_correlation_subpixel",
  "chain_hops": ["20x->40x"],          // >1 entries when chained
  "reason": null,                      // populated for any non-matched status
  "output_crop_path": "output/.../crops/40x_image__crop_from_20x-7.tif",
  "run_id": "2026-09-17T21:00:00Z-uuid",
  "pipeline_version": "0.1.0"
}
```

---

## 8. Architecture / Components

```
magniprep/
├── discovery.py               # FR1 — sample/magnification/file discovery, fuzzy layout tolerant
├── ordering.py                # FR8, FR9 — filename/timestamp order extraction, "!" exclusion,
│                               #   raster grid position estimation (soft prior, off by default)
├── pyramid.py                 # matched-density image pyramid construction for both images
├── registration.py            # FR2, FR4 — coarse NCC search + confidence scoring + sub-pixel refine
├── chaining.py                # FR3 — skip-level resolution: chain vs. direct, disagreement cross-check
├── geometry.py                # FR5 — MATLAB-compatible rounding, crop-box math, boundary validation
├── cropper.py                 # FR6, FR7 — pixel-index crop execution, output file writing
├── manifest.py                # FR7 — manifest schema, JSON/CSV writers, run summary
├── config.py                  # NFR7 — typed config for every tunable (thresholds, pyramid depth, etc.)
├── pipeline.py                # orchestrates discovery → ordering → chaining → registration →
│                               #   geometry → cropper → manifest for one sample or a batch
├── synthetic_ground_truth.py  # §9/§10 — generates synthetic (image, known-crop) pairs from
│                               #   real repo images for automated accuracy testing
└── cli.py                     # FR11 — headless batch entrypoint
tests/
├── test_geometry.py                # rounding, boundary, MATLAB-formula parity (unit)
├── test_discovery.py               # fuzzy layout parsing against real Honeybee/Hydrilla fixtures
├── test_ordering.py                # "!" exclusion, order/grid inference
├── test_registration_synthetic.py  # accuracy against synthetic_ground_truth (integration)
├── test_chaining.py                # composition math, disagreement flagging
└── test_manifest.py                # schema round-trip
```

Data flows strictly left-to-right through `pipeline.py`; every module above it is a pure function or a small stateless class over explicit inputs (no shared global state), so each stage is independently unit-testable — this follows directly from NFR4 and the general coding-style rules already in force (small, cohesive, single-responsibility files; no hidden mutation).

---

## 9. Test Strategy

Because there is no prior MATLAB output or recorded coordinates in this repository to diff against (§12), and the stakeholder explicitly chose **automatic registration with no manual click**, real MATLAB-vs-new-system comparison (as originally envisioned in the task's §9/§10 template) is not achievable as literally stated. The following strategy is the honest substitute, and its limitation is stated plainly rather than glossed over:

### Unit tests

- `geometry.py`: `matlab_round` against known MATLAB round-half-away-from-zero cases (including the exact `round(2.5) == 3` case where Python's builtin diverges); crop-box formula against hand-computed examples at several scales (0.5, 0.25, 0.125); boundary-violation detection at every edge/corner case.
- `discovery.py`: fuzzy layout parsing run directly against the real `Honeybee worker leg - composite/` and `Hydrilla Verticillata Leaf/` directories as fixtures (these are real, already-known-inconsistent layouts — perfect regression fixtures).
- `ordering.py`: `!`-prefix exclusion; order inference on the real Honeybee 10x filename set (which has genuine gaps) to confirm it degrades gracefully rather than crashing.
- `manifest.py`: schema round-trip (write → read → equal), CSV/JSON consistency.

### Integration tests — synthetic ground truth (primary accuracy gate)

This is the core of validating registration accuracy without MATLAB or manual clicks, per the plan proposed and unchallenged by the stakeholder:

- For each real low-mag image in the repo (5x, 10x, 20x of both samples), programmatically crop a known random rectangle at the ratio corresponding to a real pair (e.g. 0.5 for an adjacent pair), then **resample it up** to 5120×3840 to simulate what a genuine higher-magnification capture of that exact region would look like.
- Run the full registration pipeline on this synthetic pair; compare the recovered crop box to the known, exactly-correct answer.
- Assert recovered box within a small pixel tolerance (configurable) across a large, randomized sample of synthetic pairs, at every supported scale ratio (0.5, 0.25, 0.125), including near-edge/near-corner cases (crop near the low-mag image boundary) to exercise the boundary-validation path.
- Also generate deliberately **low-information** synthetic crops (flat/repetitive regions) to confirm the confidence metric correctly flags them as low-confidence rather than returning a confident wrong answer — this directly tests the peak-to-second-peak safety mechanism, which is the plan's core defense against the repetitive-microscopy-texture failure mode.

**Explicit limitation, stated for the record:** synthetic pairs are literally resampled crops of the same source pixels, so they share noise, focus, and illumination characteristics with their "parent" — real captures at a genuinely different magnification will differ in focus, exposure, and possibly staining/contrast in ways synthetic pairs cannot reproduce. This test suite validates coordinate math, boundary handling, rounding, chaining/composition logic, and the confidence-metric's behavior — **not** real-world cross-magnification registration robustness.

### Manual spot-check (the real-data gate)

- After the automated pipeline runs on the two real samples in this repo, produce overlay visualizations (the recovered crop box drawn on the low-mag image, alongside the corresponding high-mag image) for a sample of `matched` results across the confidence-score range (not just the highest-confidence ones), for the stakeholder to visually confirm correctness before the pipeline is trusted to run unattended on new samples. This is manual, but it is a one-time-per-dataset-revision gate, not a per-image workflow step — a fundamentally different burden than the original MATLAB process.

### Boundary/edge cases explicitly covered

- Skip-level pairs with and without the intermediate level's data present (chained vs. direct fallback).
- A sample missing a magnification level entirely.
- Duplicate-numbered filenames of different content (`20x_30.bpm.bmp` vs `20x_30.jpg`).
- `!`-prefixed exclusions mixed into an otherwise-valid sequence.
- 40x-involving pairs exercised **only** via synthetic ground truth until real 40x data exists (per stakeholder decision to build now, validate later on real data).

---

## 10. Migration / Validation Against MATLAB

**This section is necessarily different from the task template's original framing**, because no prior MATLAB-produced coordinates or output crops exist anywhere in this repository (confirmed by direct search), and the stakeholder confirmed no such external outputs exist to supply either. There is no `MATLAB crop coordinates vs. new system crop coordinates` diff possible against historical data.

What *is* preserved and directly validated against the MATLAB source (not its output, its **formula**):

- The crop-box formula itself (§5, step 5) is transcribed and unit-tested against the MATLAB script's literal arithmetic, generalized only by parameterizing `20`/`40` into `low_mag`/`high_mag` — this is checked line-for-line in code review against `crop_images_from_point_v3 1 1.m`, and covered by `test_geometry.py`.
- The native-crop-size, no-resampling behavior is preserved exactly (stakeholder-confirmed).
- The abort-on-out-of-bounds *semantic* is preserved (a pair with an invalid box never produces a crop file) — only the batch-continuation behavior differs, deliberately, since single-pair-abort doesn't make sense in an unattended batch context.

**If real MATLAB-produced comparison data becomes available later** (e.g. the stakeholder locates prior saved outputs, or runs the MATLAB script manually on a handful of pairs), this section should be revisited to add a direct pixel-level diff test (`MATLAB cropped pixels vs. new system cropped pixels`, feeding the new pipeline the *same* anchor point MATLAB used, bypassing automatic registration for that specific test) — this would validate the coordinate/geometry code path independent of registration accuracy. This is flagged as a **future, currently-blocked test** in §12, not implemented now for lack of data.

Confidence in the automated pipeline for now rests on: (a) synthetic ground truth (§9) validating the math and safety mechanisms, and (b) manual spot-check (§9) validating real-image behavior before trusting unattended runs on new samples.

---

## 11. Implementation Steps

Phased by technical dependency (stakeholder confirmed no external deadline).

**Phase 0 — Environment & scaffolding**
- What: set up `magniprep` Python package skeleton, `pyproject.toml`/`requirements.txt` (opencv-python, numpy, scikit-image, Pillow, pydantic or dataclasses, pytest, pytest-cov, click, tqdm), CI-less local test runner.
- Why: nothing else can be verified without a working environment (this machine currently has no pip/numpy/PIL/OpenCV installed).
- Verify before proceeding: `pytest` runs (even with zero tests) and a plain image can be read/written with the chosen I/O library across all four observed formats (BMP, TIFF-Deflate, JPEG, PNG).

**Phase 1 — Discovery & data model**
- What: `discovery.py`, `ordering.py`, `config.py`.
- Why: everything downstream needs a validated, typed view of "what samples and images exist."
- Verify: `test_discovery.py` and `test_ordering.py` pass against the real `Honeybee worker leg - composite/` and `Hydrilla Verticillata Leaf/` fixtures, correctly handling their known inconsistencies (folder naming, `!` files, numbering gaps, duplicate numbers).

**Phase 2 — Geometry & MATLAB-formula parity**
- What: `geometry.py` (rounding, crop-box math, boundary validation).
- Why: this is the one piece of MATLAB behavior being preserved exactly; get it right and tested before anything depends on it.
- Verify: `test_geometry.py` passes, including the explicit round-half-away-from-zero divergence-from-Python-builtin test case.

**Phase 3 — Registration core**
- What: `pyramid.py`, `registration.py` (coarse NCC pyramid search, peak-to-second-peak confidence, sub-pixel phase-correlation refinement).
- Why: this is the central automated-replacement for the manual click step — the highest-risk, most novel component.
- Verify: `synthetic_ground_truth.py` exists and `test_registration_synthetic.py` passes across all three scale ratios (0.5, 0.25, 0.125), including the deliberately-repetitive low-confidence cases correctly flagged, before moving on.

**Phase 4 — Chaining & skip-level resolution**
- What: `chaining.py`.
- Why: depends on a working single-pair registration core (Phase 3); composes it for 5→20, 5→40, 10→40.
- Verify: `test_chaining.py` passes; synthetic ground truth extended to skip-level ratios confirms chained results are at least as accurate as direct, per the stakeholder's stated rationale for preferring chaining.

**Phase 5 — Cropping, manifest, and pipeline orchestration**
- What: `cropper.py`, `manifest.py`, `pipeline.py`.
- Why: wires Phases 1–4 into the end-to-end flow and produces the actual deliverables (crops + manifest).
- Verify: `test_manifest.py` passes; a full pipeline run on synthetic data produces the expected output directory structure (§4) and manifest schema (§7) exactly.

**Phase 6 — CLI & batch execution**
- What: `cli.py`.
- Why: this is what the stakeholder actually runs.
- Verify: running the CLI against the real `magnification images/` root (all adjacent + skip-level pairs, on both real samples, 40x pairs naturally producing zero results since no 40x data exists yet) completes without crashing and produces a sensible manifest/summary.

**Phase 7 — Real-data validation gate**
- What: generate overlay visualizations for stakeholder spot-check (§9), across the confidence range, on both real samples.
- Why: this is the actual trust-building step before the pipeline is used unattended on new samples.
- Verify: stakeholder sign-off on a sample of results, or documented adjustments to confidence threshold / pyramid parameters based on what the spot-check reveals.

**Phase 8 — Documentation & handoff**
- What: README covering CLI usage, config tunables, manifest schema, and the explicit limitations from §9/§10.
- Why: future developers (including a coding agent) need to pick this up without re-deriving the same investigation this plan already did.

---

## 12. Open Questions / Assumptions

### Confirmed facts (repository evidence)

- All inspected images (5x, 10x, 20x, both samples) are 8-bit grayscale, 5120×3840 px, regardless of magnification level — magnification does not change stored resolution.
- No 40x images exist anywhere in the repository.
- No stage-position (X/Y) metadata exists in any file's embedded metadata (verified by manually parsing TIFF IFD/Exif tags) — only camera model, exposure time, capture datetime, and a unique-ID hash are present.
- Ascending TIFF `DateTimeOriginal` timestamps exactly match ascending filename numbers on both samples' 20x sets, confirming filename number is a valid capture-order proxy (subject to gaps/exclusions).
- The two existing sample folders use inconsistent directory/file naming conventions with each other.
- No prior MATLAB-produced output (cropped images, coordinate logs) exists anywhere in this repository.
- Honeybee's 10x set has filename-numbering gaps (11–13 missing while 14 present) independent of the `!`-prefixed files.

### Decisions the stakeholder explicitly provided

1. No MATLAB comparison data is available or expected; validated instead via synthetic ground truth + unit tests (§9).
2. Scope is **automatic registration**, not a ported manual-anchor tool.
3. Support adjacent **and** skip-level magnification pairs.
4. Low-mag crops stay at native size — no upsampling/resizing to match the high-mag image.
5. Translation-only registration — no rotation/skew between captures.
6. Trust the nominal magnification ratio as an exact fixed scale — do not solve for scale per pair.
7. Captures follow a systematic grid/tiling pattern, specifically a **simple raster (carriage-return)** scan, not serpentine.
8. The capture-order/grid-position prior is a **soft seed** only, never a hard constraint.
9. Low-confidence or otherwise-failed matches are **skipped and logged for manual review**, not silently dropped or fatal to the run.
10. Build and ship 40x-involving pair support now, despite no real 40x data existing yet.
11. Input directory/file layout must be tolerated flexibly, not standardized/cleaned up first.
12. Standard internet-connected pip/venv Python environment setup is assumed available.
13. `!`-prefixed filenames denote rejected/retake captures and must be excluded from processing.
14. `20x_30.bpm.bmp` and `20x_30.jpg` (same numeric suffix) are confirmed **different** images — filename number is not a reliable unique key.
15. Eventual dataset scale is large (many samples) — performance (pyramid search, parallelization) is a first-class design concern from the start.
16. Skip-level pairs are resolved by **chaining** through intermediate levels where available, with direct registration as fallback/cross-check.
17. Whole-frame tiling coverage is the expected-but-not-guaranteed case; the soft-prior policy (#8) already accommodates incomplete coverage, so no separate handling was requested.
18. Confidence scoring uses the peak-to-second-peak correlation ratio, approved as proposed.
19. Output uses a new structured, sample/pair-keyed directory layout with a manifest, not MATLAB's flat flat-folder naming pattern.
20. No external deadline; phase by technical dependency.
21. **Sub-pixel handling:** estimate sub-pixel shift internally for search accuracy, but always round the final output crop box to whole pixels via MATLAB-compatible rounding. The stakeholder explicitly asked for the author's recommendation on this question and accepted it as given — this is a closed decision, not a deferred one. Rationale: consistent with decision #4 (native crop size, no resampling of output) — internal sub-pixel estimation improves *where* the box is centered at zero cost, while the output box itself stays pixel-exact and MATLAB-comparable.

### Author's recommendations, stated for explicit veto (not yet separately confirmed by stakeholder)

- Output directory layout, manifest field names/schema (§4, §7), and the exact naming template for crop files (§4) are the author's proposed design — approved in principle ("new structured layout"), but the literal schema/paths in §4/§7 have not been reviewed field-by-field by the stakeholder.
- Specific library choices (OpenCV for NCC/pyramid, scikit-image for sub-pixel phase correlation, Pillow for general I/O) are the author's technical recommendation, not stakeholder-specified.
- The exact chain-confidence combination rule (minimum of hop confidences, §5 step 2) is a default; alternatives (e.g. weighted product) were not discussed with the stakeholder.
- Grid-width inference method for the raster soft-prior (§5 step 3, detecting "jump back" resets) is a proposed heuristic, untested against real large-scale multi-row datasets (both current samples' tile counts are ambiguous as single- vs multi-row without ground truth) — for this reason it ships **disabled by default** (§5 step 3), and enabling it is a separate, explicitly-opt-in decision left for after Phase 7's real-data validation.

### Remaining open items requiring confirmation before/during implementation

- **Phase 7 (real-data validation gate) requires actual stakeholder time** to review overlay visualizations — this plan cannot self-certify real-world accuracy; it is explicitly designed to surface that need rather than paper over it (§9, §10).
- If/when real 40x images are added, Phase 3–4's synthetic-only validation for 40x-involving pairs should be re-run against real data as a follow-up gate, per the stakeholder's "design now, no data yet" decision.
- The exact confidence threshold and pyramid-depth defaults are placeholders until tuned against the synthetic ground-truth suite in Phase 3 — no default values are claimed correct here.

---

## 13. Post-Phase-7 Scope Growth (Real-Usage-Driven)

This section records functionality added **after** the original 8-phase plan (§11) was substantially complete, driven by the stakeholder's own experience actually using the pipeline's output during Phase 7's real-data validation — not scope this plan originally anticipated. Kept separate from §11 deliberately: §11 remains an accurate record of what was planned up front, and this section records what real usage subsequently revealed was needed. See the progress doc for full implementation detail on each item below.

### Review queue (Accept/Regenerate)

While spot-checking real results per §9's manual-spot-check requirement, the stakeholder found no mechanism to work through results systematically or record a decision + reason per pair, and found the original `review/` folder (symlinks to source images) an unwanted content-duplication mechanism. Added: a local, single-operator web app (`magniprep/review_store.py` + `magniprep/review_app.py`) presenting every pipeline-produced crop next to its real high-magnification capture, with Accept/Regenerate actions and free-text notes on Regenerate, persisted independently of `output/` so an output regeneration never destroys review history.

### Manual anchor override & reprocess-flagged-pairs

Using the review queue surfaced a real, expected limitation: the registration algorithm is fully deterministic, so some pairs will never be fixed by re-running it unchanged (repetitive/low-texture content producing a confident but wrong match — the same failure mode already documented in §9's synthetic-ground-truth findings, now confirmed on real data). Two additions close this loop without pretending the algorithm can fix everything on its own:

- **Manual anchor override**: for a pair with no algorithmic fix, an operator can click one point on the full low-magnification image and the corresponding point on the real high-magnification capture directly in the review app — the same one-anchor-point-correspondence workflow as the original MATLAB script (`MATLAB files/crop_images_from_point_v3 1 1.m`), reusing the exact same crop-box formula (`geometry.compute_crop_box`) Unit B already built for MATLAB parity. A manually-anchored crop is recorded with `registration_method="manual_anchor"` so the manifest always shows honestly whether a box came from correlation or a human.
- **Reprocess flagged pairs**: a button in the review app that re-runs registration for pairs currently flagged Regenerate (only), after a real fix has been identified for them — never a blind, parameter-free retry loop, since re-running an unchanged deterministic algorithm on an unchanged pair reproduces the identical result. Pairs judged to need a manual anchor instead are flagged `manual_needed` and explicitly excluded from this reprocess action until re-flagged.

Status of this addition: see the progress doc's Unit H entry for current implementation status.

### Manual anchor UX: failure diagnostics + live crop preview

Real usage of manual anchor override surfaced a usability gap, not a correctness bug: `apply_manual_anchor` already faithfully replicates the MATLAB script's own out-of-bounds rejection (`crop_images_from_point_v3 1 1.m`'s `is_clipped` check and `warndlg`), but the review app only ever showed a generic `alert()` regardless of the actual reason, and gave no feedback about whether a click pair would succeed until after a failed submission. Since the crop box is the *entire* high-magnification field of view positioned by a single anchor-point correspondence (not two independent corner clicks), where in the high-mag image an operator clicks — not just the low-mag side — determines whether the box clips, which is easy to get wrong by eye.

Implemented (see the progress doc's Unit I entry):
- A server-computed live preview (reusing `geometry.compute_crop_box`/`check_bounds` directly, no duplicate client-side math) fires once both anchor points are set, returning the computed box plus whether it's in bounds.
- The review app draws that box as an overlay on the low-mag anchor image, converting the source-pixel box back into the image's on-screen display coordinates.
- The Apply button stays disabled until the current preview reports in-bounds, so an operator cannot submit a click pair already known to fail.
- Any other Apply failure (network error, stale data, etc.) is surfaced as a persistent inline error, matching the notes-required-validation pattern from Unit H, replacing the generic `alert()`.

Status: **Done** — see the progress doc's Unit I entry.

### Deterministic multi-candidate search for reprocess

Real usage also surfaced that "Regenerate" → "Reprocess flagged pairs" is a provable no-op when nothing about a pair's inputs has changed: registration is a pure, parameter-free function of its inputs today, so re-running it on unchanged data always reproduces the identical result — the exact behavior Unit H's `ReprocessOutcome.changed`/auto-mark-`manual_needed` policy was built to detect and stop from looping. That's correct as far as it goes, but it means Reprocess currently has no way to *actually try harder* on a pair the operator hasn't manually fixed. Stakeholder decision: expand reprocessing into a deterministic multi-attempt search — a fixed grid of parameter/candidate variations per pair, keeping the highest-confidence result — rather than a single deterministic attempt, while explicitly keeping the search itself deterministic (no randomness) so an unmodified pair still always converges to the same "best of N" answer and Unit H's existing idempotency tests and auto-mark policy require no redesign, only a richer search feeding the same comparison.

Originally scoped (not implemented):
- Reprocess tries a fixed, deterministic grid of variations per flagged pair (candidate low-mag images × a fixed set of registration parameter variations — exact grid axes are an implementation-phase decision pending a read of `registration.py`'s actual `pyramid_ncc` parameters, not pre-baked here), budgeted at roughly 15–30 variations per pair, and keeps the highest-confidence (NCC) result. Deterministic tie-breaking (fixed, stable grid iteration order) preserves the "same inputs → same output" property.
- Runs automatically as part of the existing "Reprocess flagged pairs" button — no separate opt-in action.
- A per-pair fingerprint (covering the candidate image set and search-grid version) lets a later Reprocess click skip a pair that was already fully searched with nothing since changed, instead of repeating the full ~15–30-variation search every click.
- `ReprocessOutcome.changed` and the existing "unchanged → auto-mark `manual_needed`" policy in `_handle_reprocess` are kept exactly as-is: they now mean "searched harder and still found nothing better," not "a single deterministic attempt reproduced identically," but the comparison logic itself doesn't change.

Status: **Closed — not pursued.** Real-data research (see the progress doc's Unit J entry) showed the deterministic grid over registration parameters returns the same position in 9 of 10 real pairs and no available score separates correct from wrong matches, so the stakeholder dropped it in favour of manual anchor + live preview (Unit I).

### Registration verification: out-of-frame detection + SIFT cross-check

Reviewing the stakeholder-supplied `cross_magnification_image_registration_implementation_handoff.md` against real data (see the progress doc's handoff-review section) showed why some crops come from a different section than the real high-mag capture: (1) some high-mag tiles extend past the low-mag frame, and because NCC can only search in-bounds positions the pipeline emits a crop clamped to the frame edge, hundreds of pixels off the true region; (2) some pairs have two equally-scoring distinct peaks, which NCC cannot resolve. The handoff's own proposed remedies were tested and mostly rejected (SIFT is not a viable fallback matcher here — it yields a sane fit on only ~12% of pairs; affine is unsupported since rotation ≈ 0°; phase correlation and preprocessing showed no gain). What survived is using SIFT as an *independent verifier* and detecting out-of-frame tiles.

Scoped, not yet implemented (stakeholder decisions):
- **Out-of-frame detection (flag only):** for a clamped full-tile match, compare against independent half-tile matches; when the in-frame half's implied tile origin lies beyond the clamp by more than a threshold with a competitive peak, set a new status `out_of_frame`, write **no crop**, record the estimated overhang, and route to review. Never emit a shifted crop. No partial or padded crops.
- **Gated SIFT cross-check:** an independent SIFT+RANSAC similarity fit compared against the NCC position, recorded as `agree` / `disagree` / `unavailable`, with the offset and inlier count. A fit only counts if it is geometrically sane (enough inliers, scale within a few % of nominal, rotation ≈ 0°, non-degenerate). Disagreement is a badge plus sort-to-top in the review queue; it does **not** change status or crops.
- **Scope:** all adjacent pairs (skip-level chained pairs are checked at their final composed position).
- **Out of scope:** finding the correct position for ambiguous/weak pairs (those go to manual anchor), scale re-calibration, a tile-lattice prior.

Status: **Done** — see the progress doc's Unit K entry.

### Unit M — Per-sample scale calibration

Stakeholder decision: estimate the true low/high magnification ratio (nominal ±~1%, from candidate SIFT sane-fit scale ratios and/or match-score scale scan) and re-register at the corrected ratio. Evaluation against a labelled calibration set (Unit L) would justify the added runtime.

Status: **Closed — not pursued.** Real-data evidence (see the progress doc's "Units M and N: measured before building" section): scale variants (0.97/0.985/1.0/1.015/1.03 × nominal) were tested on 17 manual anchor labels. No scale beats nominal: even an oracle choosing the best scale per label only reduces median position error from 933 to 895 px, a negligible gain. **Closed on measured evidence.**

### Unit N — Matching pre-processing variants

Stakeholder decision: apply preprocessing (gradient, background-flattening, CLAHE) to both low-mag parent and high-mag template before NCC, evaluated against the labelled calibration set. Low priority; earlier ad-hoc preprocessing tests showed no systematic gain.

Status: **Closed — not pursued.** Real-data evidence (see the progress doc's "Units M and N: measured before building" section): gradient and background-flattening were strictly worse; CLAHE showed no improvement on 32 Accept labels. Manual anchor labels hit identical counts and showed no reliability gain. **Closed on measured evidence.**

### Unit O — Neighbour-tile layout consistency

High-mag tiles of one sample overlap each other, so their positions on the low-mag image must be mutually consistent. Proposed approach: use pairwise tile-to-tile offsets (measured via normalized cross-correlation at coarse resolution) as constraints to pick among ambiguous NCC candidates and to place tiles that fall outside the frame relative to those in-frame.

Status: **Done** — see the progress doc's "Unit O implementation (done; suggest-only, stakeholder-approved scope)" and "Unit O follow-up: 10x→20x layout and a safe refresh tool (done)" sections. The implementation is suggest-only (position suggestions in the review queue, never automatic) on the stakeholder's explicit decision. Neighbour-tile layout is composed transitively for skip-level pairs (10x→20x tiles are positioned relative to their containing 10x frame's position on the 5x frame, then scaled appropriately). A standalone CLI tool (`python -m magniprep.refresh_layout OUTPUT_ROOT INPUT_ROOT`) recomputes layout suggestions on existing manifests without a full pipeline re-run, preserving manual-anchor records that would otherwise be overwritten.

### Unit S — Folder selection, structure check, analysis run

Trigger: the review queue presents results *after* a pipeline run completes, and the run is driven by command-line specification of samples. To enable integrated human-in-the-loop use, the pipeline needed a web UI entry point — filesystem browsing, folder layout validation, multi-folder selection, run triggering, and per-run summary display — before directing the user into the per-pair review queue.

Scope decisions (stakeholder-confirmed):
- **Browsing:** restricted to the CLI `--input-root` (data root) for security; folder structure is validated (must contain one lowest-magnification-level image e.g. `5x.bmp` at the root, plus subfolders like `10x images/` or `20x/` for higher levels); non-conforming folders are visualized in detail; multiple folders are selectable. (Superseded by the Unit S follow-up below: the same in-app Browse panel can also navigate anywhere on disk, not only under `--input-root`.)
- **Validation:** problems are categorized (errors block the run, warnings inform but allow, info is advisory) and displayed in a role-coloured tree annotated with problem badges.
- **Run:** displays distinct object count from the selection, then streams a loading UI showing per-object state (queued/running/done/reused/failed) with elapsed time.
- **Post-run:** either re-enters the folder-selection screen (Change folders), or routes directly to the review workspace (Unit T) if results already exist.
- **Rerun logic:** folders with an existing manifest under `output/` are REUSED on a new run (no reprocess, so manifests/manual anchors survive); explicit Rerun is offered via a per-folder checkbox, and backing up prior manifests is automatic before any reprocessing.
- **Security:** DNS-rebinding defence (403 unless Host is `127.0.0.1`/`localhost`/`[::1]` with the server port); POST requests also guard against foreign Origin.
- **Status API design:** `/api/run/status` returns machine-readable state (idle/running/done/failed, counts, elapsed, per-object list), designed for polling intervals that survive transient network hiccups.

Status: **Built and reviewed; stakeholder sign-off pending** — see the progress doc's Unit S entry for full implementation detail (folder_browser.py, run_manager.py, review_ui_setup.py, routes, security measures, acceptance criteria, and Playwright verification on synthetic fixture data; not yet run on the real Honeybee/Hydrilla folders).

**Unit S follow-up (stakeholder clarification, revised twice):** the browsing restriction above was a misreading of the actual request — "Choose folder" meant being able to point at *any* folder on disk, with the same structure check applied afterward, not a browser confined to `--input-root`. A first iteration built this as a native OS folder-picker dialog (tkinter); the stakeholder rejected that UI and asked for "Choose folder" to work exactly like the existing in-app Browse panel, just not confined to `input_root`. The feature was rebuilt accordingly: the same breadcrumb/list Browse panel now navigates anywhere on disk (an unconfined `browse_any`/`/api/browse`, alongside the still-confined in-root `inspect_folder`), and the native dialog (`folder_picker.py`) was deleted entirely. `object_paths.py` (a name → absolute-path registry for folders outside the data root, so their images remain resolvable by every later process) is unchanged by this revision. Status: **Built and reviewed; stakeholder sign-off pending** — see the progress doc's "Unit S follow-up" entry for full implementation detail, both review rounds' findings across both iterations (including a CRITICAL image-resolution bug and a MEDIUM symlink-loop crash, both fixed), and Playwright verification.

### Unit T — Per-object workspace

Trigger: after a multi-folder run, the review queue would present all pairs from all selected objects together. This complicates both filtering (which pairs from which object) and operational clarity (the operator should see one object at a time). The UI needed scoped views — one tab per distinct chosen object, each tab showing only that object's pairs.

Scope decisions (stakeholder-confirmed):
- **Workspace tabs:** a tab bar with one tab per distinct sample name from the run, with pending-pair counts per tab; tabs are the primary navigation, not literal modals; clicking a tab refetches the queue for that sample only.
- **Queue scoping:** backend routes accept an optional `sample` query parameter and filter results to that exact sample name; reset/reprocess actions respect the same parameter.
- **Filter reset:** when switching tabs, the active filter resets to 'all' to avoid confusion; other UI state (sort order, page) persists.
- **Image fit:** the display's image-width measurement must happen when the workspace becomes visible (it was measuring 0px while hidden under Setup/Running screens), requiring a MutationObserver or Resize-aware trigger.
- **Interpretation deviation:** "tabs" rather than "literal modals" reflects the decision to use standard tab semantics (a tab bar with aria-selected) rather than modal dialogs that open/close, aligning with the modern review-UI pattern.

Status: **Built and reviewed; stakeholder sign-off pending** — see the progress doc's Unit T entry for full implementation detail (tab-scoped queue fetch, per-tab pending counts refreshed after decisions, scoped Reprocess and Reset, image fit re-measurement, Playwright E2E verification on synthetic nested-folder fixture data with 360px layout testing, and bug fixes found by Playwright).

---
