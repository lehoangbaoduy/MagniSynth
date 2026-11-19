# MagniGAN on OSC — runbook

For the stakeholder running training on the Ohio Supercomputer Center (project **PJS0401**, Cardinal H100 or Ascend A100). Spec: [gan_magnification_PRD.md](./gan_magnification_PRD.md) §6.6. Progress and decisions: [gan_progress.md](./gan_progress.md).

Every command below runs **from the repository root on OSC** (`$GAN_REPO`). Numbers you see in logs from these runs are the real results; local CPU runs are smoke tests only.

> **VERIFY first.** The module names, partitions and CUDA wheel index in `osc/settings.sh` are educated guesses until the output of `env_setup.sh` (step 1) has been checked. Paste that output into `gan_progress.md` (phase 0) or send it over, and the settings will be corrected.

## 0. One-time layout

| Variable (osc/settings.sh) | Default | Holds |
|---|---|---|
| `GAN_HOME` | `~/magnisynth-gan` | the venv |
| `GAN_STORE` | `/fs/ess/PJS0401/$USER/magnisynth-gan` (or `$GAN_HOME` if project space is missing) | data and runs |
| `GAN_REPO` | the clone that holds `settings.sh` (any location) | this repository (`git clone`, branch `feature/gan`) |
| `GAN_VENV` | `$GAN_HOME/venv` | Python environment |
| `GAN_DATA` | `$GAN_STORE/data` | bundles, calibration files, L1 shards, public weights |
| `GAN_RUNS` | `$GAN_STORE/runs` | training runs, SLURM logs |

Storage (GAN-FR59): the default plan needs ≤ 200 GB. On 2026-11-19 `env_setup.sh` confirmed project space `/fs/ess/PJS0401` with a 500 GB quota **shared by the whole project**, about 8 GB used. `settings.sh` therefore puts data and runs there under your user name. Check `quota -s` before the L1 shard build so the project's teammates are not squeezed. Never keep the only copy of anything on `/fs/scratch` (it is purged).

The cluster is detected from where you submit: a job runs on the cluster whose login node you are on. Ascend means A100 40/80 GB, batch 16; Cardinal means H100 94 GB, batch 32. Set `CLUSTER=cardinal` or `CLUSTER=ascend` in front of a command only to override the detection. `submit.sh` prints the cluster it used.

## Start of every session (review M1)

Steps 2–8 use `$GAN_DATA`, `$GAN_RUNS`, `$GAN_VENV` and the venv's Python. In every new login shell, first run:

```bash
cd ~/magnisynth-gan/MagniSynth
source plan/GAN_plan/osc/settings.sh      # sets GAN_DATA, GAN_RUNS, GAN_VENV, account and cluster settings
source "$GAN_VENV/bin/activate"          # login-node commands (l0, degrade, train export) need the venv
```

Without this the variables are empty, and a run directory such as `$GAN_RUNS/x2_l1psnr_hyd` becomes `/x2_l1psnr_hyd`.

## 1. Environment

```bash
git clone <repo> ~/magnisynth-gan/MagniSynth && cd ~/magnisynth-gan/MagniSynth && git checkout feature/gan
bash plan/GAN_plan/osc/env_setup.sh            # builds the venv, prints versions and storage -> send this output
bash plan/GAN_plan/osc/submit.sh gpu_check     # a short GPU job: confirms CUDA, GPU model, bf16
```

## 2. Data from the local machine

Build the MagniSynth bundles **locally**, where the raw images and the Fly backup live, then copy them. Bundles are self-contained, with relative paths.

```bash
# local machine, from the repo root, on a copy of the latest backup:
python -m magniprep.export_dataset output "magnification images" reviews/review_decisions.jsonl export --license none
python -m magnigan.bundle export gan_data/bundle_x2 --scale 2
python -m magnigan.bundle export gan_data/bundle_x4 --scale 4
rsync -av gan_data/bundle_x2 gan_data/bundle_x4 <osc-user>@cardinal.osc.edu:/fs/ess/PJS0401/<osc-user>/magnisynth-gan/data/
```

Check `stats.json` in each bundle: pair counts, exclusions with reasons, warnings.

## 3. Public weights (layer L0)

```bash
python -m magnigan.l0 realesrgan_x2plus models --cache $GAN_DATA/weights
python -m magnigan.l0 realesrgan_x4plus models --cache $GAN_DATA/weights
```

This downloads over HTTPS once and pins the SHA-256 in `weights.lock.json`. The local pins (2026-11-17) were x2plus `49fafd45…6abb` and x4plus `4fa0d389…82f1`; if OSC pins differ, stop and report it.

## 4. Degradation calibration (per fold, leak-free)

```bash
for FOLD in "test=Honeybee worker leg - composite" "test=Hydrilla Verticillata Leaf" final; do
  TAG=$(echo "$FOLD" | tr -c 'A-Za-z0-9\n' '_')
  python -m magnigan.degrade calibrate $GAN_DATA/bundle_x2 $GAN_DATA/cal_x2_$TAG.json --fold "$FOLD"
  python -m magnigan.degrade calibrate $GAN_DATA/bundle_x4 $GAN_DATA/cal_x4_$TAG.json --fold "$FOLD"
done
```

These are CPU-only and take seconds. Fold names are exactly as in each bundle's `splits.json`.

## 5. Pre-training data (layer L1, CAMELYON17, CC0)

```bash
bash plan/GAN_plan/osc/submit.sh pretrain_data $GAN_DATA/l1_shards
```

- **Slides:** 10 slides, about 20 GB downloaded **one at a time**; each is deleted after use.
- **If interrupted:** rerun; finished slides are skipped.
- **Rejected slides:** listed in `l1_shards/manifest.json` (`rejected`) with reasons. Retry them with `python -m magnigan.pretrain_data build $GAN_DATA/l1_shards --retry-rejected`.

## 6. Training (per scale, per fold)

The order matches PRD §5.4 and §11. Run one chain per fold (`test=<specimen>`) for evaluation, and `final` at the end (phase 7).

```bash
F="test=Hydrilla Verticillata Leaf"; T=hyd          # fold and a short tag
CAL=$GAN_DATA/cal_x2_test_Hydrilla_Verticillata_Leaf.json
# 6a. L1 PSNR stage, initialised from L0
bash plan/GAN_plan/osc/submit.sh train magnigan/config/train/pretrain_psnr.toml $GAN_RUNS/x2_l1psnr_$T \
  --set "fold=$F" --set init=model:models/l0-realesrgan_x2plus --set shards=$GAN_DATA/l1_shards --set calibration=$CAL
# 6b. L1 GAN stage from 6a's last checkpoint
bash plan/GAN_plan/osc/submit.sh train magnigan/config/train/pretrain_gan.toml $GAN_RUNS/x2_l1gan_$T \
  --set "fold=$F" --set init=checkpoint:$GAN_RUNS/x2_l1psnr_$T/ckpt-00100000.pt \
  --set shards=$GAN_DATA/l1_shards --set calibration=$CAL
python -m magnigan.train export $GAN_RUNS/x2_l1gan_$T models --model-id x2-L0L1-$T --layers L0,L1
# 6c. Fine-tune on MagniSynth pairs (the fold's training pairs only)
bash plan/GAN_plan/osc/submit.sh train magnigan/config/train/finetune_gan.toml $GAN_RUNS/x2_ft_$T \
  --set "fold=$F" --set bundle=$GAN_DATA/bundle_x2 --set init=model:models/x2-L0L1-$T
python -m magnigan.train export $GAN_RUNS/x2_ft_$T models --model-id x2-L0L1FT-$T --layers L0,L1,FT
```

To chain steps without waiting, set `DEPENDENCY=afterok:<jobid>` in front of `submit.sh`. Remember that the training job resubmits itself, so wait for `DONE` before exporting.

**The ablation (§11) also needs:**
- an L0+FT run: step 6c with `--set init=model:models/l0-realesrgan_x2plus`;
- a no-GAN control: a copy of `finetune_gan.toml` with `stage = "psnr"`, `w_perceptual = 0.0` and `w_gan = 0.0`.

**For ×4,** add `--set scale=4 --set transition=5x->20x` with `bundle_x4`, `cal_x4_*` and `l0-realesrgan_x4plus`.

**Running and resuming:**
- **Cancelling:** `scancel` sends TERM. The run checkpoints and does **not** resubmit; submit again to continue.
- **Determinism:** a resumed run is bit-identical on CPU (tested) and statistically equivalent on GPU (cuDNN/bf16 kernels are not bitwise deterministic).
- **Shard runs:** `val.jsonl` is in-sample (synthetic LR from training shards, labelled `kind`). Only fine-tuning validation uses held-out pairs.
- **Time limits:** jobs checkpoint on SLURM's early-warning signal (`USR1`, `SIGNAL_LEAD_SECONDS` = 10 min before the limit) and resubmit themselves until `RUN_DIR/DONE` exists, at most `CHAIN_LEFT` times (default 10).
- **Resume:** always automatic from the newest whole checkpoint. A corrupted checkpoint is skipped.
- **Check on a run:** `tail $GAN_RUNS/<run>/log.jsonl`, `val.jsonl`, and `images/step-*.png` (bicubic | model | real).

## 7. Evaluation (phase 5)

```bash
bash plan/GAN_plan/osc/submit.sh evaluate $GAN_DATA/bundle_x2 $GAN_RUNS/eval_x2_$T \
  --methods bicubic,lanczos,model:L0,model:FT --model L0=models/l0-realesrgan_x2plus --model FT=models/x2-L0L1FT-$T --lpips
```

A model trained for fold `test=X` is scored only on X's held-out specimen, and the report says so.

- **Options:** add `--fid` for FID/KID (Inception-v3 downloads once; reported only for groups with ≥ 20 patches, so use `--patches 16` or more). For ×4, `chain:NAME` runs a ×2 model twice next to the direct ×4 model.
- **Ablation and success check** (PRD §11, GAN-FR32): run every method of the ablation on each fold's model, then:

```bash
python -m magnigan.report $GAN_RUNS/report_x2 $GAN_RUNS/eval_x2_hyd $GAN_RUNS/eval_x2_bee \
  --role gan=model:FT --role no_gan=model:NOGAN --ablation model:L0FT,model:L0L1FT \
  --calibration $GAN_DATA/cal_x2_test_Hydrilla_Verticillata_Leaf.json --run $GAN_RUNS/x2_ft_hyd
```

  Name each method the same way in every fold's evaluation (for example `--model FT=models/x2-L0L1FT-hyd` in one fold and `--model FT=models/x2-L0L1FT-bee` in the other). The report then pairs them up across folds.

- **Blind review** (R11), one kit per rater. Send the folder **without** `answer_key/`:

```bash
python -m magnigan.review_kit build $GAN_DATA/bundle_x2 kit_prof --rater prof \
  --model "test=Hydrilla Verticillata Leaf=models/x2-L0L1FT-hyd" --model "test=Honeybee worker leg - composite=models/x2-L0L1FT-bee"
python -m magnigan.review_kit score kit_prof=prof.csv kit_r2=r2.csv --out review_scores.json   # then report --review review_scores.json
```

## 8. Bring results home

Copy `models/<id>/` (weights plus `model_card.json`) and the `eval_*` folders back to the local `models/` and the progress doc. A model is listed by the app only if its card's SHA-256 matches its weights.

## 9. Use a model in the local app (Generate page)

```bash
pip install -r requirements-gan.txt                 # once, in the app's venv (CPU PyTorch is enough)
python -m magniprep.review_app output "magnification images" --models-root models   # --generated-root defaults to generated/
```

- **Opening it:** open an object and press **Generate…** on an image, or use **Generate from a file…** on the first screen.
- **Where things go:** generations are stored under `generated/`, outside the data root, and are never analysed.
- **New models:** restart the app after copying a new model folder into `models/`.
- **CPU speed:** the full model takes about 17 s per tile, roughly 55 min per 5120×3840 output (measured 2026-11-18). Prefer a fast (`srvgg`) model for local use.

## Troubleshooting
- **"init model arch … differs":** the config's `arch` must match the model you initialise from. For ×4 use `--set scale=4`.
- **A job stops resubmitting:** look for `not finished and not resubmitting` in `slurm-*.out`. Python failed (status ≠ 0) or `CHAIN_LEFT` reached 0. Fix the cause, then submit again; the run resumes.
- **Calibration / fold mismatch error:** a shard run's `--set fold=` must equal the `fold` inside the calibration file (leakage guard).
- **Not verified locally:** there is no SLURM on the development machine. The signal forwarding and self-resubmission in `train.sbatch` are syntax-checked only; confirm them on the first real job by watching for `USR1: asking the run to checkpoint` and the resubmission line in `slurm-*.out`.
