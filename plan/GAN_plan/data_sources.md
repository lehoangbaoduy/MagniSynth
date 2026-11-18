# MagniGAN — outside data and weights: licences, provenance, citations

GAN-FR60 / GAN-FR61. **Results will be published** (PRD §13.1 item 17). A source may be part of the **published recipe** only if its terms allow publishing results and derived model weights with attribution. A source with unclear terms can be used only in unpublished ablations, clearly labelled as such.

Checked 2026-11-17. "Checked" means the licence text, or its absence, was read from the source itself, not from a third-party listing, unless noted.

| Source | Used as | Licence | Status for the published recipe | How checked |
|---|---|---|---|---|
| **Real-ESRGAN** code and weights (`RealESRGAN_x2plus.pth`, `RealESRGAN_x4plus.pth`) | Layer L0: initial weights; architecture reference | **BSD 3-Clause**, "Copyright (c) 2021, Xintao Wang" | **Allowed** (keep the copyright notice in `magnigan/models/`; cite the paper) | LICENSE file in github.com/xinntao/Real-ESRGAN (HTTP 200, read 2026-11-17) |
| **CAMELYON17** whole-slide images | Layer L1: synthetic-pair pre-training (HR = native level-0 patches) | **CC0 1.0** | **Allowed** (cite the dataset paper as good practice) | `CAMELYON17/license.txt` in the public bucket ("CAMELYON17 data set is available under CC0", read 2026-11-18), plus the AWS Registry entry and the data page |
| **RealSR** (Cai et al., ICCV 2019) | Layer L2 (optional): real optical-zoom pairs | **None stated.** The README has no licence or terms; the repository has no LICENSE file; only a citation request. | **Not allowed** until the authors grant terms in writing. Ablation-only, labelled "unpublished". | github.com/csjcai/RealSR README and file list (HTTP 200, read 2026-11-17) |
| **DRealSR** | Layer L2 (optional) | **Unknown.** The repository URL `github.com/DRealSR/DRealSR` returned 404; a third-party listing says "Other". | **Not allowed** until a real licence is found | Fetch failed (404); TIB/hyper.ai listings only |
| **Rivenson et al., Deep learning microscopy** (Optica 2017), 40×/0.95 NA → 100×/1.4 NA brightfield | Candidate real brightfield pairs (not in the recipe) | **Unknown.** The figshare collection page returned 403 to automated fetching. | Not used. **(S)** Open the collection in a browser to see whether the paired images and a licence are there. | Fetch refused (403) |
| **VGG19 (torchvision ImageNet weights)** | Perceptual loss (GAN-FR23) | torchvision code BSD-3-Clause; the weights' terms follow the torchvision model docs | Allowed for computing a loss (weights are not redistributed) | torchvision docs (standard use) |
| **LPIPS** (`lpips` 0.1.4) | Evaluation metric (GAN-FR31) | BSD 2-Clause (package) | Allowed (cite the LPIPS paper) | Package metadata |

## What this means for the recipe
- The published recipe is **L0 (Real-ESRGAN weights) → L1 (CAMELYON17, synthetic) → FT (MagniSynth)**.
- **L2 (RealSR/DRealSR) stays optional and unpublished** unless clear terms are obtained. The training config makes L2 opt-in (`enable_l2 = false` by default).
- MagniSynth's own pairs are the project's data. The licence of any public release is chosen at `export_dataset --license`.

## Provenance recorded per artifact (GAN-FR61)
- **Bundles:** source backup path and date, `export_dataset` arguments, file SHA-256 list.
- **Shards:** CAMELYON17 slide names and S3 keys, degradation calibration version, shard SHA-256s.
- **Runs and model cards:** all of the above, plus the git commit and the L0 weight SHA-256.

## BibTeX

```bibtex
@inproceedings{wang2021realesrgan,
  title     = {Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data},
  author    = {Wang, Xintao and Xie, Liangbin and Dong, Chao and Shan, Ying},
  booktitle = {International Conference on Computer Vision Workshops (ICCVW)},
  year      = {2021}
}

@inproceedings{wang2018esrgan,
  title     = {ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks},
  author    = {Wang, Xintao and Yu, Ke and Wu, Shixiang and Gu, Jinjin and Liu, Yihao and Dong, Chao and Qiao, Yu and Loy, Chen Change},
  booktitle = {European Conference on Computer Vision Workshops (ECCVW)},
  year      = {2018}
}

@article{litjens2018camelyon,
  title   = {1399 H\&E-stained sentinel lymph node sections of breast cancer patients: the CAMELYON dataset},
  author  = {Litjens, Geert and Bandi, Peter and Ehteshami Bejnordi, Babak and others},
  journal = {GigaScience},
  volume  = {7},
  number  = {6},
  year    = {2018}
}

@inproceedings{zhang2018lpips,
  title     = {The Unreasonable Effectiveness of Deep Features as a Perceptual Metric},
  author    = {Zhang, Richard and Isola, Phillip and Efros, Alexei A. and Shechtman, Eli and Wang, Oliver},
  booktitle = {CVPR},
  year      = {2018}
}

@inproceedings{zhang2019zoom,
  title     = {Zoom to Learn, Learn to Zoom},
  author    = {Zhang, Xuaner and Chen, Qifeng and Ng, Ren and Koltun, Vladlen},
  booktitle = {CVPR},
  year      = {2019}
}

@inproceedings{cai2019realsr,
  title     = {Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model},
  author    = {Cai, Jianrui and Zeng, Hui and Yong, Hongwei and Cao, Zisheng and Zhang, Lei},
  booktitle = {ICCV},
  year      = {2019}
}

@article{rivenson2017deep,
  title   = {Deep learning microscopy},
  author  = {Rivenson, Yair and G{\"o}r{\"o}cs, Zolt{\'a}n and G{\"u}nayd{\i}n, Harun and Zhang, Yibo and Wang, Hongda and Ozcan, Aydogan},
  journal = {Optica},
  volume  = {4},
  number  = {11},
  pages   = {1437--1443},
  year    = {2017}
}
```

The CAMELYON citation's author list is abbreviated with "and others"; complete it from the GigaScience page before submission. Check every entry against the publisher's page before the paper is submitted.
