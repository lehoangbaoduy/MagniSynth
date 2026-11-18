"""Distribution distances between generated and real high-mag patches (GAN-FR31).

* FID (Heusel et al. 2017): Frechet distance between Gaussians fitted to two feature sets.
* KID (Binkowski et al. 2018): unbiased MMD^2 with the cubic polynomial kernel, averaged over
  random subsets -- better behaved than FID for the small patch counts we have.

Features normally come from torchvision's Inception-v3 (``InceptionFeatures``; weights download
on first use, loaded by torchvision). Any callable ``patches -> (N, D) array`` can be passed
instead, which the tests do.
"""
import numpy as np
from scipy import linalg

KID_SUBSETS = 50
KID_SUBSET_SIZE = 100
INCEPTION_SIZE = 299


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = np.real(linalg.sqrtm(cov_a @ cov_b))   # SciPy >= 1.18 returns the matrix only
    value = float(((mu_a - mu_b) ** 2).sum() + np.trace(cov_a + cov_b - 2 * covmean))
    return max(value, 0.0)


def _poly_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x @ y.T / x.shape[1] + 1.0) ** 3


def kernel_distance(a: np.ndarray, b: np.ndarray, subsets: int = KID_SUBSETS,
                    subset_size: int = KID_SUBSET_SIZE, seed: int = 0) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = min(subset_size, len(a), len(b))
    if m < 2:
        raise ValueError("KID needs at least two samples in each set")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(subsets):
        x, y = a[rng.choice(len(a), m, replace=False)], b[rng.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = _poly_kernel(x, x), _poly_kernel(y, y), _poly_kernel(x, y)
        within = (kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (m * (m - 1))
        values.append(within - 2 * kxy.mean())
    return float(np.mean(values))


class InceptionFeatures:
    """Inception-v3 pool features (2048-d) for uint8 gray patches (replicated to RGB)."""

    def __init__(self, device=None):
        import torch
        from torchvision.models import Inception_V3_Weights, inception_v3
        self.torch = torch
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(self.device)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)

    def __call__(self, patches: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(np.stack(patches).astype(np.float32) / 255.0)[:, None].to(self.device)
        x = torch.nn.functional.interpolate(x, size=(INCEPTION_SIZE, INCEPTION_SIZE), mode="bilinear",
                                            align_corners=False).repeat(1, 3, 1, 1)
        with torch.inference_mode():
            return self.net((x - self.mean) / self.std).float().cpu().numpy()
