"""Training losses (GAN-FR23): L1 pixel, VGG19 perceptual, vanilla GAN, and an optional
contextual (CoBi-style) loss that tolerates the residual misalignment of real pairs.

Value range: images are float in [0, 1], single channel. The perceptual network sees
the gray channel replicated to RGB and ImageNet-normalised. Real-ESRGAN's defaults are
pixel 1, perceptual 1, GAN 0.1 with VGG19 layers conv1_2..conv5_4 weighted
0.1/0.1/1/1/1 (taken before the ReLU).
"""
import torch
from torch import nn
from torch.nn import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# VGG19 `features` indices of the conv layers Real-ESRGAN uses (pre-activation).
VGG19_LAYERS = {"conv1_2": 2, "conv2_2": 7, "conv3_4": 16, "conv4_4": 25, "conv5_4": 34}
DEFAULT_PERCEPTUAL_LAYERS = {"conv1_2": 0.1, "conv2_2": 0.1, "conv3_4": 1.0, "conv4_4": 1.0, "conv5_4": 1.0}
CX_EPS = 1e-5
CX_BAND_WIDTH = 0.5


def l1_loss(out: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean absolute error; with a mask, only over valid pixels."""
    diff = (out - target).abs()
    if mask is None:
        return diff.mean()
    return (diff * mask).sum() / mask.sum().clamp_min(1.0)


class VGGFeatures(nn.Module):
    """Frozen VGG19 returning the requested pre-activation conv outputs (downloads the
    torchvision ImageNet weights on first use; torchvision loads them safely)."""

    def __init__(self, layers: tuple[str, ...], body: nn.Module | None = None, indices: dict | None = None):
        super().__init__()
        indices = indices or VGG19_LAYERS
        last = max(indices[name] for name in layers)
        if body is None:
            from torchvision.models import VGG19_Weights, vgg19
            body = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        self.body = body[:last + 1].eval()
        self.wanted = {indices[name]: name for name in layers}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        for index, layer in enumerate(self.body):
            x = layer(x)
            if index in self.wanted:
                # torchvision's VGG uses ReLU(inplace=True): without a copy the next layer would
                # rectify the stored conv output and the loss would silently be post-activation
                out[self.wanted[index]] = x.clone()
        return out


class PerceptualLoss(nn.Module):
    def __init__(self, layer_weights: dict[str, float], extractor: nn.Module | None = None):
        super().__init__()
        self.layer_weights = dict(layer_weights)
        self.extractor = extractor if extractor is not None else VGGFeatures(tuple(self.layer_weights))
        for parameter in self.extractor.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.extractor((x.repeat(1, 3, 1, 1) - self.mean) / self.std)

    def forward(self, out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        fo, ft = self.features(out), self.features(target.detach())
        return sum(weight * F.l1_loss(fo[name], ft[name]) for name, weight in self.layer_weights.items())


class GANLoss:
    """Vanilla (non-saturating) GAN loss on per-pixel discriminator logits."""

    @staticmethod
    def generator(fake_logits: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))

    @staticmethod
    def discriminator(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        real = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
        fake = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
        return real + fake


def contextual_loss(fx: torch.Tensor, fy: torch.Tensor, band_width: float = CX_BAND_WIDTH) -> torch.Tensor:
    """Contextual loss (Mechrez et al. 2018; used by Zoom-to-Learn's CoBi): each target feature
    looks for its most similar output feature anywhere in the patch, so a shifted but correct
    output is barely penalised. Inputs (N, C, H, W); memory is O((H*W)^2) -- use on small maps."""
    n, c = fx.shape[:2]
    mean = fy.mean(dim=(0, 2, 3), keepdim=True)
    x = F.normalize((fx - mean).reshape(n, c, -1), dim=1)
    y = F.normalize((fy - mean).reshape(n, c, -1), dim=1)
    distance = 1.0 - torch.bmm(x.transpose(1, 2), y)                          # (N, HWx, HWy)
    relative = distance / (distance.min(dim=1, keepdim=True).values + CX_EPS)
    affinity = torch.exp((1.0 - relative) / band_width)
    contextual = affinity / affinity.sum(dim=1, keepdim=True)
    similarity = contextual.max(dim=1).values.mean(dim=1)
    return (-torch.log(similarity + CX_EPS)).mean()
