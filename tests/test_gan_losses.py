"""magnigan.losses: pixel, perceptual, adversarial and contextual losses (GAN-FR23)."""
import pytest

torch = pytest.importorskip("torch")

from magnigan.losses import GANLoss, PerceptualLoss, contextual_loss, l1_loss  # noqa: E402


class FakeExtractor(torch.nn.Module):
    """Two 'layers' so tests never download VGG; records the channel count it was given."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.a = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.b = torch.nn.Conv2d(4, 4, 3, padding=1)
        self.seen = []

    def forward(self, x):
        self.seen.append(x.shape[1])
        fa = self.a(x)
        return {"a": fa, "b": self.b(torch.relu(fa))}


def test_l1_respects_the_mask():
    out, target = torch.zeros(1, 1, 4, 4), torch.ones(1, 1, 4, 4)
    mask = torch.zeros(1, 1, 4, 4)
    mask[..., :2] = 1
    assert l1_loss(out, target).item() == pytest.approx(1.0)
    target_masked = target.clone()
    target_masked[..., 2:] = 0
    assert l1_loss(out, target_masked * mask + out * (1 - mask), mask).item() == pytest.approx(1.0)
    assert l1_loss(out, out, mask).item() == 0.0


def test_perceptual_is_zero_for_identical_images_and_feeds_three_channels():
    extractor = FakeExtractor()
    loss = PerceptualLoss({"a": 0.5, "b": 1.0}, extractor=extractor)
    x = torch.rand(2, 1, 16, 16)
    assert loss(x, x).item() == pytest.approx(0.0, abs=1e-7)
    assert loss(x, torch.rand(2, 1, 16, 16)).item() > 0
    assert set(extractor.seen) == {3}


def test_perceptual_does_not_train_the_extractor():
    loss = PerceptualLoss({"a": 1.0}, extractor=FakeExtractor())
    assert all(not p.requires_grad for p in loss.extractor.parameters())


def test_gan_loss_values():
    gan = GANLoss()
    big = torch.full((1, 1, 2, 2), 20.0)
    assert gan.generator(big).item() == pytest.approx(0.0, abs=1e-6)        # fake judged real
    assert gan.discriminator(big, -big).item() == pytest.approx(0.0, abs=1e-6)
    assert gan.discriminator(-big, big).item() > 10


def test_contextual_loss_is_near_zero_for_identical_features_and_tolerates_shifts():
    torch.manual_seed(1)
    f = torch.rand(1, 8, 12, 12)
    same = contextual_loss(f, f).item()
    shifted = contextual_loss(torch.roll(f, 2, dims=3), f).item()
    other = contextual_loss(torch.rand(1, 8, 12, 12), f).item()
    assert same < 0.05 and shifted < other


def test_vgg_features_are_taken_before_an_inplace_relu():
    # review H1: torchvision VGG uses ReLU(inplace=True); a stored conv output must not be rectified
    from magnigan.losses import VGGFeatures
    torch.manual_seed(0)
    body = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(inplace=True),
                               torch.nn.Conv2d(4, 4, 3, padding=1), torch.nn.ReLU(inplace=True))
    features = VGGFeatures(("a", "b"), body=body, indices={"a": 0, "b": 2})(torch.randn(1, 3, 8, 8))
    assert features["a"].min() < 0 and features["b"].min() < 0
