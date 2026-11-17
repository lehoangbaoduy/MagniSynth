"""magnigan.models: single-channel Real-ESRGAN generator, U-Net discriminator and the
compact "fast" generator (GAN-FR20, GAN-FR21). Parameter names must match the official
checkpoints so the public weights load after adaptation (GAN-FR22)."""
import pytest

torch = pytest.importorskip("torch")

from magnigan.models import RRDBNet, SRVGGNetCompact, UNetDiscriminatorSN, build_generator  # noqa: E402

TINY = {"num_feat": 8, "num_block": 1, "num_grow_ch": 4}


@pytest.mark.parametrize("scale", [2, 4])
def test_rrdbnet_upscales_a_single_channel_image(scale):
    net = RRDBNet(scale=scale, **TINY).eval()
    with torch.no_grad():
        out = net(torch.rand(1, 1, 12, 16))
    assert out.shape == (1, 1, 12 * scale, 16 * scale)


def test_rrdbnet_x2_unshuffles_its_input_like_the_official_x2plus():
    assert RRDBNet(scale=2, **TINY).conv_first.in_channels == 4
    assert RRDBNet(num_in_ch=3, num_out_ch=3, scale=2, **TINY).conv_first.in_channels == 12
    assert RRDBNet(scale=4, **TINY).conv_first.in_channels == 1


def test_rrdbnet_parameter_names_match_the_official_checkpoints():
    keys = set(RRDBNet(scale=4, **TINY).state_dict())
    for key in ("conv_first.weight", "body.0.rdb1.conv1.weight", "body.0.rdb3.conv5.bias", "conv_body.weight",
                "conv_up1.weight", "conv_up2.weight", "conv_hr.weight", "conv_last.weight"):
        assert key in keys


def test_discriminator_scores_every_pixel_and_uses_spectral_norm():
    d = UNetDiscriminatorSN(num_in_ch=1, num_feat=8).eval()
    with torch.no_grad():
        out = d(torch.rand(1, 1, 32, 32))
    assert out.shape == (1, 1, 32, 32)
    keys = set(d.state_dict())
    assert "conv0.weight" in keys and "conv1.weight_orig" in keys and "conv9.weight" in keys


@pytest.mark.parametrize("scale", [2, 4])
def test_compact_generator_upscales(scale):
    net = SRVGGNetCompact(num_feat=8, num_conv=2, upscale=scale).eval()
    with torch.no_grad():
        out = net(torch.rand(1, 1, 10, 14))
    assert out.shape == (1, 1, 10 * scale, 14 * scale)
    assert "body.0.weight" in net.state_dict()


def test_build_generator_from_an_arch_description():
    net = build_generator({"name": "rrdbnet", "scale": 2, **TINY})
    assert isinstance(net, RRDBNet) and net.scale == 2
    net = build_generator({"name": "srvgg", "scale": 4, "num_feat": 8, "num_conv": 2, "act_type": "prelu"})
    assert isinstance(net, SRVGGNetCompact)
    with pytest.raises(ValueError, match="unknown"):
        build_generator({"name": "unet", "scale": 2})
    with pytest.raises(ValueError, match="scale"):
        build_generator({"name": "rrdbnet", "scale": 3, **TINY})


def test_initialisation_is_deterministic_under_a_seed():
    torch.manual_seed(7)
    a = RRDBNet(scale=2, **TINY).state_dict()
    torch.manual_seed(7)
    b = RRDBNet(scale=2, **TINY).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_an_incomplete_arch_description_is_refused_not_defaulted():
    # review L6: a card that omits num_block must not silently get 23
    with pytest.raises(ValueError, match="num_block"):
        build_generator({"name": "rrdbnet", "scale": 2, "num_feat": 8, "num_grow_ch": 4})
