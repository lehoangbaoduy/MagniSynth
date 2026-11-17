"""MagniGAN networks (GAN-FR20, GAN-FR21). Importing this package needs PyTorch."""
from magnigan.models.discriminator import UNetDiscriminatorSN
from magnigan.models.rrdbnet import RRDBNet
from magnigan.models.srvgg import SRVGGNetCompact

SUPPORTED_SCALES = (2, 4)
_GENERATORS = {"rrdbnet": RRDBNet, "srvgg": SRVGGNetCompact}
_ARCH_KEYS = {
    "rrdbnet": ("num_feat", "num_block", "num_grow_ch"),
    "srvgg": ("num_feat", "num_conv", "act_type"),
}


def build_generator(arch: dict):
    """Build a single-channel generator from an architecture description such as
    {"name": "rrdbnet", "scale": 2, "num_block": 23} (as stored in model cards)."""
    name = arch.get("name")
    if name not in _GENERATORS:
        raise ValueError(f"unknown generator architecture {name!r}; expected one of {sorted(_GENERATORS)}")
    scale = arch.get("scale")
    if scale not in SUPPORTED_SCALES:
        raise ValueError(f"generator scale must be one of {SUPPORTED_SCALES}, not {scale!r}")
    missing = [key for key in _ARCH_KEYS[name] if key not in arch]
    if missing:   # no hidden architecture defaults (GAN-NFR6, review L6)
        raise ValueError(f"{name} architecture is missing {', '.join(missing)}")
    options = {key: arch[key] for key in _ARCH_KEYS[name]}
    if name == "rrdbnet":
        return RRDBNet(num_in_ch=1, num_out_ch=1, scale=scale, **options)
    return SRVGGNetCompact(num_in_ch=1, num_out_ch=1, upscale=scale, **options)


__all__ = ["RRDBNet", "SRVGGNetCompact", "UNetDiscriminatorSN", "build_generator", "SUPPORTED_SCALES"]
