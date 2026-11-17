"""MagniGAN: GAN magnification synthesis for MagniSynth.

Spec: plan/GAN_plan/gan_magnification_PRD.md. Progress: plan/GAN_plan/gan_progress.md.

Import discipline (GAN-NFR8 / GAN-FR49): modules that need PyTorch import it
themselves; this package root imports nothing heavy, so the data-preparation
modules (config, align, normalise, splits, bundle) work without PyTorch and
``magniprep`` can probe for ``magnigan`` without paying for torch.
"""
