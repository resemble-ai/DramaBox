"""Basic signal checks before saving generated speech."""

import torch


def validate_waveform(waveform, sample_rate):
    if waveform.ndim != 2 or waveform.shape[-1] < sample_rate // 4:
        raise ValueError("Expected at least 250 ms of channels-first audio")
    if not torch.isfinite(waveform).all():
        raise ValueError("Generated audio contains NaN or infinity")
    if waveform.float().std(dim=-1).min() < 1e-4:
        raise ValueError("Generated audio is silent or constant")
    if (waveform.abs() >= 1).float().mean() > 0.01:
        raise ValueError("More than 1% of the generated signal is clipped")
