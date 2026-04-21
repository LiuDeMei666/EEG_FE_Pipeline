import random
import torch


def gaussian_noise(x, std=0.05):
    return x + torch.randn_like(x) * float(std)


def temporal_mask(x, mask_ratio=0.1):
    if mask_ratio <= 0:
        return x
    length = x.size(-1)
    mask_len = max(1, int(length * float(mask_ratio)))
    if mask_len >= length:
        return torch.zeros_like(x)
    start = random.randint(0, length - mask_len)
    out = x.clone()
    out[..., start:start + mask_len] = 0.0
    return out


def channel_dropout(x, dropout_ratio=0.1):
    if dropout_ratio <= 0:
        return x
    n_channels = x.size(1)
    n_drop = max(1, int(n_channels * float(dropout_ratio)))
    if n_drop >= n_channels:
        return torch.zeros_like(x)
    channel_idx = torch.randperm(n_channels, device=x.device)[:n_drop]
    out = x.clone()
    out[:, channel_idx, :] = 0.0
    return out


def bandstop_perturbation(x, prob=0.3, min_ratio=0.02, max_ratio=0.12):
    if prob <= 0 or random.random() > float(prob):
        return x
    length = x.size(-1)
    spec = torch.fft.rfft(x, dim=-1)
    freq_bins = spec.size(-1)
    min_bins = max(1, int(freq_bins * float(min_ratio)))
    max_bins = max(min_bins, int(freq_bins * float(max_ratio)))
    band_bins = random.randint(min_bins, max_bins)
    if band_bins >= freq_bins:
        band_bins = freq_bins - 1
    start = random.randint(1, max(1, freq_bins - band_bins - 1))
    spec[..., start:start + band_bins] = 0
    return torch.fft.irfft(spec, n=length, dim=-1).to(x.dtype)


def corrupt_eeg(x, config):
    if x.ndim != 3:
        raise ValueError(f'Expected x with shape [B, C, T], got {tuple(x.shape)}')

    noisy = x.clone()
    ops = [
        ('gaussian', lambda z: gaussian_noise(z, std=config.get('corrupt_gaussian_std', 0.05))),
        ('temporal_mask', lambda z: temporal_mask(z, mask_ratio=config.get('corrupt_temporal_mask_ratio', 0.1))),
        ('channel_dropout', lambda z: channel_dropout(z, dropout_ratio=config.get('corrupt_channel_dropout_ratio', 0.1))),
        ('bandstop', lambda z: bandstop_perturbation(z, prob=1.0, min_ratio=0.02, max_ratio=0.12)),
    ]

    enabled_ops = [op for name, op in ops if name != 'bandstop' or float(config.get('corrupt_bandstop_prob', 0.3)) > 0]
    n_ops = random.randint(1, min(2, len(enabled_ops)))
    chosen = random.sample(enabled_ops, k=n_ops)
    for op in chosen:
        noisy = op(noisy)

    return noisy
