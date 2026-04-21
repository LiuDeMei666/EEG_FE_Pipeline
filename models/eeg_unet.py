import torch
from torch import nn
import torch.nn.functional as F

def _group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1

class ConvNormAct1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.norm = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.act = nn.ELU(inplace=True)
        self.proj = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.proj_norm = nn.GroupNorm(_group_count(out_channels), out_channels)

    def forward(self, x):
        x = self.act(self.norm(self.conv(x)))
        x = self.act(self.proj_norm(self.proj(x)))
        return x

class SEBlock1d(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)
        self.act = nn.ELU(inplace=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        scale = self.pool(x)
        scale = self.act(self.fc1(scale))
        scale = self.gate(self.fc2(scale))
        return x * scale

class Bottleneck1d(nn.Module):
    def __init__(self, channels, kernel_size=7, use_se=True):
        super().__init__()
        padding1 = kernel_size // 2
        padding2 = 2 * (kernel_size // 2)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding1, dilation=1)
        self.norm1 = nn.GroupNorm(_group_count(channels), channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding2, dilation=2)
        self.norm2 = nn.GroupNorm(_group_count(channels), channels)
        self.act = nn.ELU(inplace=True)
        self.se = SEBlock1d(channels) if use_se else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.act(self.norm1(self.conv1(x)))
        x = self.act(self.norm2(self.conv2(x)))
        x = self.se(x)
        return x + residual

class EEGUNet(nn.Module):
    def __init__(self, in_channels, base_channels=(32, 64, 128), kernel_size=9, use_se=True):
        super().__init__()
        c1, c2, c3 = base_channels
        self.in_channels = int(in_channels)
        self.enc1 = ConvNormAct1d(self.in_channels, c1, kernel_size=kernel_size)
        self.enc2 = ConvNormAct1d(c1, c2, kernel_size=kernel_size)
        self.enc3 = ConvNormAct1d(c2, c3, kernel_size=kernel_size)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)
        self.bottleneck = Bottleneck1d(c3, kernel_size=kernel_size, use_se=use_se)
        self.dec3 = ConvNormAct1d(c3 + c3, c3, kernel_size=kernel_size)
        self.dec2 = ConvNormAct1d(c3 + c2, c2, kernel_size=kernel_size)
        self.dec1 = ConvNormAct1d(c2 + c1, c1, kernel_size=kernel_size)
        self.noise_head = nn.Conv1d(c1, self.in_channels, kernel_size=1)

    def _upsample_to(self, x, target_length):
        return F.interpolate(x, size=target_length, mode='linear', align_corners=False)

    def _forward_3d(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self._upsample_to(b, e3.size(-1))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self._upsample_to(d3, e2.size(-1))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self._upsample_to(d2, e1.size(-1))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        noise_hat = self.noise_head(d1)
        clean_hat = x - noise_hat
        return clean_hat, noise_hat

    def forward(self, x, return_noise=False):
        input_rank = x.ndim
        if input_rank == 4:
            if x.size(1) != 1:
                raise ValueError(f'Expected 4D EEG input [B, 1, C, T], got {tuple(x.shape)}')
            x_3d = x.squeeze(1)
        elif input_rank == 3:
            x_3d = x
        else:
            raise ValueError(f'Expected input rank 3 or 4, got rank {input_rank}')

        clean_hat, noise_hat = self._forward_3d(x_3d)

        if input_rank == 4:
            clean_hat = clean_hat.unsqueeze(1)
            noise_hat = noise_hat.unsqueeze(1)

        if return_noise:
            return clean_hat, noise_hat
        return clean_hat

