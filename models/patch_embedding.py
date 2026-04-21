"""
PatchEmbeddingCNN and BranchEEGNetTransformer modules.
Extracts local spatio-temporal features via CNN and projects them into patch embeddings.
"""
import torch
from torch import nn, Tensor
from einops.layers.torch import Rearrange


class PatchEmbeddingCNN(nn.Module):
    def __init__(self, f1=8, kernel_size=64, D=2, pooling_size1=8, pooling_size2=8,
                 dropout_rate=0.3, number_channel=22, emb_size=16):
        super().__init__()
        f2 = D * f1
        self.cnn_module = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel_size), (1, 1), padding='same', bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f2, (number_channel, 1), (1, 1), groups=f1, padding='valid', bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, pooling_size1)),
            nn.Dropout(dropout_rate),
            nn.Conv2d(f2, f2, (1, 16), padding='same', bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, pooling_size2)),
            nn.Dropout(dropout_rate),
        )
        self.projection = nn.Sequential(
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.cnn_module(x)
        x = self.projection(x)
        return x


class BranchEEGNetTransformer(nn.Sequential):
    def __init__(self, heads=2, depth=6, emb_size=40, number_channel=22,
                 f1=8, kernel_size=64, D=2, pooling_size1=8, pooling_size2=8,
                 dropout_rate=0.3, **kwargs):
        super().__init__(
            PatchEmbeddingCNN(f1=f1, kernel_size=kernel_size, D=D,
                              pooling_size1=pooling_size1, pooling_size2=pooling_size2,
                              dropout_rate=dropout_rate, number_channel=number_channel,
                              emb_size=emb_size),
        )
