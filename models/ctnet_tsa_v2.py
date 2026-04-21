"""CTNetTSA2: compact CNN + TSA v2 backbone without Transformer or positional encoding."""

import torch
from torch import nn, Tensor
from einops.layers.torch import Rearrange

from .ctnet import number_class_channel
from .heads import ClassificationHead


TSA_FAMILY_POOL_SIZE1 = 4
TSA_FAMILY_POOL_SIZE2 = 8


class TemporalChannelResidualGate(nn.Module):
    def __init__(self, channels, time_kernel=9, reduction=4, gate_scale=0.5):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.gate_scale = float(gate_scale)
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )
        self.temporal_conv = nn.Conv1d(
            1,
            1,
            kernel_size=time_kernel,
            padding=time_kernel // 2,
            bias=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        batch_size, channels, _, timesteps = x.shape
        channel_context = x.mean(dim=(2, 3))
        channel_gate = torch.sigmoid(self.channel_mlp(channel_context)).view(batch_size, channels, 1, 1)

        temporal_context = x.mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        temporal_gate = torch.sigmoid(self.temporal_conv(temporal_context)).view(batch_size, 1, 1, timesteps)

        gate = channel_gate * temporal_gate
        return x + self.gate_scale * x * gate


class CNNBackboneTSAV2(nn.Module):
    def __init__(
        self,
        f1=8,
        kernel_size=64,
        D=2,
        pooling_size1=4,
        pooling_size2=8,
        dropout_rate=0.3,
        number_channel=22,
        tsa_reduction=4,
        tsa_time_kernel=9,
        tsa_gate_scale=0.5,
    ):
        super().__init__()
        pooling_size1 = TSA_FAMILY_POOL_SIZE1
        pooling_size2 = TSA_FAMILY_POOL_SIZE2
        f2 = D * f1

        self.temporal_conv = nn.Conv2d(1, f1, (1, kernel_size), (1, 1), padding='same', bias=False)
        self.temporal_bn = nn.BatchNorm2d(f1)
        self.spatial_conv = nn.Conv2d(
            f1,
            f2,
            (number_channel, 1),
            (1, 1),
            groups=f1,
            padding='valid',
            bias=False,
        )
        self.spatial_bn = nn.BatchNorm2d(f2)
        self.spatial_activation = nn.ELU()
        self.spatial_pool = nn.AvgPool2d((1, pooling_size1))
        self.spatial_drop = nn.Dropout(dropout_rate)

        self.temporal_refine = nn.Conv2d(f2, f2, (1, 16), padding='same', bias=False)
        self.temporal_refine_bn = nn.BatchNorm2d(f2)
        self.temporal_refine_activation = nn.ELU()
        self.temporal_refine_pool = nn.AvgPool2d((1, pooling_size2))
        self.temporal_refine_drop = nn.Dropout(dropout_rate)
        self.tsa = TemporalChannelResidualGate(
            channels=f2,
            time_kernel=tsa_time_kernel,
            reduction=tsa_reduction,
            gate_scale=tsa_gate_scale,
        )

        self.projection = Rearrange('b e h w -> b (h w) e')

    def forward(self, x: Tensor) -> Tensor:
        x = self.temporal_bn(self.temporal_conv(x))
        x = self.spatial_conv(x)
        x = self.spatial_bn(x)
        x = self.spatial_activation(x)
        x = self.spatial_pool(x)
        x = self.spatial_drop(x)
        x = self.temporal_refine(x)
        x = self.temporal_refine_bn(x)
        x = self.temporal_refine_activation(x)
        x = self.temporal_refine_pool(x)
        x = self.temporal_refine_drop(x)
        x = self.tsa(x)
        return self.projection(x)


# Backward-compatible alias for older checkpoints / imports.
PatchEmbeddingCNNTSaV2 = CNNBackboneTSAV2


class EEGTSAV2(nn.Module):
    def __init__(
        self,
        database_type='A',
        eeg1_f1=8,
        eeg1_kernel_size=64,
        eeg1_D=2,
        eeg1_pooling_size1=4,
        eeg1_pooling_size2=8,
        eeg1_dropout_rate=0.3,
        flatten_eeg1=600,
        tsa_reduction=4,
        tsa_time_kernel=9,
        tsa_gate_scale=0.5,
        **kwargs,
    ):
        super().__init__()
        eeg1_pooling_size1 = TSA_FAMILY_POOL_SIZE1
        eeg1_pooling_size2 = TSA_FAMILY_POOL_SIZE2
        self.number_class, self.number_channel = number_class_channel(database_type)
        self.flatten_eeg1 = flatten_eeg1

        self.cnn = CNNBackboneTSAV2(
            f1=eeg1_f1,
            kernel_size=eeg1_kernel_size,
            D=eeg1_D,
            pooling_size1=eeg1_pooling_size1,
            pooling_size2=eeg1_pooling_size2,
            dropout_rate=eeg1_dropout_rate,
            number_channel=self.number_channel,
            tsa_reduction=tsa_reduction,
            tsa_time_kernel=tsa_time_kernel,
            tsa_gate_scale=tsa_gate_scale,
        )
        self.flatten = nn.Flatten()
        self.classification = ClassificationHead(self.flatten_eeg1, self.number_class)

    def __setstate__(self, state):
        self.__dict__.update(state)

    def extract_token_features(self, x):
        return self.cnn(x)

    def extract_features(self, x):
        token_features = self.extract_token_features(x)
        penultimate = self.flatten(token_features)
        return penultimate, token_features

    def classify(self, penultimate):
        return self.classification(penultimate)

    def forward(self, x, return_features=False):
        penultimate, token_features = self.extract_features(x)
        logits = self.classify(penultimate)
        if return_features:
            return {
                'logits': logits,
                'features': penultimate,
                'token_features': token_features,
            }
        return token_features, logits


# Backward-compatible alias for older checkpoints / builder imports.
EEGTransformerTSAV2 = EEGTSAV2
