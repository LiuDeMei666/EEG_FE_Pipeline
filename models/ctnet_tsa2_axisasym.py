"""CTNetTSA2 variant with a TSception-inspired hemispheric asymmetry spatial branch."""

import torch
from torch import nn, Tensor
from einops.layers.torch import Rearrange

from .ctnet import number_class_channel
from .heads import ClassificationHead
from .ctnet_tsa_v2 import TemporalChannelResidualGate


TSA_FAMILY_POOL_SIZE1 = 4
TSA_FAMILY_POOL_SIZE2 = 8


DATASET_HEMISPHERE_LAYOUTS = {
    'A': {
        'order': [
            'Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
            'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
            'CP3', 'CP1', 'CPz', 'CP2', 'CP4',
            'P1', 'Pz', 'P2', 'POz',
        ],
        'left': {'FC3', 'FC1', 'C5', 'C3', 'C1', 'CP3', 'CP1', 'P1'},
        'right': {'FC2', 'FC4', 'C2', 'C4', 'C6', 'CP2', 'CP4', 'P2'},
        'mid': {'Fz', 'FCz', 'Cz', 'CPz', 'Pz', 'POz'},
    },
    'B': {
        # BCI Competition IV-2b uses three bipolar channels: C3, Cz, C4.
        'order': ['C3', 'Cz', 'C4'],
        'left': {'C3'},
        'right': {'C4'},
        'mid': {'Cz'},
    },
    'PhysionetMI': {
        # Channel order follows the cached MNE epochs saved by data/physionet_mi.py.
        'order': [
            'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6',
            'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
            'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6',
            'Fp1', 'Fpz', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8',
            'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8',
            'FT7', 'FT8', 'T7', 'T8', 'T9', 'T10', 'TP7', 'TP8',
            'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8',
            'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2', 'Iz',
        ],
        'left': {
            'FC5', 'FC3', 'FC1', 'C5', 'C3', 'C1', 'CP5', 'CP3', 'CP1',
            'Fp1', 'AF7', 'AF3', 'F7', 'F5', 'F3', 'F1', 'FT7', 'T7', 'T9', 'TP7',
            'P7', 'P5', 'P3', 'P1', 'PO7', 'PO3', 'O1',
        },
        'right': {
            'FC2', 'FC4', 'FC6', 'C2', 'C4', 'C6', 'CP2', 'CP4', 'CP6',
            'Fp2', 'AF4', 'AF8', 'F2', 'F4', 'F6', 'F8', 'FT8', 'T8', 'T10', 'TP8',
            'P2', 'P4', 'P6', 'P8', 'PO4', 'PO8', 'O2',
        },
        'mid': {'FCz', 'Cz', 'CPz', 'Fpz', 'AFz', 'Fz', 'Pz', 'POz', 'Oz', 'Iz'},
    },
}


def _indices(channel_names, selected):
    return [idx for idx, name in enumerate(channel_names) if name in selected]


def _resolve_hemisphere_indices(dataset_type: str, number_channel: int):
    layout = DATASET_HEMISPHERE_LAYOUTS.get(str(dataset_type))
    if layout is None:
        supported = ', '.join(sorted(DATASET_HEMISPHERE_LAYOUTS.keys()))
        raise ValueError(
            f'CTNetTSA2AxisAsym currently supports hemisphere layouts for '
            f'dataset_type in {{{supported}}}, got {dataset_type!r}.'
        )

    channel_order = list(layout['order'])
    if len(channel_order) != int(number_channel):
        raise ValueError(
            f'Hemisphere layout for dataset_type={dataset_type!r} expects '
            f'{len(channel_order)} channels, got number_channel={number_channel}.'
        )

    left_idx = _indices(channel_order, layout['left'])
    right_idx = _indices(channel_order, layout['right'])
    mid_idx = _indices(channel_order, layout['mid'])
    if not left_idx or not right_idx:
        raise ValueError(
            f'Hemisphere layout for dataset_type={dataset_type!r} must define '
            'at least one left and one right channel.'
        )
    return left_idx, right_idx, mid_idx


class HemisphereAsymmetryBranch(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dataset_type: str,
        number_channel: int,
        asym_scale: float = 0.15,
    ):
        super().__init__()
        self.asym_scale = float(asym_scale)
        self.left_idx, self.right_idx, self.mid_idx = _resolve_hemisphere_indices(dataset_type, number_channel)
        self.spatial_asym_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(3, 1),
            stride=(1, 1),
            groups=in_channels,
            bias=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        left = x[:, :, self.left_idx, :].mean(dim=2, keepdim=True)
        right = x[:, :, self.right_idx, :].mean(dim=2, keepdim=True)
        if self.mid_idx:
            mid = x[:, :, self.mid_idx, :].mean(dim=2, keepdim=True)
        else:
            mid = 0.5 * (left + right)
        asym_input = torch.cat([left, right, left - right + 0.5 * mid], dim=2)
        return self.asym_scale * self.spatial_asym_conv(asym_input)


class CNNBackboneTSA2AxisAsym(nn.Module):
    def __init__(
        self,
        f1=8,
        kernel_size=64,
        D=2,
        pooling_size1=4,
        pooling_size2=8,
        dropout_rate=0.3,
        dataset_type='A',
        number_channel=22,
        tsa_reduction=4,
        tsa_time_kernel=9,
        tsa_gate_scale=0.5,
        asym_branch_scale=0.15,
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
        self.hemisphere_branch = HemisphereAsymmetryBranch(
            f1,
            f2,
            dataset_type=dataset_type,
            number_channel=number_channel,
            asym_scale=asym_branch_scale,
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
        self.axis_gate = TemporalChannelResidualGate(
            channels=f2,
            time_kernel=tsa_time_kernel,
            reduction=tsa_reduction,
            gate_scale=tsa_gate_scale,
        )

        self.projection = Rearrange('b e h w -> b (h w) e')

    def forward(self, x: Tensor) -> Tensor:
        x = self.temporal_bn(self.temporal_conv(x))
        spatial_main = self.spatial_conv(x)
        spatial_asym = self.hemisphere_branch(x)
        x = self.spatial_bn(spatial_main + spatial_asym)
        x = self.spatial_activation(x)
        x = self.spatial_pool(x)
        x = self.spatial_drop(x)
        x = self.temporal_refine(x)
        x = self.temporal_refine_bn(x)
        x = self.temporal_refine_activation(x)
        x = self.temporal_refine_pool(x)
        x = self.temporal_refine_drop(x)
        x = self.axis_gate(x)
        return self.projection(x)


class EEGTSA2AxisAsym(nn.Module):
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
        asym_branch_scale=0.15,
        **kwargs,
    ):
        super().__init__()
        eeg1_pooling_size1 = TSA_FAMILY_POOL_SIZE1
        eeg1_pooling_size2 = TSA_FAMILY_POOL_SIZE2
        self.number_class, self.number_channel = number_class_channel(database_type)
        self.flatten_eeg1 = flatten_eeg1

        self.cnn = CNNBackboneTSA2AxisAsym(
            f1=eeg1_f1,
            kernel_size=eeg1_kernel_size,
            D=eeg1_D,
            pooling_size1=eeg1_pooling_size1,
            pooling_size2=eeg1_pooling_size2,
            dropout_rate=eeg1_dropout_rate,
            dataset_type=database_type,
            number_channel=self.number_channel,
            tsa_reduction=tsa_reduction,
            tsa_time_kernel=tsa_time_kernel,
            tsa_gate_scale=tsa_gate_scale,
            asym_branch_scale=asym_branch_scale,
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
