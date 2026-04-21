"""
EEGTransformer — the main CTNet model.
Combines CNN patch embedding + Positional Encoding + Transformer Encoder + Classifier.
"""
import math
import torch
from torch import nn

from .patch_embedding import BranchEEGNetTransformer
from .transformer import TransformerEncoder, PositionalEncoding
from .heads import ClassificationHead


CTNET_POOL_SIZE1 = 8
CTNET_POOL_SIZE2 = 8


def number_class_channel(dataset_type):
    """Return (n_classes, n_channels) for the given dataset type."""
    if dataset_type == 'A':
        return 4, 22
    elif dataset_type == 'B':
        return 2, 3
    elif dataset_type == 'HGD':
        return 4, 128
    elif dataset_type == 'PhysionetMI':
        return 5, 64
    elif dataset_type == 'SleepEDFx':
        return 5, 1
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


class EEGTransformer(nn.Module):
    def __init__(self, heads=2, emb_size=16, depth=6, database_type='A',
                 eeg1_f1=8, eeg1_kernel_size=64, eeg1_D=2,
                 eeg1_pooling_size1=8, eeg1_pooling_size2=8,
                 eeg1_dropout_rate=0.3, eeg1_number_channel=22,
                 flatten_eeg1=600, use_transformer=True, **kwargs):
        super().__init__()
        # CTNet keeps the original 8/8 pooling regardless of config values.
        eeg1_pooling_size1 = CTNET_POOL_SIZE1
        eeg1_pooling_size2 = CTNET_POOL_SIZE2
        self.number_class, self.number_channel = number_class_channel(database_type)
        self.emb_size = emb_size
        self.flatten_eeg1 = flatten_eeg1
        self.use_transformer = bool(use_transformer)

        self.cnn = BranchEEGNetTransformer(
            heads, depth, emb_size, number_channel=self.number_channel,
            f1=eeg1_f1, kernel_size=eeg1_kernel_size, D=eeg1_D,
            pooling_size1=eeg1_pooling_size1, pooling_size2=eeg1_pooling_size2,
            dropout_rate=eeg1_dropout_rate,
        )
        self.position = PositionalEncoding(emb_size, dropout=0.1)
        self.trans = TransformerEncoder(heads, depth, emb_size)
        self.flatten = nn.Flatten()
        self.classification = ClassificationHead(self.flatten_eeg1, self.number_class)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self, 'use_transformer'):
            self.use_transformer = True

    def extract_token_features(self, x):
        cnn = self.cnn(x)
        cnn = cnn * math.sqrt(self.emb_size)
        cnn = self.position(cnn)
        if getattr(self, 'use_transformer', True):
            trans = self.trans(cnn)
            token_features = cnn + trans
        else:
            token_features = cnn
        return token_features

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
                "logits": logits,
                "features": penultimate,
                "token_features": token_features,
            }
        return token_features, logits
