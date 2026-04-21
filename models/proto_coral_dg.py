"""ProtoCORAL-DG wrapper that adds prototype-based classification on top of an existing backbone."""

import inspect

import torch
import torch.nn.functional as F
from torch import nn, Tensor


def _supports_return_features(module: nn.Module) -> bool:
    try:
        signature = inspect.signature(module.forward)
    except (TypeError, ValueError):
        return False
    return 'return_features' in signature.parameters


class ProtoCORALDGWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim: int, num_classes: int, temperature: float = 0.07):
        super().__init__()
        if feat_dim <= 0:
            raise ValueError(f'ProtoCORAL-DG requires feat_dim > 0, got {feat_dim}.')
        if num_classes <= 1:
            raise ValueError(f'ProtoCORAL-DG requires num_classes > 1, got {num_classes}.')

        self.backbone = backbone
        self.feat_dim = int(feat_dim)
        self.num_classes = int(num_classes)
        self.temperature = float(temperature)
        self.proto_sep = nn.Parameter(torch.randn(self.num_classes, self.feat_dim))
        self.register_buffer('proto_cpt', torch.zeros(self.num_classes, self.feat_dim))
        self.register_buffer('proto_cpt_initialized', torch.zeros(self.num_classes, dtype=torch.bool))

        self._backbone_has_extract_features = hasattr(backbone, 'extract_features') and callable(backbone.extract_features)
        self._backbone_supports_return_features = _supports_return_features(backbone)
        if not self._backbone_has_extract_features and not self._backbone_supports_return_features:
            raise ValueError(
                'ProtoCORAL-DG requires a backbone that exposes penultimate features via '
                'extract_features(x) or forward(x, return_features=True).'
            )

        classification_head = getattr(self.backbone, 'classification', None)
        if classification_head is not None:
            for param in classification_head.parameters():
                param.requires_grad_(False)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self, '_backbone_has_extract_features'):
            self._backbone_has_extract_features = hasattr(self.backbone, 'extract_features') and callable(self.backbone.extract_features)
        if not hasattr(self, '_backbone_supports_return_features'):
            self._backbone_supports_return_features = _supports_return_features(self.backbone)

    def _extract_backbone_outputs(self, x: Tensor):
        if self._backbone_has_extract_features:
            penultimate, token_features = self.backbone.extract_features(x)
            return penultimate, token_features

        output = self.backbone(x, return_features=True)
        if isinstance(output, dict):
            penultimate = output.get('features')
            token_features = output.get('token_features')
        elif isinstance(output, tuple) and len(output) >= 2:
            penultimate = output[0]
            token_features = output[2] if len(output) > 2 else None
        else:
            raise ValueError('Unsupported backbone output format for ProtoCORAL-DG feature extraction.')

        if penultimate is None:
            raise ValueError('Backbone did not provide penultimate features for ProtoCORAL-DG.')
        return penultimate, token_features

    def cosine_logits(self, feat: Tensor) -> Tensor:
        if self.temperature <= 0:
            raise ValueError(f'ProtoCORAL-DG temperature must be > 0, got {self.temperature}.')
        feat_n = F.normalize(feat, dim=-1)
        proto_sep_n = F.normalize(self.proto_sep, dim=-1)
        return feat_n @ proto_sep_n.t() / self.temperature

    @torch.no_grad()
    def update_compact_prototypes_ema(self, feat: Tensor, y: Tensor, momentum: float = 0.9):
        if feat.ndim != 2:
            feat = feat.reshape(feat.size(0), -1)
        y = y.reshape(-1).long()
        momentum = float(momentum)
        for cls_idx in range(self.num_classes):
            cls_mask = (y == cls_idx)
            if int(cls_mask.sum().item()) == 0:
                continue
            mean_feat = feat[cls_mask].mean(dim=0)
            if not bool(self.proto_cpt_initialized[cls_idx].item()):
                self.proto_cpt[cls_idx].copy_(mean_feat)
                self.proto_cpt_initialized[cls_idx] = True
            else:
                self.proto_cpt[cls_idx].mul_(momentum).add_(mean_feat * (1.0 - momentum))

    def extract_features(self, x: Tensor):
        return self._extract_backbone_outputs(x)

    def classify(self, penultimate: Tensor) -> Tensor:
        return self.cosine_logits(penultimate)

    def forward(self, x: Tensor, return_features: bool = False):
        penultimate, token_features = self.extract_features(x)
        logits = self.classify(penultimate)
        if return_features:
            return {
                'logits': logits,
                'features': penultimate,
                'token_features': token_features,
            }
        return token_features, logits
