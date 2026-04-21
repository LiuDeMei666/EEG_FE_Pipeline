"""BatchNorm adaptation helpers for online test-time adaptation."""
import torch.nn as nn


def _batchnorm_types():
    return (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def configure_bn_adapt(model):
    """Keep model in eval mode except BN layers, which update running stats online."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, _batchnorm_types()):
            module.train()
    return model
