"""Tent-style entropy minimization helpers for online TTA."""
import torch
import torch.nn as nn


def _batchnorm_types():
    return (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def softmax_entropy(logits):
    probs = torch.softmax(logits, dim=1)
    return -(probs * torch.log_softmax(logits, dim=1)).sum(dim=1)


def configure_tent_model(model, update_scope='bn_affine_only'):
    if update_scope != 'bn_affine_only':
        raise ValueError(f'Unsupported update_scope: {update_scope}')

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    for module in model.modules():
        if isinstance(module, _batchnorm_types()):
            module.train()
            if module.affine:
                module.weight.requires_grad_(True)
                module.bias.requires_grad_(True)
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
    return model


def collect_tent_params(model, update_scope='bn_affine_only'):
    params = []
    names = []
    if update_scope != 'bn_affine_only':
        raise ValueError(f'Unsupported update_scope: {update_scope}')

    for module_name, module in model.named_modules():
        if isinstance(module, _batchnorm_types()) and module.affine:
            params.append(module.weight)
            params.append(module.bias)
            names.extend([f'{module_name}.weight', f'{module_name}.bias'])
    return params, names


def setup_tent(model, lr=1e-4, update_scope='bn_affine_only'):
    model = configure_tent_model(model, update_scope=update_scope)
    params, names = collect_tent_params(model, update_scope=update_scope)
    if not params:
        raise ValueError('Tent found no trainable BN affine parameters.')
    optimizer = torch.optim.Adam(params, lr=float(lr))
    return model, optimizer, names
