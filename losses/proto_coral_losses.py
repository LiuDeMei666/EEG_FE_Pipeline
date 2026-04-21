"""Loss helpers for ProtoCORAL-DG."""

import torch
import torch.nn.functional as F


def _safe_zero_like(reference: torch.Tensor) -> torch.Tensor:
    return reference.new_zeros(())


def safe_covariance_matrix(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError(f'Expected 2D features [N, D], got {tuple(features.shape)}')
    n_samples = int(features.size(0))
    if n_samples < 2:
        return features.new_zeros((features.size(1), features.size(1)))
    centered = features - features.mean(dim=0, keepdim=True)
    return centered.transpose(0, 1).matmul(centered) / float(max(n_samples - 1, 1))


def compactness_loss(feat: torch.Tensor, labels: torch.Tensor, proto_cpt: torch.Tensor, initialized: torch.Tensor | None = None) -> torch.Tensor:
    if feat.ndim != 2:
        feat = feat.reshape(feat.size(0), -1)
    labels = labels.reshape(-1).long()
    if feat.size(0) == 0:
        return _safe_zero_like(feat)

    feat_n = F.normalize(feat, dim=-1)
    proto_n = F.normalize(proto_cpt, dim=-1)
    target_proto = proto_n[labels]
    if initialized is not None:
        valid_mask = initialized[labels].bool()
        if int(valid_mask.sum().item()) == 0:
            return _safe_zero_like(feat)
        feat_n = feat_n[valid_mask]
        target_proto = target_proto[valid_mask]
    return ((feat_n - target_proto) ** 2).sum(dim=-1).mean()


def separation_margin_loss(feat: torch.Tensor, labels: torch.Tensor, proto_sep: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    if feat.ndim != 2:
        feat = feat.reshape(feat.size(0), -1)
    labels = labels.reshape(-1).long()
    if feat.size(0) == 0:
        return _safe_zero_like(feat)

    feat_n = F.normalize(feat, dim=-1)
    proto_n = F.normalize(proto_sep, dim=-1)
    pos = (feat_n * proto_n[labels]).sum(dim=-1, keepdim=True)
    all_scores = feat_n @ proto_n.t()
    mask = F.one_hot(labels, num_classes=proto_sep.size(0)).bool()
    neg = all_scores.masked_fill(mask, float('-inf'))
    loss = F.relu(float(margin) - pos + neg)
    valid = ~torch.isinf(loss)
    if not bool(valid.any().item()):
        return _safe_zero_like(feat)
    return loss[valid].mean()


def prototype_expansion_loss(proto_sep: torch.Tensor) -> torch.Tensor:
    if proto_sep.ndim != 2 or proto_sep.size(0) == 0:
        return _safe_zero_like(proto_sep)
    return -proto_sep.norm(dim=-1).mean()


def class_conditional_coral_loss(
    feat: torch.Tensor,
    labels: torch.Tensor,
    domain_ids: torch.Tensor,
    proto_cpt: torch.Tensor,
    num_classes: int,
    initialized: torch.Tensor | None = None,
):
    if feat.ndim != 2:
        feat = feat.reshape(feat.size(0), -1)
    labels = labels.reshape(-1).long()
    domain_ids = domain_ids.reshape(-1).long()
    if feat.size(0) == 0:
        return _safe_zero_like(feat), 0, 0
    if feat.size(0) != labels.size(0) or feat.size(0) != domain_ids.size(0):
        raise ValueError(
            'class_conditional_coral_loss expects aligned feat/labels/domain_ids, got '
            f'{feat.size(0)}, {labels.size(0)}, {domain_ids.size(0)}'
        )

    feat = feat.float()
    proto_cpt = proto_cpt.float()
    feat_dim = feat.size(1)
    total = _safe_zero_like(feat)
    valid_class_count = 0
    total_pair_count = 0

    for cls_idx in range(int(num_classes)):
        if initialized is not None and not bool(initialized[cls_idx].item()):
            continue
        class_mask = (labels == cls_idx)
        if int(class_mask.sum().item()) < 4:
            continue

        domains_c = torch.unique(domain_ids[class_mask])
        covariances = {}
        for domain in domains_c.tolist():
            mask_cd = class_mask & (domain_ids == int(domain))
            feat_cd = feat[mask_cd]
            if int(feat_cd.size(0)) < 2:
                continue
            centered = feat_cd - proto_cpt[cls_idx].unsqueeze(0)
            covariances[int(domain)] = safe_covariance_matrix(centered)

        domain_keys = sorted(covariances.keys())
        if len(domain_keys) < 2:
            continue

        class_loss = _safe_zero_like(feat)
        class_pair_count = 0
        for i, domain_i in enumerate(domain_keys):
            cov_i = covariances[domain_i]
            for domain_j in domain_keys[i + 1:]:
                cov_j = covariances[domain_j]
                diff = cov_i - cov_j
                class_loss = class_loss + diff.pow(2).sum() / (4.0 * feat_dim * feat_dim)
                class_pair_count += 1

        if class_pair_count > 0:
            total = total + class_loss / float(class_pair_count)
            valid_class_count += 1
            total_pair_count += class_pair_count

    if valid_class_count == 0:
        return _safe_zero_like(feat), 0, 0
    return total / float(valid_class_count), valid_class_count, total_pair_count
