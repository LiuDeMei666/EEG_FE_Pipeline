"""Deep CORAL loss for feature-level domain alignment."""
import torch


def _covariance_matrix(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError(f"Expected 2D features [B, D], got {tuple(features.shape)}")

    n_samples = features.size(0)
    if n_samples < 2:
        return features.new_zeros((features.size(1), features.size(1)))

    centered = features - features.mean(dim=0, keepdim=True)
    cov = centered.transpose(0, 1).matmul(centered)
    cov = cov / float(max(n_samples - 1, 1))
    return cov


def coral_loss(source_feat: torch.Tensor, target_feat: torch.Tensor) -> torch.Tensor:
    if source_feat.ndim != 2 or target_feat.ndim != 2:
        raise ValueError(
            f"coral_loss expects 2D tensors, got {tuple(source_feat.shape)} and {tuple(target_feat.shape)}"
        )
    if source_feat.size(1) != target_feat.size(1):
        raise ValueError(
            f"Feature dims must match for CORAL, got {source_feat.size(1)} and {target_feat.size(1)}"
        )
    if source_feat.size(0) < 2 or target_feat.size(0) < 2:
        return source_feat.new_zeros(())

    source_feat = source_feat.float()
    target_feat = target_feat.float()

    source_cov = _covariance_matrix(source_feat)
    target_cov = _covariance_matrix(target_feat)

    feat_dim = source_feat.size(1)
    diff = source_cov - target_cov
    loss = diff.pow(2).sum() / (4.0 * feat_dim * feat_dim)
    return loss



def pairwise_source_coral_loss(features: torch.Tensor, domain_ids: torch.Tensor, max_domains: int = 0):
    if features.ndim != 2:
        raise ValueError(f"Expected 2D features [B, D], got {tuple(features.shape)}")
    if domain_ids.ndim != 1:
        domain_ids = domain_ids.reshape(-1)
    if features.size(0) != domain_ids.size(0):
        raise ValueError(
            f"Feature batch and domain_ids must align, got {features.size(0)} and {domain_ids.size(0)}"
        )
    if features.size(0) < 2:
        return features.new_zeros(()), 0, 0

    unique_domains = torch.unique(domain_ids)
    valid_domains = []
    for domain in unique_domains.tolist():
        if int((domain_ids == domain).sum().item()) >= 2:
            valid_domains.append(int(domain))

    if len(valid_domains) < 2:
        return features.new_zeros(()), len(valid_domains), 0

    if max_domains and max_domains > 0 and len(valid_domains) > max_domains:
        perm = torch.randperm(len(valid_domains), device=features.device)
        valid_domains = [valid_domains[i] for i in perm[:max_domains].tolist()]

    pair_losses = []
    for i, domain_i in enumerate(valid_domains):
        feat_i = features[domain_ids == domain_i]
        for domain_j in valid_domains[i + 1:]:
            feat_j = features[domain_ids == domain_j]
            pair_losses.append(coral_loss(feat_i, feat_j))

    if not pair_losses:
        return features.new_zeros(()), len(valid_domains), 0

    loss = torch.stack(pair_losses).mean()
    return loss, len(valid_domains), len(pair_losses)
