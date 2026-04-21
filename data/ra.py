"""Riemannian Alignment (RA) utilities for EEG trials."""
import numpy as np
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann


_EPS = 1e-6


def compute_covariances(X, eps=_EPS):
    """Compute regularized trial-wise covariance matrices for X with shape [N, C, T]."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"compute_covariances expects [N, C, T], got shape {X.shape}")

    _, n_channels, n_times = X.shape
    covs = np.matmul(X, np.transpose(X, (0, 2, 1))) / max(n_times, 1)
    covs = 0.5 * (covs + np.transpose(covs, (0, 2, 1)))
    covs += eps * np.eye(n_channels, dtype=np.float64)[None, :, :]
    return covs.astype(np.float32)


def compute_mean_riemann_cov(X, max_iter=50, tol=1e-6):
    """Compute the Riemannian geometric mean covariance for trials X with shape [N, C, T]."""
    covs = compute_covariances(X)
    ref_cov = mean_riemann(covs, tol=float(tol), maxiter=int(max_iter))
    ref_cov = 0.5 * (ref_cov + ref_cov.T)
    return ref_cov.astype(np.float32)


def matrix_inv_sqrt(C):
    """Compute C^{-1/2} for a SPD reference covariance."""
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"matrix_inv_sqrt expects square matrix, got shape {C.shape}")
    C = 0.5 * (C + C.T)
    inv_sqrt = invsqrtm(C)
    inv_sqrt = np.real_if_close(inv_sqrt)
    inv_sqrt = 0.5 * (inv_sqrt + inv_sqrt.T)
    return inv_sqrt.astype(np.float32)


def apply_ra(X, ref_cov):
    """Apply RA to trials X with shape [N, C, T] using reference covariance ref_cov."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3:
        raise ValueError(f"apply_ra expects [N, C, T], got shape {X.shape}")

    inv_sqrt = matrix_inv_sqrt(ref_cov)
    aligned = np.einsum('cc,nct->nct', inv_sqrt, X, optimize=True)
    return aligned.astype(np.float32)
