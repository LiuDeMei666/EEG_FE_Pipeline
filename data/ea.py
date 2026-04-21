"""Euclidean Alignment (EA) utilities for EEG trials."""
import numpy as np


_EPS = 1e-10


def compute_mean_cov(X):
    """Compute the arithmetic mean covariance for trials X with shape [N, C, T]."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"compute_mean_cov expects [N, C, T], got shape {X.shape}")

    n_trials, n_channels, _ = X.shape
    mean_cov = np.zeros((n_channels, n_channels), dtype=np.float64)

    for trial in X:
        cov = trial @ trial.T
        mean_cov += cov

    mean_cov /= max(n_trials, 1)
    mean_cov = 0.5 * (mean_cov + mean_cov.T)
    return mean_cov.astype(np.float32)


def matrix_inv_sqrt(C):
    """Compute C^{-1/2} for a symmetric positive semi-definite matrix."""
    C = np.asarray(C, dtype=np.float64)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"matrix_inv_sqrt expects square matrix, got shape {C.shape}")

    C = 0.5 * (C + C.T)
    eigvals, eigvecs = np.linalg.eigh(C)
    eigvals = np.clip(eigvals, _EPS, None)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    inv_sqrt = 0.5 * (inv_sqrt + inv_sqrt.T)
    return inv_sqrt.astype(np.float32)


def apply_ea(X, ref_cov):
    """Apply EA to trials X with shape [N, C, T] using reference covariance ref_cov."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3:
        raise ValueError(f"apply_ea expects [N, C, T], got shape {X.shape}")

    inv_sqrt = matrix_inv_sqrt(ref_cov).astype(np.float32)
    aligned = np.einsum('cc,nct->nct', inv_sqrt, X, optimize=True)
    return aligned.astype(np.float32)
