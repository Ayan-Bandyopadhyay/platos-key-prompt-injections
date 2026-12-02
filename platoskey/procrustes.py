"""Closed-form Orthogonal Procrustes + Global Scale and Generalized Procrustes Hub."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class ProcrustesMap:
    """Direct closed-form orthogonal Procrustes + global scale map (src -> dst)."""

    src_name: str
    dst_name: str
    mu_src: np.ndarray  # (d_src,)
    mu_dst: np.ndarray  # (d_dst,)
    R: np.ndarray  # (d_src, d_dst) semi-orthogonal
    scale: float
    dst_mean_norm: float

    def transform(self, x: np.ndarray, match_norm: bool = False) -> np.ndarray:
        """Map hidden state(s) from src space to dst space."""
        x_arr = np.asarray(x, dtype=np.float32)
        out = self.mu_dst + self.scale * ((x_arr - self.mu_src) @ self.R)
        if match_norm:
            norms = np.linalg.norm(out, axis=-1, keepdims=True)
            out = out * (self.dst_mean_norm / np.maximum(norms, 1e-8))
        return out.astype(np.float32)


@dataclass
class SpokeKey:
    """A single model's key into and out of the canonical Platonic Hub."""

    model_name: str
    model_id: str
    layer_idx: int
    hidden_dim: int
    hub_dim: int
    mu: np.ndarray  # (hidden_dim,)
    R: np.ndarray  # (hidden_dim, hub_dim), R^T R = I
    enc_scale: float  # spoke -> hub
    dec_scale: float  # hub -> spoke
    mean_norm: float  # typical L2 norm of native hidden states at layer_idx

    def encode(self, h: np.ndarray) -> np.ndarray:
        """Project a native hidden state into the compact canonical hub space."""
        h_arr = np.asarray(h, dtype=np.float32)
        return (self.enc_scale * ((h_arr - self.mu) @ self.R)).astype(np.float32)

    def decode(self, z: np.ndarray, match_norm: bool = False) -> np.ndarray:
        """Reconstruct a native hidden state from a canonical hub vector."""
        z_arr = np.asarray(z, dtype=np.float32)
        h_hat = self.mu + self.dec_scale * (z_arr @ self.R.T)
        if match_norm:
            norms = np.linalg.norm(h_hat, axis=-1, keepdims=True)
            h_hat = h_hat * (self.mean_norm / np.maximum(norms, 1e-8))
        return h_hat.astype(np.float32)


def fit_procrustes(
    X_src: np.ndarray,
    X_dst: np.ndarray,
    src_name: str = "src",
    dst_name: str = "dst",
) -> ProcrustesMap:
    """Fit closed-form orthogonal Procrustes rotation + global scale from X_src to X_dst.

    Minimizes || s * (X_src - mu_src) @ R - (X_dst - mu_dst) ||_F^2
    subject to R having orthonormal columns (or rows if d_src < d_dst).
    """
    X_src = np.asarray(X_src, dtype=np.float64)
    X_dst = np.asarray(X_dst, dtype=np.float64)
    assert X_src.shape[0] == X_dst.shape[0], "Anchor counts must match"

    mu_src = X_src.mean(axis=0)
    mu_dst = X_dst.mean(axis=0)
    Xc_src = X_src - mu_src
    Xc_dst = X_dst - mu_dst

    # SVD of cross-covariance matrix
    M = Xc_src.T @ Xc_dst
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt

    # Exact optimal global scalar
    proj = Xc_src @ R
    denom = float(np.sum(proj * proj))
    scale = float(np.sum(proj * Xc_dst) / max(denom, 1e-12))

    dst_mean_norm = float(np.mean(np.linalg.norm(X_dst, axis=1)))
    return ProcrustesMap(
        src_name=src_name,
        dst_name=dst_name,
        mu_src=mu_src.astype(np.float32),
        mu_dst=mu_dst.astype(np.float32),
        R=R.astype(np.float32),
        scale=scale,
        dst_mean_norm=dst_mean_norm,
    )


def fit_spoke_to_hub(
    X: np.ndarray,
    H: np.ndarray,
    model_name: str,
    model_id: str,
    layer_idx: int,
) -> SpokeKey:
    """Fit a single spoke's orthogonal key against an existing canonical hub matrix H."""
    X = np.asarray(X, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    n_anchors, hidden_dim = X.shape
    hub_dim = H.shape[1]
    assert H.shape[0] == n_anchors

    mu = X.mean(axis=0)
    Xc = X - mu

    # Semi-orthogonal R: (hidden_dim, hub_dim), R^T R = I
    U, _, Vt = np.linalg.svd(Xc.T @ H, full_matrices=False)
    R = U @ Vt

    # Encoder scale: s_enc * (Xc @ R) ~= H
    Z = Xc @ R
    enc_scale = float(np.sum(Z * H) / max(float(np.sum(Z * Z)), 1e-12))

    # Decoder scale: s_dec * (H @ R^T) ~= Xc
    X_rec = H @ R.T
    dec_scale = float(np.sum(X_rec * Xc) / max(float(np.sum(X_rec * X_rec)), 1e-12))

    mean_norm = float(np.mean(np.linalg.norm(X, axis=1)))
    return SpokeKey(
        model_name=model_name,
        model_id=model_id,
        layer_idx=layer_idx,
        hidden_dim=hidden_dim,
        hub_dim=hub_dim,
        mu=mu.astype(np.float32),
        R=R.astype(np.float32),
        enc_scale=enc_scale,
        dec_scale=dec_scale,
        mean_norm=mean_norm,
    )


def fit_platonic_hub(
    spoke_states: Dict[str, np.ndarray],
    spoke_meta: Dict[str, Tuple[str, int]],
    hub_dim: int = 256,
    n_iters: int = 8,
) -> Tuple[np.ndarray, Dict[str, SpokeKey]]:
    """Build a shared canonical Platonic Hub using Generalized Procrustes Analysis (GPA).

    Args:
        spoke_states: dict mapping spoke_name -> (K, d_i) hidden states on shared anchors.
        spoke_meta: dict mapping spoke_name -> (hf_model_id, layer_idx).
        hub_dim: dimensionality of the shared hub space (e.g. 256).
        n_iters: GPA iterations.

    Returns:
        (H, spoke_keys) where H is (K, hub_dim) canonical anchor coordinates.
    """
    names = list(spoke_states.keys())
    K = next(iter(spoke_states.values())).shape[0]
    min_dim = min(v.shape[1] for v in spoke_states.values())
    effective_dim = min(hub_dim, min_dim, K - 1)

    # Symmetric initialization: SVD of concatenated RMS-normalized centered states
    normed_blocks = []
    centered = {}
    for name in names:
        X = np.asarray(spoke_states[name], dtype=np.float64)
        Xc = X - X.mean(axis=0)
        rms = float(np.linalg.norm(Xc) / np.sqrt(K))
        centered[name] = Xc
        normed_blocks.append(Xc / max(rms, 1e-12))

    concat = np.concatenate(normed_blocks, axis=1)
    U_init, S_init, _ = np.linalg.svd(concat, full_matrices=False)
    H = U_init[:, :effective_dim] * S_init[:effective_dim]
    H = H * (np.sqrt(K) / max(float(np.linalg.norm(H)), 1e-12))

    # Generalized Procrustes iterations
    for _ in range(n_iters):
        aligned_sum = np.zeros_like(H)
        for name in names:
            Xc = centered[name]
            U, _, Vt = np.linalg.svd(Xc.T @ H, full_matrices=False)
            R = U @ Vt
            Z = Xc @ R
            s = float(np.sum(Z * H) / max(float(np.sum(Z * Z)), 1e-12))
            aligned_sum += s * Z
        H_new = aligned_sum / len(names)
        H_new -= H_new.mean(axis=0)
        H = H_new * (np.sqrt(K) / max(float(np.linalg.norm(H_new)), 1e-12))

    # Finalize spoke keys against converged canonical hub H
    keys: Dict[str, SpokeKey] = {}
    for name in names:
        model_id, layer_idx = spoke_meta[name]
        keys[name] = fit_spoke_to_hub(
            X=spoke_states[name],
            H=H,
            model_name=name,
            model_id=model_id,
            layer_idx=layer_idx,
        )

    return H.astype(np.float32), keys
