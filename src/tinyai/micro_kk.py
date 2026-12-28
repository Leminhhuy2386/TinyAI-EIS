"""Micro-KK: Lightweight Sparse Kramers-Kronig Physical Consistency Gate for BMS MCUs.

Given K selected frequencies (typically K = 4..6), fits a pre-computed regularized
Voigt projection matrix P_K of size (2K, 2K) offline on the K frequencies:
    z_hat = P_K @ z_vec,    r_microKK = ||z_vec - z_hat||_2 / ||z_vec||_2

Memory & compute footprint on Cortex-M4F for K = 4 (2K = 8):
  - Matrix P_K: 8 x 8 = 64 floats (256 bytes FP32, 64 bytes INT8)
  - MACCs per check: 64 + 16 = 80 MACCs (< 0.01 ms at 120 MHz)
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class MicroKKGate:
    freqs_hz: np.ndarray
    proj_matrix: np.ndarray    # (2K, 2K) pre-computed Voigt projection matrix
    threshold: float           # Decision threshold on relative residual (%)
    n_maccs: int
    ram_bytes_fp32: int

    @classmethod
    def build(
        cls,
        freqs_hz: np.ndarray,
        n_voigt: int = 8,
        reg_lambda: float = 1e-2,
        threshold_pct: float = 3.0,
    ) -> "MicroKKGate":
        f = np.asarray(freqs_hz, dtype=np.float64)
        k = len(f)
        omega = 2.0 * np.pi * f
        # Voigt basis spanning 1 decade beyond [f_min, f_max] + ohmic R0 + inductance L0
        tau_min = 0.2 / (2.0 * np.pi * f.max())
        tau_max = 5.0 / (2.0 * np.pi * f.min())
        taus = np.geomspace(tau_min, tau_max, n_voigt)
        wt = np.outer(omega, taus)
        denom = 1.0 + wt ** 2

        # Design matrix A for [Re(Z); Im(Z)] with columns: [R0, L0, R_1..R_M]
        # Re(Z) = R0 + sum R_m / (1 + (w tau_m)^2)
        # Im(Z) = w L0 - sum R_m (w tau_m) / (1 + (w tau_m)^2)
        a_re = np.column_stack([np.ones(k), np.zeros(k), 1.0 / denom])
        a_im = np.column_stack([np.zeros(k), omega / omega.max(), -wt / denom])
        A = np.vstack([a_re, a_im])  # (2K, 2 + n_voigt)

        # Regularized ridge projection: P = A (A^T A + lambda I)^-1 A^T
        reg = reg_lambda * np.eye(A.shape[1])
        reg[0, 0] = 1e-8  # Do not shrink ohmic R0
        reg[1, 1] = 1e-6  # Minimal shrinkage on L0
        P = A @ np.linalg.solve(A.T @ A + reg, A.T)

        dim = 2 * k
        return cls(
            freqs_hz=f,
            proj_matrix=P.astype(np.float32),
            threshold=float(threshold_pct),
            n_maccs=int(dim * dim + 2 * dim),
            ram_bytes_fp32=int(dim * dim * 4 + 3 * dim * 4),
        )

    def score_pct(self, zre: np.ndarray, zim: np.ndarray) -> np.ndarray:
        """Compute Micro-KK relative residual (%) for batch (N, K)."""
        z_vec = np.concatenate([zre, zim], axis=1).astype(np.float32)  # (N, 2K)
        z_hat = z_vec @ self.proj_matrix.T
        err = np.linalg.norm(z_vec - z_hat, axis=1)
        norm = np.maximum(np.linalg.norm(z_vec, axis=1), 1e-9)
        return (err / norm) * 100.0

    def predict_valid(self, zre: np.ndarray, zim: np.ndarray) -> np.ndarray:
        return self.score_pct(zre, zim) <= self.threshold
