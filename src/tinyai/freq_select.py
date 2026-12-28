"""Hardware- and Noise-Aware Minimal Frequency Selection (HNMFS) and SOTA baselines.

Every selector fits ONLY on the training split (zero test leakage) and enforces the
target BMS AFE chip bandwidth [f_min_hz, f_max_hz].

Methods implemented:
  1. hnmfs        : Proposed Hardware- & Noise-Aware Minimal Frequency Selection
                    Maximizes chip-SNR-weighted SOH Fisher/correlation information minus
                    SOC/T nuisance sensitivity minus log-scaled measurement time/energy cost,
                    with greedy orthogonal diversity across log-frequency.
  2. logdet_drt   : Baseline inspired by Khan & Onori (JPS 2026) — greedy D-optimal log-det
                    of the DRT Voigt kernel restricted to Spearman-correlated frequencies.
  3. corr_soc     : Baseline inspired by Ning et al. (IEEE TIE 2025) — SOH correlation
                    penalized by SOC variance and cell-to-cell inconsistency.
  4. log_uniform  : Baseline — K log-uniformly spaced frequencies inside chip bandwidth.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .chip_noise import ChipProfile, chip_noise_std_ohm, measurement_energy_mj, measurement_time_sec


def _abs_spearman_cols(mat: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Vectorized absolute Spearman correlation between every column of mat (N, F) and target (N,)."""
    r_y = rankdata(target).astype(np.float64)
    r_y -= r_y.mean()
    y_norm = np.linalg.norm(r_y) + 1e-12
    r_x = np.apply_along_axis(rankdata, 0, mat).astype(np.float64)
    r_x -= r_x.mean(axis=0, keepdims=True)
    x_norm = np.linalg.norm(r_x, axis=0) + 1e-12
    return np.abs((r_x.T @ r_y) / (x_norm * y_norm))


def _chip_valid_indices(freqs_hz: np.ndarray, chip: ChipProfile) -> np.ndarray:
    mask = (freqs_hz >= chip.f_min_hz * 0.98) & (freqs_hz <= chip.f_max_hz * 1.02)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        idx = np.arange(len(freqs_hz))
    return idx


def _voigt_kernel(freqs_hz: np.ndarray, n_tau: int = 24) -> np.ndarray:
    """Real+Imag stacked Voigt/DRT kernel matrix A of shape (2*F, n_tau)."""
    omega = 2.0 * np.pi * freqs_hz
    tau_min = 1.0 / (2.0 * np.pi * freqs_hz.max())
    tau_max = 1.0 / (2.0 * np.pi * freqs_hz.min())
    taus = np.geomspace(tau_min, tau_max, n_tau)
    wt = np.outer(omega, taus)
    denom = 1.0 + wt ** 2
    a_re = 1.0 / denom
    a_im = -wt / denom
    return np.vstack([a_re, a_im])


def select_frequencies(
    method: str,
    freqs_hz: np.ndarray,
    zre_train: np.ndarray,
    zim_train: np.ndarray,
    soh_train: np.ndarray,
    soc_train: np.ndarray,
    temp_train: np.ndarray,
    chip: ChipProfile,
    k: int = 4,
    lambda_nuisance: float = 0.25,
    lambda_energy: float = 0.25,
    lambda_redundancy: float = 0.35,
    min_fast_hz: float = 0.25,
) -> np.ndarray:
    """Return sorted array of K frequency indices within `chip` bandwidth."""
    valid = _chip_valid_indices(freqs_hz, chip)
    k = min(int(k), len(valid))
    if k <= 0:
        return np.array([], dtype=int)

    if method == "full":
        return valid

    if method == "log_uniform":
        pos = np.linspace(0, len(valid) - 1, k).round().astype(int)
        return np.sort(np.unique(valid[pos]))

    # Compute per-frequency SOH sensitivity |dZ/dSOH| (Ohm per % SOH) and Spearman |rho|
    n_v = len(valid)
    zre_v = zre_train[:, valid].astype(np.float64)
    zim_v = zim_train[:, valid].astype(np.float64)
    zmag_v = np.hypot(zre_v, zim_v)
    f_v = freqs_hz[valid]

    soh_c = soh_train.astype(np.float64) - np.mean(soh_train)
    soh_var = float(np.var(soh_c)) + 1e-12

    # Vectorized slope of complex impedance w.r.t. SOH
    zre_c = zre_v - zre_v.mean(axis=0, keepdims=True)
    zim_c = zim_v - zim_v.mean(axis=0, keepdims=True)
    slope_re = (zre_c.T @ soh_c) / (len(soh_c) * soh_var)
    slope_im = (zim_c.T @ soh_c) / (len(soh_c) * soh_var)
    dz_dsoh = np.hypot(slope_re, slope_im)

    rho_soh = np.maximum(_abs_spearman_cols(zre_v, soh_train), _abs_spearman_cols(zim_v, soh_train))
    has_soc_var = float(np.std(soc_train)) > 1.0
    has_tmp_var = float(np.std(temp_train)) > 1.0
    rho_soc = np.maximum(_abs_spearman_cols(zre_v, soc_train), _abs_spearman_cols(zim_v, soc_train)) if has_soc_var else np.zeros(n_v)
    rho_tmp = np.maximum(_abs_spearman_cols(zre_v, temp_train), _abs_spearman_cols(zim_v, temp_train)) if has_tmp_var else np.zeros(n_v)

    if method == "corr_soc":
        # Ning TIE 2025 style: high SOH correlation, low SOC sensitivity, greedy de-correlation
        base_score = rho_soh - 0.4 * rho_soc
        # Correlation matrix between candidate frequencies (using Z_im + Z_re)
        feat_mat = np.vstack([zre_v, zim_v])
        corr = np.abs(np.corrcoef(feat_mat.T))
        corr = np.nan_to_num(corr, nan=0.0)
        chosen: list[int] = []
        for _ in range(k):
            best_j, best_val = -1, -1e18
            for j in range(n_v):
                if j in chosen:
                    continue
                red = max(corr[j, c] for c in chosen) if chosen else 0.0
                sc = base_score[j] - 0.35 * red
                if sc > best_val:
                    best_val = sc
                    best_j = j
            chosen.append(best_j)
        return np.sort(valid[chosen])

    if method == "logdet_drt":
        # Khan & Onori JPS 2026 style: greedy D-optimal log-det of Voigt kernel weighted by Spearman
        A = _voigt_kernel(f_v, n_tau=20)
        # Filter to top-75% Spearman-relevant candidates (mirrors Spearman constraint)
        thresh = float(np.percentile(rho_soh, 25))
        cand = [j for j in range(n_v) if rho_soh[j] >= thresh]
        if len(cand) < k:
            cand = list(range(n_v))
        chosen = []
        reg = 1e-4 * np.eye(A.shape[1])
        M = reg.copy()
        for _ in range(k):
            best_j, best_val = -1, -1e18
            for j in cand:
                if j in chosen:
                    continue
                # Both real and imag rows for frequency j
                a_j = np.vstack([A[j : j + 1, :], A[n_v + j : n_v + j + 1, :]])
                M_try = M + a_j.T @ a_j
                sign, logdet = np.linalg.slogdet(M_try)
                val = (logdet if sign > 0 else -1e9) + 0.5 * rho_soh[j]
                if val > best_val:
                    best_val = val
                    best_j = j
            chosen.append(best_j)
            a_b = np.vstack([A[best_j : best_j + 1, :], A[n_v + best_j : n_v + best_j + 1, :]])
            M = M + a_b.T @ a_b
        return np.sort(valid[chosen])

    if method == "hnmfs":
        # Proposed Hardware- & Noise-Aware Minimal Frequency Selection (Shannon-SNR gated + stationarity/energy-aware)
        z_med = np.median(zmag_v, axis=0)
        sigma_f = chip_noise_std_ohm(f_v, chip, z_mag_ohm=z_med)

        # Effective 1%-SOH Signal-to-Noise Ratio per frequency: SNR(f) = |dZ/dSOH| / sigma_chip(f)
        # Smooth capacity-like SNR gate: saturates near 1 for SNR >> 1, attenuates SNR << 1 without
        # letting slow low-frequency |dZ/dSOH| spikes overwhelm monotonic SOH predictive power.
        snr_f = dz_dsoh / np.maximum(sigma_f, 1e-9)
        snr_gate = np.sqrt(snr_f / (0.25 + snr_f))
        info_raw = rho_soh * snr_gate
        info_norm = info_raw / (np.max(info_raw) + 1e-12)

        # Nuisance sensitivity (SOC + Temperature)
        nuis_norm = 0.6 * rho_soc + 0.4 * rho_tmp

        # Per-frequency measurement cost (time & energy dominated by 1/f at low frequency)
        r_med = float(np.median(zre_v))
        e_single = np.array([measurement_energy_mj(np.array([ff]), chip, r_cell_ohm=r_med) for ff in f_v])
        t_single = np.array([measurement_time_sec(np.array([ff]), chip) for ff in f_v])
        cost_raw = np.log1p(e_single) + 1.5 * np.log1p(t_single)
        cost_norm = cost_raw / (np.max(cost_raw) + 1e-12)
        # Stationarity penalty for slow sub-0.5 Hz single-sine tones (Kallel & Kanoun 2026)
        stat_pen = np.where(f_v < 0.5, 0.35, 0.0)

        # Redundancy matrix combining impedance correlation and log-frequency proximity
        feat_mat = np.vstack([zre_v, zim_v])
        corr = np.abs(np.corrcoef(feat_mat.T))
        corr = np.nan_to_num(corr, nan=0.0)
        log_f = np.log10(f_v)
        span = max(float(log_f[-1] - log_f[0]), 1e-3)

        chosen = []
        for _ in range(k):
            best_j, best_val = -1, -1e18
            for j in range(n_v):
                if j in chosen:
                    continue
                if chosen:
                    max_corr = max(corr[j, c] for c in chosen)
                    min_dist = min(abs(log_f[j] - log_f[c]) / span for c in chosen)
                    red = 0.65 * max_corr + 0.35 * np.exp(-5.0 * min_dist)
                else:
                    red = 0.0
                score = info_norm[j] - 0.35 * nuis_norm[j] - lambda_energy * cost_norm[j] - stat_pen[j] - lambda_redundancy * red
                if score > best_val:
                    best_val = score
                    best_j = j
            chosen.append(best_j)
        return np.sort(valid[chosen])

    raise ValueError(f"Unknown frequency selection method: {method}")
