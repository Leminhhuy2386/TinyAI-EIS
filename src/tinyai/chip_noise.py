"""Physics-grounded BMS AFE hardware constraint, noise, and measurement-energy models.

Chip bandwidth and accuracy specifications are parameterized directly from published
datasheets and application notes (verified 12/2026):
  - TI BQ79826Z-Q1: 0.01 Hz - 3.5 kHz, 1% accuracy @ 1 A & 200 uOhm (TIDA-010978: 0.04 Hz - 2 kHz, 1% @ 5 A, 100 uOhm)
  - NXP BMA7418:    0.1 Hz - 1.0 kHz, single-frequency DFT
  - ST L9965x:      5.0 Hz - 520 Hz (AN6310 Rev 1, ~24 uOhm Bode mag, 0.6 deg phase on 32 Ah cell)
  - ADI AD5941:     1.0 Hz - 2.0 kHz (CN0510; elevated 1/f noise below 200 Hz on <10 mOhm cells)
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ChipProfile:
    name: str
    label: str
    f_min_hz: float
    f_max_hz: float
    sigma_floor_ohm: float       # High-frequency broadband impedance noise floor (Ohm)
    f_corner_hz: float           # 1/f noise corner frequency (Hz)
    alpha_lowfreq: float         # 1/f low-frequency noise exponent
    rel_gain_err: float          # Multiplicative magnitude tolerance (fraction, e.g., 0.01 = 1%)
    phase_err_deg: float         # Phase error std (degrees)
    contact_jitter_ohm: float    # Wire/contact resistance drift std (Ohm)
    i_exc_a: float               # Typical sinusoidal excitation amplitude (A RMS)
    n_cycles: int                # Cycles averaged per frequency point (min settling + DFT)
    settle_sec: float            # Per-frequency switching/settling overhead (s)
    parallel_multisine: bool     # False for single-frequency DFT (NXP)


CHIP_PROFILES: dict[str, ChipProfile] = {
    "ideal_lab": ChipProfile(
        name="ideal_lab",
        label="Lab Potentiostat (Ref.)",
        f_min_hz=0.05,
        f_max_hz=10000.0,
        sigma_floor_ohm=1.0e-6,
        f_corner_hz=0.1,
        alpha_lowfreq=0.0,
        rel_gain_err=0.001,
        phase_err_deg=0.05,
        contact_jitter_ohm=0.0,
        i_exc_a=0.1,
        n_cycles=5,
        settle_sec=0.10,
        parallel_multisine=False,
    ),
    "ti_bq79826": ChipProfile(
        name="ti_bq79826",
        label="TI BQ79826Z-Q1",
        f_min_hz=0.05,
        f_max_hz=3500.0,
        sigma_floor_ohm=10.0e-6,      # 10 uOhm broadband floor
        f_corner_hz=1.0,
        alpha_lowfreq=0.5,
        rel_gain_err=0.01,            # 1% datasheet spec
        phase_err_deg=0.30,
        contact_jitter_ohm=25.0e-6,
        i_exc_a=1.0,                  # 1 A datasheet condition
        n_cycles=4,
        settle_sec=0.05,
        parallel_multisine=False,
    ),
    "nxp_bma7418": ChipProfile(
        name="nxp_bma7418",
        label="NXP BMA7418",
        f_min_hz=0.10,
        f_max_hz=1000.0,
        sigma_floor_ohm=20.0e-6,      # 20 uOhm nominal
        f_corner_hz=2.0,
        alpha_lowfreq=0.5,
        rel_gain_err=0.015,
        phase_err_deg=0.50,
        contact_jitter_ohm=40.0e-6,
        i_exc_a=1.0,
        n_cycles=5,
        settle_sec=0.08,
        parallel_multisine=False,
    ),
    "st_l9965x": ChipProfile(
        name="st_l9965x",
        label="ST L9965x (AN6310)",
        f_min_hz=5.0,
        f_max_hz=520.0,
        sigma_floor_ohm=24.0e-6,      # 24 uOhm AN6310 Bode error
        f_corner_hz=10.0,
        alpha_lowfreq=0.4,
        rel_gain_err=0.015,
        phase_err_deg=0.60,           # 0.6 deg AN6310 phase error
        contact_jitter_ohm=40.0e-6,
        i_exc_a=2.0,
        n_cycles=4,
        settle_sec=0.04,
        parallel_multisine=False,
    ),
    "adi_ad5941": ChipProfile(
        name="adi_ad5941",
        label="ADI AD5941 (CN0510)",
        f_min_hz=1.0,
        f_max_hz=2000.0,
        sigma_floor_ohm=150.0e-6,     # 150 uOhm high-freq floor
        f_corner_hz=200.0,            # Elevated noise below 200 Hz (EZ forum)
        alpha_lowfreq=0.75,
        rel_gain_err=0.025,
        phase_err_deg=1.00,
        contact_jitter_ohm=150.0e-6,
        i_exc_a=0.15,
        n_cycles=4,
        settle_sec=0.05,
        parallel_multisine=False,
    ),
}


def chip_noise_std_ohm(freqs_hz: np.ndarray, chip: ChipProfile, z_mag_ohm: np.ndarray | float = 0.015) -> np.ndarray:
    """Frequency-dependent per-component impedance noise std (Ohm) for a BMS AFE."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    low_f_factor = np.where(
        f < chip.f_corner_hz,
        (chip.f_corner_hz / np.maximum(f, 1e-3)) ** chip.alpha_lowfreq,
        1.0,
    )
    add_sigma = chip.sigma_floor_ohm * low_f_factor
    z_mag = np.asarray(z_mag_ohm, dtype=np.float64)
    # Relative gain + phase uncertainty projected to Re/Im components
    phase_rad = np.deg2rad(chip.phase_err_deg)
    mult_sigma = z_mag * np.hypot(chip.rel_gain_err / 2.0, phase_rad / 2.0)
    return np.hypot(add_sigma, mult_sigma)


def measurement_time_sec(freqs_hz: np.ndarray, chip: ChipProfile) -> float:
    """Total sequential single-sine EIS measurement duration (seconds) for selected frequencies."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    if len(f) == 0:
        return 0.0
    per_f = (chip.n_cycles / np.maximum(f, 1e-4)) + chip.settle_sec
    return float(np.sum(per_f))


def measurement_energy_mj(
    freqs_hz: np.ndarray,
    chip: ChipProfile,
    r_cell_ohm: float = 0.015,
    afe_active_power_w: float = 0.08,
) -> float:
    """Total measurement energy (mJ): AC excitation dissipation + AFE active power over T_meas."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    if len(f) == 0:
        return 0.0
    t_per_f = (chip.n_cycles / np.maximum(f, 1e-4)) + chip.settle_sec
    p_exc = (chip.i_exc_a ** 2) * max(r_cell_ohm, 1e-4)
    e_joules = float(np.sum(t_per_f * (p_exc + afe_active_power_w)))
    return e_joules * 1000.0


def inject_chip_noise(
    zre: np.ndarray,
    zim: np.ndarray,
    freqs_hz: np.ndarray,
    chip: ChipProfile,
    rng: np.random.Generator,
    include_systematic_bias: bool = False,
    pwm_ripple_scale: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject physics-grounded BMS AFE measurement noise into complex impedance arrays.

    Args:
        zre, zim: shape (N, F) arrays in Ohm.
        freqs_hz: shape (F,) frequency grid in Hz.
        chip: ChipProfile specification.
        rng: NumPy random generator.
        include_systematic_bias: if True, adds a fixed board-level gain/phase/contact offset
            (representing an uncalibrated BMS AFE vs. lab potentiostat).
        pwm_ripple_scale: optional multiplier for high-frequency switching/PWM interference
            above 500 Hz (0.0 = idle parked EV, >0 = active inverter interference).
    """
    z_c = zre.astype(np.float64) + 1j * zim.astype(np.float64)
    z_mag = np.abs(z_c)
    f = np.asarray(freqs_hz, dtype=np.float64)

    # Frequency-dependent additive noise floor
    low_f_factor = np.where(
        f < chip.f_corner_hz,
        (chip.f_corner_hz / np.maximum(f, 1e-3)) ** chip.alpha_lowfreq,
        1.0,
    )
    sigma_add = chip.sigma_floor_ohm * low_f_factor  # (F,)

    # Optional PWM interference above 500 Hz
    if pwm_ripple_scale > 0.0:
        pwm_factor = np.where(f >= 500.0, 1.0 + pwm_ripple_scale * (f / 500.0), 1.0)
        sigma_add = sigma_add * pwm_factor

    n_samples, n_freq = zre.shape
    noise_re = rng.normal(0.0, 1.0, size=(n_samples, n_freq)) * sigma_add[None, :]
    noise_im = rng.normal(0.0, 1.0, size=(n_samples, n_freq)) * sigma_add[None, :]

    # Random gain & phase jitter per spectrum
    gain_jit = 1.0 + rng.normal(0.0, chip.rel_gain_err / 2.0, size=(n_samples, 1))
    phase_jit = np.deg2rad(rng.normal(0.0, chip.phase_err_deg / 2.0, size=(n_samples, 1)))
    contact_jit = rng.normal(0.0, chip.contact_jitter_ohm, size=(n_samples, 1))

    z_noisy = z_c * gain_jit * np.exp(1j * phase_jit) + contact_jit + (noise_re + 1j * noise_im)

    if include_systematic_bias:
        # Uncalibrated board-to-lab offset (deterministic per-chip bias direction)
        sys_gain = 1.0 + chip.rel_gain_err
        sys_phase = np.deg2rad(chip.phase_err_deg)
        sys_contact = 2.0 * chip.contact_jitter_ohm
        z_noisy = z_noisy * sys_gain * np.exp(1j * sys_phase) + sys_contact

    return z_noisy.real.astype(np.float32), z_noisy.imag.astype(np.float32)
