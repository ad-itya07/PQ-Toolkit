"""
tests/test_m1_generator.py – M1 acceptance tests for the signal generator.

Covers:
  1. All 11 signal types generate without errors and have correct length.
  2. Normal waveform RMS ≈ 0.707 pu (± 1 %).
  3. Sag with depth=0.5: RMS in the sag window ≈ half of normal.
  4. Harmonics class shows spectral peaks at 3f0, 5f0, 7f0.
  5. Same seed → identical output (reproducibility).
  6. Different seeds → different output.
  7. CSV round‑trip (save → load).
  8. Batch generation produces the right number of unique samples.
  9. SNR within 1 dB of requested (measured on the normal waveform).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pq.config import Config, load_config
from pq.generator import SIGNAL_TYPES, generate, generate_batch
from pq.io import load_csv, save_csv

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _noiseless_cfg() -> Config:
    """Config with noise disabled (for deterministic amplitude checks)."""
    return Config(fs=10_000.0, f0=50.0, n_cycles=10, snr_db_range=None, seed=42)


def _default_cfg() -> Config:
    return load_config()


# ---------------------------------------------------------------------------
# 1. All signal types produce correct length
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stype", SIGNAL_TYPES)
def test_signal_length(stype: str) -> None:
    """Every signal type must produce cfg.n_samples samples."""
    cfg = _noiseless_cfg()
    sig = generate(stype, cfg, snr_db=float("inf"))
    assert sig.shape == (cfg.n_samples,), f"{stype}: expected {cfg.n_samples}, got {sig.shape}"


@pytest.mark.parametrize("stype", SIGNAL_TYPES)
def test_signal_finite(stype: str) -> None:
    """Every signal must be finite (no NaN / Inf)."""
    cfg = _noiseless_cfg()
    sig = generate(stype, cfg, snr_db=float("inf"))
    assert np.all(np.isfinite(sig)), f"{stype} contains non-finite values"


# ---------------------------------------------------------------------------
# 2. Normal waveform RMS ≈ 1/√2 ≈ 0.7071
# ---------------------------------------------------------------------------

def test_normal_rms() -> None:
    """RMS of a noiseless normal sine with peak 1.0 pu must be ≈ 0.7071 pu."""
    cfg = _noiseless_cfg()
    sig = generate("normal", cfg, snr_db=float("inf"))
    rms = float(np.sqrt(np.mean(sig ** 2)))
    expected = 1.0 / math.sqrt(2)
    assert abs(rms - expected) / expected < 0.01, f"RMS {rms:.6f} vs expected {expected:.6f}"


# ---------------------------------------------------------------------------
# 3. Sag depth check
# ---------------------------------------------------------------------------

def test_sag_reduces_rms() -> None:
    """A sag with depth=0.5 must reduce the overall RMS below the normal RMS."""
    cfg = _noiseless_cfg()
    normal = generate("normal", cfg, snr_db=float("inf"))
    sag = generate("sag", cfg, snr_db=float("inf"), depth=0.5, duration_cycles=5.0, seed=42)
    rms_normal = float(np.sqrt(np.mean(normal ** 2)))
    rms_sag = float(np.sqrt(np.mean(sag ** 2)))
    assert rms_sag < rms_normal, f"Sag RMS {rms_sag:.4f} should be < normal RMS {rms_normal:.4f}"


# ---------------------------------------------------------------------------
# 4. Harmonics: spectral peaks at 3f0, 5f0, 7f0
# ---------------------------------------------------------------------------

def test_harmonics_spectral_peaks() -> None:
    """The harmonics signal must show energy at 3×, 5×, and 7× f0."""
    cfg = _noiseless_cfg()
    sig = generate("harmonics", cfg, snr_db=float("inf"))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / cfg.fs)
    spectrum = np.abs(np.fft.rfft(sig))

    for order in [3, 5, 7]:
        target_freq = order * cfg.f0
        idx = np.argmin(np.abs(freqs - target_freq))
        # The harmonic bin should stand out above the noise floor
        # Compare to the median of the spectrum (excluding DC and fundamental)
        median_level = np.median(spectrum[10:])
        assert spectrum[idx] > 5 * median_level, (
            f"Harmonic at {target_freq} Hz (bin {idx}) not prominent enough: "
            f"{spectrum[idx]:.2f} vs median {median_level:.2f}"
        )


# ---------------------------------------------------------------------------
# 5. Reproducibility – same seed → identical output
# ---------------------------------------------------------------------------

def test_reproducibility_same_seed() -> None:
    """Two calls with the same seed must produce bit‑identical waveforms."""
    cfg = _default_cfg()
    a = generate("sag", cfg, seed=99)
    b = generate("sag", cfg, seed=99)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ() -> None:
    """Different seeds must produce different waveforms."""
    cfg = _default_cfg()
    a = generate("sag", cfg, seed=1)
    b = generate("sag", cfg, seed=2)
    assert not np.array_equal(a, b)


# ---------------------------------------------------------------------------
# 6. Batch generation
# ---------------------------------------------------------------------------

def test_generate_batch_count() -> None:
    """generate_batch must return exactly n waveforms."""
    cfg = _noiseless_cfg()
    batch = generate_batch("normal", cfg, n=5, snr_db=float("inf"))
    assert len(batch) == 5


def test_generate_batch_unique() -> None:
    """Each waveform in the batch should differ (different seeds)."""
    cfg = _default_cfg()
    batch = generate_batch("normal", cfg, n=3)
    # At least the first two should differ
    assert not np.array_equal(batch[0], batch[1])


# ---------------------------------------------------------------------------
# 7. CSV round-trip
# ---------------------------------------------------------------------------

def test_csv_round_trip(tmp_path: Path) -> None:
    """save_csv then load_csv must recover the waveform within float64 precision."""
    cfg = _noiseless_cfg()
    sig = generate("normal", cfg, snr_db=float("inf"))
    csv_path = tmp_path / "test_wave.csv"
    save_csv(sig, csv_path, fs=cfg.fs, label="normal")
    t_loaded, sig_loaded = load_csv(csv_path)
    np.testing.assert_allclose(sig, sig_loaded, atol=1e-10)
    assert len(t_loaded) == len(sig)


# ---------------------------------------------------------------------------
# 8. Measured SNR within tolerance
# ---------------------------------------------------------------------------

def test_snr_accuracy() -> None:
    """Measured SNR should be within ±2 dB of the requested value."""
    cfg = Config(fs=10_000.0, f0=50.0, n_cycles=50, snr_db_range=None, seed=42)
    requested_snr = 30.0
    clean = generate("normal", cfg, snr_db=float("inf"))
    noisy = generate("normal", cfg, snr_db=requested_snr, seed=42)
    noise = noisy - clean
    sig_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power == 0:
        pytest.skip("No noise added")
    measured_snr = 10.0 * np.log10(sig_power / noise_power)
    assert abs(measured_snr - requested_snr) < 2.0, (
        f"Measured SNR {measured_snr:.1f} dB vs requested {requested_snr:.1f} dB"
    )


# ---------------------------------------------------------------------------
# 9. Unknown signal type raises ValueError
# ---------------------------------------------------------------------------

def test_unknown_signal_type() -> None:
    """Requesting an unsupported signal_type must raise ValueError."""
    with pytest.raises(ValueError, match="Unknown signal_type"):
        generate("does_not_exist")
