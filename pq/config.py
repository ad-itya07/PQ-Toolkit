"""
pq/config.py – Configuration dataclass for the PQ Toolkit.

Loads parameters from configs/default.yaml and exposes them as a typed
dataclass so every module can rely on consistent, validated settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import yaml


@dataclass
class Config:
    """Central configuration for the PQ Toolkit.

    All time values are in seconds, frequencies in Hz, amplitudes in per-unit.
    """

    # Signal parameters
    fs: float = 10_000.0
    """Sampling frequency (Hz)."""

    f0: float = 50.0
    """Nominal power-system frequency (Hz)."""

    n_cycles: int = 10
    """Record length in fundamental cycles."""

    # Noise
    snr_db_range: Tuple[float, float] = (20.0, 50.0)
    """Min and max SNR (dB) for random noise injection."""

    # Reproducibility
    seed: int = 42
    """Global random seed – same seed → identical output."""

    # Dataset
    n_samples_per_class: int = 1_000
    """Number of waveform samples per disturbance class."""

    # ------------------------------------------------------------------ #
    # Derived / computed properties                                        #
    # ------------------------------------------------------------------ #

    @property
    def n_samples(self) -> int:
        """Total number of time-domain samples per waveform."""
        return int(self.n_cycles * self.fs / self.f0)

    @property
    def dt(self) -> float:
        """Sample interval (seconds)."""
        return 1.0 / self.fs

    @property
    def T(self) -> float:
        """Period of one fundamental cycle (seconds)."""
        return 1.0 / self.f0

    @property
    def duration(self) -> float:
        """Total waveform duration (seconds)."""
        return self.n_cycles * self.T


def load_config(path: str | Path | None = None) -> Config:
    """Load a :class:`Config` from a YAML file.

    Parameters
    ----------
    path:
        Path to the YAML file.  If *None*, the function looks for
        ``configs/default.yaml`` relative to the repository root (the
        directory two levels above this file).

    Returns
    -------
    Config
        Populated configuration dataclass.
    """
    if path is None:
        repo_root = Path(__file__).parent.parent
        path = repo_root / "configs" / "default.yaml"

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    # Handle the snr_db_range list → tuple conversion
    snr = raw.get("snr_db_range", [20.0, 50.0])
    if isinstance(snr, list):
        snr = tuple(snr)

    return Config(
        fs=float(raw.get("fs", 10_000.0)),
        f0=float(raw.get("f0", 50.0)),
        n_cycles=int(raw.get("n_cycles", 10)),
        snr_db_range=snr,
        seed=int(raw.get("seed", 42)),
        n_samples_per_class=int(raw.get("n_samples_per_class", 1_000)),
    )
