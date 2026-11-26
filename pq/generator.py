"""
pq/generator.py – Power quality waveform generator.

Generates synthetic power-system voltage waveforms with IEEE 1159‑style
disturbances and additive white Gaussian noise.

All amplitudes are in per‑unit (pu) where nominal peak = 1.0 pu
(≈ 325.27 V for a 230 V RMS system).

Milestone M1.
"""

from __future__ import annotations

import numpy as np

from .config import Config

# IEEE 1159‑style disturbance classes supported by this module.
SIGNAL_TYPES: list[str] = [
    "normal",
    "sag",
    "swell",
    "interruption",
    "harmonics",
    "oscillatory_transient",
    "flicker",
    "notch",
    "sag+harmonics",
    "swell+harmonics",
    "flicker+harmonics",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _time_axis(cfg: Config) -> np.ndarray:
    """Return the time axis for one waveform.

    Parameters
    ----------
    cfg : Config
        Must have ``fs``, ``f0``, ``n_cycles``.

    Returns
    -------
    np.ndarray
        Time vector in seconds, shape ``(n_samples,)``.
    """
    n = cfg.n_cycles * int(cfg.fs / cfg.f0)
    return np.arange(n, dtype=np.float64) / cfg.fs


def _sine(cfg: Config, amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """Pure sinusoid at the nominal frequency ``f0``.

    Parameters
    ----------
    cfg : Config
    amplitude : float
        Peak amplitude in pu (default 1.0).
    phase : float
        Phase offset in radians (default 0.0).

    Returns
    -------
    np.ndarray
        Waveform in pu.
    """
    t = _time_axis(cfg)
    return amplitude * np.sin(2.0 * np.pi * cfg.f0 * t + phase)


def _add_noise(
    signal: np.ndarray,
    cfg: Config,
    rng: np.random.Generator,
    snr_db: float | None = None,
) -> np.ndarray:
    """Add AWGN to *signal*.

    If *snr_db* is ``None``, a random SNR is drawn uniformly from
    ``cfg.snr_db_range``.  If ``snr_db_range`` is ``None`` or empty the
    signal is returned unchanged (noiseless mode).

    Parameters
    ----------
    signal : np.ndarray
        Clean waveform (pu).
    cfg : Config
    rng : np.random.Generator
    snr_db : float | None
        Explicit SNR in dB.  Overrides random draw when given.

    Returns
    -------
    np.ndarray
        Noisy waveform (pu).
    """
    snr_range = getattr(cfg, "snr_db_range", None)
    if snr_db is None:
        if snr_range is None:
            return signal.copy()
        snr_db = rng.uniform(snr_range[0], snr_range[1])
    sig_power = np.mean(signal ** 2)
    if sig_power == 0.0:
        return signal.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal + noise


# ---------------------------------------------------------------------------
# Disturbance generators (all return *clean* waveforms; noise is added in
# the public ``generate`` function).
# ---------------------------------------------------------------------------

def _gen_normal(cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Pure 50/60 Hz sinusoid – no disturbance (pu)."""
    return _sine(cfg)


def _gen_sag(
    cfg: Config,
    rng: np.random.Generator,
    depth: float = 0.5,
    duration_cycles: float = 3.0,
) -> np.ndarray:
    """Voltage sag — amplitude drops by *depth* for *duration_cycles*.

    Parameters
    ----------
    depth : float
        Fractional drop (0–1).  0.5 means the amplitude halves.
    duration_cycles : float
        Duration of the event in fundamental cycles.
    """
    sig = _sine(cfg)
    spc = int(cfg.fs / cfg.f0)
    sag_len = int(duration_cycles * spc)
    start = rng.integers(0, max(len(sig) - sag_len, 1))
    sig[start : start + sag_len] *= (1.0 - depth)
    return sig


def _gen_swell(
    cfg: Config,
    rng: np.random.Generator,
    height: float = 0.3,
    duration_cycles: float = 3.0,
) -> np.ndarray:
    """Voltage swell — amplitude increases by *height* for *duration_cycles*.

    Parameters
    ----------
    height : float
        Fractional rise.  0.3 → 130 % of nominal.
    duration_cycles : float
        Duration of the event in fundamental cycles.
    """
    sig = _sine(cfg)
    spc = int(cfg.fs / cfg.f0)
    sw_len = int(duration_cycles * spc)
    start = rng.integers(0, max(len(sig) - sw_len, 1))
    sig[start : start + sw_len] *= (1.0 + height)
    return sig


def _gen_interruption(
    cfg: Config,
    rng: np.random.Generator,
    duration_cycles: float = 2.0,
) -> np.ndarray:
    """Complete voltage interruption (amplitude → 0) for *duration_cycles*."""
    sig = _sine(cfg)
    spc = int(cfg.fs / cfg.f0)
    int_len = int(duration_cycles * spc)
    start = rng.integers(0, max(len(sig) - int_len, 1))
    sig[start : start + int_len] = 0.0
    return sig


def _gen_harmonics(
    cfg: Config,
    rng: np.random.Generator,
    orders: list[int] | None = None,
    amplitudes: list[float] | None = None,
) -> np.ndarray:
    """Fundamental + additive harmonics.

    Parameters
    ----------
    orders : list[int] | None
        Harmonic orders (multiples of f0).  Default ``[3, 5, 7]``.
    amplitudes : list[float] | None
        Per‑harmonic amplitudes in pu.  Default ``[0.15, 0.10, 0.05]``.
    """
    if orders is None:
        orders = [3, 5, 7]
    if amplitudes is None:
        amplitudes = [0.15, 0.10, 0.05][: len(orders)]
    t = _time_axis(cfg)
    sig = _sine(cfg)
    for order, amp in zip(orders, amplitudes):
        sig = sig + amp * np.sin(2.0 * np.pi * order * cfg.f0 * t)
    return sig


def _gen_oscillatory_transient(
    cfg: Config,
    rng: np.random.Generator,
    amplitude: float = 0.8,
    freq_hz: float = 900.0,
    tau_cycles: float = 0.3,
) -> np.ndarray:
    """Oscillatory transient — a damped high-frequency burst.

    Parameters
    ----------
    amplitude : float
        Peak amplitude of the transient in pu.
    freq_hz : float
        Oscillation frequency of the transient (Hz).
    tau_cycles : float
        Decay time constant expressed in fundamental cycles.
    """
    sig = _sine(cfg)
    t = _time_axis(cfg)
    spc = int(cfg.fs / cfg.f0)
    # random onset
    start = rng.integers(spc, max(len(sig) - spc, spc + 1))
    tau = tau_cycles / cfg.f0  # convert cycles → seconds
    t_local = t[start:] - t[start]
    burst = amplitude * np.exp(-t_local / tau) * np.sin(2.0 * np.pi * freq_hz * t_local)
    sig[start:] = sig[start:] + burst
    return sig


def _gen_flicker(
    cfg: Config,
    rng: np.random.Generator,
    depth: float = 0.1,
    freq_hz: float = 8.0,
) -> np.ndarray:
    """Amplitude‑modulated flicker.

    Parameters
    ----------
    depth : float
        Modulation depth (0–1).  Default 0.1.
    freq_hz : float
        Modulation frequency in Hz.  Default 8 Hz.
    """
    t = _time_axis(cfg)
    mod = 1.0 + depth * np.sin(2.0 * np.pi * freq_hz * t)
    return _sine(cfg) * mod


def _gen_notch(
    cfg: Config,
    rng: np.random.Generator,
    depth: float = 0.3,
    notch_width_samples: int = 10,
    notches_per_cycle: int = 2,
) -> np.ndarray:
    """Periodic notches (brief dips each half‑cycle).

    Parameters
    ----------
    depth : float
        How deep the notch cuts (fraction of instantaneous value).
    notch_width_samples : int
        Width of each notch in samples.
    notches_per_cycle : int
        Number of notches per fundamental cycle (default 2 = one per half‑cycle).
    """
    sig = _sine(cfg)
    spc = int(cfg.fs / cfg.f0)
    n_cycles = cfg.n_cycles
    for c in range(n_cycles):
        for k in range(notches_per_cycle):
            center = c * spc + int((k + 0.5) * spc / notches_per_cycle)
            lo = max(center - notch_width_samples // 2, 0)
            hi = min(lo + notch_width_samples, len(sig))
            sig[lo:hi] *= (1.0 - depth)
    return sig


# --- Composite disturbances ---

def _gen_sag_harmonics(cfg: Config, rng: np.random.Generator, **kw) -> np.ndarray:
    """Sag with harmonic content superimposed."""
    t = _time_axis(cfg)
    spc = int(cfg.fs / cfg.f0)

    # Start with fundamental
    sig = _sine(cfg)

    # Add harmonics to the full record
    orders = [3, 5, 7]
    amps = [0.15, 0.10, 0.05]
    for order, amp in zip(orders, amps):
        sig = sig + amp * np.sin(2.0 * np.pi * order * cfg.f0 * t)

    # Apply sag window
    depth = kw.get("depth", 0.5)
    duration_cycles = kw.get("duration_cycles", 3.0)
    sag_len = int(duration_cycles * spc)
    start = rng.integers(0, max(len(sig) - sag_len, 1))
    sig[start : start + sag_len] *= (1.0 - depth)
    return sig


def _gen_swell_harmonics(cfg: Config, rng: np.random.Generator, **kw) -> np.ndarray:
    """Swell with harmonic content superimposed."""
    t = _time_axis(cfg)
    spc = int(cfg.fs / cfg.f0)

    sig = _sine(cfg)
    orders = [3, 5, 7]
    amps = [0.15, 0.10, 0.05]
    for order, amp in zip(orders, amps):
        sig = sig + amp * np.sin(2.0 * np.pi * order * cfg.f0 * t)

    height = kw.get("height", 0.3)
    duration_cycles = kw.get("duration_cycles", 3.0)
    sw_len = int(duration_cycles * spc)
    start = rng.integers(0, max(len(sig) - sw_len, 1))
    sig[start : start + sw_len] *= (1.0 + height)
    return sig


def _gen_flicker_harmonics(cfg: Config, rng: np.random.Generator, **kw) -> np.ndarray:
    """Flicker with harmonic content superimposed."""
    t = _time_axis(cfg)

    sig = _sine(cfg)
    orders = [3, 5, 7]
    amps = [0.15, 0.10, 0.05]
    for order, amp in zip(orders, amps):
        sig = sig + amp * np.sin(2.0 * np.pi * order * cfg.f0 * t)

    depth = kw.get("depth", 0.1)
    freq_hz = kw.get("freq_hz", 8.0)
    mod = 1.0 + depth * np.sin(2.0 * np.pi * freq_hz * t)
    return sig * mod


# ---------------------------------------------------------------------------
# Dispatch table
# ---------------------------------------------------------------------------

_GENERATORS = {
    "normal": _gen_normal,
    "sag": _gen_sag,
    "swell": _gen_swell,
    "interruption": _gen_interruption,
    "harmonics": _gen_harmonics,
    "oscillatory_transient": _gen_oscillatory_transient,
    "flicker": _gen_flicker,
    "notch": _gen_notch,
    "sag+harmonics": _gen_sag_harmonics,
    "swell+harmonics": _gen_swell_harmonics,
    "flicker+harmonics": _gen_flicker_harmonics,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate(
    signal_type: str,
    cfg: Config | None = None,
    *,
    snr_db: float | None = None,
    seed: int | None = None,
    **kwargs,
) -> np.ndarray:
    """Generate a single waveform of the requested disturbance class.

    Parameters
    ----------
    signal_type : str
        One of :data:`SIGNAL_TYPES`.
    cfg : Config | None
        Configuration.  Uses default if ``None``.
    snr_db : float | None
        Explicit SNR for noise injection (dB).  ``None`` → random from
        ``cfg.snr_db_range``.  Pass ``float('inf')`` for a noiseless signal.
    seed : int | None
        Override seed.  ``None`` → use ``cfg.seed``.
    **kwargs
        Forwarded to the underlying disturbance generator (e.g. ``depth``).

    Returns
    -------
    np.ndarray
        Waveform of shape ``(cfg.n_samples,)`` in pu.
    """
    if cfg is None:
        from .config import load_config
        cfg = load_config()

    if signal_type not in _GENERATORS:
        raise ValueError(
            f"Unknown signal_type {signal_type!r}. "
            f"Choose from: {', '.join(SIGNAL_TYPES)}"
        )

    _seed = seed if seed is not None else cfg.seed
    rng = np.random.default_rng(_seed)

    clean = _GENERATORS[signal_type](cfg, rng, **kwargs)

    # Inject noise
    if snr_db == float("inf"):
        return clean
    return _add_noise(clean, cfg, rng, snr_db=snr_db)


def generate_batch(
    signal_type: str,
    cfg: Config | None = None,
    n: int = 10,
    **kwargs,
) -> list[np.ndarray]:
    """Generate *n* independent waveforms of *signal_type*.

    Each sample gets seed = ``cfg.seed + i`` so the batch is reproducible
    yet each waveform is unique.

    Parameters
    ----------
    signal_type : str
    cfg : Config | None
    n : int
        Batch size.
    **kwargs
        Forwarded to :func:`generate`.

    Returns
    -------
    list[np.ndarray]
    """
    if cfg is None:
        from .config import load_config
        cfg = load_config()

    base_seed = cfg.seed if cfg.seed is not None else 0
    return [
        generate(signal_type, cfg, seed=base_seed + i, **kwargs)
        for i in range(n)
    ]


__all__ = ["SIGNAL_TYPES", "generate", "generate_batch"]
