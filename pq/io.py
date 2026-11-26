"""
pq/io.py – CSV I/O and waveform plotting utilities.

Provides ``save_csv`` / ``load_csv`` for waveform persistence and
``plot_waveform`` for quick visual inspection.

Milestone M1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_csv(
    signal: np.ndarray,
    path: str | Path,
    fs: float = 10_000.0,
    *,
    label: str | None = None,
) -> Path:
    """Save a waveform to a two‑column CSV (time_s, amplitude_pu).

    Parameters
    ----------
    signal : np.ndarray
        1‑D waveform in per‑unit.
    path : str | Path
        Destination file path.
    fs : float
        Sampling frequency (Hz) used to reconstruct the time axis.
    label : str | None
        Optional label written as a ``# label: <value>`` comment header.

    Returns
    -------
    Path
        The written file path (resolved).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(signal)
    t = np.arange(n, dtype=np.float64) / fs
    header = "time_s,amplitude_pu"
    if label:
        header = f"# label: {label}\n{header}"
    np.savetxt(path, np.column_stack([t, signal]), delimiter=",", header=header, comments="")
    return path.resolve()


def load_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a waveform CSV previously saved by :func:`save_csv`.

    Parameters
    ----------
    path : str | Path
        Path to the CSV file.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(time_s, amplitude_pu)`` both as 1‑D float64 arrays.
    """
    path = Path(path)
    # Skip comment lines starting with '#'
    lines: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            lines.append(stripped)
    # First non-comment line may be the column header
    if lines and lines[0].startswith("time_s"):
        lines = lines[1:]
    data = np.loadtxt(lines, delimiter=",", dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data[:, 0], data[:, 1]


def plot_waveform(
    signal: np.ndarray,
    fs: float = 10_000.0,
    *,
    title: str = "Waveform",
    ylabel: str = "Amplitude (pu)",
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Plot a single waveform with Matplotlib.

    Parameters
    ----------
    signal : np.ndarray
        1‑D waveform in pu.
    fs : float
        Sampling frequency (Hz).
    title : str
        Plot title.
    ylabel : str
        Y‑axis label.
    save_path : str | Path | None
        If given, the figure is saved to this path (PNG).
    show : bool
        Whether to call ``plt.show()`` (blocks in scripts).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plotting.  Install with: "
            "pip install matplotlib"
        ) from exc

    t_ms = np.arange(len(signal)) / fs * 1000.0  # time in ms
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t_ms, signal, linewidth=0.6)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


__all__ = ["save_csv", "load_csv", "plot_waveform"]
