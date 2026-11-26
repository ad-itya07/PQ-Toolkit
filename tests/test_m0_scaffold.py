"""
tests/test_m0_scaffold.py – M0 acceptance tests.

Verifies that:
  1. The pq package can be imported.
  2. Config loads from the default YAML and returns a Config dataclass.
  3. All derived properties (n_samples, dt, T, duration) are correct.
  4. A Config with a custom path also works.
  5. All sub-modules are importable (even if they are stubs).
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest

import pq
from pq.config import Config, load_config

# ---------------------------------------------------------------------------
# 1. Package import
# ---------------------------------------------------------------------------

def test_package_importable() -> None:
    """The top-level pq package must be importable."""
    assert pq.__version__ == "0.1.0"


# ---------------------------------------------------------------------------
# 2. Config loads from default YAML
# ---------------------------------------------------------------------------

def test_load_config_default() -> None:
    """load_config() with no arguments must succeed and return a Config."""
    cfg = load_config()
    assert isinstance(cfg, Config)


def test_config_fields_match_yaml() -> None:
    """Config fields must match the values in configs/default.yaml."""
    cfg = load_config()
    assert cfg.fs == 10_000.0
    assert cfg.f0 == 50.0
    assert cfg.n_cycles == 10
    assert cfg.seed == 42
    assert cfg.n_samples_per_class == 1_000
    assert cfg.snr_db_range == (20.0, 50.0)


# ---------------------------------------------------------------------------
# 3. Derived properties
# ---------------------------------------------------------------------------

def test_config_n_samples() -> None:
    """n_samples = n_cycles × (fs / f0)."""
    cfg = load_config()
    expected = int(cfg.n_cycles * cfg.fs / cfg.f0)  # 10 × 200 = 2000
    assert cfg.n_samples == expected


def test_config_dt() -> None:
    """dt = 1 / fs."""
    cfg = load_config()
    assert math.isclose(cfg.dt, 1.0 / cfg.fs, rel_tol=1e-9)


def test_config_period() -> None:
    """T = 1 / f0 = 0.02 s for 50 Hz."""
    cfg = load_config()
    assert math.isclose(cfg.T, 1.0 / cfg.f0, rel_tol=1e-9)


def test_config_duration() -> None:
    """duration = n_cycles × T = 0.2 s for 10 cycles at 50 Hz."""
    cfg = load_config()
    assert math.isclose(cfg.duration, cfg.n_cycles / cfg.f0, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 4. Config from a custom path
# ---------------------------------------------------------------------------

def test_load_config_custom_path(tmp_path: Path) -> None:
    """load_config() must work with a user-supplied YAML path."""
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        "fs: 8000\nf0: 60\nn_cycles: 5\nseed: 7\nn_samples_per_class: 200\nsnr_db_range:\n  - 15\n  - 45\n"
    )
    cfg = load_config(custom_yaml)
    assert cfg.fs == 8_000.0
    assert cfg.f0 == 60.0
    assert cfg.n_cycles == 5
    assert cfg.seed == 7
    assert cfg.n_samples_per_class == 200
    assert cfg.snr_db_range == (15.0, 45.0)
    assert cfg.n_samples == int(5 * 8000 / 60)


def test_load_config_missing_file() -> None:
    """load_config() must raise FileNotFoundError for a missing YAML."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yaml")


# ---------------------------------------------------------------------------
# 5. All stub sub-modules importable
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "module_name",
    [
        "pq.config",
        "pq.generator",
        "pq.metrics",
        "pq.features",
        "pq.dataset",
        "pq.detection",
        "pq.evaluation",
        "pq.benchmark",
        "pq.io",
        "pq.estimators",
        "pq.estimators.base",
        "pq.models",
    ],
)
def test_submodule_importable(module_name: str) -> None:
    """Every sub-module must be importable without errors."""
    mod = importlib.import_module(module_name)
    assert mod is not None
