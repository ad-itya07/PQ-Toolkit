# PQ Toolkit

**Adaptive Signal Processing & AI-Based Power Quality Disturbance Detection, Classification and Harmonic Estimation Toolkit**

> Phase 1 — Minor Project (7th Semester)

---

## Overview

A pure-software toolkit that:
1. **Generates** synthetic power-system voltage waveforms with IEEE 1159-style disturbances and noise
2. **Estimates** fundamental and harmonics using adaptive algorithms (LMS, NLMS, RLS, Kalman) + SOGI-PLL
3. **Computes** power quality metrics (RMS, THD, frequency, sag/swell depth & duration)
4. **Classifies** disturbances with ML (Random Forest, SVM) and deep learning (1D-CNN)
5. **Presents** everything in an interactive Streamlit dashboard

No hardware, MATLAB, or Simulink required.

---

## Milestones (Phase 1)

| Milestone | Description | Status |
|-----------|-------------|--------|
| M0 | Project scaffold, config, repo structure | ✅ Done |
| M1 | Signal generator (11 disturbance classes) | 🔄 Planned |
| M2 | Core metrics (RMS, THD, frequency) | 🔄 Planned |
| M3 | Adaptive estimators (LMS, NLMS, RLS, Kalman, SOGI-PLL) | 🔄 Planned |
| M4 | Estimator comparison study | 🔄 Planned |
| M5 | Feature extraction & dataset builder | 🔄 Planned |
| M6 | Classifiers (RF, SVM, 1D-CNN) | 🔄 Planned |
| M7 | C++ DSP core & benchmark | 🔄 Planned |
| M8 | Streamlit dashboard | 🔄 Planned |

---

## Quick Start

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # Linux/macOS

# 2. Install in editable mode
pip install -e ".[dev]"

# 3. Run tests
pytest -q

# 4. Lint check
ruff check .

# 5. Load config (Python REPL)
from pq.config import load_config
cfg = load_config()
print(cfg)
```

---

## Project Structure

```
pq-toolkit/
├── pyproject.toml          # Package metadata & deps
├── configs/
│   └── default.yaml        # Default signal parameters
├── pq/                     # Main library
│   ├── config.py           # Config dataclass
│   ├── generator.py        # Waveform generator (M1)
│   ├── metrics.py          # PQ metrics (M2)
│   ├── estimators/         # Adaptive algorithms (M3)
│   ├── features.py         # Feature extraction (M5)
│   ├── models/             # ML classifiers (M6)
│   └── io.py               # CSV import/export
├── app/
│   └── dashboard.py        # Streamlit dashboard (M8)
├── tests/                  # pytest test suite
├── docs/
│   ├── DECISIONS.md        # Design decisions log
│   └── THEORY.md           # Signal processing theory
└── results/                # Generated plots & metrics (git-ignored)
```

---

## Configuration

Edit `configs/default.yaml` to change signal parameters:

```yaml
fs: 10000       # Sampling frequency (Hz)
f0: 50          # Nominal frequency (Hz)
n_cycles: 10    # Record length in cycles
seed: 42        # Random seed for reproducibility
```

---

## Tech Stack

| Area | Choice |
|------|--------|
| Language | Python 3.11+, C++17 |
| Numerics | NumPy, SciPy |
| Wavelets | PyWavelets |
| ML | scikit-learn |
| Deep Learning | PyTorch |
| Dashboard | Streamlit + Plotly |
| Config | YAML |
| Testing | pytest |
| Lint | ruff |
