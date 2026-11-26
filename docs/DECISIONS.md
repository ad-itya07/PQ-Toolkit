# docs/DECISIONS.md – Design decisions log

All non-obvious choices made during implementation are recorded here so the
team can understand the rationale and revisit them if needed.

---

## M0 – Project Scaffold

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | Use `setuptools` as the build backend (not `scikit-build-core`) | C++ bindings are deferred to M7; keeping build simple until then avoids CMake overhead for all earlier milestones. |
| 2 | `configs/default.yaml` for all runtime parameters | YAML is human-editable and avoids hard-coding magic numbers in source files. |
| 3 | Signals are `float64` NumPy arrays in per-unit (pu) | Consistent with power-systems convention; simplifies algorithm implementations that assume nominal amplitude = 1.0. |
| 4 | Time axis derived from `fs`, never stored | Saves memory; every module reconstructs `t = np.arange(N) / fs` when needed. |
| 5 | Stubs for M1–M8 modules created upfront | Allows `import pq` to succeed immediately; `pytest` can verify imports across the whole package from day 1. |

---

## M1 – Signal Generator & I/O

| # | Decision | Rationale |
|---|----------|-----------|
| 1 | 11 IEEE 1159‑style disturbance classes in `SIGNAL_TYPES` | Matches the full Phase 1 class list (`normal`, `sag`, `swell`, `interruption`, `harmonics`, `oscillatory_transient`, `flicker`, `notch`, `sag+harmonics`, `swell+harmonics`, `flicker+harmonics`). |
| 2 | `generate(..., snr_db=..., seed=...)` overrides | Allows deterministic per‑sample seeds in `generate_batch` and noiseless testing (`snr_db=float("inf")`) without mutating `Config`. |
| 3 | Non‑interactive Matplotlib `Agg` backend in `plot_waveform` | Ensures plotting works reliably in headless test/CI environments and scripts when saving PNGs. |
