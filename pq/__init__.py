"""
pq – Power Quality Toolkit

A pure-software toolkit for adaptive signal processing and AI-based
power quality disturbance detection, classification, and harmonic estimation.

Phase 1 (Minor Project, 7th Semester) covers:
  M0 – Project scaffold and configuration
  M1 – Signal generator  (11 IEEE 1159 disturbance classes)
  M2 – Core PQ metrics   (RMS, THD, frequency estimation)
  M3 – Adaptive estimators (LMS, NLMS, RLS, Kalman, SOGI-PLL)
  ...

Sampling convention
-------------------
  fs      = 10 000 Hz  (default)
  f0      =    50 Hz  (default)
  Signals are NumPy float64 arrays in per-unit (pu) amplitude.
  Time axis is derived from fs; it is never stored redundantly.
"""

__version__ = "0.1.0"
