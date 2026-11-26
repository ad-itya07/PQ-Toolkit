# docs/THEORY.md – Signal Processing Theory

A student-friendly reference explaining the core concepts used in the PQ Toolkit.

---

## 1. What is Power Quality?

Power quality (PQ) describes how closely the supply voltage and current conform to the ideal sinusoidal waveform at the nominal voltage and frequency. Deviations cause problems for sensitive equipment.

---

## 2. The Ideal Waveform

The ideal single-phase voltage is:

```
v(t) = V_peak × sin(2π f₀ t + φ)
```

where `V_peak = 325.27 V` for a 230 V RMS system, `f₀ = 50 Hz`, and `φ` is an arbitrary phase angle. We work in **per-unit (pu)** internally, so `V_peak = 1.0 pu`.

---

## 3. Common Disturbances (IEEE 1159)

| Class | Description |
|-------|-------------|
| Normal | Clean sinusoid; amplitude ≈ 1.0 pu |
| Sag | Short-duration voltage dip (0.1–0.9 pu reduction) |
| Swell | Short-duration voltage rise (0.1–0.8 pu increase) |
| Interruption | Near-complete loss of voltage (< 0.1 pu) |
| Harmonics | Integer multiples of fundamental frequency |
| Oscillatory transient | High-frequency damped oscillation superimposed |
| Flicker | Amplitude modulation at low frequency (5–20 Hz) |
| Notch | Periodic dips near zero crossings |

---

## 4. RMS (Root Mean Square)

RMS gives the effective value of the waveform:

```
V_rms = sqrt( (1/N) × Σ v[n]² )
```

For a pure sine with amplitude 1.0 pu: `V_rms = 1/√2 ≈ 0.7071 pu`.

---

## 5. THD (Total Harmonic Distortion)

```
THD = sqrt( V₂² + V₃² + ... + Vₙ² ) / V₁  × 100%
```

where `Vk` is the amplitude of the k-th harmonic and `V₁` is the fundamental. IEEE 519 limits THD to 5% at the point of common coupling.

---

## 6. Adaptive Algorithms (M3)

### LMS (Least Mean Squares)
The simplest adaptive filter. Updates weights proportional to the error:
```
e[n] = y[n] − ŷ[n]
w[n+1] = w[n] + μ × e[n] × x[n]
```
`μ` controls the speed vs stability trade-off.

### NLMS (Normalised LMS)
Normalises the step size by the input power — more stable across different signal amplitudes:
```
w[n+1] = w[n] + (μ / (ε + ‖x[n]‖²)) × e[n] × x[n]
```

### RLS (Recursive Least Squares)
Minimises a weighted sum of past squared errors. Converges much faster than LMS but is more computationally expensive. Uses a forgetting factor λ ∈ (0, 1] to discount old data.

### Kalman Filter
Models the harmonic weights as a random-walk state. Optimal for Gaussian noise. Automatically adapts its gain based on estimated noise levels (Q and R matrices).

### SOGI-PLL
A Second-Order Generalised Integrator (SOGI) generates orthogonal (in-phase and quadrature) signal components. A Phase-Locked Loop (PLL) then locks onto the fundamental frequency and phase, enabling frequency-adaptive harmonic estimation.

---

*More sections will be added as milestones progress.*
