"""
pq/estimators/base.py – Abstract base class for all adaptive estimators (M3 stub).

Will be implemented in Milestone 3.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class EstimatorOutput:
    """Container for the output of an adaptive estimator run. (M3 placeholder)"""

    pass


class Estimator(ABC):
    """Abstract interface shared by all adaptive harmonic estimators."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state to initial conditions."""

    @abstractmethod
    def step(self, y_n: float, n: int) -> float:
        """Process one sample.

        Parameters
        ----------
        y_n : float
            Current input sample (pu).
        n : int
            Sample index.

        Returns
        -------
        float
            Reconstructed signal estimate at sample n (pu).
        """

    @abstractmethod
    def run(self, y: np.ndarray) -> EstimatorOutput:
        """Process a full waveform array.

        Parameters
        ----------
        y : np.ndarray
            Input waveform of shape (N,) in pu.

        Returns
        -------
        EstimatorOutput
            Named fields: y_hat, error, amplitudes, phases, fundamental, harmonic_sum.
        """
