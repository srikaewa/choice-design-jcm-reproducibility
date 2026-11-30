"""Five-objective optimization view for paired VOT inclusion experiments.

The original ChoiceDesignProblem remains unchanged; evaluation still computes
all six metrics and the view only exposes five to the optimizer.
"""
from __future__ import annotations

import numpy as np


class _FiveValues:
    def __init__(self, values: np.ndarray):
        self.values = np.asarray(values, dtype=float)[:5]

    def as_array(self) -> np.ndarray:
        return self.values.copy()


class FiveObjectiveChoiceView:
    """Remove VOT precision from optimizer dominance and decomposition, not the test evaluation."""

    def __init__(self, base):
        self.base = base
        self.objective_names = base.objective_names[:5]

    def objectives(self, design, prior_draws, prior_mean):
        return _FiveValues(self.base.objectives(design, prior_draws, prior_mean).as_array())

    def __getattr__(self, name):
        return getattr(self.base, name)
