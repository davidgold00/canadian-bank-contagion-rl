"""Hypothetical bank stress propagation for the published research case."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from src.research.provenance import TRADABLES

BANKS = TRADABLES[:6]
PRESETS = {
    "Housing crisis": [35, 35, 30, 30, 45, 32],
    "Oil crash": [20, 18, 26, 25, 22, 18],
    "Liquidity squeeze": [40, 38, 36, 36, 38, 34],
    "Yield-curve inversion": [24, 24, 22, 22, 28, 20],
    "Global risk-off": [32, 32, 30, 31, 33, 29],
}
DEFAULT_PRESET = "Liquidity squeeze"
LOOKBACK = 126
STEPS = 5
PERSISTENCE = .70
SPILLOVER = .45
CAP = 100


def scenario_network(prices: pd.DataFrame) -> np.ndarray:
    """Normalize positive trailing bank-return correlations into outgoing shock weights."""
    adjacency = prices[BANKS].pct_change(fill_method=None).tail(LOOKBACK).corr().fillna(0).clip(lower=0).to_numpy()
    np.fill_diagonal(adjacency, 0)
    outgoing = adjacency.sum(axis=1, keepdims=True)
    return np.divide(adjacency, outgoing, out=np.zeros_like(adjacency), where=outgoing != 0)


def scenario_paths(matrix: ArrayLike, initial: ArrayLike, severity: float = 1.,
                   spillover: float = SPILLOVER) -> list[list[float]]:
    """Apply the existing persistence and spillover recurrence to assumed initial stress."""
    adjacency = np.asarray(matrix)
    stress = np.clip(np.asarray(initial, float) * severity, 0, CAP)
    path = [stress.tolist()]
    for _ in range(STEPS):
        stress = np.clip(PERSISTENCE * stress + spillover * adjacency.T @ stress, 0, CAP)
        path.append(stress.tolist())
    return path


def scenario_evidence(prices: pd.DataFrame) -> dict:
    """Save the network, assumptions and default comparison paths for static rendering."""
    network = scenario_network(prices)
    uniform = np.full_like(network, 1 / (len(BANKS) - 1))
    np.fill_diagonal(uniform, 0)
    initial = PRESETS[DEFAULT_PRESET]
    return {
        "banks": BANKS,
        "matrix": network.tolist(),
        "presets": PRESETS,
        "default": DEFAULT_PRESET,
        "steps": STEPS,
        "lookback": LOOKBACK,
        "persistence": PERSISTENCE,
        "spillover": SPILLOVER,
        "cap": CAP,
        "default_path": scenario_paths(network, initial),
        "uniform_path": scenario_paths(uniform, initial),
        "isolated_path": scenario_paths(network, initial, spillover=0.),
    }
