"""Fixed classifier weights and the versioned BatchNorm statistics store.

Network: features -> BN1 -> ReLU -> BN2 -> linear head.

Only the BN statistics (per-channel mean and population variance of each
BN's *input*) are re-estimated during calibration. All weights -- gamma/beta
of both BN layers and the linear head -- are fixed for the process lifetime.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

FEATURE_DIM = 8
N_CLASSES = 3
EPS = 1e-5

# Fixed weights, generated from a deterministic seed so every replica and
# every restart sees the exact same model. Calibration never touches these.
_rng = np.random.default_rng(20261205)
GAMMA1 = _rng.uniform(0.6, 1.4, FEATURE_DIM).astype(np.float64)
BETA1 = _rng.uniform(-0.4, 0.4, FEATURE_DIM).astype(np.float64)
GAMMA2 = _rng.uniform(0.6, 1.4, FEATURE_DIM).astype(np.float64)
BETA2 = _rng.uniform(-0.4, 0.4, FEATURE_DIM).astype(np.float64)
HEAD_W = _rng.normal(0.0, 0.6, (FEATURE_DIM, N_CLASSES)).astype(np.float64)
HEAD_B = _rng.normal(0.0, 0.1, N_CLASSES).astype(np.float64)


@dataclass(frozen=True)
class BNStats:
    """Per-channel mean and population variance of each BN layer's input."""

    mean1: np.ndarray
    var1: np.ndarray
    mean2: np.ndarray
    var2: np.ndarray


class StatsStore:
    """Holds the committed BN statistics.

    Both layers' statistics are swapped together inside one lock, so a
    reader always sees a consistent (version, layer1, layer2) triple: the
    new statistics take effect atomically, and only after a full
    calibration round succeeds.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Version 1 = statistics shipped with the old camera setup.
        self._version = 1
        self._stats = BNStats(
            mean1=np.zeros(FEATURE_DIM),
            var1=np.ones(FEATURE_DIM),
            mean2=np.zeros(FEATURE_DIM),
            var2=np.ones(FEATURE_DIM),
        )

    def snapshot(self) -> tuple[int, BNStats]:
        with self._lock:
            return self._version, self._stats

    def commit(self, stats: BNStats) -> int:
        """Commit both layers' statistics together; returns the new version."""
        with self._lock:
            self._stats = stats
            self._version += 1
            return self._version


def bn1_relu_block(x: np.ndarray, stats: BNStats) -> np.ndarray:
    """BN1 (committed stats) + ReLU on one block, mostly in-place."""
    out = np.empty_like(x)
    np.subtract(x, stats.mean1, out=out)
    out *= 1.0 / np.sqrt(stats.var1 + EPS)
    out *= GAMMA1
    out += BETA1
    np.maximum(out, 0.0, out=out)  # ReLU between the two BN layers
    return out


def bn2_block(x: np.ndarray, stats: BNStats) -> np.ndarray:
    """BN2 (committed stats) on one block, mostly in-place."""
    out = np.empty_like(x)
    np.subtract(x, stats.mean2, out=out)
    out *= 1.0 / np.sqrt(stats.var2 + EPS)
    out *= GAMMA2
    out += BETA2
    return out
