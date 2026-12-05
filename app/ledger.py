"""Activation-row memory ledger.

The service may only keep a bounded number of activation rows (float64
vectors of length FEATURE_DIM) in memory at the same time. Every temporary
activation block allocated during computation counts toward the same quota.

Only 2-D activation blocks (rows x channels) are tracked here. Per-channel
statistic vectors (mean / var / accumulators -- a fixed handful of them) are
not activations; chunk sizing reserves VECTOR_RESERVE_ROWS of headroom so
they can never push the process over the cap.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

# Headroom (in row-equivalents) for per-channel vectors such as mean/var and
# the running sum accumulators. Chunk sizing subtracts this from the cap.
VECTOR_RESERVE_ROWS = 8


class MemoryQuotaExceeded(RuntimeError):
    """Raised when an allocation would exceed the activation-row quota."""


class ActivationLedger:
    """Tracks rows of activation blocks held in memory simultaneously."""

    def __init__(self, max_rows: int) -> None:
        if max_rows <= VECTOR_RESERVE_ROWS:
            raise ValueError(f"max_rows must exceed {VECTOR_RESERVE_ROWS}")
        self.max_rows = max_rows
        self._current = 0
        self.peak = 0
        self._lock = threading.Lock()

    @property
    def current_rows(self) -> int:
        return self._current

    def acquire(self, rows: int) -> None:
        if rows <= 0:
            return
        with self._lock:
            nxt = self._current + rows
            if nxt > self.max_rows:
                raise MemoryQuotaExceeded(
                    f"activation quota exceeded: {nxt} rows > cap {self.max_rows}"
                )
            self._current = nxt
            if nxt > self.peak:
                self.peak = nxt

    def release(self, rows: int) -> None:
        if rows <= 0:
            return
        with self._lock:
            self._current -= rows
            if self._current < 0:  # defensive; indicates a bug upstream
                self._current = 0

    @contextmanager
    def held(self, rows: int):
        """Context manager: hold `rows` activation rows inside the block."""
        self.acquire(rows)
        try:
            yield
        finally:
            self.release(rows)


def chunk_rows_for(max_rows: int) -> int:
    """Largest chunk (rows) that keeps every computation pass within quota.

    Pass 2 (BN1 forward + ReLU + second-moment temp) holds at most 3
    activation blocks of `chunk_rows` at once; pass 1 holds 2; spilling a
    batch to disk holds 1. So chunk = (cap - reserve) // 3 is always safe.
    """
    return max(1, (max_rows - VECTOR_RESERVE_ROWS) // 3)
