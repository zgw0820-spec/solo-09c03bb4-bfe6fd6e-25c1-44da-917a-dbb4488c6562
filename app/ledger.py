"""Process-wide activation-row quota shared by inference and calibration.

The service may only keep a bounded number of activation rows (float64
vectors of length FEATURE_DIM) in memory across *all* concurrent work at the
same time. Calibration uploads, calibration finalize and ``/infer`` all draw
from this one quota; every temporary activation block allocated while
computing counts toward the same cap.

Only 2-D activation blocks (rows x channels) are tracked here. Per-channel
statistic vectors (mean / var / accumulators -- a fixed handful of them) are
not activations; chunk sizing reserves ``VECTOR_RESERVE_ROWS`` of headroom so
they can never push the process over the cap.

Admission policy
----------------
Callers ask for a block of ``desired_rows`` with an activation ``factor``
(how many activation blocks that computation holds at once, e.g. 1 while
spilling, 2 in pass 1, 3 in pass 2 / inference). The quota then:

* grants ``min(desired_rows, free_rows // factor)`` when at least one row of
  the requested shape fits, so a side that is squeezed by the other side
  still makes progress on a small block instead of failing or waiting;
* only waits when not even one row (``factor`` activation rows) fits;
* serves waiters in FIFO ticket order, so under sustained contention every
  side gets its turn rather than one side barging ahead;
* when only one side is running, ``free_rows`` is the whole cap and the
  caller receives its normal ``desired_rows`` (the original chunk size).

Every grant must be released when the block finishes *or* raises; the
``block`` context manager does that in a ``finally`` clause.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

# Headroom (in row-equivalents) for per-channel vectors such as mean/var and
# the running sum accumulators. Chunk sizing subtracts this from the cap.
VECTOR_RESERVE_ROWS = 8


class MemoryQuotaExceeded(RuntimeError):
    """Kept for callers that catch the old allocator's failure mode.

    With admission control the quota never over-commits: a caller is either
    granted a smaller block or waits, so this is no longer raised for normal
    operation.
    """


class SharedActivationQuota:
    """Process-wide, fair admission control for activation-row blocks."""

    def __init__(self, max_rows: int) -> None:
        if max_rows <= VECTOR_RESERVE_ROWS:
            raise ValueError(f"max_rows must exceed {VECTOR_RESERVE_ROWS}")
        self.max_rows = max_rows
        self._cond = threading.Condition(threading.Lock())
        self._current = 0
        self._peak = 0
        # FIFO tickets: ticket `_serving` is the only one allowed to take a
        # grant right now. A granted ticket advances `_serving` immediately,
        # so several blocks may compute concurrently while still being
        # served strictly in arrival order.
        self._next_ticket = 0
        self._serving = 0
        self._waits = 0
        self._grants = 0
        self._partial_grants = 0

    # ------------------------------------------------------------------
    # accounting
    # ------------------------------------------------------------------
    def acquire(self, factor: int, desired_rows: int) -> int:
        """Reserve one block; returns the granted rows (>= 1).

        The caller holds ``factor * granted_rows`` activation rows until it
        calls :meth:`release` with the same numbers.
        """
        if factor < 1:
            raise ValueError("factor must be >= 1")
        if desired_rows < 1:
            raise ValueError("desired_rows must be >= 1")

        with self._cond:
            ticket = self._next_ticket
            self._next_ticket += 1
            while True:
                if ticket != self._serving:
                    # Someone arrived earlier is still waiting for room.
                    self._cond.wait()
                    continue
                free = self.max_rows - self._current
                fit_rows = free // factor
                if fit_rows >= 1:
                    rows = min(desired_rows, fit_rows)
                    held = factor * rows
                    self._current += held
                    if self._current > self._peak:
                        self._peak = self._current
                    self._grants += 1
                    if rows < desired_rows:
                        self._partial_grants += 1
                    self._serving += 1
                    self._cond.notify_all()
                    return rows
                # Not even one row of this shape fits: wait for a release.
                self._waits += 1
                self._cond.wait()

    def release(self, factor: int, rows: int) -> None:
        if rows <= 0:
            return
        with self._cond:
            self._current -= factor * rows
            if self._current < 0:  # defensive; indicates a bug upstream
                self._current = 0
            self._cond.notify_all()

    @contextmanager
    def block(self, factor: int, desired_rows: int) -> Iterator[int]:
        """Hold one activation block for the duration of the block.

        Releases the reservation even if the wrapped computation raises, so
        a failed request can never leak quota from other work.
        """
        rows = self.acquire(factor, desired_rows)
        try:
            yield rows
        finally:
            self.release(factor, rows)

    # ------------------------------------------------------------------
    # observability
    # ------------------------------------------------------------------
    @property
    def current_rows(self) -> int:
        with self._cond:
            return self._current

    @property
    def peak_rows(self) -> int:
        with self._cond:
            return self._peak

    def usage(self) -> dict:
        """Point-in-time snapshot of shared usage and admission counters."""
        with self._cond:
            return {
                "max_rows": self.max_rows,
                "current_rows": self._current,
                "peak_rows": self._peak,
                "grants": self._grants,
                "partial_grants": self._partial_grants,
                "waits": self._waits,
            }


def chunk_rows_for(max_rows: int) -> int:
    """Largest chunk (rows) that keeps every computation pass within quota.

    Pass 2 (BN1 forward + ReLU + second-moment temp) holds at most 3
    activation blocks of `chunk_rows` at once; pass 1 holds 2; spilling a
    batch to disk holds 1. So chunk = (cap - reserve) // 3 is always safe.
    This remains the *desired* chunk: under contention the shared quota may
    grant a smaller block and the caller simply loops more often.
    """
    return max(1, (max_rows - VECTOR_RESERVE_ROWS) // 3)
