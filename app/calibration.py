"""Calibration sessions: chunked, spill-to-disk BatchNorm re-estimation.

Flow of one calibration round:

1. ``add_batch`` (possibly many times): the batch is written to a temp
   ``.npy`` file slice by slice (never materializing more than
   ``chunk_rows`` of NumPy activation at once), then pass 1 accumulates
   per-channel sum and sum-of-squares of the raw features by reading the
   file back in chunks.
2. ``finalize``: layer-1 mean / population variance are derived from the
   accumulators. Pass 2 then re-reads every spilled batch, computes the
   BN1 forward transform *with the new layer-1 statistics* + ReLU in
   chunks, and accumulates layer-2 statistics from that. Both layers are
   committed to the StatsStore together, exactly once, at the very end.

If anything fails before the commit (including the demo fault injection
after layer-1 statistics are done), nothing is committed and inference
keeps serving the previous version.
"""

from __future__ import annotations

import os
import shutil
import threading
import uuid
from pathlib import Path

import numpy as np

from .ledger import ActivationLedger, chunk_rows_for
from .model import BETA1, EPS, FEATURE_DIM, GAMMA1, BNStats, StatsStore


class CalibrationError(RuntimeError):
    """Client-visible calibration problem (bad state, bad input, ...)."""


class SimulatedFault(CalibrationError):
    """Fault injected after layer-1 statistics were computed (demo only)."""


class CalibrationSession:
    def __init__(self, temp_root: Path, max_rows: int) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.max_rows = max_rows
        self.chunk_rows = chunk_rows_for(max_rows)
        self.ledger = ActivationLedger(max_rows)
        self.dir = temp_root / self.id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.state = "open"  # open -> finalizing -> committed | failed | aborted
        self.n_rows = 0
        self.n_batches = 0
        self.temp_file_bytes = 0
        self.layer1_computed_rows = 0
        self._sum1 = np.zeros(FEATURE_DIM)
        self._sumsq1 = np.zeros(FEATURE_DIM)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # batch intake
    # ------------------------------------------------------------------
    def add_batch(self, features: list[list[float]]) -> None:
        with self._lock:
            if self.state != "open":
                raise CalibrationError(f"session is {self.state}")
            n = len(features)
            if n == 0:
                raise CalibrationError("empty batch")
            if any(len(row) != FEATURE_DIM for row in features):
                raise CalibrationError(
                    f"every row must have exactly {FEATURE_DIM} features"
                )
            path = self.dir / f"batch_{self.n_batches:05d}.npy"
            try:
                self._spill(path, features, n)
                self.temp_file_bytes += os.path.getsize(path)
                self._accumulate_layer1(path)
            except Exception:
                path.unlink(missing_ok=True)  # never keep a partial file
                raise
            self.n_rows += n
            self.n_batches += 1

    def _spill(self, path: Path, features: list[list[float]], n: int) -> None:
        """Write the batch to a temp .npy file slice by slice.

        The whole batch may be far larger than the activation quota, so we
        convert and write at most ``chunk_rows`` rows at a time; only those
        slices exist as NumPy activations in memory.
        """
        mm = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float64, shape=(n, FEATURE_DIM)
        )
        try:
            for s in range(0, n, self.chunk_rows):
                e = min(s + self.chunk_rows, n)
                with self.ledger.held(e - s):
                    block = np.asarray(features[s:e], dtype=np.float64)
                    if not np.isfinite(block).all():
                        raise CalibrationError("non-finite feature value")
                    mm[s:e] = block
                    del block
            mm.flush()
        finally:
            del mm

    def _accumulate_layer1(self, path: Path) -> None:
        """Pass 1: streaming sum / sum-of-squares of the raw features."""
        src = np.load(path, mmap_mode="r")
        try:
            for s in range(0, src.shape[0], self.chunk_rows):
                e = min(s + self.chunk_rows, src.shape[0])
                r = e - s
                # chunk + squared temporary: 2 activation blocks in memory.
                with self.ledger.held(2 * r):
                    chunk = np.asarray(src[s:e])
                    self._sum1 += chunk.sum(axis=0)
                    sq = chunk * chunk  # temp activation block, counts too
                    self._sumsq1 += sq.sum(axis=0)
                    del chunk, sq
        finally:
            del src

    # ------------------------------------------------------------------
    # finalize
    # ------------------------------------------------------------------
    def finalize(self, store: StatsStore, fail_after_layer1: bool = False) -> dict:
        with self._lock:
            if self.state != "open":
                raise CalibrationError(f"session is {self.state}")
            if self.n_rows == 0:
                raise CalibrationError("no batches uploaded")
            self.state = "finalizing"
        try:
            # Layer-1 statistics over ALL samples: per-channel mean and
            # population variance (ddof=0) of the pre-normalization input.
            mean1 = self._sum1 / self.n_rows
            var1 = self._sumsq1 / self.n_rows - mean1 * mean1
            np.maximum(var1, 0.0, out=var1)  # float64 round-off guard

            if fail_after_layer1:
                raise SimulatedFault(
                    "fault injected after layer-1 statistics; nothing committed"
                )

            mean2, var2 = self._accumulate_layer2(mean1, var1)

            # Both layers' new statistics take effect together, only now.
            new_version = store.commit(BNStats(mean1, var1, mean2, var2))
        except Exception:
            self.state = "failed"
            self._cleanup()
            raise

        self.state = "committed"
        result = {
            "session_id": self.id,
            "version": new_version,
            "total_rows": self.n_rows,
            "layer1": {"mean": mean1.tolist(), "var": var1.tolist()},
            "layer2": {"mean": mean2.tolist(), "var": var2.tolist()},
            "peak_activation_rows": self.ledger.peak,
            "layer1_computed_rows": self.layer1_computed_rows,
            "temp_file_bytes": self.temp_file_bytes,
        }
        self._cleanup()
        return result

    def _accumulate_layer2(
        self, mean1: np.ndarray, var1: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pass 2: layer-2 input statistics from the NEW layer-1 stats.

        Re-reads every spilled batch in chunks, applies BN1 with the new
        mean1/var1 followed by ReLU, and accumulates per-channel sum and
        sum-of-squares of the result over all samples.
        """
        inv_std1 = 1.0 / np.sqrt(var1 + EPS)
        sum2 = np.zeros(FEATURE_DIM)
        sumsq2 = np.zeros(FEATURE_DIM)
        for idx in range(self.n_batches):
            path = self.dir / f"batch_{idx:05d}.npy"
            src = np.load(path, mmap_mode="r")
            try:
                for s in range(0, src.shape[0], self.chunk_rows):
                    e = min(s + self.chunk_rows, src.shape[0])
                    r = e - s
                    # chunk + bn1-out + squared temp: 3 blocks in memory.
                    with self.ledger.held(3 * r):
                        chunk = np.asarray(src[s:e])
                        t = np.empty_like(chunk)
                        np.subtract(chunk, mean1, out=t)
                        t *= inv_std1
                        t *= GAMMA1
                        t += BETA1
                        np.maximum(t, 0.0, out=t)  # ReLU between the BNs
                        self.layer1_computed_rows += r
                        sum2 += t.sum(axis=0)
                        sq = t * t  # temp activation block, counts too
                        sumsq2 += sq.sum(axis=0)
                        del chunk, t, sq
            finally:
                del src
        mean2 = sum2 / self.n_rows
        var2 = sumsq2 / self.n_rows - mean2 * mean2
        np.maximum(var2, 0.0, out=var2)
        return mean2, var2

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def abort(self) -> None:
        with self._lock:
            if self.state != "open":
                raise CalibrationError(f"session is {self.state}")
            self.state = "aborted"
            self._cleanup()

    def _cleanup(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def status(self) -> dict:
        return {
            "session_id": self.id,
            "state": self.state,
            "batches": self.n_batches,
            "rows": self.n_rows,
            "temp_file_bytes": self.temp_file_bytes,
            "peak_activation_rows": self.ledger.peak,
            "layer1_computed_rows": self.layer1_computed_rows,
            "chunk_rows": self.chunk_rows,
            "max_activation_rows": self.max_rows,
        }


class CalibrationManager:
    """Owns the (single) active calibration session plus recent history."""

    def __init__(self, store: StatsStore, temp_root: Path, max_rows: int) -> None:
        self.store = store
        self.temp_root = temp_root
        self.max_rows = max_rows
        self.temp_root.mkdir(parents=True, exist_ok=True)
        self._active: CalibrationSession | None = None
        self._history: dict[str, CalibrationSession] = {}
        self._lock = threading.Lock()

    def start(self) -> CalibrationSession:
        with self._lock:
            if self._active is not None:
                raise CalibrationError(
                    f"calibration session {self._active.id} is already active"
                )
            session = CalibrationSession(self.temp_root, self.max_rows)
            self._active = session
            return session

    def _require_active(self, session_id: str) -> CalibrationSession:
        with self._lock:
            session = self._active
        if session is None or session.id != session_id:
            raise CalibrationError(f"no active calibration session {session_id}")
        return session

    def get(self, session_id: str) -> CalibrationSession | None:
        with self._lock:
            if self._active is not None and self._active.id == session_id:
                return self._active
            return self._history.get(session_id)

    def add_batch(self, session_id: str, features: list[list[float]]) -> dict:
        session = self._require_active(session_id)
        session.add_batch(features)
        return session.status()

    def finalize(self, session_id: str, fail_after_layer1: bool) -> dict:
        session = self._require_active(session_id)
        try:
            return session.finalize(self.store, fail_after_layer1)
        finally:
            self._retire(session)

    def abort(self, session_id: str) -> dict:
        session = self._require_active(session_id)
        try:
            session.abort()
            return session.status()
        finally:
            self._retire(session)

    def _retire(self, session: CalibrationSession) -> None:
        with self._lock:
            if self._active is session:
                self._active = None
            self._history[session.id] = session
            # Keep the history bounded.
            while len(self._history) > 20:
                self._history.pop(next(iter(self._history)))
