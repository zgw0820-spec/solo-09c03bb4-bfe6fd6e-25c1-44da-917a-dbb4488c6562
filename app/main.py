"""FastAPI surface: inference + memory-capped BN calibration."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .calibration import CalibrationError, CalibrationManager, SimulatedFault
from .ledger import SharedActivationQuota, chunk_rows_for
from .model import (
    EPS,
    FEATURE_DIM,
    HEAD_B,
    HEAD_W,
    N_CLASSES,
    StatsStore,
    bn1_relu_block,
    bn2_block,
)

MAX_ACTIVATION_ROWS = int(os.environ.get("MAX_ACTIVATION_ROWS", "1024"))
TEMP_DIR = Path(os.environ.get("TEMP_DIR", "/tmp/bn_calib_tmp"))

store = StatsStore()
# One process-wide quota: calibration uploads, finalize and /infer all draw
# activation blocks from the same MAX_ACTIVATION_ROWS cap.
quota = SharedActivationQuota(MAX_ACTIVATION_ROWS)
manager = CalibrationManager(store, TEMP_DIR, MAX_ACTIVATION_ROWS, quota)

app = FastAPI(
    title="BN recalibration service",
    version="1.0.0",
    summary="Re-estimate two-layer BatchNorm statistics after a camera swap.",
)


class InferRequest(BaseModel):
    features: list[list[float]] = Field(min_length=1)


class BatchRequest(BaseModel):
    features: list[list[float]] = Field(min_length=1)


class FinalizeRequest(BaseModel):
    # Demo-only fault injection: raise after layer-1 statistics are done,
    # before anything is committed.
    fail_after_layer1: bool = False


def _check_dims(features: list[list[float]]) -> None:
    if any(len(row) != FEATURE_DIM for row in features):
        raise HTTPException(
            status_code=400,
            detail=f"every row must have exactly {FEATURE_DIM} features",
        )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model")
def model_info() -> dict:
    version, stats = store.snapshot()
    return {
        "version": version,
        "feature_dim": FEATURE_DIM,
        "n_classes": N_CLASSES,
        "eps": EPS,
        "max_activation_rows": MAX_ACTIVATION_ROWS,
        "chunk_rows": chunk_rows_for(MAX_ACTIVATION_ROWS),
        # Shared usage of the single process-wide activation quota.
        "shared_activation": quota.usage(),
        "bn1": {"mean": stats.mean1.tolist(), "var": stats.var1.tolist()},
        "bn2": {"mean": stats.mean2.tolist(), "var": stats.var2.tolist()},
    }


@app.post("/infer")
def infer(req: InferRequest) -> dict:
    _check_dims(req.features)
    # Snapshot first: a calibration round committing mid-request never
    # makes one response mix two versions. The snapshot (and the chunks
    # already admitted) are ours for the whole request even if the commit
    # lands while we are still computing.
    version, stats = store.snapshot()
    n = len(req.features)
    chunk = chunk_rows_for(MAX_ACTIVATION_ROWS)
    logits_blocks = []
    s = 0
    while s < n:
        # input block + bn1-out + bn2-out: 3 activation blocks at most,
        # drawn from the same process-wide quota as calibration. Under
        # contention fewer rows may be granted; loop on that.
        with quota.block(3, min(chunk, n - s)) as r:
            e = s + r
            xb = np.asarray(req.features[s:e], dtype=np.float64)
            if not np.isfinite(xb).all():
                raise HTTPException(400, "non-finite feature value")
            h = bn1_relu_block(xb, stats)
            z = bn2_block(h, stats)
            logits_blocks.append(z @ HEAD_W + HEAD_B)  # (r, N_CLASSES) output
            del xb, h, z
        s = e
    logits = np.concatenate(logits_blocks, axis=0)
    return {
        "version": version,
        "logits": logits.tolist(),
        "predictions": logits.argmax(axis=1).tolist(),
    }


@app.post("/calibration/start", status_code=201)
def calibration_start() -> dict:
    try:
        session = manager.start()
    except CalibrationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return session.status()


@app.get("/calibration/{session_id}")
def calibration_status(session_id: str) -> dict:
    session = manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="unknown calibration session")
    return session.status()


@app.post("/calibration/{session_id}/batches")
def calibration_add_batch(session_id: str, req: BatchRequest) -> dict:
    _check_dims(req.features)
    try:
        return manager.add_batch(session_id, req.features)
    except CalibrationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/calibration/{session_id}/finalize")
def calibration_finalize(session_id: str, req: FinalizeRequest) -> dict:
    try:
        return manager.finalize(session_id, req.fail_after_layer1)
    except SimulatedFault as exc:
        # Injected fault: nothing was committed; the old version still serves.
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except CalibrationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/calibration/{session_id}/abort")
def calibration_abort(session_id: str) -> dict:
    try:
        return manager.abort(session_id)
    except CalibrationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
