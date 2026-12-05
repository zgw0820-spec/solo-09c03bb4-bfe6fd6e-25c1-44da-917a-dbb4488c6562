#!/usr/bin/env python3
"""Self-test for the BN recalibration service (no server needed).

Runs the FastAPI app in-process via TestClient with a small activation
quota so chunking and spilling are exercised, and cross-checks every
committed statistic against a brute-force NumPy computation.

Run from the repo root:  python3 tests/selftest.py
"""

import os
import sys
import tempfile

# Configure the app BEFORE importing it (env is read at import time).
os.environ["MAX_ACTIVATION_ROWS"] = "50"
_TMP = tempfile.mkdtemp(prefix="bn_selftest_")
os.environ["TEMP_DIR"] = _TMP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.model import BETA1, EPS, GAMMA1  # noqa: E402

MAX_ROWS = 50
CHUNK = (MAX_ROWS - 8) // 3  # 14

client = TestClient(app)
rng = np.random.default_rng(7)
SCALE = np.linspace(0.5, 1.5, 8)

checks = 0


def check(name, cond):
    global checks
    checks += 1
    assert cond, f"FAILED: {name}"
    print(f"ok {checks:02d} - {name}")


def make_batch(rows, shift, seed):
    r = np.random.default_rng(seed)
    return (r.normal(shift, 1.0, size=(rows, 8)) * SCALE).tolist()


def leftover_dirs():
    return [d for d in os.listdir(_TMP) if os.path.isdir(os.path.join(_TMP, d))]


# ---------------------------------------------------------------- model info
r = client.get("/model")
check("GET /model -> 200", r.status_code == 200)
body = r.json()
check("initial version is 1", body["version"] == 1)
check("initial bn1 mean is 0", np.allclose(body["bn1"]["mean"], 0.0))
check("chunk_rows derived from cap", body["chunk_rows"] == CHUNK)

# ------------------------------------------------------- calibration round 1
batches = [make_batch(37, 2.5, 1), make_batch(53, 2.5, 2), make_batch(30, 2.5, 3)]
data = np.array([row for b in batches for row in b])  # 120 x 8
n_total = data.shape[0]
check("total rows exceed the quota (spill required)", n_total > MAX_ROWS)

r = client.post("/calibration/start")
check("start -> 201", r.status_code == 201)
sid = r.json()["session_id"]

r = client.post("/calibration/start")
check("second concurrent session -> 409", r.status_code == 409)

for b in batches:
    r = client.post(f"/calibration/{sid}/batches", json={"features": b})
    check("batch upload -> 200", r.status_code == 200)
check("temp files exist while calibrating", len(leftover_dirs()) == 1)

# Inference during calibration still serves the old version.
probe = make_batch(4, 2.5, 99)
r = client.post("/infer", json={"features": probe})
check("infer during calibration -> version 1", r.json()["version"] == 1)

r = client.post(f"/calibration/{sid}/finalize", json={"fail_after_layer1": False})
check("finalize -> 200", r.status_code == 200)
res = r.json()

# Brute-force expectations over ALL samples.
exp_mean1 = data.mean(axis=0)
exp_var1 = data.var(axis=0)  # population variance (ddof=0)
z = (data - exp_mean1) / np.sqrt(exp_var1 + EPS) * GAMMA1 + BETA1
z = np.maximum(z, 0.0)  # layer-2 input uses the NEW layer-1 stats + ReLU
exp_mean2 = z.mean(axis=0)
exp_var2 = z.var(axis=0)

check("version bumped to 2", res["version"] == 2)
check("layer1 mean matches brute force",
      np.allclose(res["layer1"]["mean"], exp_mean1, rtol=1e-10, atol=1e-12))
check("layer1 population var matches brute force",
      np.allclose(res["layer1"]["var"], exp_var1, rtol=1e-10, atol=1e-12))
check("layer2 mean matches brute force (new stats + ReLU)",
      np.allclose(res["layer2"]["mean"], exp_mean2, rtol=1e-10, atol=1e-12))
check("layer2 population var matches brute force",
      np.allclose(res["layer2"]["var"], exp_var2, rtol=1e-10, atol=1e-12))
check("layer1 actually computed every row once",
      res["layer1_computed_rows"] == n_total)
check("peak activation rows within quota",
      0 < res["peak_activation_rows"] <= MAX_ROWS)
check("peak matches 3-block pass-2 bound",
      res["peak_activation_rows"] == 3 * CHUNK)
check("temp bytes = 3 npy files (header + rows*8*8)",
      res["temp_file_bytes"] == sum(128 + len(b) * 8 * 8 for b in batches))
check("temp dir cleaned after finalize", leftover_dirs() == [])

r = client.get("/model")
check("model now reports version 2", r.json()["version"] == 2)
check("committed stats match calibration response",
      np.allclose(r.json()["bn1"]["mean"], res["layer1"]["mean"]))

# Inference result equals a direct NumPy forward pass with version-2 stats.
big = make_batch(120, 2.5, 42)  # also exercises chunked inference
r = client.post("/infer", json={"features": big})
check("infer -> version 2", r.json()["version"] == 2)
x = np.array(big)
h = (x - exp_mean1) / np.sqrt(exp_var1 + EPS) * GAMMA1 + BETA1
h = np.maximum(h, 0.0)
from app.model import BETA2, GAMMA2, HEAD_B, HEAD_W  # noqa: E402

z2 = (h - exp_mean2) / np.sqrt(exp_var2 + EPS) * GAMMA2 + BETA2
exp_logits = z2 @ HEAD_W + HEAD_B
check("infer logits match direct forward pass",
      np.allclose(r.json()["logits"], exp_logits, rtol=1e-10, atol=1e-10))

# ------------------------------------------- failure after layer-1 statistics
r = client.post("/infer", json={"features": probe})
probe_logits_v2 = r.json()["logits"]

r = client.post("/calibration/start")
sid2 = r.json()["session_id"]
r = client.post(f"/calibration/{sid2}/batches", json={"features": make_batch(60, 3.0, 5)})
check("round 2 batch upload -> 200", r.status_code == 200)
r = client.post(f"/calibration/{sid2}/finalize", json={"fail_after_layer1": True})
check("injected fault -> 500", r.status_code == 500)
check("fault message says nothing committed",
      "nothing committed" in r.json()["detail"])

r = client.get("/model")
check("version still 2 after failed round", r.json()["version"] == 2)
r = client.post("/infer", json={"features": probe})
check("inference still serves version 2", r.json()["version"] == 2)
check("failed round logits identical to pre-failure",
      np.allclose(r.json()["logits"], probe_logits_v2))
check("temp dir cleaned after failure", leftover_dirs() == [])

r = client.get(f"/calibration/{sid2}")
check("failed session queryable", r.status_code == 200 and r.json()["state"] == "failed")

# Slot freed: a new round can start and succeeds.
r = client.post("/calibration/start")
check("new session after failure -> 201", r.status_code == 201)
sid3 = r.json()["session_id"]
client.post(f"/calibration/{sid3}/batches", json={"features": make_batch(10, 4.0, 6)})
r = client.post(f"/calibration/{sid3}/finalize", json={})
check("round 3 commits -> version 3", r.json()["version"] == 3)

# ------------------------------------------------------------- input validation
r = client.post("/calibration/start")
sid4 = r.json()["session_id"]
r = client.post(f"/calibration/{sid4}/batches", json={"features": [[1.0, 2.0]]})
check("wrong feature dim -> 400", r.status_code == 400)
r = client.post(
    f"/calibration/{sid4}/batches",
    content='{"features": [[NaN, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]}',
    headers={"Content-Type": "application/json"},
)
check("non-finite batch -> 409 with cleanup", r.status_code == 409)
r = client.post(f"/calibration/{sid4}/finalize", json={})
check("finalize with no data -> 409", r.status_code == 409)
client.post(f"/calibration/{sid4}/abort")
r = client.post("/infer", json={"features": [[1.0, 2.0]]})
check("infer wrong dim -> 400", r.status_code == 400)
r = client.post("/infer", json={"features": []})
check("infer empty -> 422", r.status_code == 422)

print(f"\nAll {checks} checks passed.")
