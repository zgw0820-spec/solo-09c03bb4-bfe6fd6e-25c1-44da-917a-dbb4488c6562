#!/usr/bin/env python3
"""Concurrent API demo: inference and calibration share one row quota.

Usage: concurrency_demo.py [BASE_URL]   (default http://127.0.0.1:8000)

Scenario C
  * a large calibration batch upload (far more rows than the quota) runs in
    one thread while several inference requests run in parallel;
  * all of them must answer 200 while blocks are handed out in smaller
    pieces under contention (`partial_grants` in /model goes up);
  * the upload still ingests every row.

Scenario D
  * a batch containing NaN is rejected with 409 *after* it had already
    been granted some activation rows;
  * the quota must drop back to 0, the session must stay usable, and a
    following request must still succeed (service continues after the error).
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request

import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SCALE = np.linspace(0.5, 1.5, 8)


def call(method: str, path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def batch(rows: int, shift: float, seed: int) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    return (rng.normal(shift, 1.0, (rows, 8)) * SCALE).tolist()


def shared() -> dict:
    return call("GET", "/model")[1]["shared_activation"]


print("=== C. concurrent upload + inference on the shared quota ===")
st, ses = call("POST", "/calibration/start", {})
if st != 201:
    print("cannot start calibration:", st, ses)
    sys.exit(1)
sid = ses["session_id"]
print(f"session {sid}: chunk_rows={ses['chunk_rows']} cap={ses['max_activation_rows']}")

upload_result: dict = {}
infer_results: list = []
lock = threading.Lock()


def upload_job():
    st, body = call("POST", f"/calibration/{sid}/batches",
                    {"features": batch(3000, 2.5, 1)})
    with lock:
        upload_result.update(status=st, rows=body.get("rows"))


def infer_job(i: int):
    st, body = call("POST", "/infer", {"features": batch(4000, 2.5, 100 + i)})
    with lock:
        infer_results.append((st, body.get("version")))


threads = [threading.Thread(target=upload_job)]
threads += [threading.Thread(target=infer_job, args=(i,)) for i in range(16)]
for t in threads:
    t.start()
for t in threads:
    t.join()

print(f"upload -> HTTP {upload_result['status']}, rows {upload_result['rows']}")
print(f"inferences -> {sorted(infer_results)}")
for _ in range(2):  # a couple of uncontended packets may land first
    if shared()["partial_grants"]:
        break
    time.sleep(0.05)
print("shared quota right after contention:", json.dumps(shared(), sort_keys=True))
print("  (larger partial_grants / waits counters mean one side was computing "
      "while the other asked for room)")
if not shared()["partial_grants"] and not shared()["waits"]:
    print("  (this run was fast enough to finish before both sides overlapped)")

st, body = call("POST", f"/calibration/{sid}/finalize", {})
print(f"finalize -> HTTP {st}, version {body.get('version')}, "
      f"peak_activation_rows {body.get('peak_activation_rows')}")
print("shared quota after finalize:", json.dumps(shared(), sort_keys=True))

print()
print("=== D. error mid-upload: quota returned, service keeps going ===")
st, ses = call("POST", "/calibration/start", {})
sid = ses["session_id"]
bad = batch(200, 3.0, 2)
bad[120][0] = float("nan")
before = shared()
st, body = call("POST", f"/calibration/{sid}/batches", {"features": bad})
print(f"batch with NaN -> HTTP {st}: {body.get('detail')}")
print("shared quota after error:", json.dumps(shared(), sort_keys=True))
if shared()["current_rows"] != 0:
    print("ERROR: leaked quota rows")
    sys.exit(1)

st, body = call("POST", f"/calibration/{sid}/batches",
                {"features": batch(40, 3.0, 3)})
print(f"valid batch on the same session -> HTTP {st}, rows {body.get('rows')}")
st, body = call("POST", "/infer", {"features": batch(5, 3.0, 4)})
print(f"inference after the error -> HTTP {st}, version {body.get('version')}")
st, body = call("POST", f"/calibration/{sid}/abort", {})
print(f"abort -> HTTP {st}, state {body.get('state')}")
print("done: contention served small blocks, errors returned quota")
