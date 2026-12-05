#!/usr/bin/env bash
# End-to-end API demo against a running service (default http://127.0.0.1:8000).
#
#   docker compose up -d        # or: uvicorn app.main:app (with the same env)
#   ./scripts/demo.sh
#
# Scenario A: calibrate with batches whose total activation far exceeds the
#             in-memory row cap (spill to temp files + chunked passes).
# Scenario B: inject a fault after layer-1 statistics; inference must keep
#             serving the old version.
set -euo pipefail

BASE="${BASE:-http://127.0.0.1:8000}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

req() { # req METHOD PATH [BODY_FILE]
  local method="$1" path="$2" body="${3:-}"
  if [[ -n "$body" ]]; then
    curl -sS -w '\nHTTP %{http_code}\n' -X "$method" "$BASE$path" \
      -H 'Content-Type: application/json' --data @"$body"
  else
    curl -sS -w '\nHTTP %{http_code}\n' -X "$method" "$BASE$path"
  fi
}

echo '=== 0. current model (old camera statistics) ==='
req GET /model

echo
echo '=== A. calibration with activations that do not fit in memory ==='
echo '--- A.1 start a calibration round (note chunk_rows vs. batch sizes) ---'
req POST /calibration/start | tee "$WORK/start.json"
SID=$(grep -v '^HTTP ' "$WORK/start.json" | python3 -c "import json,sys; print(json.load(sys.stdin)['session_id'])")
echo "session: $SID"

echo
echo '--- A.2 upload three batches of 150 rows each (cap is 64 rows) ---'
for i in 1 2 3; do
  python3 "$HERE/gen_batch.py" 150 2.5 "$i" > "$WORK/b$i.json"
  req POST "/calibration/$SID/batches" "$WORK/b$i.json"
  echo
  echo '--- inference during calibration still serves the old version ---'
  python3 "$HERE/gen_batch.py" 2 2.5 99 > "$WORK/probe.json"
  req POST /infer "$WORK/probe.json" | python3 -c \
    "import json,sys; lines=sys.stdin.read().rsplit('\n',2); d=json.loads(lines[0]); print('version:', d['version'], '| predictions:', d['predictions'], '|', lines[1].strip())"
done

echo
echo '--- A.3 finalize: both layers commit together, version bumps ---'
echo '{"fail_after_layer1": false}' > "$WORK/fin.json"
req POST "/calibration/$SID/finalize" "$WORK/fin.json"

echo
echo '--- A.4 inference now serves the new version ---'
req POST /infer "$WORK/probe.json"

echo
echo '=== B. failure after layer-1 statistics: old version keeps serving ==='
echo '--- B.1 start a second round and upload one batch ---'
req POST /calibration/start | tee "$WORK/start2.json"
SID2=$(grep -v '^HTTP ' "$WORK/start2.json" | python3 -c "import json,sys; print(json.load(sys.stdin)['session_id'])")
python3 "$HERE/gen_batch.py" 120 3.0 7 > "$WORK/bb.json"
req POST "/calibration/$SID2/batches" "$WORK/bb.json"

echo
echo '--- B.2 finalize with injected fault after layer-1 statistics ---'
echo '{"fail_after_layer1": true}' > "$WORK/finfail.json"
req POST "/calibration/$SID2/finalize" "$WORK/finfail.json" || true

echo
echo '--- B.3 model and inference are unchanged (previous version) ---'
req GET /model
req POST /infer "$WORK/probe.json"

echo
echo '--- B.4 failed session status (temp files already cleaned up) ---'
req GET "/calibration/$SID2"
