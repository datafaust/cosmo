#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./perf_run.sh <label> [app_cmd]
#
# Examples:
#   ./perf_run.sh baseline0
#   ./perf_run.sh baseline0 "python randd/vision_a.py"
#   ./perf_run.sh baseline0 "/full/path/to/python /full/path/to/vision_a.py"
#
# Optional env vars:
#   DURATION_SEC=60 INTERVAL_SEC=1 TOP_INTERVAL_SEC=2 THERM_INTERVAL_SEC=2
#   RUNS_ROOT=/path/to/perf_runs
#   PYTHON_BIN=/full/path/to/python
#   OUT_DIR=/some/output/dir (exported to the app; created if missing)
#   REPO_ROOT=/path/to/repo  (override auto-detect)
#   APP_PATH=/path/to/vision_a.py (override auto-find)

LABEL=${1:-run}
APP_CMD=${2:-""}

DURATION_SEC=${DURATION_SEC:-60}
INTERVAL_SEC=${INTERVAL_SEC:-1}
TOP_INTERVAL_SEC=${TOP_INTERVAL_SEC:-2}
THERM_INTERVAL_SEC=${THERM_INTERVAL_SEC:-2}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: required command not found: $1"
    echo "  Hint: sudo apt install -y sysstat   (for pidstat)"
    exit 1
  }
}

# Required tools
need_cmd top
need_cmd vcgencmd

# --- Find repo root robustly (can run from anywhere) ---
# Priority:
#   1) explicit REPO_ROOT env var
#   2) git root from current directory (if we're inside repo)
#   3) walk up from script location to find a .git directory
if [[ -n "${REPO_ROOT:-}" ]]; then
  REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"
elif command -v git >/dev/null 2>&1 && git rev-parse --show-toplevel >/dev/null 2>&1; then
  REPO_ROOT="$(git rev-parse --show-toplevel)"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  # Walk up to 8 levels looking for .git
  FOUND=""
  CUR="$SCRIPT_DIR"
  for _ in {1..8}; do
    if [[ -d "$CUR/.git" ]]; then
      FOUND="$CUR"
      break
    fi
    CUR="$(dirname "$CUR")"
  done
  if [[ -n "$FOUND" ]]; then
    REPO_ROOT="$FOUND"
  else
    # last resort: where you invoked it
    REPO_ROOT="$(pwd)"
  fi
fi

# Runs folder location (default: repo_root/perf_runs)
RUNS_ROOT=${RUNS_ROOT:-"$REPO_ROOT/perf_runs"}
RUN_DIR="$RUNS_ROOT/$(date +%Y%m%d_%H%M%S)_${LABEL}"
mkdir -p "$RUN_DIR"

# Pick python: prefer explicit PYTHON_BIN, else current PATH python (so venv wins)
PYTHON_BIN=${PYTHON_BIN:-"$(command -v python || true)"}
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "ERROR: python not found on PATH"
  exit 1
fi

# Default app resolution if not provided:
# - use APP_PATH if set
# - else find vision_a.py within repo
if [[ -z "$APP_CMD" ]]; then
  if [[ -n "${APP_PATH:-}" ]]; then
    APP_PATH="$(cd "$(dirname "$APP_PATH")" && pwd)/$(basename "$APP_PATH")"
  else
    APP_PATH="$(find "$REPO_ROOT" -maxdepth 6 -type f -name 'vision_a.py' | head -n 1 || true)"
  fi

  if [[ -z "$APP_PATH" ]]; then
    echo "ERROR: vision_a.py not found under $REPO_ROOT"
    echo "  Fix: set APP_PATH=/full/path/to/vision_a.py OR pass an explicit app_cmd"
    exit 1
  fi

  APP_CMD="$PYTHON_BIN $APP_PATH"
fi

# OUT_DIR: if not set, put outputs under this run directory
OUT_DIR=${OUT_DIR:-"$RUN_DIR/out"}
mkdir -p "$OUT_DIR"

echo "Repo root:   $REPO_ROOT"
echo "Run dir:     $RUN_DIR"
echo "Out dir:     $OUT_DIR"
echo "Label:       $LABEL"
echo "Python bin:  $PYTHON_BIN"
echo "Command:     $APP_CMD"
echo "Duration:    ${DURATION_SEC}s"

LOGGER_PIDS=()

cleanup() {
  echo "Stopping loggers/app..."

  if [[ -n "${APP_PID:-}" ]] && kill -0 "$APP_PID" 2>/dev/null; then
    kill "$APP_PID" 2>/dev/null || true
    wait "$APP_PID" 2>/dev/null || true
  fi

  for pid in "${LOGGER_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true

  echo "Done. Logs in: $RUN_DIR"
  echo "App OUT_DIR:  $OUT_DIR"
}
trap cleanup EXIT INT TERM

# Snapshot environment + python identity (prove venv was used) + OUT_DIR
{
  echo "=== date ==="; date
  echo "=== repo_root ==="; echo "$REPO_ROOT"
  echo "=== runs_root ==="; echo "$RUNS_ROOT"
  echo "=== run_dir ==="; echo "$RUN_DIR"
  echo "=== out_dir ==="; echo "$OUT_DIR"
  echo "=== uname ==="; uname -a
  echo "=== python ==="; "$PYTHON_BIN" -c "import sys; print(sys.executable); print(sys.version)"
  echo "=== sys.path (first 5) ==="; "$PYTHON_BIN" -c "import sys; print('\n'.join(sys.path[:5]))"
  echo "=== cv2 check ==="; "$PYTHON_BIN" -c "import cv2; print('cv2 OK', cv2.__version__)" || echo "cv2 IMPORT FAILED"
  echo "=== free ==="; free -h || true
  echo "=== vcgencmd start ==="; vcgencmd measure_temp; vcgencmd get_throttled
} > "$RUN_DIR/system_info.log" 2>&1

# Start app FROM REPO_ROOT (critical for ./models paths), export OUT_DIR
# shellcheck disable=SC2090
(
  cd "$REPO_ROOT"
  export OUT_DIR="$OUT_DIR"
  exec bash -c "exec $APP_CMD"
) > >(tee "$RUN_DIR/app.log") 2>&1 &
APP_PID=$!
echo "$APP_PID" > "$RUN_DIR/app.pid"

# Helpful proof: what process is PID?
ps -p "$APP_PID" -o pid=,comm=,args= > "$RUN_DIR/app_ps.log" 2>/dev/null || true

sleep 1

# Start loggers (pidstat optional but recommended)
if command -v pidstat >/dev/null 2>&1; then
  pidstat -p "$APP_PID" -t "$INTERVAL_SEC" > "$RUN_DIR/pidstat_threads.log" &
  LOGGER_PIDS+=("$!")
  pidstat -p "$APP_PID" -w "$INTERVAL_SEC" > "$RUN_DIR/pidstat_ctxsw.log" &
  LOGGER_PIDS+=("$!")
else
  echo "WARNING: pidstat not found; install with: sudo apt install -y sysstat" | tee -a "$RUN_DIR/app.log"
fi

top -H -b -d "$TOP_INTERVAL_SEC" -p "$APP_PID" > "$RUN_DIR/top_threads.log" &
LOGGER_PIDS+=("$!")

(
  while kill -0 "$APP_PID" 2>/dev/null; do
    echo "$(date +%s),$(vcgencmd measure_temp),$(vcgencmd get_throttled)"
    sleep "$THERM_INTERVAL_SEC"
  done
) > "$RUN_DIR/thermal.log" &
LOGGER_PIDS+=("$!")

# Run for duration or until app exits
end=$((SECONDS + DURATION_SEC))
while kill -0 "$APP_PID" 2>/dev/null; do
  if (( SECONDS >= end )); then
    echo "Duration reached (${DURATION_SEC}s)."
    break
  fi
  sleep 1
done
