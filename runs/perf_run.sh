#!/usr/bin/env bash
set -euo pipefail

LABEL=${1:-run}
APP_CMD=${2:-"python -m randd.vision_refactor_2"}

DURATION_SEC=${DURATION_SEC:-60}
INTERVAL_SEC=${INTERVAL_SEC:-1}
TOP_INTERVAL_SEC=${TOP_INTERVAL_SEC:-2}
THERM_INTERVAL_SEC=${THERM_INTERVAL_SEC:-2}

# Detect repo root (git), otherwise use current directory.
if command -v git >/dev/null 2>&1 && git rev-parse --show-toplevel >/dev/null 2>&1; then
  REPO_ROOT="$(git rev-parse --show-toplevel)"
else
  REPO_ROOT="$(pwd)"
fi

# Where to store runs (default: repo_root/perf_runs)
RUNS_ROOT=${RUNS_ROOT:-"$REPO_ROOT/perf_runs"}

RUN_DIR="$RUNS_ROOT/$(date +%Y%m%d_%H%M%S)_${LABEL}"
mkdir -p "$RUN_DIR"

echo "Repo root: $REPO_ROOT"
echo "Run dir:   $RUN_DIR"
echo "Label:     $LABEL"
echo "Command:   $APP_CMD"
echo "Duration:  ${DURATION_SEC}s"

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
}
trap cleanup EXIT INT TERM

# Start app FROM REPO_ROOT (important), but log into RUN_DIR
bash -lc "cd '$REPO_ROOT' && $APP_CMD" 2>&1 | tee "$RUN_DIR/app.log" &
APP_PID=$!
echo "$APP_PID" > "$RUN_DIR/app.pid"

sleep 1

pidstat -p "$APP_PID" -t "$INTERVAL_SEC" > "$RUN_DIR/pidstat_threads.log" &
LOGGER_PIDS+=("$!")

pidstat -p "$APP_PID" -w "$INTERVAL_SEC" > "$RUN_DIR/pidstat_ctxsw.log" &
LOGGER_PIDS+=("$!")

top -H -b -d "$TOP_INTERVAL_SEC" -p "$APP_PID" > "$RUN_DIR/top_threads.log" &
LOGGER_PIDS+=("$!")

(
  while kill -0 "$APP_PID" 2>/dev/null; do
    echo "$(date +%s),$(vcgencmd measure_temp),$(vcgencmd get_throttled)"
    sleep "$THERM_INTERVAL_SEC"
  done
) > "$RUN_DIR/thermal.log" &
LOGGER_PIDS+=("$!")

{
  echo "=== date ==="; date
  echo "=== repo_root ==="; echo "$REPO_ROOT"
  echo "=== runs_root ==="; echo "$RUNS_ROOT"
  echo "=== uname ==="; uname -a
  echo "=== lscpu ==="; (lscpu || true)
  echo "=== free ==="; free -h
  echo "=== vcgencmd start ==="; vcgencmd measure_temp; vcgencmd get_throttled
} > "$RUN_DIR/system_info.log" 2>&1

end=$((SECONDS + DURATION_SEC))
while kill -0 "$APP_PID" 2>/dev/null; do
  if (( SECONDS >= end )); then
    echo "Duration reached (${DURATION_SEC}s)."
    break
  fi
  sleep 1
done
