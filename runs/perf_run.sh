#!/usr/bin/env bash
set -euo pipefail

LABEL=${1:-run}
APP_CMD=${2:-python3 vision_refactor_2.py}

DURATION_SEC=${DURATION_SEC:-60}            # override: DURATION_SEC=120 ...
INTERVAL_SEC=${INTERVAL_SEC:-1}             # pidstat interval
TOP_INTERVAL_SEC=${TOP_INTERVAL_SEC:-2}     # top interval
THERM_INTERVAL_SEC=${THERM_INTERVAL_SEC:-2} # thermal interval

RUN_DIR=~/perf_runs/$(date +%Y%m%d_%H%M%S)_${LABEL}
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

echo "Run dir: $RUN_DIR"
echo "Label:   $LABEL"
echo "Command: $APP_CMD"
echo "Duration: ${DURATION_SEC}s"

cleanup() {
  echo "Stopping loggers/app..."

  # Stop app first
  if [[ -n "${APP_PID:-}" ]] && kill -0 "$APP_PID" 2>/dev/null; then
    kill "$APP_PID" 2>/dev/null || true
    wait "$APP_PID" 2>/dev/null || true
  fi

  # Stop background loggers
  for pid in "${LOGGER_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true

  echo "Done. Logs in: $RUN_DIR"
}

trap cleanup EXIT INT TERM

# Start app (tee to app.log)
bash -lc "$APP_CMD" 2>&1 | tee app.log &
APP_PID=$!
echo "$APP_PID" > app.pid

# Give it a moment to start
sleep 1

LOGGER_PIDS=()

pidstat -p "$APP_PID" -t "$INTERVAL_SEC" > pidstat_threads.log &
LOGGER_PIDS+=("$!")

pidstat -p "$APP_PID" -w "$INTERVAL_SEC" > pidstat_ctxsw.log &
LOGGER_PIDS+=("$!")

top -H -b -d "$TOP_INTERVAL_SEC" -p "$APP_PID" > top_threads.log &
LOGGER_PIDS+=("$!")

(
  while kill -0 "$APP_PID" 2>/dev/null; do
    echo "$(date +%s),$(vcgencmd measure_temp),$(vcgencmd get_throttled)"
    sleep "$THERM_INTERVAL_SEC"
  done
) > thermal.log &
LOGGER_PIDS+=("$!")

# Optional: basic system snapshot at start
{
  echo "=== date ==="; date
  echo "=== uname ==="; uname -a
  echo "=== lscpu ==="; (lscpu || true)
  echo "=== free ==="; free -h
  echo "=== vcgencmd start ==="; vcgencmd measure_temp; vcgencmd get_throttled
} > system_info.log 2>&1

# Run for duration or until app exits
end=$((SECONDS + DURATION_SEC))
while kill -0 "$APP_PID" 2>/dev/null; do
  if (( SECONDS >= end )); then
    echo "Duration reached (${DURATION_SEC}s)."
    break
  fi
  sleep 1
done
