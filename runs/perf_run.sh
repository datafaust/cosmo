#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./perf_run.sh <label> [app_cmd]
#
# Examples (run from anywhere):
#   /home/cosmo/cosmo/runs/perf_run.sh baseline0
#   ./perf_run.sh baseline0
#   OUT_DIR="./" ./perf_run.sh baseline0 "python vision_a.py"
#
# Optional env vars:
#   DURATION_SEC=60 INTERVAL_SEC=1 TOP_INTERVAL_SEC=2 THERM_INTERVAL_SEC=2
#   RUNS_ROOT=/path/to/perf_runs     (default: <script_dir>/perf_runs)
#   PYTHON_BIN=/full/path/to/python  (default: python on PATH)
#   OUT_DIR=/some/output/dir         (exported to the app; created if missing)
#   APP_CWD=/path/to/cwd             (default: <script_dir>)
#   APP_PATH=/path/to/vision_a.py    (optional override for default app)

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

CALLER_CWD="$(pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Detect repo root if available (mostly for reference / optional APP_CWD override)
REPO_ROOT=""
if command -v git >/dev/null 2>&1; then
  REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null || true)"
fi

# Default: put perf_runs next to this script (runs folder)
RUNS_ROOT=${RUNS_ROOT:-"$SCRIPT_DIR/perf_runs"}
RUN_DIR="$RUNS_ROOT/$(date +%Y%m%d_%H%M%S)_${LABEL}"
mkdir -p "$RUN_DIR"

# Pick python: prefer explicit PYTHON_BIN, else PATH python (venv wins)
PYTHON_BIN=${PYTHON_BIN:-"$(command -v python || true)"}
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "ERROR: python not found on PATH"
  exit 1
fi

abspath() {
  local p="$1"
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$p"
  else
    "$PYTHON_BIN" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$p"
  fi
}

# OUT_DIR: make absolute so it remains stable even if we cd elsewhere
if [[ -n "${OUT_DIR:-}" ]]; then
  if [[ "$OUT_DIR" != /* ]]; then
    OUT_DIR="$(abspath "$CALLER_CWD/$OUT_DIR")"
  else
    OUT_DIR="$(abspath "$OUT_DIR")"
  fi
else
  OUT_DIR="$(abspath "$RUN_DIR/out")"
fi
mkdir -p "$OUT_DIR"

# Default app cwd: run from script dir (runs/) unless overridden
APP_CWD=${APP_CWD:-"$SCRIPT_DIR"}

# If no app_cmd provided, default to running vision_a.py from script dir (or APP_PATH)
if [[ -z "$APP_CMD" ]]; then
  if [[ -n "${APP_PATH:-}" ]]; then
    APP_PATH="$(abspath "$APP_PATH")"
  elif [[ -f "$SCRIPT_DIR/vision_a.py" ]]; then
    APP_PATH="$SCRIPT_DIR/vision_a.py"
  elif [[ -n "$REPO_ROOT" ]]; then
    APP_PATH="$(find "$REPO_ROOT" -maxdepth 6 -type f -name 'vision_a.py' | head -n 1 || true)"
  else
    APP_PATH=""
  fi

  if [[ -z "$APP_PATH" ]]; then
    echo "ERROR: vision_a.py not found (looked in $SCRIPT_DIR and repo)."
    echo "  Fix: put vision_a.py next to perf_run.sh, or set APP_PATH=/full/path/to/vision_a.py,"
    echo "       or pass an explicit app_cmd."
    exit 1
  fi

  APP_CMD="$PYTHON_BIN $(abspath "$APP_PATH")"
else
  # Normalize "python ..." to use the chosen PYTHON_BIN (venv-safe)
  if [[ "$APP_CMD" == python\ * ]]; then
    APP_CMD="$PYTHON_BIN ${APP_CMD#python }"
  elif [[ "$APP_CMD" == python3\ * ]]; then
    APP_CMD="$PYTHON_BIN ${APP_CMD#python3 }"
  elif [[ "$APP_CMD" == vision_a.py* ]]; then
    APP_CMD="$PYTHON_BIN $APP_CMD"
  fi

  # If user passed a bare "vision_a.py" (or ./vision_a.py), resolve it (script dir first)
  if [[ "$APP_CMD" == *" vision_a.py"* || "$APP_CMD" == *" ./vision_a.py"* ]]; then
    FOUND=""
    if [[ -f "$SCRIPT_DIR/vision_a.py" ]]; then
      FOUND="$(abspath "$SCRIPT_DIR/vision_a.py")"
    elif [[ -f "$CALLER_CWD/vision_a.py" ]]; then
      FOUND="$(abspath "$CALLER_CWD/vision_a.py")"
    elif [[ -n "$REPO_ROOT" ]]; then
      FOUND="$(find "$REPO_ROOT" -maxdepth 6 -type f -name 'vision_a.py' | head -n 1 || true)"
      [[ -n "$FOUND" ]] && FOUND="$(abspath "$FOUND")"
    fi

    if [[ -n "$FOUND" ]]; then
      APP_CMD="${APP_CMD// vision_a.py/ $FOUND}"
      APP_CMD="${APP_CMD// ./vision_a.py/ $FOUND}"
    fi
  fi
fi

echo "Script dir:  $SCRIPT_DIR"
echo "Caller cwd:  $CALLER_CWD"
echo "Repo root:   ${REPO_ROOT:-"(unknown)"}"
echo "Run dir:     $RUN_DIR"
echo "Out dir:     $OUT_DIR"
echo "App cwd:     $APP_CWD"
echo "Label:       $LABEL"
echo "Python bin:  $PYTHON_BIN"
echo "Command:     $APP_CMD"
echo "Duration:    ${DURATION_SEC}s"

LOGGER_PIDS=()

merge_run_outputs() {
  local out="$RUN_DIR/combined.txt"
  : > "$out"

  {
    echo "=== combined run output ==="
    echo "date: $(date)"
    echo "label: $LABEL"
    echo "script_dir: $SCRIPT_DIR"
    echo "caller_cwd: $CALLER_CWD"
    echo "repo_root: ${REPO_ROOT:-"(unknown)"}"
    echo "run_dir: $RUN_DIR"
    echo "out_dir: $OUT_DIR"
    echo "app_cwd: $APP_CWD"
    echo "command: $APP_CMD"
    echo
  } >> "$out"

  local ordered=(
    "system_info.log"
    "app_ps.log"
    "app.pid"
    "app.log"
    "pidstat_threads.log"
    "pidstat_ctxsw.log"
    "top_threads.log"
    "thermal.log"
  )

  local seen=""

  append_file() {
    local f="$1"
    [[ -f "$f" ]] || return 0
    echo -e "\n\n===== FILE: $(basename "$f") =====\n" >> "$out"
    cat "$f" >> "$out"
  }

  for name in "${ordered[@]}"; do
    append_file "$RUN_DIR/$name"
    seen+="|$name|"
  done

  # Any other .log/.txt in RUN_DIR not already included
  shopt -s nullglob
  for f in "$RUN_DIR"/*.log "$RUN_DIR"/*.txt; do
    base="$(basename "$f")"
    if [[ "$seen" == *"|$base|"* ]]; then
      continue
    fi
    append_file "$f"
  done
  shopt -u nullglob

  echo "Wrote merged output: $out"
}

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

  merge_run_outputs || true

  echo "Done. Logs in: $RUN_DIR"
  echo "App OUT_DIR:  $OUT_DIR"
}
trap cleanup EXIT INT TERM

# Snapshot environment + python identity + OUT_DIR
{
  echo "=== date ==="; date
  echo "=== script_dir ==="; echo "$SCRIPT_DIR"
  echo "=== caller_cwd ==="; echo "$CALLER_CWD"
  echo "=== repo_root ==="; echo "${REPO_ROOT:-"(unknown)"}"
  echo "=== runs_root ==="; echo "$RUNS_ROOT"
  echo "=== run_dir ==="; echo "$RUN_DIR"
  echo "=== out_dir ==="; echo "$OUT_DIR"
  echo "=== app_cwd ==="; echo "$APP_CWD"
  echo "=== uname ==="; uname -a
  echo "=== python ==="; "$PYTHON_BIN" -c "import sys; print(sys.executable); print(sys.version)"
  echo "=== sys.path (first 5) ==="; "$PYTHON_BIN" -c "import sys; print('\n'.join(sys.path[:5]))"
  echo "=== cv2 check ==="; "$PYTHON_BIN" -c "import cv2; print('cv2 OK', cv2.__version__)" || echo "cv2 IMPORT FAILED"
  echo "=== free ==="; free -h || true
  echo "=== vcgencmd start ==="; vcgencmd measure_temp; vcgencmd get_throttled
} > "$RUN_DIR/system_info.log" 2>&1

# Start app FROM APP_CWD (defaults to script dir), export OUT_DIR
# shellcheck disable=SC2090
(
  cd "$APP_CWD"
  export OUT_DIR="$OUT_DIR"
  exec bash -c "exec $APP_CMD"
) > >(tee "$RUN_DIR/app.log") 2>&1 &
APP_PID=$!
echo "$APP_PID" > "$RUN_DIR/app.pid"

ps -p "$APP_PID" -o pid=,comm=,args= > "$RUN_DIR/app_ps.log" 2>/dev/null || true

sleep 1

# Loggers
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




# #!/usr/bin/env bash
# set -euo pipefail

# # Usage:
# #   ./perf_run.sh <label> [app_cmd]
# # Examples:
# #   ./perf_run.sh baseline0
# #   ./perf_run.sh baseline0 "python -m randd.vision_refactor_hz"
# #   ./perf_run.sh baseline0 "/full/path/to/python -m randd.vision_refactor_hz"
# #
# # Optional env vars:
# #   DURATION_SEC=60 INTERVAL_SEC=1 TOP_INTERVAL_SEC=2 THERM_INTERVAL_SEC=2 RUNS_ROOT=/path
# #   PYTHON_BIN=/full/path/to/python  (overrides detected python)

# LABEL=${1:-run}
# APP_CMD=${2:-""}

# DURATION_SEC=${DURATION_SEC:-60}
# INTERVAL_SEC=${INTERVAL_SEC:-1}
# TOP_INTERVAL_SEC=${TOP_INTERVAL_SEC:-2}
# THERM_INTERVAL_SEC=${THERM_INTERVAL_SEC:-2}

# need_cmd() {
#   command -v "$1" >/dev/null 2>&1 || {
#     echo "ERROR: required command not found: $1"
#     echo "  Hint: sudo apt install -y sysstat   (for pidstat)"
#     exit 1
#   }
# }

# # Tools (pidstat may not be installed yet; we'll check before starting loggers)
# need_cmd top
# need_cmd vcgencmd

# # Detect repo root (git), otherwise use current directory.
# if command -v git >/dev/null 2>&1 && git rev-parse --show-toplevel >/dev/null 2>&1; then
#   REPO_ROOT="$(git rev-parse --show-toplevel)"
# else
#   REPO_ROOT="$(pwd)"
# fi

# # Runs folder location (default: repo_root/perf_runs)
# RUNS_ROOT=${RUNS_ROOT:-"$REPO_ROOT/perf_runs"}
# RUN_DIR="$RUNS_ROOT/$(date +%Y%m%d_%H%M%S)_${LABEL}"
# mkdir -p "$RUN_DIR"

# # Pick python: prefer explicit PYTHON_BIN, else current PATH python (so venv wins)
# PYTHON_BIN=${PYTHON_BIN:-"$(command -v python || true)"}
# if [[ -z "${PYTHON_BIN}" ]]; then
#   echo "ERROR: python not found on PATH"
#   exit 1
# fi

# # Default command if not provided
# if [[ -z "$APP_CMD" ]]; then
#   APP_CMD="$PYTHON_BIN -m randd.vision_a"
# fi

# echo "Repo root:  $REPO_ROOT"
# echo "Run dir:    $RUN_DIR"
# echo "Label:      $LABEL"
# echo "Python bin: $PYTHON_BIN"
# echo "Command:    $APP_CMD"
# echo "Duration:   ${DURATION_SEC}s"

# LOGGER_PIDS=()

# cleanup() {
#   echo "Stopping loggers/app..."

#   if [[ -n "${APP_PID:-}" ]] && kill -0 "$APP_PID" 2>/dev/null; then
#     kill "$APP_PID" 2>/dev/null || true
#     wait "$APP_PID" 2>/dev/null || true
#   fi

#   for pid in "${LOGGER_PIDS[@]:-}"; do
#     kill "$pid" 2>/dev/null || true
#   done
#   wait 2>/dev/null || true

#   echo "Done. Logs in: $RUN_DIR"
# }
# trap cleanup EXIT INT TERM

# # Snapshot environment + python identity (so we can prove venv was used)
# {
#   echo "=== date ==="; date
#   echo "=== repo_root ==="; echo "$REPO_ROOT"
#   echo "=== runs_root ==="; echo "$RUNS_ROOT"
#   echo "=== uname ==="; uname -a
#   echo "=== python ==="; "$PYTHON_BIN" -c "import sys; print(sys.executable); print(sys.version)"
#   echo "=== sys.path (first 5) ==="; "$PYTHON_BIN" -c "import sys; print('\n'.join(sys.path[:5]))"
#   echo "=== cv2 check ==="; "$PYTHON_BIN" -c "import cv2; print('cv2 OK', cv2.__version__)" || echo "cv2 IMPORT FAILED"
#   echo "=== free ==="; free -h || true
#   echo "=== vcgencmd start ==="; vcgencmd measure_temp; vcgencmd get_throttled
# } > "$RUN_DIR/system_info.log" 2>&1

# # Start app FROM REPO_ROOT (critical for ./models paths), no login shell
# # shellcheck disable=SC2090
# (
#   cd "$REPO_ROOT"
#   exec bash -c "exec $APP_CMD"
# ) > >(tee "$RUN_DIR/app.log") 2>&1 &
# APP_PID=$!
# echo "$APP_PID" > "$RUN_DIR/app.pid"

# # Helpful proof: what process is PID?
# ps -p "$APP_PID" -o pid=,comm=,args= > "$RUN_DIR/app_ps.log" 2>/dev/null || true
# echo "$APP_PID" > "$RUN_DIR/app.pid"

# sleep 1

# # Start loggers (pidstat optional but recommended)
# if command -v pidstat >/dev/null 2>&1; then
#   pidstat -p "$APP_PID" -t "$INTERVAL_SEC" > "$RUN_DIR/pidstat_threads.log" &
#   LOGGER_PIDS+=("$!")
#   pidstat -p "$APP_PID" -w "$INTERVAL_SEC" > "$RUN_DIR/pidstat_ctxsw.log" &
#   LOGGER_PIDS+=("$!")
# else
#   echo "WARNING: pidstat not found; install with: sudo apt install -y sysstat" | tee -a "$RUN_DIR/app.log"
# fi

# top -H -b -d "$TOP_INTERVAL_SEC" -p "$APP_PID" > "$RUN_DIR/top_threads.log" &
# LOGGER_PIDS+=("$!")

# (
#   while kill -0 "$APP_PID" 2>/dev/null; do
#     echo "$(date +%s),$(vcgencmd measure_temp),$(vcgencmd get_throttled)"
#     sleep "$THERM_INTERVAL_SEC"
#   done
# ) > "$RUN_DIR/thermal.log" &
# LOGGER_PIDS+=("$!")

# # Run for duration or until app exits
# end=$((SECONDS + DURATION_SEC))
# while kill -0 "$APP_PID" 2>/dev/null; do
#   if (( SECONDS >= end )); then
#     echo "Duration reached (${DURATION_SEC}s)."
#     break
#   fi
#   sleep 1
# done
