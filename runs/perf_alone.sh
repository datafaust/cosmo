#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# Defaults
# ----------------------------
DURATION=60
INTERVAL=1
OUTDIR=""
PID=""
MATCH=""
FOLLOW=0

usage() {
  cat <<'EOF'
Usage:
  capture_perf.sh --duration SECONDS [--interval SECONDS] [--outdir DIR] (--pid PID | --match PATTERN) [--follow]

Examples:
  # Track a specific PID for 60s, sample every 1s
  ./capture_perf.sh --duration 60 --interval 1 --pid 12345

  # Find PID by pattern once, then sample for 120s
  ./capture_perf.sh --duration 120 --match "python -m cosmo_vision.main"

  # Re-resolve PID each sample (survives restarts)
  ./capture_perf.sh --duration 120 --match "python -m cosmo_vision.main" --follow

Notes:
  - --outdir defaults to the directory where this script lives.
  - If mpstat/pidstat/iostat are installed (package: sysstat), extra info will be captured.
EOF
}

# ----------------------------
# Arg parsing
# ----------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --duration) DURATION="${2:-}"; shift 2 ;;
    --interval) INTERVAL="${2:-}"; shift 2 ;;
    --outdir)   OUTDIR="${2:-}"; shift 2 ;;
    --pid)      PID="${2:-}"; shift 2 ;;
    --match)    MATCH="${2:-}"; shift 2 ;;
    --follow)   FOLLOW=1; shift 1 ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "$OUTDIR" ]]; then
  # Directory where the script itself lives
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  OUTDIR="$SCRIPT_DIR"
fi

mkdir -p "$OUTDIR"

if [[ -z "$PID" && -z "$MATCH" ]]; then
  echo "Error: you must provide --pid or --match"
  usage
  exit 1
fi

if ! [[ "$DURATION" =~ ^[0-9]+$ ]] || ! [[ "$INTERVAL" =~ ^[0-9]+$ ]] || [[ "$INTERVAL" -le 0 ]]; then
  echo "Error: --duration and --interval must be positive integers"
  exit 1
fi

have_cmd() { command -v "$1" >/dev/null 2>&1; }

resolve_pid() {
  local out=""
  if [[ -n "$PID" ]]; then
    if kill -0 "$PID" >/dev/null 2>&1; then
      out="$PID"
    else
      out=""
    fi
  elif [[ -n "$MATCH" ]]; then
    # -n => newest matching PID (usually what you want if multiple)
    if have_cmd pgrep; then
      out="$(pgrep -f -n -- "$MATCH" || true)"
    else
      # Fallback: very rough (avoid if possible)
      out="$(ps aux | grep -F "$MATCH" | grep -v grep | awk '{print $2}' | tail -n 1 || true)"
    fi
  fi
  echo -n "$out"
}

ts_file="$(date +%Y%m%d_%H%M%S)"
OUTFILE="$OUTDIR/perf_${ts_file}.txt"

# ----------------------------
# Header
# ----------------------------
{
  echo "=== PERF CAPTURE START ==="
  echo "started_at: $(date -Is)"
  echo "host: $(hostname || true)"
  echo "uname: $(uname -a || true)"
  echo "duration_s: $DURATION"
  echo "interval_s: $INTERVAL"
  echo "outdir: $OUTDIR"
  echo "outfile: $OUTFILE"
  echo "pid_arg: ${PID:-}"
  echo "match_arg: ${MATCH:-}"
  echo "follow: $FOLLOW"
  echo
  echo "--- Tool availability ---"
  echo "mpstat: $(have_cmd mpstat && echo yes || echo no)"
  echo "pidstat: $(have_cmd pidstat && echo yes || echo no)"
  echo "iostat: $(have_cmd iostat && echo yes || echo no)"
  echo "vmstat: $(have_cmd vmstat && echo yes || echo no)"
  echo "vcgencmd: $(have_cmd vcgencmd && echo yes || echo no)"
  echo
} | tee -a "$OUTFILE" >/dev/null

# Resolve PID once (unless --follow)
CURRENT_PID="$(resolve_pid)"
{
  echo "initial_resolved_pid: ${CURRENT_PID:-NONE}"
  echo "=== BEGIN SAMPLES ==="
  echo
} | tee -a "$OUTFILE" >/dev/null

start_epoch="$(date +%s)"
end_epoch=$((start_epoch + DURATION))
sample_i=0

while [[ "$(date +%s)" -lt "$end_epoch" ]]; do
  sample_i=$((sample_i + 1))
  now_iso="$(date -Is)"
  now_epoch="$(date +%s)"
  elapsed=$((now_epoch - start_epoch))

  if [[ "$FOLLOW" -eq 1 || -z "$CURRENT_PID" ]]; then
    CURRENT_PID="$(resolve_pid)"
  fi

  {
    echo "=== sample=$sample_i t=${elapsed}s at=${now_iso} ==="
    echo "uptime: $(uptime || true)"

    echo
    echo "[system] loadavg / mem"
    if [[ -r /proc/loadavg ]]; then
      echo "loadavg: $(cat /proc/loadavg)"
    fi
    if have_cmd free; then
      free -h || true
    fi

    echo
    echo "[system] cpu snapshot"
    if have_cmd mpstat; then
      # one quick sample (no 1-second wait)
      mpstat -P ALL 1 1 || true
    else
      # fallback
      top -bn1 | head -n 15 || true
    fi

    if have_cmd vcgencmd; then
      echo
      echo "[pi] temp/freq"
      vcgencmd measure_temp || true
      vcgencmd measure_clock arm || true
      vcgencmd get_throttled || true
    fi

    if [[ -n "$CURRENT_PID" ]] && kill -0 "$CURRENT_PID" >/dev/null 2>&1; then
      echo
      echo "[proc] pid=$CURRENT_PID"
      ps -p "$CURRENT_PID" -o pid,ppid,etime,%cpu,%mem,rss,vsz,comm,args --no-headers || true

      # Threads + RSS from /proc if available
      if [[ -r "/proc/$CURRENT_PID/status" ]]; then
        echo "--- /proc/$CURRENT_PID/status (selected) ---"
        egrep -i '^(Name|State|Threads|VmRSS|VmSize|voluntary_ctxt_switches|nonvoluntary_ctxt_switches):' "/proc/$CURRENT_PID/status" || true
      fi

      if have_cmd pidstat; then
        echo "--- pidstat (1 sample) ---"
        pidstat -p "$CURRENT_PID" 1 1 || true
      fi
    else
      echo
      echo "[proc] pid=NONE (not found / not running)"
    fi

    if have_cmd vmstat; then
      echo
      echo "[system] vmstat"
      vmstat 1 2 || true
    fi

    if have_cmd iostat; then
      echo
      echo "[system] iostat"
      iostat -xz 1 1 || true
    fi

    echo
  } >>"$OUTFILE"

  sleep "$INTERVAL"
done

{
  echo "=== PERF CAPTURE END ==="
  echo "ended_at: $(date -Is)"
} | tee -a "$OUTFILE" >/dev/null

echo "Wrote: $OUTFILE"