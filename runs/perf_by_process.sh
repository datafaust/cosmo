#!/usr/bin/env bash
# perf_by_process.sh — per-process CPU sampler (Pi-friendly)
set -euo pipefail

export LC_ALL=C
export LANG=C

DURATION=60
INTERVAL=1
TITLE="perf_by_process"
OUTDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOP_N=15

usage() {
  cat <<'EOF'
Usage:
  ./perf_by_process.sh [-d SECONDS] [-i SECONDS] [-o OUTDIR] [-t TITLE] [-n TOP_N]

Defaults:
  duration: 60s
  interval: 1s
  outdir:   directory where this script lives
  title:    perf_by_process
  top_n:    15

Examples:
  ./perf_by_process.sh
  ./perf_by_process.sh -d 120 -i 2 -t cosmo_vision_run -n 10
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--duration)  DURATION="${2:?missing seconds}"; shift 2 ;;
    -i|--interval)  INTERVAL="${2:?missing seconds}"; shift 2 ;;
    -o|--outdir)    OUTDIR="${2:?missing path}"; shift 2 ;;
    -t|--title)     TITLE="${2:?missing title}"; shift 2 ;;
    -n|--top-n)     TOP_N="${2:?missing number}"; shift 2 ;;
    -h|--help)      usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

mkdir -p "$OUTDIR"

ts="$(date +%Y%m%d_%H%M%S)"
safe_title="$(printf '%s' "$TITLE" | tr ' /:' '___' | tr -cd '[:alnum:]_.-')"
LOGFILE="${OUTDIR}/${safe_title}_${ts}.txt"

{
  echo "==== PERF BY PROCESS ===="
  echo "title:      $TITLE"
  echo "start:      $(date -Is)"
  echo "duration:   ${DURATION}s"
  echo "interval:   ${INTERVAL}s"
  echo "top_n:      ${TOP_N}"
  echo "host:       $(hostname)"
  echo "kernel:     $(uname -a)"
  echo
  echo "---- columns ----"
  echo "time_iso | pid | comm | cpu_pct | mem_pct"
  echo "-------------------"
} > "$LOGFILE"

end_epoch=$(( $(date +%s) + DURATION ))
while (( $(date +%s) < end_epoch )); do
  now="$(date -Is)"
  ps -eo pid,comm,%cpu,%mem --sort=-%cpu | head -n "$((TOP_N + 1))" \
    | tail -n "$TOP_N" \
    | awk -v now="$now" '{printf "%s | %s | %s | %s | %s\n", now, $1, $2, $3, $4}' >> "$LOGFILE"
  sleep "$INTERVAL"
done

echo "Wrote: $LOGFILE"
