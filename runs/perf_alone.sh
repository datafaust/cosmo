#!/usr/bin/env bash
set -euo pipefail

# Keep output stable even if locale isn't configured
export LC_ALL=C
export LANG=C

DURATION=60
INTERVAL=1
OUTDIR=""

usage() {
  cat <<'EOF'
Usage:
  ./perf_alone.sh --duration SECONDS [--interval SECONDS] [--outdir DIR]

Examples:
  ./perf_alone.sh --duration 60
  ./perf_alone.sh --duration 120 --interval 2
  ./perf_alone.sh --duration 60 --outdir /tmp
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --duration) DURATION="${2:-}"; shift 2 ;;
    --interval) INTERVAL="${2:-}"; shift 2 ;;
    --outdir)   OUTDIR="${2:-}"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "$OUTDIR" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  OUTDIR="$SCRIPT_DIR"
fi
mkdir -p "$OUTDIR"

if ! [[ "$DURATION" =~ ^[0-9]+$ ]] || ! [[ "$INTERVAL" =~ ^[0-9]+$ ]] || [[ "$INTERVAL" -le 0 ]]; then
  echo "Error: --duration and --interval must be positive integers"
  exit 1
fi

ts_file="$(date +%Y%m%d_%H%M%S)"
OUTFILE="$OUTDIR/system_perf_${ts_file}.txt"

have_cmd() { command -v "$1" >/dev/null 2>&1; }

# ---- CPU utilization from /proc/stat (no mpstat needed) ----
cpu_read_total_idle() {
  # returns: "<total> <idle>"
  # cpu  user nice system idle iowait irq softirq steal guest guest_nice
  read -r _ user nice system idle iowait irq softirq steal guest guest_nice < /proc/stat
  local idle_all=$((idle + iowait))
  local non_idle=$((user + nice + system + irq + softirq + steal))
  local total=$((idle_all + non_idle))
  echo "$total $idle_all"
}

# ---- Network totals from /proc/net/dev ----
net_read_totals() {
  # returns "<rx_bytes> <tx_bytes>" summed over non-loopback interfaces
  awk -F'[: ]+' '
    NR>2 && $2!="lo" {
      rx += $3; tx += $11
    }
    END { printf "%d %d\n", rx, tx }
  ' /proc/net/dev
}

# ---- Mem summary from /proc/meminfo ----
mem_summary() {
  # Try to compute used = MemTotal - MemAvailable (closest to "real used")
  local mt ma
  mt=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
  ma=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if [[ -n "${mt:-}" && -n "${ma:-}" ]]; then
    local used=$((mt - ma))
    # Values are in kB
    printf "MemTotal=%d kB  MemAvailable=%d kB  MemUsed~=%d kB\n" "$mt" "$ma" "$used"
  else
    # fallback
    head -n 5 /proc/meminfo
  fi
}

# ---- Header ----
{
  echo "=== SYSTEM PERF CAPTURE START ==="
  echo "started_at: $(date -Is)"
  echo "host: $(hostname || true)"
  echo "uname: $(uname -a || true)"
  echo "duration_s: $DURATION"
  echo "interval_s: $INTERVAL"
  echo "outdir: $OUTDIR"
  echo "outfile: $OUTFILE"
  echo
  echo "--- One-time snapshots ---"
  echo "[df -h]"
  df -h 2>/dev/null || true
  echo
  if have_cmd ip; then
    echo "[ip -brief addr]"
    ip -brief addr 2>/dev/null || true
    echo
  fi
  echo "=== BEGIN SAMPLES ==="
  echo
} >>"$OUTFILE"

start_epoch="$(date +%s)"
end_epoch=$((start_epoch + DURATION))
sample_i=0

read -r prev_total prev_idle < <(cpu_read_total_idle)
read -r prev_rx prev_tx < <(net_read_totals)

while [[ "$(date +%s)" -lt "$end_epoch" ]]; do
  sample_i=$((sample_i + 1))
  now_iso="$(date -Is)"
  now_epoch="$(date +%s)"
  elapsed=$((now_epoch - start_epoch))

  read -r cur_total cur_idle < <(cpu_read_total_idle)
  dt_total=$((cur_total - prev_total))
  dt_idle=$((cur_idle - prev_idle))
  cpu_pct="NA"
  if [[ "$dt_total" -gt 0 ]]; then
    # integer percent
    cpu_pct=$(( (100 * (dt_total - dt_idle)) / dt_total ))
  fi
  prev_total="$cur_total"
  prev_idle="$cur_idle"

  read -r cur_rx cur_tx < <(net_read_totals)
  drx=$((cur_rx - prev_rx))
  dtx=$((cur_tx - prev_tx))
  prev_rx="$cur_rx"
  prev_tx="$cur_tx"

  {
    echo "=== sample=$sample_i t=${elapsed}s at=${now_iso} ==="
    echo "uptime: $(uptime || true)"
    [[ -r /proc/loadavg ]] && echo "loadavg: $(cat /proc/loadavg)"
    echo "cpu_util~: ${cpu_pct}% (from /proc/stat deltas over ~${INTERVAL}s)"
    echo "[mem]"
    mem_summary

    if have_cmd vcgencmd; then
      echo "[pi]"
      vcgencmd measure_temp 2>/dev/null || true
      vcgencmd get_throttled 2>/dev/null || true
    fi

    echo "[net] delta over ~${INTERVAL}s: rx_bytes=${drx} tx_bytes=${dtx} (totals rx=${cur_rx} tx=${cur_tx})"

    echo "[top procs by %CPU]"
    # ps is cheap and gives you the top CPU consumers
    ps -eo pid,ppid,etime,%cpu,%mem,rss,comm,args --sort=-%cpu 2>/dev/null | head -n 15 || true

    echo
  } >>"$OUTFILE"

  sleep "$INTERVAL"
done

{
  echo "=== SYSTEM PERF CAPTURE END ==="
  echo "ended_at: $(date -Is)"
} >>"$OUTFILE"

echo "Wrote: $OUTFILE"