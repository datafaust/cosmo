#!/usr/bin/env bash
# perf_capture.sh — minimalist performance logger (Pi-friendly)
set -euo pipefail

# Avoid locale warnings + locale-dependent tr behavior on some Pi installs
export LC_ALL=C
export LANG=C

DURATION=60
INTERVAL=1
TITLE="perf"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTDIR="$SCRIPT_DIR"

usage() {
  cat <<'EOF'
Usage:
  ./perf_capture.sh [-d SECONDS] [-i SECONDS] [-o OUTDIR] [-t TITLE]

Defaults:
  duration: 60s
  interval: 1s
  outdir:   directory where this script lives
  title:    perf

Examples:
  ./perf_capture.sh
  ./perf_capture.sh -d 120 -o ./logs -t cosmo_vision_run
  ./perf_capture.sh --duration 90 --interval 0.5 --title nav_test
EOF
}

# --- args ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--duration)  DURATION="${2:?missing seconds}"; shift 2 ;;
    -i|--interval)  INTERVAL="${2:?missing seconds}"; shift 2 ;;
    -o|--outdir)    OUTDIR="${2:?missing path}"; shift 2 ;;
    -t|--title)     TITLE="${2:?missing title}"; shift 2 ;;
    -h|--help)      usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

mkdir -p "$OUTDIR"

ts="$(date +%Y%m%d_%H%M%S)"
# Put '-' at the end to prevent "reverse collating sequence" warnings in tr
safe_title="$(printf '%s' "$TITLE" | tr ' /:' '___' | tr -cd '[:alnum:]_.-')"
LOGFILE="${OUTDIR}/${safe_title}_${ts}.txt"

# --- helpers ---
read_cpu_counters() {
  # /proc/stat: cpu user nice system idle iowait irq softirq steal ...
  read -r _ user nice system idle iowait irq softirq steal _rest < /proc/stat
  local idle_all=$((idle + iowait))
  local total=$((user + nice + system + idle + iowait + irq + softirq + steal))
  echo "$total $idle_all"
}

cpu_usage_pct() {
  # computes CPU usage over INTERVAL via delta of /proc/stat counters
  local t1 i1 t2 i2 dt di
  read -r t1 i1 < <(read_cpu_counters)
  sleep "$INTERVAL"
  read -r t2 i2 < <(read_cpu_counters)
  dt=$((t2 - t1))
  di=$((i2 - i1))
  if (( dt <= 0 )); then
    echo "0.0"
  else
    awk -v dt="$dt" -v di="$di" 'BEGIN{printf "%.1f", (100.0*(dt-di))/dt}'
  fi
}

get_temp_c() {
  if command -v vcgencmd >/dev/null 2>&1; then
    vcgencmd measure_temp 2>/dev/null | sed -E "s/^temp=([0-9.]+).*/\1/"
  elif [[ -r /sys/class/thermal/thermal_zone0/temp ]]; then
    awk '{printf "%.1f", $1/1000}' /sys/class/thermal/thermal_zone0/temp
  else
    echo "NA"
  fi
}

get_freq_mhz() {
  local f=""
  if [[ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq ]]; then
    f="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || true)"
  fi
  if [[ -n "${f:-}" ]]; then
    awk -v khz="$f" 'BEGIN{printf "%.0f", khz/1000}'
  else
    echo "NA"
  fi
}

mem_used_mb() {
  # used = MemTotal - MemAvailable (kB -> MB)
  awk '
    /MemTotal/ {t=$2}
    /MemAvailable/ {a=$2}
    END{
      if (t>0 && a>0) printf "%.0f", (t-a)/1024;
      else printf "NA"
    }' /proc/meminfo
}

mem_total_mb() {
  awk '/MemTotal/ {printf "%.0f", $2/1024}' /proc/meminfo
}

swap_used_mb() {
  awk '
    /SwapTotal/ {t=$2}
    /SwapFree/ {f=$2}
    END{
      if (t>0) printf "%.0f", (t-f)/1024;
      else printf "0"
    }' /proc/meminfo
}

swap_total_mb() {
  awk '/SwapTotal/ {printf "%.0f", $2/1024}' /proc/meminfo
}

throttle_info() {
  if command -v vcgencmd >/dev/null 2>&1; then
    vcgencmd get_throttled 2>/dev/null || true
  else
    echo "throttled=NA"
  fi
}

# --- header ---
{
  echo "==== PERF CAPTURE ===="
  echo "title:      $TITLE"
  echo "start:      $(date -Is)"
  echo "duration:   ${DURATION}s"
  echo "interval:   ${INTERVAL}s"
  echo "host:       $(hostname)"
  echo "kernel:     $(uname -a)"
  echo "uptime:     $(uptime)"
  [[ -r /etc/os-release ]] && { echo; echo "---- /etc/os-release ----"; cat /etc/os-release; }
  echo
  echo "---- baseline (df/free) ----"
  df -h / 2>/dev/null || true
  free -h 2>/dev/null || true
  echo
  echo "---- throttling ----"
  throttle_info
  echo
  echo "---- columns ----"
  echo "time_iso | cpu_pct | load1 load5 load15 | mem_used/total_MB | swap_used/total_MB | temp_C | freq_MHz"
  echo "-------------------"
} > "$LOGFILE"

cleanup() {
  {
    echo "-------------------"
    echo "end: $(date -Is)"
    echo
    echo "---- top (cpu) ----"
    ps -eo pid,comm,%cpu,%mem --sort=-%cpu | head -n 15 2>/dev/null || true
    echo
    echo "---- top (mem) ----"
    ps -eo pid,comm,%mem,%cpu --sort=-%mem | head -n 15 2>/dev/null || true
  } >> "$LOGFILE"
}
trap cleanup EXIT

# --- sampling loop ---
end_epoch=$(( $(date +%s) + DURATION ))
while (( $(date +%s) < end_epoch )); do
  # cpu_usage_pct sleeps INTERVAL seconds internally, so loop naturally advances by INTERVAL
  cpu="$(cpu_usage_pct)"
  load="$(awk '{print $1" "$2" "$3}' /proc/loadavg)"
  mu="$(mem_used_mb)"; mt="$(mem_total_mb)"
  su="$(swap_used_mb)"; st="$(swap_total_mb)"
  temp="$(get_temp_c)"
  freq="$(get_freq_mhz)"
  printf "%s | %s | %s | %s/%s | %s/%s | %s | %s\n" \
    "$(date -Is)" "$cpu" "$load" "$mu" "$mt" "$su" "$st" "$temp" "$freq" >> "$LOGFILE"
done

echo "Wrote: $LOGFILE"