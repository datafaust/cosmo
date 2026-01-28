cat > bench_capture.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

DUR="${1:-60}"         # seconds
LABEL="${2:-baseline}" # baseline | tracker | etc
OUTDIR="bench/${LABEL}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTDIR"

echo "[bench] writing to $OUTDIR"

# 1) One-time system info
{
  echo "=== LABEL ==="
  echo "$LABEL"
  echo
  echo "=== DATE ==="
  date
  echo
  echo "=== UNAME ==="
  uname -a
  echo
  echo "=== PYTHON ==="
  which python || true
  python --version 2>/dev/null || true
  echo
  echo "=== PIP FREEZE (optional) ==="
  python -m pip freeze 2>/dev/null | head -n 80 || true
  echo
} > "$OUTDIR/info.txt"

# 2) Fast repeating samples (once/sec)
# Captures: uptime/load, temp, throttling, top processes snapshot.
for i in $(seq 1 "$DUR"); do
  {
    echo "=== t=$i ==="
    date
    uptime
    vcgencmd measure_temp
    vcgencmd get_throttled
    ps -eo pid,%cpu,%mem,cmd --sort=-%cpu | head -n 20
    echo
  } >> "$OUTDIR/samples_1s.txt"
  sleep 1
done

# 3) pidstat if available (best per-process CPU)
if command -v pidstat >/dev/null 2>&1; then
  pidstat -u -p ALL 1 "$DUR" > "$OUTDIR/pidstat_cpu.txt" || true
  pidstat -r -p ALL 1 "$DUR" > "$OUTDIR/pidstat_mem.txt" || true
else
  echo "pidstat not installed. sudo apt-get install -y sysstat" > "$OUTDIR/pidstat_missing.txt"
fi

# 4) pack it up
tar -czf "${OUTDIR}.tar.gz" -C "$(dirname "$OUTDIR")" "$(basename "$OUTDIR")"
echo "[bench] created ${OUTDIR}.tar.gz"
EOF

