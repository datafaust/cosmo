#!/usr/bin/env bash
set -euo pipefail

# Dev helper for Raspberry Pi
# Starts mosquitto (if available) and runs the three Pi services in the foreground.
# Use Ctrl+C to stop.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[dev] Repo root: ${ROOT}"

# Start mosquitto if installed and not already running
if command -v mosquitto >/dev/null 2>&1; then
  if ! pgrep -x mosquitto >/dev/null 2>&1; then
    echo "[dev] Starting mosquitto..."
    mosquitto -d
  else
    echo "[dev] mosquitto already running."
  fi
else
  echo "[dev] mosquitto not found. Install with: sudo apt-get install -y mosquitto"
fi

echo "[dev] Starting cosmo-brain..."
( cd "${ROOT}/services/cosmo-brain" &&   [ -f config.env ] || cp config.env.example config.env &&   python3 brain.py ) &

echo "[dev] Starting cosmo-audio..."
( cd "${ROOT}/services/cosmo-audio" &&   [ -f config.env ] || cp config.env.example config.env &&   python3 wake_vad_loop.py ) &

echo "[dev] Starting cosmo-vision..."
( cd "${ROOT}/services/cosmo-vision" &&   [ -f config.env ] || cp config.env.example config.env &&   python3 mp_face_detect_identify_rpicamvid.py ) &

wait
