#!/usr/bin/env bash
set -euo pipefail

# Run on Raspberry Pi:
#   cd deploy/pi
#   chmod +x install.sh
#   ./install.sh

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYSTEMD_DIR="/etc/systemd/system"

echo "[install] Copying systemd unit files..."
sudo cp "${HERE}/systemd/"cosmo-*.service "${SYSTEMD_DIR}/"

echo "[install] Reloading systemd..."
sudo systemctl daemon-reload

echo "[install] Enabling services..."
sudo systemctl enable cosmo-audio.service cosmo-vision.service cosmo-brain.service

echo "[install] Starting services..."
sudo systemctl restart cosmo-audio.service cosmo-vision.service cosmo-brain.service

echo "[install] Done. Check logs with:"
echo "  journalctl -u cosmo-brain -f"
