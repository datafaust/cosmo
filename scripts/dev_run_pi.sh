#!/usr/bin/env bash
set -euo pipefail

# Dev helper for Raspberry Pi
# - Starts mosquitto (if installed and not already running)
# - Starts cosmo-brain, cosmo-audio, cosmo-vision concurrently
# - Uses each service's venv if present: <service>/.venv/bin/python
# - Skips starting a service if its main script doesn't exist
# - Ensures config.env exists (copies from config.env.example if missing)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[dev] Repo root: ${ROOT}"

pids=()

cleanup() {
  echo ""
  echo "[dev] Stopping services..."
  for pid in "${pids[@]:-}"; do
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill "$pid" >/dev/null 2>&1 || true
    fi
  done
  sleep 0.5
  for pid in "${pids[@]:-}"; do
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill -9 "$pid" >/dev/null 2>&1 || true
    fi
  done
}
trap cleanup INT TERM EXIT

start_mosquitto() {
  if ! command -v mosquitto >/dev/null 2>&1; then
    echo "[dev] mosquitto not found. Install with: sudo apt-get install -y mosquitto mosquitto-clients"
    return 0
  fi

  if pgrep -x mosquitto >/dev/null 2>&1; then
    echo "[dev] mosquitto already running."
    return 0
  fi

  echo "[dev] Starting mosquitto (daemon)..."
  mosquitto -d
  sleep 0.2

  if pgrep -x mosquitto >/dev/null 2>&1; then
    echo "[dev] mosquitto started."
  else
    echo "[dev] WARNING: mosquitto did not start (check port 1883 / config)."
  fi
}

pick_python() {
  local service_dir="$1"
  local venv_py="${service_dir}/.venv/bin/python"
  if [[ -x "$venv_py" ]]; then
    echo "$venv_py"
  else
    echo "python3"
  fi
}

ensure_env() {
  local service_dir="$1"
  if [[ -f "${service_dir}/config.env" ]]; then
    return 0
  fi
  if [[ -f "${service_dir}/config.env.example" ]]; then
    cp "${service_dir}/config.env.example" "${service_dir}/config.env"
    echo "[dev] Created ${service_dir}/config.env from example."
  else
    echo "[dev] WARNING: ${service_dir}/config.env.example missing; not creating config.env."
  fi
}

start_service() {
  local name="$1"
  local rel_dir="$2"
  local entry="$3"

  local service_dir="${ROOT}/${rel_dir}"
  local entry_path="${service_dir}/${entry}"

  if [[ ! -d "$service_dir" ]]; then
    echo "[dev] SKIP ${name}: folder not found: ${service_dir}"
    return 0
  fi

  if [[ ! -f "$entry_path" ]]; then
    echo "[dev] SKIP ${name}: entrypoint not found: ${entry_path}"
    return 0
  fi

  ensure_env "$service_dir"
  local py
  py="$(pick_python "$service_dir")"

  echo "[dev] Starting ${name} using: ${py} ${entry}"
  (
    cd "$service_dir"
    exec "$py" "$entry"
  ) &
  local pid=$!
  pids+=("$pid")
  echo "[dev] ${name} pid=${pid}"
}

start_mosquitto

start_service "cosmo-brain" "services/cosmo-brain" "brain.py"
start_service "cosmo-audio" "services/cosmo-audio" "wake_vad_loop.py"
start_service "cosmo-vision" "services/cosmo-vision" "mp_face_detect_identify_rpicamvid.py"

echo "[dev] All requested services launched."
echo "[dev] Tip: in another terminal run: mosquitto_sub -t 'cosmo/#' -v"

wait
