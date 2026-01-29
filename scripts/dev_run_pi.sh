#!/usr/bin/env bash
set -euo pipefail

# Dev helper for Raspberry Pi
# - Verifies mosquitto is active (starts it if possible)
# - Starts cosmo-brain, cosmo-audio, cosmo-vision, cosmo-hud concurrently
# - Uses each service's venv: <service>/.venv/bin/python (recommended)
# - Ensures config.env exists (copies from config.env.example if missing)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[dev] Repo root: ${ROOT}"

# Toggle services (defaults: on)
: "${START_BRAIN:=1}"
: "${START_AUDIO:=1}"
: "${START_VISION:=1}"
: "${START_HUD:=1}"

# Optional vision preview flags (env-controlled)
: "${VISION_PREVIEW:=1}"               # 1 to enable
: "${VISION_PREVIEW_PORT:=8080}"       # if preview enabled
: "${VISION_PREVIEW_HOST:=0.0.0.0}"    # if preview enabled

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

ensure_env() {
  local service_dir="$1"
  if [[ -f "${service_dir}/config.env" ]]; then
    return 0
  fi
  if [[ -f "${service_dir}/config.env.example" ]]; then
    cp "${service_dir}/config.env.example" "${service_dir}/config.env"
    echo "[dev] Created ${service_dir}/config.env from example (edit it with real IPs/URLs)."
  else
    echo "[dev] WARNING: ${service_dir}/config.env.example missing; not creating config.env."
  fi
}

require_venv_python() {
  local service_dir="$1"
  local venv_py="${service_dir}/.venv/bin/python"
  if [[ -x "$venv_py" ]]; then
    echo "$venv_py"
    return 0
  fi
  echo ""
  return 1
}

start_mosquitto() {
  if ! command -v mosquitto >/dev/null 2>&1; then
    echo "[dev] mosquitto not found. Install with:"
    echo "      sudo apt-get install -y mosquitto mosquitto-clients"
    return 0
  fi

  # Prefer systemd-managed mosquitto if available
  if command -v systemctl >/dev/null 2>&1; then
    if systemctl list-unit-files | grep -q '^mosquitto\.service'; then
      if systemctl is-active --quiet mosquitto; then
        echo "[dev] mosquitto.service is active."
        return 0
      fi

      echo "[dev] mosquitto.service is not active. Attempting to start..."
      if sudo -n true >/dev/null 2>&1; then
        sudo systemctl start mosquitto || true
      else
        echo "[dev] (no passwordless sudo) Run: sudo systemctl start mosquitto"
      fi

      if systemctl is-active --quiet mosquitto; then
        echo "[dev] mosquitto.service started."
        return 0
      else
        echo "[dev] WARNING: mosquitto.service still not active."
        # fall through to manual daemon attempt
      fi
    fi
  fi

  # Fallback: manual daemon if not already running
  if pgrep -x mosquitto >/dev/null 2>&1; then
    echo "[dev] mosquitto already running (manual)."
    return 0
  fi

  echo "[dev] Starting mosquitto (manual daemon)..."
  mosquitto -d || true
  sleep 0.2
  if pgrep -x mosquitto >/dev/null 2>&1; then
    echo "[dev] mosquitto started (manual)."
  else
    echo "[dev] WARNING: mosquitto did not start (check port 1883 / config)."
  fi
}

start_service() {
  local name="$1"
  local rel_dir="$2"
  local entry="$3"
  shift 3
  local extra_args=("$@")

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

  local py=""
  if ! py="$(require_venv_python "$service_dir")"; then
    echo "[dev] SKIP ${name}: venv python not found at ${service_dir}/.venv/bin/python"
    echo "[dev]       Create it first (example): python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    return 0
  fi

  echo "[dev] Starting ${name}: ${py} -u ${entry} ${extra_args[*]:-}"
  (
    cd "$service_dir"
    exec "$py" -u "$entry" "${extra_args[@]}"
  ) &
  local pid=$!
  pids+=("$pid")
  echo "[dev] ${name} pid=${pid}"
}

start_mosquitto

# Build optional args for vision preview (env-controlled)
VISION_EXTRA_ARGS=()
if [[ "${VISION_PREVIEW}" == "1" ]]; then
  VISION_EXTRA_ARGS+=(--preview --preview-host "${VISION_PREVIEW_HOST}" --preview-port "${VISION_PREVIEW_PORT}")
  echo "[dev] Vision preview enabled: http://<PI_IP>:${VISION_PREVIEW_PORT}/"
fi

if [[ "${START_BRAIN}" == "1" ]]; then
  start_service "cosmo-brain" "services/cosmo-brain" "brain.py"
else
  echo "[dev] cosmo-brain disabled (START_BRAIN=0)"
fi

if [[ "${START_AUDIO}" == "1" ]]; then
  #start_service "cosmo-audio" "services/cosmo-audio" "wake_vad_loop.py"
  start_service "cosmo-audio" "services/cosmo-audio" "wake_vad_loop.py" --converse-mode stream

else
  echo "[dev] cosmo-audio disabled (START_AUDIO=0)"
fi

if [[ "${START_VISION}" == "1" ]]; then
  start_service "cosmo-vision" "services/cosmo-vision" "mp_face_detect_identify_rpicamvid.py" "${VISION_EXTRA_ARGS[@]}"
else
  echo "[dev] cosmo-vision disabled (START_VISION=0)"
fi

if [[ "${START_HUD}" == "1" ]]; then
  start_service "cosmo-hud" "services/cosmo-hud" "hud.py"
else
  echo "[dev] cosmo-hud disabled (START_HUD=0)"
fi

echo "[dev] All requested services launched."
echo "[dev] Tip: in another terminal run: mosquitto_sub -t 'cosmo/#' -v"
wait
