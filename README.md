# Cosmo (v1) — Service-oriented Robot Stack (Pi + Windows)

This repo is a **v1 monorepo skeleton** for running Cosmo components as separate services.

## What runs where

### Raspberry Pi (robot)
- **cosmo-audio**: VAD/STT loop + sends text to your LLM server + plays TTS
- **cosmo-vision**: MediaPipe + face identify + enrollment capture
- **cosmo-brain**: Behavior Manager (command router + skills + task memory via SQLite)
- **MQTT broker**: run Mosquitto locally on the Pi (recommended for v1)

### Windows (server)
- **cosmo-llm-server**: your existing LLM server (not included in this scaffold)
- **cosmo-faces-server**: your existing face/embeddings server (not included in this scaffold)

## What this scaffold includes / excludes

Included:
- Folder structure
- Example config env files
- MQTT topic contract docs + example message payloads
- SQLite schema for task memory
- systemd unit files + Pi install script
- A simple Pi dev runner script

Excluded (per your request):
- The Python scripts + requirements for:
  - services/cosmo-audio
  - services/cosmo-vision
  - services/cosmo-llm-server
  - services/cosmo-faces-server

Included (cosmo-brain is included, with stub code):
- services/cosmo-brain/{brain.py,skills.py,memory.py,requirements.txt}

## Quick start (Pi)
1) Copy this repo to the Pi (e.g. into ~/cosmo)
2) Install dependencies for cosmo-brain (and later your audio/vision deps)
3) Install mosquitto:
   - sudo apt-get update && sudo apt-get install -y mosquitto mosquitto-clients
4) Create env files:
   - cp services/cosmo-brain/config.env.example services/cosmo-brain/config.env
   - (and same for audio/vision once you add scripts)
5) Install systemd services:
   - cd deploy/pi && ./install.sh

Logs:
- journalctl -u cosmo-brain -f
- journalctl -u cosmo-audio -f
- journalctl -u cosmo-vision -f

## Contracts
See `contracts/mqtt_topics.md` and `contracts/messages/` for the initial topic + payload conventions.
