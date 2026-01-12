#!/usr/bin/env python3
import os
import random
from pathlib import Path
import requests

BRAIN = os.getenv("LLM_SERVER_URL", "http://10.2.1.137:8000").rstrip("/")
VOICE = os.getenv("VOICE_ID", "") or None  # leave blank to use server default
OUT = Path(os.getenv("STALL_WAV_DIR", "/home/pi/cosmo/assets/stall_wavs"))

PHRASES = {
    "ack": [
        "Okay.", "Got it.", "Alright.", "Mm-hm.", "Sure.", "Understood.", "Yep.", "Okay, got it.",
        "Alright, I hear you.", "Got it. One second."
    ],
    "think": [
        "One second.", "Let me think.", "Give me a moment.", "Thinking.", "Let me work this out.",
        "Okay. Let me think.", "Alright. One moment.", "Hold on a second.", "Just a moment.", "Let me check."
    ],
    "working": [
        "Still working on it.", "Almost there.", "Just a little longer.", "Okay. Nearly ready.", "One more moment."
    ],
}

def synth(text: str) -> bytes:
    data = {"text": text}
    if VOICE:
        data["voice_id"] = VOICE
    r = requests.post(f"{BRAIN}/tts", data=data, timeout=(5, 60))
    r.raise_for_status()
    return r.content

def main():
    random.seed(0)
    for cat, items in PHRASES.items():
        d = OUT / cat
        d.mkdir(parents=True, exist_ok=True)
        for i, text in enumerate(items):
            wav = synth(text)
            path = d / f"{cat}_{i:02d}.wav"
            path.write_bytes(wav)
            print("wrote", path, "chars=", len(text), "bytes=", len(wav))

if __name__ == "__main__":
    main()
