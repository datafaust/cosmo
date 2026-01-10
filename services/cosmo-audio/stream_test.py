#!/usr/bin/env python3
"""
Minimal Pi-side prototype:
- POST to brain /converse_text_stream (NDJSON)
- For each streamed text chunk:
    - call brain /tts to get WAV
    - play immediately with aplay

Uses config.env like wake_vad_loop.py:
  LLM_SERVER_URL
  LLM_TTS_PATH (default /tts)
  SESSION_ID (default default)
  PLAY_DEVICE (optional)
  VOICE_ID (optional override; omitted by default)
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv


def _load_env():
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=False)


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name, default) or "").strip()


def _none_if_empty(s: Optional[str]) -> Optional[str]:
    s = (s or "").strip()
    return s if s else None


def aplay(path: Path, device: Optional[str] = None):
    cmd = ["aplay"]
    if device:
        cmd += ["-D", device]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)


def main():
    _load_env()

    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=_env("LLM_SERVER_URL", ""), help="Brain base URL (LLM_SERVER_URL)")
    ap.add_argument("--stream-path", default=_env("LLM_CONVERSE_TEXT_STREAM_PATH", "/converse_text_stream"))
    ap.add_argument("--tts-path", default=_env("LLM_TTS_PATH", "/tts"))
    ap.add_argument("--session-id", default=_env("SESSION_ID", "default"))
    ap.add_argument("--voice-id", default=_none_if_empty(_env("VOICE_ID", "")),
                    help="Optional voice override (omit to let server choose)")
    ap.add_argument("--play-device", default=_none_if_empty(_env("PLAY_DEVICE", "")))
    ap.add_argument("--text", default="", help="If empty, you’ll be prompted")
    args = ap.parse_args()

    if not args.server:
        ap.error("Missing --server or LLM_SERVER_URL in config.env")

    text = (args.text or "").strip()
    if not text:
        text = input("Type your message to Cosmo: ").strip()
    if not text:
        print("Empty text, exiting.")
        return

    work = Path("/tmp/cosmo_stream_test")
    work.mkdir(parents=True, exist_ok=True)

    stream_url = args.server.rstrip("/") + args.stream_path
    tts_url = args.server.rstrip("/") + args.tts_path

    # Reuse one session for lower overhead (keep-alive)
    sess = requests.Session()

    print(f"[pi] stream_url: {stream_url}")
    print(f"[pi] tts_url:    {tts_url}")
    print(f"[pi] session_id: {args.session_id}")
    print(f"[pi] voice_id:   {args.voice_id or '(server default)'}")
    print()

    t0 = time.time()
    first_audio_at = None

    # Start streaming NDJSON
    with sess.post(
        stream_url,
        data={"text": text, "session_id": args.session_id},
        stream=True,
        timeout=(5, 180),
    ) as r:
        if r.status_code != 200:
            print(f"[pi] stream error {r.status_code}: {r.text}")
            return

        for raw_line in r.iter_lines(decode_unicode=True):
            if not raw_line:
                continue

            try:
                msg = json.loads(raw_line)
            except Exception:
                print(f"[pi] bad json line: {raw_line[:200]!r}")
                continue

            mtype = msg.get("type")
            if mtype == "meta":
                dt = time.time() - t0
                print(f"[pi] meta in {dt:.2f}s: {msg}")

            elif mtype == "chunk":
                i = int(msg.get("i", 0))
                chunk_text = (msg.get("text") or "").strip()
                if not chunk_text:
                    continue

                print(f"\n[pi] chunk {i}: {chunk_text[:80]}{'...' if len(chunk_text) > 80 else ''}")

                # TTS for this chunk
                tts_form = {"text": chunk_text}
                if args.voice_id:
                    tts_form["voice_id"] = args.voice_id

                t_chunk0 = time.time()
                tr = sess.post(tts_url, data=tts_form, timeout=(5, 60))
                if tr.status_code != 200:
                    print(f"[pi] tts error {tr.status_code}: {tr.text}")
                    return

                wav_path = work / f"chunk_{i:03d}.wav"
                wav_path.write_bytes(tr.content)

                if first_audio_at is None:
                    first_audio_at = time.time()
                    print(f"[pi] first audio ready at {first_audio_at - t0:.2f}s")

                print(f"[pi] tts for chunk {i} took {time.time() - t_chunk0:.2f}s → playing...")
                aplay(wav_path, device=args.play_device)

            elif mtype == "done":
                print("\n[pi] done")
                break

            else:
                # e.g. {"detail": "..."} or unknown types
                print(f"[pi] msg: {msg}")

    total = time.time() - t0
    print(f"[pi] total time: {total:.2f}s")
    if first_audio_at:
        print(f"[pi] time-to-first-audio: {first_audio_at - t0:.2f}s")


if __name__ == "__main__":
    main()
