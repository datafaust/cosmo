#!/usr/bin/env python3
"""
cosmo-audio (v1)

Wake + VAD loop:
- Records short speech segments using arecord + WebRTC VAD
- Sends audio to Windows server for STT (/transcribe)
- If wake word present, sends text to LLM/TTS endpoint (/converse_text_audio)
- Plays returned WAV via aplay

This version supports config.env/.env (dotenv) so you can run with:
  python wake_vad_loop.py
…as long as LLM_SERVER_URL is set in config.env.

CLI args still override env defaults.
"""

import argparse
import collections
import os
import subprocess
import time
import wave
from pathlib import Path

import requests
import webrtcvad
from dotenv import load_dotenv


def _load_env():
    # Load local service config first (same pattern as cosmo-brain)
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=False)


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name, default) or "").strip()


def _env_int(name: str, default: int) -> int:
    v = _env(name, "")
    if not v:
        return default
    try:
        return int(v)
    except ValueError:
        return default


def write_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 16000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def transcribe(server: str, wav_path: Path, transcribe_path: str = "/transcribe") -> str:
    url = server.rstrip("/") + transcribe_path
    with wav_path.open("rb") as f:
        files = {"audio": (wav_path.name, f, "audio/wav")}
        r = requests.post(url, files=files, timeout=(5, 120))
    r.raise_for_status()
    return (r.json().get("transcript") or "").strip()


def converse_text_audio(
    server: str,
    text: str,
    out_wav: Path,
    session_id: str,
    voice_id: str,
    converse_path: str = "/converse_text_audio",
):
    url = server.rstrip("/") + converse_path
    data = {"text": text, "session_id": session_id, "voice_id": voice_id}
    with requests.post(url, data=data, stream=True, timeout=(5, 180)) as r:
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code}: {r.text}")
        with out_wav.open("wb") as f:
            for chunk in r.iter_content(chunk_size=64 * 1024):
                if chunk:
                    f.write(chunk)


def aplay(path: Path, device: str | None = None):
    cmd = ["aplay"]
    if device:
        cmd += ["-D", device]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)


def normalize(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def extract_command_after_wake(transcript: str, wake_word: str) -> str | None:
    """
    Very simple wake parsing:
      "cosmo what's the weather" -> "what's the weather"
      "hey cosmo, turn left" -> "turn left" (if 'cosmo' exists anywhere)
    """
    t = normalize(transcript)
    w = (wake_word or "").lower().strip()

    if not w:
        # If wake word disabled/empty, treat entire transcript as command
        return t

    if w not in t:
        return None

    parts = t.split(w, 1)
    after = parts[1].strip(" ,.!?:;")
    return after if after else ""


def build_arg_parser() -> argparse.ArgumentParser:
    _load_env()

    ap = argparse.ArgumentParser()

    # ---- server + endpoints ----
    ap.add_argument(
        "--server",
        default=_env("LLM_SERVER_URL", ""),
        help="LLM server base URL (defaults to LLM_SERVER_URL in config.env), e.g. http://<windows-ip>:8000",
    )
    ap.add_argument(
        "--transcribe-path",
        default=_env("LLM_TRANSCRIBE_PATH", "/transcribe"),
        help="STT endpoint path (defaults to LLM_TRANSCRIBE_PATH)",
    )
    ap.add_argument(
        "--converse-path",
        default=_env("LLM_CONVERSE_TEXT_AUDIO_PATH", "/converse_text_audio"),
        help="LLM+TTS endpoint path (defaults to LLM_CONVERSE_TEXT_AUDIO_PATH)",
    )

    # ---- devices ----
    ap.add_argument(
        "--mic-device",
        default=_env("MIC_DEVICE", "plughw:3,0"),
        help="arecord device (from arecord -l). Defaults to MIC_DEVICE",
    )
    ap.add_argument(
        "--play-device",
        default=_env("PLAY_DEVICE", "") or None,
        help="optional aplay device. Defaults to PLAY_DEVICE (blank = default device)",
    )

    # ---- session / voice / wake ----
    ap.add_argument("--session-id", default=_env("SESSION_ID", "default"))
    ap.add_argument("--voice-id", default=_env("VOICE_ID", "zira"))
    ap.add_argument("--wake-word", default=_env("WAKE_WORD", _env("WAKE_PHRASE", "cosmo")))
    ap.add_argument("--sr", type=int, default=_env_int("SR", _env_int("SAMPLE_RATE", 16000)))

    # ---- VAD tuning ----
    ap.add_argument("--vad-mode", type=int, default=_env_int("VAD_MODE", _env_int("VAD_AGGRESSIVENESS", 2)),
                    help="0-3 (3 most aggressive)")
    ap.add_argument("--frame-ms", type=int, default=_env_int("FRAME_MS", 30), choices=[10, 20, 30])
    ap.add_argument("--pre-roll-ms", type=int, default=_env_int("PRE_ROLL_MS", 300),
                    help="keep a bit of audio before speech triggers")
    ap.add_argument("--start-speech-ms", type=int, default=_env_int("START_SPEECH_MS", 120),
                    help="speech needed to trigger recording")
    ap.add_argument("--end-silence-ms", type=int, default=_env_int("END_SILENCE_MS", 800),
                    help="silence needed to stop recording")
    ap.add_argument("--cooldown-ms", type=int, default=_env_int("COOLDOWN_MS", 250),
                    help="pause after playback to avoid self-trigger")

    return ap


def main():
    ap = build_arg_parser()
    args = ap.parse_args()

    if not args.server:
        ap.error("Missing server. Set --server or define LLM_SERVER_URL in config.env")

    vad = webrtcvad.Vad(args.vad_mode)

    bytes_per_sample = 2
    frame_bytes = int(args.sr * (args.frame_ms / 1000.0) * bytes_per_sample)

    pre_roll_frames = max(1, args.pre_roll_ms // args.frame_ms)
    start_needed = max(1, args.start_speech_ms // args.frame_ms)
    end_needed = max(1, args.end_silence_ms // args.frame_ms)

    work = Path("/tmp/cosmo")
    work.mkdir(parents=True, exist_ok=True)
    seg_wav = work / "seg.wav"
    reply_wav = work / "reply.wav"

    print("\nCosmo wake+VAD loop running.")
    print(f"Server: {args.server}")
    print(f"Wake word: '{args.wake_word}'")
    print("Speak naturally: 'Cosmo ...' then your command.\n")

    # Continuous raw PCM from arecord
    arec = subprocess.Popen(
        ["arecord", "-D", args.mic_device, "-f", "S16_LE", "-r", str(args.sr), "-c", "1", "-t", "raw"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    assert arec.stdout is not None

    ring = collections.deque(maxlen=pre_roll_frames)
    collecting = False
    speech_run = 0
    silence_run = 0
    chunk = bytearray()

    try:
        while True:
            frame = arec.stdout.read(frame_bytes)
            if not frame or len(frame) < frame_bytes:
                time.sleep(0.01)
                continue

            is_speech = vad.is_speech(frame, args.sr)

            if not collecting:
                ring.append(frame)
                if is_speech:
                    speech_run += 1
                else:
                    speech_run = 0

                if speech_run >= start_needed:
                    collecting = True
                    chunk = bytearray().join(ring)
                    chunk += frame
                    ring.clear()
                    silence_run = 0
            else:
                chunk += frame
                if is_speech:
                    silence_run = 0
                else:
                    silence_run += 1

                if silence_run >= end_needed:
                    # finalize segment
                    write_wav(seg_wav, bytes(chunk), sample_rate=args.sr)

                    # ask server STT
                    try:
                        txt = transcribe(args.server, seg_wav, transcribe_path=args.transcribe_path)
                    except Exception as e:
                        print(f"[STT error] {e}")
                        collecting = False
                        speech_run = 0
                        silence_run = 0
                        chunk = bytearray()
                        continue

                    if txt:
                        cmd = extract_command_after_wake(txt, args.wake_word)
                        if cmd is None:
                            # no wake word, ignore
                            pass
                        else:
                            if cmd == "":
                                print("🟡 Wake word heard. Say your command after 'Cosmo'.")
                            else:
                                print(f"🗣️  Command: {cmd}")
                                try:
                                    converse_text_audio(
                                        args.server,
                                        cmd,
                                        reply_wav,
                                        session_id=args.session_id,
                                        voice_id=args.voice_id,
                                        converse_path=args.converse_path,
                                    )
                                    aplay(reply_wav, device=args.play_device)
                                    time.sleep(args.cooldown_ms / 1000.0)
                                except Exception as e:
                                    print(f"[Converse error] {e}")

                    # reset state
                    collecting = False
                    speech_run = 0
                    silence_run = 0
                    chunk = bytearray()

    except KeyboardInterrupt:
        print("\nBye 👋")
    finally:
        try:
            arec.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    main()
