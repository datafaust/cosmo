#!/usr/bin/env python3
import argparse
import collections
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import webrtcvad

from openwakeword.model import Model

# =========================
# Audio constants
# =========================
SR = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2  # int16

# openWakeWord likes ~80ms frames
OWW_FRAME_MS = 80
OWW_SAMPLES = int(SR * (OWW_FRAME_MS / 1000.0))     # 1280 samples
OWW_BYTES = OWW_SAMPLES * SAMPLE_WIDTH_BYTES         # 2560 bytes

# VAD frame size: 20ms is a good default
VAD_FRAME_MS = 20
VAD_SAMPLES = int(SR * (VAD_FRAME_MS / 1000.0))     # 320
VAD_BYTES = VAD_SAMPLES * SAMPLE_WIDTH_BYTES         # 640


def start_arecord_raw(mic_device: str) -> subprocess.Popen:
    """
    Stream raw PCM 16kHz mono S16_LE to stdout.
    """
    cmd = [
        "arecord", "-q",
        "-D", mic_device,
        "-f", "S16_LE",
        "-r", str(SR),
        "-c", str(CHANNELS),
        "-t", "raw",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)


def write_wav(path: Path, pcm_i16_bytes: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH_BYTES)
        wf.setframerate(SR)
        wf.writeframes(pcm_i16_bytes)


def play_wav(path: Path, play_device: Optional[str] = None) -> None:
    cmd = ["aplay", "-q"]
    if play_device:
        cmd += ["-D", play_device]
    cmd += [str(path)]
    subprocess.run(cmd, check=False)


def post_converse_audio(server: str, session_id: str, wav_path: Path, voice_id: Optional[str]) -> bytes:
    url = server.rstrip("/") + "/converse_audio"
    data = {"session_id": session_id}
    if voice_id:
        data["voice_id"] = voice_id

    with wav_path.open("rb") as f:
        files = {"audio": (wav_path.name, f, "audio/wav")}
        r = requests.post(url, files=files, data=data, timeout=(5, 180))
    if r.status_code != 200:
        raise RuntimeError(f"/converse_audio returned {r.status_code}: {r.text}")
    return r.content


def split_vad_chunks(frame_80ms: bytes):
    """
    Split an 80ms frame into 20ms chunks for webrtcvad.
    """
    for i in range(0, len(frame_80ms), VAD_BYTES):
        chunk = frame_80ms[i:i + VAD_BYTES]
        if len(chunk) == VAD_BYTES:
            yield chunk


def record_command_after_wake(
    stdout_pipe,
    vad_mode: int,
    max_command_s: float,
    silence_stop_ms: int,
    preroll_frames_80ms: int,
    ring: collections.deque,
) -> bytes:
    """
    After wake is detected, record until we see N ms of non-speech.
    Uses webrtcvad for silence detection.
    """
    vad = webrtcvad.Vad(vad_mode)

    # include preroll audio so we don't clip the first word
    captured = bytearray()
    for f in list(ring)[-preroll_frames_80ms:]:
        captured.extend(f)

    silence_needed_frames = max(1, int(silence_stop_ms / VAD_FRAME_MS))
    silence_run = 0

    max_frames_80ms = int((max_command_s * 1000) / OWW_FRAME_MS)

    for _ in range(max_frames_80ms):
        frame = stdout_pipe.read(OWW_BYTES)
        if not frame or len(frame) < OWW_BYTES:
            break

        captured.extend(frame)

        any_speech = False
        for chunk in split_vad_chunks(frame):
            if vad.is_speech(chunk, SR):
                any_speech = True
                break

        if any_speech:
            silence_run = 0
        else:
            silence_run += int(OWW_FRAME_MS / VAD_FRAME_MS)

        if silence_run >= silence_needed_frames:
            break

    return bytes(captured)


def main():
    ap = argparse.ArgumentParser(description="Cosmo wake word (openwakeword) + VAD + server converse")
    ap.add_argument("--server", required=True)
    ap.add_argument("--mic-device", required=True)
    ap.add_argument("--play-device", default=None)
    ap.add_argument("--model", required=True, help="Path to wake model (.onnx recommended on Py3.13; .tflite needs tflite-runtime)")
    ap.add_argument("--session-id", default="default")
    ap.add_argument("--voice-id", default=None)

    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--consecutive", type=int, default=2)
    ap.add_argument("--cooldown-ms", type=int, default=2000)
    ap.add_argument("--debug-scores", action="store_true")

    ap.add_argument("--vad-mode", type=int, default=2, choices=[0, 1, 2, 3])
    ap.add_argument("--silence-stop-ms", type=int, default=900)
    ap.add_argument("--max-command-s", type=float, default=8.0)
    ap.add_argument("--preroll-ms", type=int, default=400)

    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: model not found: {model_path}", file=sys.stderr)
        return 2

    suffix = model_path.suffix.lower()
    if suffix == ".onnx":
        inference = "onnx"
    elif suffix == ".tflite":
        inference = "tflite"
    else:
        print("ERROR: model must be .onnx or .tflite", file=sys.stderr)
        return 2

    print(f"Using inference framework: {inference} (model: {model_path.name})")

    # NOTE: on Python 3.13, prefer .onnx because tflite-runtime wheels may not exist.
    oww = Model(wakeword_models=[str(model_path)], inference_framework=inference)

    proc = start_arecord_raw(args.mic_device)
    if proc.stdout is None:
        print("ERROR: arecord stdout not available", file=sys.stderr)
        return 2

    work = Path("/tmp/cosmo")
    q_wav = work / "question.wav"
    a_wav = work / "answer.wav"

    preroll_frames = max(1, int(args.preroll_ms / OWW_FRAME_MS))
    ring = collections.deque(maxlen=preroll_frames)

    above = 0
    last_trigger = 0.0
    last_print = 0.0

    print("\nCosmo wake loop running. Say: 'cosmo ... <command>'\nCtrl+C to quit.\n")

    try:
        while True:
            frame = proc.stdout.read(OWW_BYTES)
            if not frame or len(frame) < OWW_BYTES:
                time.sleep(0.01)
                continue

            ring.append(frame)

            now = time.time()
            if (now - last_trigger) * 1000.0 < args.cooldown_ms:
                continue

            audio_i16 = np.frombuffer(frame, dtype=np.int16)
            pred = oww.predict(audio_i16)  # dict of {model_name: score}
            score = max(pred.values()) if pred else 0.0

            if args.debug_scores and (now - last_print) > 0.5:
                last_print = now
                print(f"[wake score] {score:.3f}")

            if score >= args.threshold:
                above += 1
            else:
                above = 0

            if above >= args.consecutive:
                above = 0
                last_trigger = now
                print("👂 Wake detected. Listening for command...")

                pcm_bytes = record_command_after_wake(
                    proc.stdout,
                    vad_mode=args.vad_mode,
                    max_command_s=args.max_command_s,
                    silence_stop_ms=args.silence_stop_ms,
                    preroll_frames_80ms=preroll_frames,
                    ring=ring,
                )
                if not pcm_bytes:
                    print("…no command captured.")
                    continue

                write_wav(q_wav, pcm_bytes)

                try:
                    reply = post_converse_audio(args.server, args.session_id, q_wav, args.voice_id)
                    a_wav.parent.mkdir(parents=True, exist_ok=True)
                    a_wav.write_bytes(reply)
                    play_wav(a_wav, args.play_device)
                    print("…listening\n")
                except Exception as e:
                    print(f"[server error] {e}")

    except KeyboardInterrupt:
        print("\nBye 👋")
    finally:
        try:
            proc.terminate()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
