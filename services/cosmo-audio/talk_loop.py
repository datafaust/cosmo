#!/usr/bin/env python3
import argparse
import subprocess
import sys
import time
from pathlib import Path

import requests


def run_cmd(cmd: list[str]) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDERR:\n{p.stderr.strip()}")


def record_wav(out_path: Path, device: str, secs: float, sr: int = 16000) -> None:
    # arecord writes WAV if filename ends with .wav; format S16_LE mono 16k is perfect for your server
    cmd = [
        "arecord",
        "-D", device,
        "-f", "S16_LE",
        "-r", str(sr),
        "-c", "1",
        "-d", str(int(round(secs))),
        str(out_path),
    ]
    run_cmd(cmd)


def play_wav(path: Path, playback_device: str | None = None) -> None:
    cmd = ["aplay"]
    if playback_device:
        cmd += ["-D", playback_device]
    cmd += [str(path)]
    run_cmd(cmd)


def post_converse_audio(server: str, wav_in: Path, wav_out: Path, session_id: str, voice_id: str | None) -> None:
    url = server.rstrip("/") + "/converse_audio"
    files = {"audio": (wav_in.name, wav_in.open("rb"), "audio/wav")}
    data = {"session_id": session_id}
    if voice_id:
        data["voice_id"] = voice_id

    # stream response to file
    with requests.post(url, files=files, data=data, stream=True, timeout=(5, 180)) as r:
        if r.status_code != 200:
            try:
                detail = r.text
            except Exception:
                detail = "<no body>"
            raise RuntimeError(f"Server returned {r.status_code}: {detail}")

        with wav_out.open("wb") as f:
            for chunk in r.iter_content(chunk_size=64 * 1024):
                if chunk:
                    f.write(chunk)


def main():
    ap = argparse.ArgumentParser(description="Cosmo Pi talk loop: record -> send -> play")
    ap.add_argument("--server", required=True, help="e.g. http://192.168.1.50:8000")
    ap.add_argument("--mic-device", default="plughw:3,0", help="arecord device, e.g. plughw:3,0")
    ap.add_argument("--play-device", default=None, help="optional aplay device, e.g. plughw:0,0")
    ap.add_argument("--secs", type=float, default=5.0, help="record seconds per turn")
    ap.add_argument("--session-id", default="default", help="conversation session id")
    ap.add_argument("--voice-id", default="zira", help='voice: "zira", "david", or full Windows voice name')
    args = ap.parse_args()

    work = Path("/tmp/cosmo")
    work.mkdir(parents=True, exist_ok=True)
    wav_in = work / "question.wav"
    wav_out = work / "reply.wav"

    print("\nCosmo talk loop ready.")
    print("Press ENTER to record. Ctrl+C to quit.\n")

    turn = 0
    try:
        while True:
            input("▶ Press ENTER to speak... ")
            turn += 1
            print(f"🎙️  Recording {args.secs:.1f}s...")
            record_wav(wav_in, device=args.mic_device, secs=args.secs)

            t0 = time.time()
            print("📡 Sending to server...")
            post_converse_audio(
                server=args.server,
                wav_in=wav_in,
                wav_out=wav_out,
                session_id=args.session_id,
                voice_id=args.voice_id,
            )
            dt = (time.time() - t0) * 1000.0
            print(f"🔊 Playing reply (round trip ~{dt:.0f} ms)...")
            play_wav(wav_out, playback_device=args.play_device)
            print("")
    except KeyboardInterrupt:
        print("\nBye 👋")
        return 0
    except Exception as e:
        print(f"\nERROR: {e}\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
