#!/usr/bin/env python3
import argparse
import collections
import subprocess
import time
import wave
from pathlib import Path

import requests
import webrtcvad


def write_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 16000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def transcribe(server: str, wav_path: Path) -> str:
    url = server.rstrip("/") + "/transcribe"
    with wav_path.open("rb") as f:
        files = {"audio": (wav_path.name, f, "audio/wav")}
        r = requests.post(url, files=files, timeout=(5, 120))
    r.raise_for_status()
    return (r.json().get("transcript") or "").strip()


def converse_text_audio(server: str, text: str, out_wav: Path, session_id: str, voice_id: str):
    url = server.rstrip("/") + "/converse_text_audio"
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
    w = wake_word.lower().strip()

    if w not in t:
        return None

    # take everything after first occurrence of wake word
    parts = t.split(w, 1)
    after = parts[1].strip(" ,.!?:;")
    return after if after else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="http://<windows-ip>:8000")
    ap.add_argument("--mic-device", default="plughw:3,0", help="arecord device (from arecord -l)")
    ap.add_argument("--play-device", default=None, help="optional aplay device")
    ap.add_argument("--session-id", default="default")
    ap.add_argument("--voice-id", default="zira")
    ap.add_argument("--wake-word", default="cosmo")
    ap.add_argument("--sr", type=int, default=16000)

    # VAD tuning
    ap.add_argument("--vad-mode", type=int, default=2, help="0-3 (3 most aggressive)")
    ap.add_argument("--frame-ms", type=int, default=30, choices=[10, 20, 30])
    ap.add_argument("--pre-roll-ms", type=int, default=300, help="keep a bit of audio before speech triggers")
    ap.add_argument("--start-speech-ms", type=int, default=120, help="speech needed to trigger recording")
    ap.add_argument("--end-silence-ms", type=int, default=800, help="silence needed to stop recording")
    ap.add_argument("--cooldown-ms", type=int, default=250, help="pause after playback to avoid self-trigger")
    args = ap.parse_args()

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
                        txt = transcribe(args.server, seg_wav)
                    except Exception as e:
                        print(f"[STT error] {e}")
                        collecting = False
                        speech_run = 0
                        continue

                    if txt:
                        cmd = extract_command_after_wake(txt, args.wake_word)
                        if cmd is None:
                            # no wake word, ignore
                            pass
                        else:
                            if cmd == "":
                                # woke up but no command; prompt user to speak again
                                print("🟡 Wake word heard. Say your command after 'Cosmo'.")
                            else:
                                print(f"🗣️  Command: {cmd}")
                                try:
                                    converse_text_audio(
                                        args.server, cmd, reply_wav, session_id=args.session_id, voice_id=args.voice_id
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
