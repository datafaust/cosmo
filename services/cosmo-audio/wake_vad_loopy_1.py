
# #!/usr/bin/env python3
# """
# cosmo-audio (v2) — server-controlled voice

# - Wake + VAD loop (arecord + webrtcvad) -> /transcribe -> /converse_text_audio -> play
# - ALSO subscribes to MQTT:
#     - cosmo/audio/greet -> calls /greet_tts (server picks template + voice) -> play
#     - cosmo/audio/speech_say -> calls /tts (text->wav; server picks voice) -> play
# - Mutes wake/VAD while playing audio to avoid self-trigger.

# Key change:
# - We DO NOT send voice_id by default.
# - If you pass --voice-id or set VOICE_ID, it will be sent (explicit override).
# """

# import argparse
# import collections
# import os
# import subprocess
# import time
# import wave
# import json
# from pathlib import Path
# from typing import Optional

# import requests
# import webrtcvad
# import paho.mqtt.client as mqtt
# from dotenv import load_dotenv


# # ---------------- env helpers ----------------
# def _load_env():
#     for fn in ("config.env", ".env"):
#         if os.path.exists(fn):
#             load_dotenv(fn, override=False)


# def _env(name: str, default: str = "") -> str:
#     return (os.getenv(name, default) or "").strip()


# def _env_int(name: str, default: int) -> int:
#     v = _env(name, "")
#     if not v:
#         return default
#     try:
#         return int(v)
#     except ValueError:
#         return default


# def _none_if_empty(s: Optional[str]) -> Optional[str]:
#     s = (s or "").strip()
#     return s if s else None


# # ---------------- wav helpers ----------------
# def write_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 16000):
#     with wave.open(str(path), "wb") as wf:
#         wf.setnchannels(1)
#         wf.setsampwidth(2)
#         wf.setframerate(sample_rate)
#         wf.writeframes(pcm_bytes)


# def wav_duration_seconds(path: Path) -> float:
#     try:
#         with wave.open(str(path), "rb") as wf:
#             frames = wf.getnframes()
#             sr = wf.getframerate()
#             return frames / float(sr or 16000)
#     except Exception:
#         return 0.0


# # ---------------- server calls ----------------
# def transcribe(server: str, wav_path: Path, transcribe_path: str) -> str:
#     url = server.rstrip("/") + transcribe_path
#     with wav_path.open("rb") as f:
#         files = {"audio": (wav_path.name, f, "audio/wav")}
#         r = requests.post(url, files=files, timeout=(5, 120))
#     r.raise_for_status()
#     return (r.json().get("transcript") or "").strip()


# def converse_text_audio(
#     server: str,
#     text: str,
#     out_wav: Path,
#     session_id: str,
#     voice_id: Optional[str],
#     converse_path: str,
# ):
#     url = server.rstrip("/") + converse_path

#     data = {"text": text, "session_id": session_id}
#     # Only send voice_id if explicitly set (otherwise server default wins)
#     if voice_id:
#         data["voice_id"] = voice_id

#     with requests.post(url, data=data, stream=True, timeout=(5, 180)) as r:
#         if r.status_code != 200:
#             raise RuntimeError(f"{r.status_code}: {r.text}")
#         with out_wav.open("wb") as f:
#             for chunk in r.iter_content(chunk_size=64 * 1024):
#                 if chunk:
#                     f.write(chunk)


# def tts_text(server: str, text: str, out_wav: Path, voice_id: Optional[str], tts_path: str):
#     url = server.rstrip("/") + tts_path

#     data = {"text": text}
#     if voice_id:
#         data["voice_id"] = voice_id

#     with requests.post(url, data=data, stream=True, timeout=(5, 60)) as r:
#         if r.status_code != 200:
#             raise RuntimeError(f"{r.status_code}: {r.text}")
#         out_wav.write_bytes(r.content)


# def greet_tts(server: str, name: str, out_wav: Path, voice_id: Optional[str], greet_path: str):
#     url = server.rstrip("/") + greet_path

#     data = {"name": name}
#     if voice_id:
#         data["voice_id"] = voice_id

#     with requests.post(url, data=data, stream=True, timeout=(5, 60)) as r:
#         if r.status_code != 200:
#             raise RuntimeError(f"{r.status_code}: {r.text}")
#         out_wav.write_bytes(r.content)


# # ---------------- audio playback ----------------
# def aplay(path: Path, device: Optional[str] = None):
#     cmd = ["aplay"]
#     if device:
#         cmd += ["-D", device]
#     cmd += [str(path)]
#     subprocess.run(cmd, check=True)


# # ---------------- wake parsing ----------------
# def normalize(text: str) -> str:
#     return " ".join((text or "").strip().lower().split())


# def extract_command_after_wake(transcript: str, wake_word: str) -> Optional[str]:
#     t = normalize(transcript)
#     w = (wake_word or "").lower().strip()

#     if not w:
#         return t

#     if w not in t:
#         return None

#     after = t.split(w, 1)[1].strip(" ,.!?:;")
#     return after if after else ""


# # ---------------- main ----------------
# def build_arg_parser() -> argparse.ArgumentParser:
#     _load_env()
#     ap = argparse.ArgumentParser()

#     # server + endpoints
#     ap.add_argument("--server", default=_env("LLM_SERVER_URL", ""),
#                     help="Base URL (defaults to LLM_SERVER_URL)")
#     ap.add_argument("--transcribe-path", default=_env("LLM_TRANSCRIBE_PATH", "/transcribe"))
#     ap.add_argument("--converse-path", default=_env("LLM_CONVERSE_TEXT_AUDIO_PATH", "/converse_text_audio"))
#     ap.add_argument("--greet-path", default=_env("LLM_GREET_TTS_PATH", "/greet_tts"))
#     ap.add_argument("--tts-path", default=_env("LLM_TTS_PATH", "/tts"))

#     # devices
#     ap.add_argument("--mic-device", default=_env("MIC_DEVICE", _env("AUDIO_INPUT_DEVICE", "plughw:3,0")))
#     ap.add_argument("--play-device", default=_env("PLAY_DEVICE", _env("AUDIO_OUTPUT_DEVICE", "")) or None)

#     # voice/session/wake
#     ap.add_argument("--session-id", default=_env("SESSION_ID", "default"))
#     # IMPORTANT: default is None so server chooses voice. Set VOICE_ID or --voice-id only if you want to override.
#     ap.add_argument("--voice-id", default=_none_if_empty(_env("VOICE_ID", "")),
#                     help="Optional voice override (omit to let server choose default voice)")
#     ap.add_argument("--wake-word", default=_env("WAKE_WORD", _env("WAKE_PHRASE", "cosmo")))
#     ap.add_argument("--sr", type=int, default=_env_int("SR", _env_int("SAMPLE_RATE", 16000)))

#     # VAD
#     ap.add_argument("--vad-mode", type=int, default=_env_int("VAD_MODE", _env_int("VAD_AGGRESSIVENESS", 2)))
#     ap.add_argument("--frame-ms", type=int, default=_env_int("FRAME_MS", 20), choices=[10, 20, 30])
#     ap.add_argument("--pre-roll-ms", type=int, default=_env_int("PRE_ROLL_MS", 300))
#     ap.add_argument("--start-speech-ms", type=int, default=_env_int("START_SPEECH_MS", 80))
#     ap.add_argument("--end-silence-ms", type=int, default=_env_int("END_SILENCE_MS", 400))
#     ap.add_argument("--cooldown-ms", type=int, default=_env_int("COOLDOWN_MS", 250))

#     # MQTT
#     ap.add_argument("--mqtt-host", default=_env("MQTT_HOST", "127.0.0.1"))
#     ap.add_argument("--mqtt-port", type=int, default=_env_int("MQTT_PORT", 1883))
#     ap.add_argument("--mqtt-topic-greet", default=_env("MQTT_TOPIC_GREET", "cosmo/audio/greet"))
#     ap.add_argument("--mqtt-topic-say", default=_env("MQTT_TOPIC_SPEECH_SAY", "cosmo/audio/speech_say"))

#     return ap


# def main():
#     ap = build_arg_parser()
#     args = ap.parse_args()

#     if not args.server:
#         ap.error("Missing server. Set --server or define LLM_SERVER_URL in config.env")

#     # Normalize voice_id: None means "server decides"
#     args.voice_id = _none_if_empty(args.voice_id)

#     # shared mute window (timestamp until which wake/VAD ignores speech)
#     mute_until = 0.0

#     def set_mute_for_playback(wav_path: Path):
#         nonlocal mute_until
#         dur = wav_duration_seconds(wav_path)
#         mute_until = time.time() + dur + (args.cooldown_ms / 1000.0)

#     # ----- MQTT speaker -----
#     def on_connect(client, userdata, flags, reason_code, properties=None):
#         print(f"[audio] MQTT connected reason_code={reason_code}")
#         client.subscribe(args.mqtt_topic_greet, qos=0)
#         client.subscribe(args.mqtt_topic_say, qos=0)

#     def on_message(client, userdata, msg):
#         nonlocal mute_until
#         try:
#             payload = json.loads(msg.payload.decode("utf-8"))
#         except Exception:
#             print(f"[audio] Bad JSON on {msg.topic}: {msg.payload[:120]!r}")
#             return

#         try:
#             work = Path("/tmp/cosmo")
#             work.mkdir(parents=True, exist_ok=True)
#             wav_out = work / "mqtt_reply.wav"

#             # NOTE: We intentionally ignore payload["voice_id"] so voice is server-controlled.
#             # If you want to allow overrides, set VOICE_ID / --voice-id on the Pi.

#             if msg.topic == args.mqtt_topic_greet:
#                 name = (payload.get("name") or "").strip()
#                 if not name:
#                     return
#                 print(f"[audio] RX greet name={name!r}")
#                 greet_tts(args.server, name=name, out_wav=wav_out, voice_id=args.voice_id, greet_path=args.greet_path)
#                 set_mute_for_playback(wav_out)
#                 aplay(wav_out, device=args.play_device)

#             elif msg.topic == args.mqtt_topic_say:
#                 text = (payload.get("text") or "").strip()
#                 if not text:
#                     return
#                 print(f"[audio] RX say text={text!r}")
#                 tts_text(args.server, text=text, out_wav=wav_out, voice_id=args.voice_id, tts_path=args.tts_path)
#                 set_mute_for_playback(wav_out)
#                 aplay(wav_out, device=args.play_device)

#         except Exception as e:
#             print(f"[audio] MQTT speak error: {e}")

#     mqttc = mqtt.Client()
#     mqttc.on_connect = on_connect
#     mqttc.on_message = on_message
#     print(f"[audio] connecting MQTT {args.mqtt_host}:{args.mqtt_port}")
#     mqttc.connect(args.mqtt_host, args.mqtt_port, keepalive=60)
#     mqttc.loop_start()

#     # ----- Wake/VAD loop -----
#     vad = webrtcvad.Vad(args.vad_mode)
#     bytes_per_sample = 2
#     frame_bytes = int(args.sr * (args.frame_ms / 1000.0) * bytes_per_sample)

#     pre_roll_frames = max(1, args.pre_roll_ms // args.frame_ms)
#     start_needed = max(1, args.start_speech_ms // args.frame_ms)
#     end_needed = max(1, args.end_silence_ms // args.frame_ms)

#     work = Path("/tmp/cosmo")
#     work.mkdir(parents=True, exist_ok=True)
#     seg_wav = work / "seg.wav"
#     reply_wav = work / "reply.wav"

#     print("\nCosmo wake+VAD+MQTT audio manager running.")
#     print(f"Server: {args.server}")
#     print(f"Wake word: '{args.wake_word}'")
#     print(f"MQTT greet topic: {args.mqtt_topic_greet}")
#     print("Speak naturally: 'Cosmo ...' then your command.\n")

#     arec = subprocess.Popen(
#         ["arecord", "-D", args.mic_device, "-f", "S16_LE", "-r", str(args.sr), "-c", "1", "-t", "raw"],
#         stdout=subprocess.PIPE,
#         stderr=subprocess.DEVNULL,
#         bufsize=0,
#     )
#     assert arec.stdout is not None

#     ring = collections.deque(maxlen=pre_roll_frames)
#     collecting = False
#     speech_run = 0
#     silence_run = 0
#     chunk = bytearray()

#     try:
#         while True:
#             frame = arec.stdout.read(frame_bytes)
#             if not frame or len(frame) < frame_bytes:
#                 time.sleep(0.01)
#                 continue

#             # If we're in "mute window" (playing TTS), ignore wake/VAD decisions
#             if time.time() < mute_until:
#                 ring.clear()
#                 collecting = False
#                 speech_run = 0
#                 silence_run = 0
#                 chunk = bytearray()
#                 continue

#             is_speech = vad.is_speech(frame, args.sr)

#             if not collecting:
#                 ring.append(frame)
#                 speech_run = speech_run + 1 if is_speech else 0

#                 if speech_run >= start_needed:
#                     collecting = True
#                     chunk = bytearray().join(ring)
#                     chunk += frame
#                     ring.clear()
#                     silence_run = 0
#             else:
#                 chunk += frame
#                 silence_run = 0 if is_speech else (silence_run + 1)

#                 if silence_run >= end_needed:
#                     write_wav(seg_wav, bytes(chunk), sample_rate=args.sr)

#                     try:
#                         txt = transcribe(args.server, seg_wav, transcribe_path=args.transcribe_path)
#                     except Exception as e:
#                         print(f"[STT error] {e}")
#                         collecting = False
#                         speech_run = 0
#                         silence_run = 0
#                         chunk = bytearray()
#                         continue

#                     if txt:
#                         cmd = extract_command_after_wake(txt, args.wake_word)
#                         if cmd is not None and cmd != "":
#                             print(f"🗣️  Command: {cmd}")
#                             try:
#                                 converse_text_audio(
#                                     args.server,
#                                     cmd,
#                                     reply_wav,
#                                     session_id=args.session_id,
#                                     voice_id=args.voice_id,  # None => server decides
#                                     converse_path=args.converse_path,
#                                 )
#                                 set_mute_for_playback(reply_wav)
#                                 aplay(reply_wav, device=args.play_device)
#                             except Exception as e:
#                                 print(f"[Converse error] {e}")

#                     collecting = False
#                     speech_run = 0
#                     silence_run = 0
#                     chunk = bytearray()

#     except KeyboardInterrupt:
#         print("\nBye 👋")
#     finally:
#         try:
#             mqttc.loop_stop()
#         except Exception:
#             pass
#         try:
#             arec.terminate()
#         except Exception:
#             pass


# if __name__ == "__main__":
#     main()
