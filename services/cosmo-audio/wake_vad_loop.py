#!/usr/bin/env python3
"""
cosmo-audio (v2+) — server-controlled voice + diagnostics + optional LLM streaming

Fixes in this version:
- CONFIRMS + gracefully handles server-side streaming disabled:
    {"detail":"Streaming is disabled (ENABLE_AUDIO_STREAMING=false)"}
  * In --text stream mode: prints a clear message and falls back to full mode.
  * In wake/VAD stream mode: prints a clear message and falls back to full mode.
- Fixes a subtle bug where cooldown was effectively doubled after streaming.
- Adds best-effort parsing of {"detail": "..."} error bodies for nicer logs.
"""

import argparse
import collections
import os
import subprocess
import time
import wave
import json
import threading
import queue
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import requests
import webrtcvad
import paho.mqtt.client as mqtt
from dotenv import load_dotenv


# ---------------- errors + helpers ----------------
class StreamingDisabledError(RuntimeError):
    """Raised when server-side audio streaming is disabled."""
    pass


def _extract_error_detail(body_text: str) -> str:
    """
    Best-effort parse for {"detail": "..."} error bodies.
    Returns a readable string even if the body isn't JSON.
    """
    try:
        j = json.loads(body_text or "")
        if isinstance(j, dict) and "detail" in j:
            return str(j["detail"])
    except Exception:
        pass
    return (body_text or "").strip()


def _is_streaming_disabled_detail(detail: str) -> bool:
    d = (detail or "")
    return ("Streaming is disabled" in d) or ("ENABLE_AUDIO_STREAMING=false" in d)


# ---------------- env helpers ----------------
def _load_env():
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


def _none_if_empty(s: Optional[str]) -> Optional[str]:
    s = (s or "").strip()
    return s if s else None


# ---------------- wav helpers ----------------
def write_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 16000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def wav_duration_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            return frames / float(sr or 16000)
    except Exception:
        return 0.0


# ---------------- audio playback ----------------
def aplay(path: Path, device: Optional[str] = None):
    cmd = ["aplay"]
    if device:
        cmd += ["-D", device]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)


# ---------------- wake parsing ----------------
def normalize(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def extract_command_after_wake(transcript: str, wake_word: str) -> Optional[str]:
    t = normalize(transcript)
    w = (wake_word or "").lower().strip()
    if not w:
        return t
    if w not in t:
        return None
    after = t.split(w, 1)[1].strip(" ,.!?:;")
    return after if after else ""


# ---------------- server calls (with optional stats) ----------------
def transcribe(
    server: str,
    wav_path: Path,
    transcribe_path: str,
    *,
    sess: requests.Session,
    stats: bool,
) -> Tuple[str, Dict[str, Any]]:
    """
    Returns (transcript, meta)
    meta may include timings_ms if server returns them.
    """
    url = server.rstrip("/") + transcribe_path
    t0 = time.perf_counter()
    with wav_path.open("rb") as f:
        files = {"audio": (wav_path.name, f, "audio/wav")}
        r = sess.post(url, files=files, timeout=(5, 120))
    dt = time.perf_counter() - t0
    r.raise_for_status()
    j = r.json()
    transcript = (j.get("transcript") or "").strip()
    meta = {"http_sec": dt}
    if isinstance(j.get("timings_ms"), dict):
        meta["timings_ms"] = j["timings_ms"]
    return transcript, meta


def converse_text_audio_full(
    server: str,
    text: str,
    out_wav: Path,
    session_id: str,
    voice_id: Optional[str],
    converse_path: str,
    *,
    sess: requests.Session,
    stats: bool,
) -> Dict[str, Any]:
    """
    Calls /converse_text_audio and writes a single WAV to disk.

    Stats returned:
      - http_headers_sec
      - first_byte_sec
      - download_sec
      - bytes
      - req_id (if header present)
    """
    url = server.rstrip("/") + converse_path
    data = {"text": text, "session_id": session_id}
    if voice_id:
        data["voice_id"] = voice_id

    t0 = time.perf_counter()
    first_byte_sec = None
    total_bytes = 0
    req_id = None

    with sess.post(url, data=data, stream=True, timeout=(5, 180)) as r:
        if r.status_code != 200:
            detail = _extract_error_detail(r.text)
            raise RuntimeError(f"{r.status_code}: {detail}")
        req_id = r.headers.get("X-Req-Id") or r.headers.get("x-req-id")

        headers_sec = time.perf_counter() - t0

        with out_wav.open("wb") as f:
            for chunk in r.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                if first_byte_sec is None:
                    first_byte_sec = time.perf_counter() - t0
                f.write(chunk)
                total_bytes += len(chunk)

    total_sec = time.perf_counter() - t0

    return {
        "mode": "full",
        "req_id": req_id,
        "http_headers_sec": headers_sec,
        "first_byte_sec": first_byte_sec,
        "download_sec": total_sec,
        "bytes": total_bytes,
    }


def tts_text(
    server: str,
    text: str,
    voice_id: Optional[str],
    tts_path: str,
    *,
    sess: requests.Session,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Calls /tts and returns (wav_bytes, meta).
    meta includes:
      - http_headers_sec
      - first_body_sec
      - body_sec
      - total_sec
      - bytes
    """
    url = server.rstrip("/") + tts_path
    data = {"text": text}
    if voice_id:
        data["voice_id"] = voice_id

    t0 = time.perf_counter()
    first_body_sec = None
    total_bytes = 0
    body_start = None

    with sess.post(url, data=data, stream=True, timeout=(5, 60)) as r:
        if r.status_code != 200:
            detail = _extract_error_detail(r.text)
            raise RuntimeError(f"{r.status_code}: {detail}")

        headers_sec = time.perf_counter() - t0

        chunks: List[bytes] = []
        for chunk in r.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            if first_body_sec is None:
                first_body_sec = time.perf_counter() - t0
                body_start = time.perf_counter()
            chunks.append(chunk)
            total_bytes += len(chunk)

    total_sec = time.perf_counter() - t0
    body_sec = (time.perf_counter() - body_start) if body_start else 0.0

    return b"".join(chunks), {
        "http_headers_sec": headers_sec,
        "first_body_sec": first_body_sec,
        "body_sec": body_sec,
        "total_sec": total_sec,
        "bytes": total_bytes,
    }


def converse_text_stream_prefetch(
    server: str,
    text: str,
    session_id: str,
    stream_path: str,
    tts_path: str,
    voice_id: Optional[str],
    play_device: Optional[str],
    work_dir: Path,
    *,
    stats: bool,
) -> Dict[str, Any]:
    """
    Streaming mode:
      - POST /converse_text_stream (NDJSON) -> receives chunk text
      - For each chunk: call /tts (WAV) -> play
      - Option A: prefetch next chunk TTS while current chunk plays
    """
    stream_url = server.rstrip("/") + stream_path
    tts_url = server.rstrip("/") + tts_path  # for stats output only

    sess_stream = requests.Session()
    sess_tts = requests.Session()

    t_start = time.perf_counter()
    msg_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=300)
    stop_evt = threading.Event()

    def reader():
        try:
            with sess_stream.post(
                stream_url,
                data={"text": text, "session_id": session_id},
                stream=True,
                timeout=(5, 180),
            ) as r:
                if r.status_code != 200:
                    detail = _extract_error_detail(r.text)
                    if _is_streaming_disabled_detail(detail):
                        msg_q.put(
                            {
                                "type": "stream_disabled",
                                "status": r.status_code,
                                "detail": detail,
                                "text": r.text,
                            }
                        )
                    else:
                        msg_q.put(
                            {
                                "type": "error",
                                "status": r.status_code,
                                "detail": detail,
                                "text": r.text,
                            }
                        )
                    return

                for raw in r.iter_lines(decode_unicode=True):
                    if stop_evt.is_set():
                        return
                    if not raw:
                        continue
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        msg_q.put({"type": "warn", "text": f"bad json: {raw[:200]!r}"})
                        continue
                    msg_q.put(msg)
                    if msg.get("type") == "done":
                        return
        except Exception as e:
            msg_q.put({"type": "error", "status": None, "detail": str(e), "text": str(e)})

    threading.Thread(target=reader, daemon=True).start()

    meta: Dict[str, Any] = {}
    first_meta_at = None
    first_chunk_text_at = None
    first_audio_ready_at = None
    first_play_at = None

    total_tts_sec = 0.0
    total_play_sec = 0.0
    total_wav_bytes = 0

    def get_next_event() -> Dict[str, Any]:
        while True:
            msg = msg_q.get()
            mtype = msg.get("type")
            if mtype == "warn":
                if stats:
                    print(f"[audio] warn: {msg.get('text')}")
                continue
            return msg

    # wait for meta or chunk
    msg = get_next_event()
    if msg.get("type") == "stream_disabled":
        raise StreamingDisabledError(msg.get("detail") or "Streaming is disabled server-side")
    if msg.get("type") == "error":
        raise RuntimeError(f"stream error: {msg}")
    if msg.get("type") == "meta":
        first_meta_at = time.perf_counter()
        meta = msg
        msg = get_next_event()

    if msg.get("type") == "stream_disabled":
        raise StreamingDisabledError(msg.get("detail") or "Streaming is disabled server-side")
    if msg.get("type") == "error":
        raise RuntimeError(f"stream error: {msg}")
    if msg.get("type") == "done":
        return {"mode": "stream", "note": "done with no chunks", "meta": meta, "stream_url": stream_url, "tts_url": tts_url}

    if msg.get("type") != "chunk":
        raise RuntimeError(f"unexpected msg: {msg}")

    first_chunk_text_at = time.perf_counter()
    i0 = int(msg.get("i", 0))
    t0_text = (msg.get("text") or "").strip()

    from concurrent.futures import ThreadPoolExecutor

    def tts_fetch(i: int, chunk_text: str) -> Tuple[int, str, bytes, Dict[str, Any]]:
        wav, tmeta = tts_text(server, chunk_text, voice_id, tts_path, sess=sess_tts)
        return i, chunk_text, wav, tmeta

    executor = ThreadPoolExecutor(max_workers=1)
    next_future = executor.submit(tts_fetch, i0, t0_text)

    try:
        while True:
            i, chunk_text, wav_bytes, tmeta = next_future.result()
            total_tts_sec += float(tmeta.get("total_sec") or 0.0)
            total_wav_bytes += len(wav_bytes)

            wav_path = work_dir / f"reply_chunk_{i:03d}.wav"
            wav_path.write_bytes(wav_bytes)

            if first_audio_ready_at is None:
                first_audio_ready_at = time.perf_counter()

            # grab next msg BEFORE playing current
            nxt = get_next_event()
            if nxt.get("type") == "stream_disabled":
                raise StreamingDisabledError(nxt.get("detail") or "Streaming is disabled server-side")
            if nxt.get("type") == "error":
                raise RuntimeError(f"stream error: {nxt}")

            # Schedule next TTS if there is a next chunk
            if nxt.get("type") == "chunk":
                i_next = int(nxt.get("i", 0))
                text_next = (nxt.get("text") or "").strip()
                next_future = executor.submit(tts_fetch, i_next, text_next)
            elif nxt.get("type") == "done":
                next_future = None
            else:
                raise RuntimeError(f"unexpected msg: {nxt}")

            if stats:
                print(
                    f"[audio] stream chunk {i} chars={len(chunk_text)} "
                    f"tts={tmeta.get('total_sec', 0):.2f}s bytes={len(wav_bytes)}"
                )

            if first_play_at is None:
                first_play_at = time.perf_counter()

            t_play0 = time.perf_counter()
            aplay(wav_path, device=play_device)
            total_play_sec += (time.perf_counter() - t_play0)

            if next_future is None:
                break

    finally:
        stop_evt.set()
        try:
            executor.shutdown(wait=False)
        except Exception:
            pass
        try:
            sess_stream.close()
        except Exception:
            pass
        try:
            sess_tts.close()
        except Exception:
            pass

    total_sec = time.perf_counter() - t_start

    return {
        "mode": "stream",
        "total_sec": total_sec,
        "time_to_meta_sec": (first_meta_at - t_start) if first_meta_at else None,
        "time_to_first_chunk_text_sec": (first_chunk_text_at - t_start) if first_chunk_text_at else None,
        "time_to_first_audio_ready_sec": (first_audio_ready_at - t_start) if first_audio_ready_at else None,
        "time_to_first_play_sec": (first_play_at - t_start) if first_play_at else None,
        "total_tts_sec": total_tts_sec,
        "total_play_sec": total_play_sec,
        "total_wav_bytes": total_wav_bytes,
        "meta": meta,
        "tts_url": tts_url,
        "stream_url": stream_url,
    }


# ---------------- args ----------------
def build_arg_parser() -> argparse.ArgumentParser:
    _load_env()
    ap = argparse.ArgumentParser()

    # server + endpoints
    ap.add_argument("--server", default=_env("LLM_SERVER_URL", ""), help="Base URL (defaults to LLM_SERVER_URL)")
    ap.add_argument("--transcribe-path", default=_env("LLM_TRANSCRIBE_PATH", "/transcribe"))
    ap.add_argument("--converse-path", default=_env("LLM_CONVERSE_TEXT_AUDIO_PATH", "/converse_text_audio"))
    ap.add_argument("--stream-path", default=_env("LLM_CONVERSE_TEXT_STREAM_PATH", "/converse_text_stream"))
    ap.add_argument("--greet-path", default=_env("LLM_GREET_TTS_PATH", "/greet_tts"))
    ap.add_argument("--tts-path", default=_env("LLM_TTS_PATH", "/tts"))

    # devices
    ap.add_argument("--mic-device", default=_env("MIC_DEVICE", _env("AUDIO_INPUT_DEVICE", "plughw:3,0")))
    ap.add_argument("--play-device", default=_env("PLAY_DEVICE", _env("AUDIO_OUTPUT_DEVICE", "")) or None)

    # voice/session/wake
    ap.add_argument("--session-id", default=_env("SESSION_ID", "default"))
    ap.add_argument(
        "--voice-id",
        default=_none_if_empty(_env("VOICE_ID", "")),
        help="Optional voice override (omit to let server choose default voice)",
    )
    ap.add_argument("--wake-word", default=_env("WAKE_WORD", _env("WAKE_PHRASE", "cosmo")))
    ap.add_argument("--sr", type=int, default=_env_int("SR", _env_int("SAMPLE_RATE", 16000)))

    # VAD
    ap.add_argument("--vad-mode", type=int, default=_env_int("VAD_MODE", _env_int("VAD_AGGRESSIVENESS", 2)))
    ap.add_argument("--frame-ms", type=int, default=_env_int("FRAME_MS", 20), choices=[10, 20, 30])
    ap.add_argument("--pre-roll-ms", type=int, default=_env_int("PRE_ROLL_MS", 300))
    ap.add_argument("--start-speech-ms", type=int, default=_env_int("START_SPEECH_MS", 80))
    ap.add_argument("--end-silence-ms", type=int, default=_env_int("END_SILENCE_MS", 400))
    ap.add_argument("--cooldown-ms", type=int, default=_env_int("COOLDOWN_MS", 250))

    # MQTT
    ap.add_argument("--mqtt-host", default=_env("MQTT_HOST", "127.0.0.1"))
    ap.add_argument("--mqtt-port", type=int, default=_env_int("MQTT_PORT", 1883))
    ap.add_argument("--mqtt-topic-greet", default=_env("MQTT_TOPIC_GREET", "cosmo/audio/greet"))
    ap.add_argument("--mqtt-topic-say", default=_env("MQTT_TOPIC_SPEECH_SAY", "cosmo/audio/speech_say"))

    # Diagnostics + benchmarking
    ap.add_argument(
        "--stats",
        action="store_true",
        default=_env("AUDIO_STATS", "false").lower() in ("1", "true", "yes", "on"),
        help="Print per-turn summary timings",
    )
    ap.add_argument("--text", default="", help="One-shot: send text directly (bypass mic/VAD). Plays reply then exits.")
    ap.add_argument(
        "--converse-mode",
        choices=["full", "stream"],
        default=_env("CONVERSE_MODE", "full") or "full",
        help="full=/converse_text_audio, stream=/converse_text_stream + /tts per chunk",
    )

    return ap


def print_stats(title: str, d: Dict[str, Any]):
    print("\n========== STATS ==========")
    print(f"[audio] {title}")
    for k, v in d.items():
        if isinstance(v, float):
            print(f"[audio] {k}: {v:.3f}")
        else:
            print(f"[audio] {k}: {v}")
    print("===========================\n")


def main():
    ap = build_arg_parser()
    args = ap.parse_args()

    if not args.server:
        ap.error("Missing server. Set --server or define LLM_SERVER_URL in config.env")

    args.voice_id = _none_if_empty(args.voice_id)

    work = Path("/tmp/cosmo")
    work.mkdir(parents=True, exist_ok=True)

    # One-shot benchmark mode (like stream_test.py)
    if (args.text or "").strip():
        q = (args.text or "").strip()
        sess = requests.Session()

        if args.converse_mode == "stream":
            try:
                t0 = time.perf_counter()
                out = converse_text_stream_prefetch(
                    args.server,
                    q,
                    session_id=args.session_id,
                    stream_path=args.stream_path,
                    tts_path=args.tts_path,
                    voice_id=args.voice_id,
                    play_device=args.play_device,
                    work_dir=work,
                    stats=args.stats,
                )
                if args.stats:
                    out2 = dict(out)
                    out2["wall_sec"] = time.perf_counter() - t0
                    meta = out.get("meta") or {}
                    if isinstance(meta, dict):
                        for key in ("req_id", "llm_ms", "first_token_ms", "num_chunks"):
                            if key in meta:
                                out2[f"meta_{key}"] = meta.get(key)
                    print_stats("one-shot stream", out2)

            except StreamingDisabledError as e:
                # Graceful: clear message + fallback to full
                print(f"[audio] Streaming could not be completed: {e}")
                print("[audio] Server-side streaming is disabled.")
                print("[audio] Enable ENABLE_AUDIO_STREAMING=true on the server, or use --converse-mode full.")
                print("[audio] Falling back to full mode now...")

                reply_wav = work / "reply_full.wav"
                t0 = time.perf_counter()
                meta = converse_text_audio_full(
                    args.server,
                    q,
                    reply_wav,
                    session_id=args.session_id,
                    voice_id=args.voice_id,
                    converse_path=args.converse_path,
                    sess=sess,
                    stats=args.stats,
                )
                dl_wall = time.perf_counter() - t0
                t_play0 = time.perf_counter()
                aplay(reply_wav, device=args.play_device)
                t_play = time.perf_counter() - t_play0

                if args.stats:
                    meta2 = dict(meta)
                    meta2["download_wall_sec"] = dl_wall
                    meta2["play_sec"] = t_play
                    meta2["wav_dur_sec"] = wav_duration_seconds(reply_wav)
                    meta2["time_to_first_audio_sec_est"] = meta.get("download_sec")
                    print_stats("one-shot full (fallback)", meta2)

            return

        # one-shot full
        reply_wav = work / "reply_full.wav"
        t0 = time.perf_counter()
        meta = converse_text_audio_full(
            args.server,
            q,
            reply_wav,
            session_id=args.session_id,
            voice_id=args.voice_id,
            converse_path=args.converse_path,
            sess=sess,
            stats=args.stats,
        )
        t_dl = time.perf_counter() - t0
        t_play0 = time.perf_counter()
        aplay(reply_wav, device=args.play_device)
        t_play = time.perf_counter() - t_play0

        if args.stats:
            meta2 = dict(meta)
            meta2["download_wall_sec"] = t_dl
            meta2["play_sec"] = t_play
            meta2["wav_dur_sec"] = wav_duration_seconds(reply_wav)
            meta2["time_to_first_audio_sec_est"] = meta.get("download_sec")
            print_stats("one-shot full", meta2)

        return

    # shared mute window (timestamp until which wake/VAD ignores speech)
    mute_until = 0.0

    def set_mute_for_seconds(sec: float, *, include_cooldown: bool = True):
        nonlocal mute_until
        extra = (args.cooldown_ms / 1000.0) if include_cooldown else 0.0
        mute_until = time.time() + float(sec) + extra

    def set_mute_for_playback(wav_path: Path):
        dur = wav_duration_seconds(wav_path)
        set_mute_for_seconds(dur, include_cooldown=True)

    # ----- MQTT speaker -----
    sess_mqtt = requests.Session()

    def greet_tts(server: str, name: str, out_wav: Path, voice_id: Optional[str], greet_path: str):
        url = server.rstrip("/") + greet_path
        data = {"name": name}
        if voice_id:
            data["voice_id"] = voice_id
        with sess_mqtt.post(url, data=data, stream=True, timeout=(5, 60)) as r:
            if r.status_code != 200:
                detail = _extract_error_detail(r.text)
                raise RuntimeError(f"{r.status_code}: {detail}")
            out_wav.write_bytes(r.content)

    def tts_say(server: str, text: str, out_wav: Path, voice_id: Optional[str], tts_path: str):
        url = server.rstrip("/") + tts_path
        data = {"text": text}
        if voice_id:
            data["voice_id"] = voice_id
        with sess_mqtt.post(url, data=data, stream=True, timeout=(5, 60)) as r:
            if r.status_code != 200:
                detail = _extract_error_detail(r.text)
                raise RuntimeError(f"{r.status_code}: {detail}")
            out_wav.write_bytes(r.content)

    def on_connect(client, userdata, flags, reason_code, properties=None):
        print(f"[audio] MQTT connected reason_code={reason_code}")
        client.subscribe(args.mqtt_topic_greet, qos=0)
        client.subscribe(args.mqtt_topic_say, qos=0)

    def on_message(client, userdata, msg):
        nonlocal mute_until
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            print(f"[audio] Bad JSON on {msg.topic}: {msg.payload[:120]!r}")
            return

        try:
            wav_out = work / "mqtt_reply.wav"

            if msg.topic == args.mqtt_topic_greet:
                name = (payload.get("name") or "").strip()
                if not name:
                    return
                print(f"[audio] RX greet name={name!r}")
                greet_tts(args.server, name=name, out_wav=wav_out, voice_id=args.voice_id, greet_path=args.greet_path)
                set_mute_for_playback(wav_out)
                aplay(wav_out, device=args.play_device)

            elif msg.topic == args.mqtt_topic_say:
                text = (payload.get("text") or "").strip()
                if not text:
                    return
                print(f"[audio] RX say text={text!r}")
                tts_say(args.server, text=text, out_wav=wav_out, voice_id=args.voice_id, tts_path=args.tts_path)
                set_mute_for_playback(wav_out)
                aplay(wav_out, device=args.play_device)

        except Exception as e:
            print(f"[audio] MQTT speak error: {e}")

    mqttc = mqtt.Client()
    mqttc.on_connect = on_connect
    mqttc.on_message = on_message
    print(f"[audio] connecting MQTT {args.mqtt_host}:{args.mqtt_port}")
    mqttc.connect(args.mqtt_host, args.mqtt_port, keepalive=60)
    mqttc.loop_start()

    # ----- Wake/VAD loop -----
    vad = webrtcvad.Vad(args.vad_mode)
    bytes_per_sample = 2
    frame_bytes = int(args.sr * (args.frame_ms / 1000.0) * bytes_per_sample)

    pre_roll_frames = max(1, args.pre_roll_ms // args.frame_ms)
    start_needed = max(1, args.start_speech_ms // args.frame_ms)
    end_needed = max(1, args.end_silence_ms // args.frame_ms)

    seg_wav = work / "seg.wav"
    reply_wav = work / "reply.wav"

    sess = requests.Session()

    print("\nCosmo wake+VAD+MQTT audio manager running.")
    print(f"Server: {args.server}")
    print(f"Wake word: '{args.wake_word}'")
    print(f"Converse mode: {args.converse_mode}")
    print(f"MQTT greet topic: {args.mqtt_topic_greet}")
    print("Speak naturally: 'Cosmo ...' then your command.\n")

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

            # If we're in mute window, ignore wake/VAD decisions
            if time.time() < mute_until:
                ring.clear()
                collecting = False
                speech_run = 0
                silence_run = 0
                chunk = bytearray()
                continue

            is_speech = vad.is_speech(frame, args.sr)

            if not collecting:
                ring.append(frame)
                speech_run = speech_run + 1 if is_speech else 0

                if speech_run >= start_needed:
                    collecting = True
                    chunk = bytearray().join(ring)
                    chunk += frame
                    ring.clear()
                    silence_run = 0
            else:
                chunk += frame
                silence_run = 0 if is_speech else (silence_run + 1)

                if silence_run >= end_needed:
                    write_wav(seg_wav, bytes(chunk), sample_rate=args.sr)

                    # STT
                    stt_meta = {}
                    try:
                        t_stt0 = time.perf_counter()
                        txt, stt_meta = transcribe(
                            args.server, seg_wav, transcribe_path=args.transcribe_path, sess=sess, stats=args.stats
                        )
                        stt_wall = time.perf_counter() - t_stt0
                    except Exception as e:
                        print(f"[STT error] {e}")
                        collecting = False
                        speech_run = 0
                        silence_run = 0
                        chunk = bytearray()
                        continue

                    if txt:
                        cmd = extract_command_after_wake(txt, args.wake_word)
                        if cmd is not None and cmd != "":
                            print(f"Command: {cmd}")

                            # Hard mute during reply generation + playback
                            set_mute_for_seconds(9999.0, include_cooldown=False)

                            try:
                                if args.converse_mode == "stream":
                                    t0 = time.perf_counter()
                                    out = converse_text_stream_prefetch(
                                        args.server,
                                        cmd,
                                        session_id=args.session_id,
                                        stream_path=args.stream_path,
                                        tts_path=args.tts_path,
                                        voice_id=args.voice_id,
                                        play_device=args.play_device,
                                        work_dir=work,
                                        stats=args.stats,
                                    )
                                    # After streaming playback ends, only apply cooldown once
                                    set_mute_for_seconds(0.0, include_cooldown=True)

                                    if args.stats:
                                        meta = out.get("meta") or {}
                                        rows = {
                                            "stt_wall_sec": stt_wall,
                                            "stt_http_sec": stt_meta.get("http_sec"),
                                            "stream_time_to_first_chunk_text_sec": out.get("time_to_first_chunk_text_sec"),
                                            "stream_time_to_first_audio_ready_sec": out.get("time_to_first_audio_ready_sec"),
                                            "stream_time_to_first_play_sec": out.get("time_to_first_play_sec"),
                                            "stream_total_tts_sec": out.get("total_tts_sec"),
                                            "stream_total_play_sec": out.get("total_play_sec"),
                                            "stream_total_wav_bytes": out.get("total_wav_bytes"),
                                            "stream_total_sec": out.get("total_sec"),
                                            "meta_req_id": meta.get("req_id"),
                                            "meta_llm_ms": meta.get("llm_ms"),
                                            "meta_first_token_ms": meta.get("first_token_ms"),
                                            "meta_num_chunks": meta.get("num_chunks"),
                                            "mode": "stream",
                                        }
                                        print_stats("wake turn", rows)

                                else:
                                    # full mode (single wav)
                                    t0 = time.perf_counter()
                                    meta = converse_text_audio_full(
                                        args.server,
                                        cmd,
                                        reply_wav,
                                        session_id=args.session_id,
                                        voice_id=args.voice_id,
                                        converse_path=args.converse_path,
                                        sess=sess,
                                        stats=args.stats,
                                    )
                                    dl_wall = time.perf_counter() - t0

                                    # playback
                                    t_play0 = time.perf_counter()
                                    aplay(reply_wav, device=args.play_device)
                                    play_sec = time.perf_counter() - t_play0

                                    set_mute_for_seconds(play_sec, include_cooldown=True)

                                    if args.stats:
                                        rows = {
                                            "stt_wall_sec": stt_wall,
                                            "stt_http_sec": stt_meta.get("http_sec"),
                                            "full_http_headers_sec": meta.get("http_headers_sec"),
                                            "full_first_byte_sec": meta.get("first_byte_sec"),
                                            "full_download_sec": meta.get("download_sec"),
                                            "full_download_wall_sec": dl_wall,
                                            "full_bytes": meta.get("bytes"),
                                            "full_play_sec": play_sec,
                                            "full_wav_dur_sec": wav_duration_seconds(reply_wav),
                                            "req_id": meta.get("req_id"),
                                            "mode": "full",
                                        }
                                        print_stats("wake turn", rows)

                            except StreamingDisabledError as e:
                                print(f"[audio] Streaming disabled server-side: {e}")
                                print("[audio] Falling back to full mode...")

                                try:
                                    meta = converse_text_audio_full(
                                        args.server,
                                        cmd,
                                        reply_wav,
                                        session_id=args.session_id,
                                        voice_id=args.voice_id,
                                        converse_path=args.converse_path,
                                        sess=sess,
                                        stats=args.stats,
                                    )
                                    aplay(reply_wav, device=args.play_device)
                                    set_mute_for_playback(reply_wav)
                                    if args.stats:
                                        rows = {"fallback": True, "mode": "full", "req_id": meta.get("req_id")}
                                        print_stats("fallback full", rows)
                                except Exception as e2:
                                    print(f"[Converse fallback error] {e2}")

                            except Exception as e:
                                # Any other streaming failure => fallback
                                print(f"[Converse error] {e}")
                                try:
                                    meta = converse_text_audio_full(
                                        args.server,
                                        cmd,
                                        reply_wav,
                                        session_id=args.session_id,
                                        voice_id=args.voice_id,
                                        converse_path=args.converse_path,
                                        sess=sess,
                                        stats=args.stats,
                                    )
                                    aplay(reply_wav, device=args.play_device)
                                    set_mute_for_playback(reply_wav)
                                    if args.stats:
                                        rows = {"fallback": True, "mode": "full", "req_id": meta.get("req_id")}
                                        print_stats("fallback full", rows)
                                except Exception as e2:
                                    print(f"[Converse fallback error] {e2}")

                    collecting = False
                    speech_run = 0
                    silence_run = 0
                    chunk = bytearray()

    except KeyboardInterrupt:
        print("\nBye")
    finally:
        try:
            mqttc.loop_stop()
        except Exception:
            pass
        try:
            arec.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    main()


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
