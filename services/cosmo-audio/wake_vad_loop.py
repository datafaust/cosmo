
#!/usr/bin/env python3
"""
cosmo-audio (v2+) — server-controlled voice + diagnostics + optional LLM streaming + stall audio

Base behavior:
- Wake + VAD loop (arecord + webrtcvad) -> /transcribe -> /converse_text_audio -> play
- MQTT:
    - cosmo/audio/greet -> /greet_tts -> play
    - cosmo/audio/speech_say -> /tts -> play
- Mutes wake/VAD while playing audio to avoid self-trigger.

Streaming mode:
- /converse_text_stream (NDJSON chunks) + /tts per chunk + Option A prefetch
- Stall audio while waiting for first chunk (default ON):
    - Plays local wavs from stall_dir/{ack,think,working} at configured times.
    - Does NOT interrupt a stall clip once it starts.
    - Once first real chunk arrives, stops scheduling new stall clips and waits for any
      currently playing stall clip to finish before speaking real audio.

Fixes included:
- Gracefully handles server-side streaming disabled (ENABLE_AUDIO_STREAMING=false):
  * In --text stream mode: prints clear message and falls back to full mode.
  * In wake/VAD stream mode: prints clear message and falls back to full mode.
- Avoids “double cooldown” after streaming by applying cooldown exactly once after stream playback.
- Best-effort parsing of {"detail": "..."} error bodies for nicer logs.
"""

import argparse
import collections
import json
import os
import queue
import random
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
import uuid

import requests
import webrtcvad
import paho.mqtt.client as mqtt
from dotenv import load_dotenv


#----------------- MQTT Helpers

# ---------------- MQTT publish helpers ----------------
def publish_transcript(
    client: mqtt.Client,
    topic: str,
    *,
    text: str,
    ts: int,
    raw_transcript: Optional[str] = None,
    wake_word: Optional[str] = None,
    source: str = "wake_vad",
    session_id: Optional[str] = None,
    request_id: Optional[str] = None
) -> None:
    """
    Publish a transcript/command event for cosmo-brain to consume.

    Expected topic: cosmo/audio/transcript (MQTT_TOPIC_TRANSCRIPT)
    Payload (minimum): {"text": "...", "ts": 123, "source": "wake_vad"}
    """

    if request_id:
        payload["request_id"] = str(request_id)

    payload: Dict[str, Any] = {
        "text": (text or "").strip(),
        "ts": int(ts),
        "source": source,
    }
    if raw_transcript is not None:
        payload["raw_transcript"] = str(raw_transcript)
    if wake_word:
        payload["wake_word"] = str(wake_word)
    if session_id:
        payload["session_id"] = str(session_id)

    info = client.publish(topic, json.dumps(payload), qos=0, retain=False)
    if info.rc != mqtt.MQTT_ERR_SUCCESS:
        print(f"[audio] WARN publish rc={info.rc} topic={topic}")



# ---------------- errors + helpers ----------------
class StreamingDisabledError(RuntimeError):
    """Raised when server-side audio streaming is disabled."""
    pass


def _extract_error_detail(body_text: str) -> str:
    """Best-effort parse for {"detail": "..."} error bodies."""
    try:
        j = json.loads(body_text or "")
        if isinstance(j, dict) and "detail" in j:
            return str(j["detail"])
    except Exception:
        pass
    return (body_text or "").strip()


def _is_streaming_disabled_detail(detail: str) -> bool:
    d = detail or ""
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


def _env_float(name: str, default: float) -> float:
    v = _env(name, "")
    if not v:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _none_if_empty(s: Optional[str]) -> Optional[str]:
    s = (s or "").strip()
    return s if s else None


def _truthy(s: str) -> bool:
    return (s or "").strip().lower() in ("1", "true", "yes", "on")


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
def aplay_blocking(path: Path, device: Optional[str] = None):
    cmd = ["aplay", "-q"]
    if device:
        cmd += ["-D", device]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)


def aplay_nonblocking(path: Path, device: Optional[str] = None) -> subprocess.Popen:
    cmd = ["aplay", "-q"]
    if device:
        cmd += ["-D", device]
    cmd.append(str(path))
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ---------------- stall audio ----------------
def load_stall_wavs(stall_dir: Path) -> Dict[str, List[Path]]:
    cats: Dict[str, List[Path]] = {}
    for cat in ("ack", "think", "working"):
        d = stall_dir / cat
        if d.exists():
            files = sorted([p for p in d.glob("*.wav") if p.is_file()])
            if files:
                cats[cat] = files
    return cats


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

# ---------------- ack helpers --------------------------------


_ack_lock = threading.Lock()
_ack_events: Dict[str, threading.Event] = {}
_ack_payloads: Dict[str, Dict[str, Any]] = {}

def ack_register(req_id: str) -> None:
    ev = threading.Event()
    with _ack_lock:
        _ack_events[req_id] = ev

def ack_resolve(req_id: str, payload: Dict[str, Any]) -> None:
    with _ack_lock:
        ev = _ack_events.get(req_id)
        if not ev:
            return
        _ack_payloads[req_id] = payload
        ev.set()

def ack_wait(req_id: str, timeout_s: float) -> Optional[Dict[str, Any]]:
    with _ack_lock:
        ev = _ack_events.get(req_id)
    if not ev:
        return None
    ev.wait(timeout_s)
    with _ack_lock:
        out = _ack_payloads.pop(req_id, None)
        _ack_events.pop(req_id, None)
    return out

# ---------------- server calls (with optional stats) ----------------
def transcribe(
    server: str,
    wav_path: Path,
    transcribe_path: str,
    *,
    sess: requests.Session,
    stats: bool,
) -> Tuple[str, Dict[str, Any]]:
    """Returns (transcript, meta). meta may include timings_ms if server returns them."""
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
    Returns stats: http_headers_sec, first_byte_sec, download_sec, bytes, req_id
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
    meta: http_headers_sec, first_body_sec, body_sec, total_sec, bytes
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
    stall_opts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Streaming mode:
      - POST /converse_text_stream (NDJSON) -> receives chunk text
      - For each chunk: call /tts (WAV) -> play
      - Option A: prefetch next chunk TTS while current chunk plays (best effort)
      - Optional stall WAVs while waiting for first chunk (default ON)
        - does NOT interrupt stall audio; waits for it to finish before first real chunk audio
    """
    stream_url = server.rstrip("/") + stream_path
    tts_url = server.rstrip("/") + tts_path  # for stats output only

    sess_stream = requests.Session()
    sess_tts = requests.Session()

    # --- stall setup ---
    stall_enabled = bool(stall_opts and stall_opts.get("enabled"))
    stall_wavs: Dict[str, List[Path]] = {}
    if stall_enabled:
        stall_dir = Path(stall_opts.get("dir") or "")
        stall_wavs = load_stall_wavs(stall_dir)
        if not stall_wavs:
            stall_enabled = False
            if stats:
                print(f"[audio] stall enabled but no wavs found under: {stall_dir} (expected ack/think/working)")

    stall_lock = threading.Lock()
    stall_state = {"proc": None, "disabled": False}  # proc: Optional[Popen]
    got_first_chunk_evt = threading.Event()
    stop_evt = threading.Event()

    def _stall_proc_running() -> bool:
        with stall_lock:
            p = stall_state["proc"]
        return bool(p and p.poll() is None)

    def disable_future_stalls():
        with stall_lock:
            stall_state["disabled"] = True

    def wait_stall_audio_to_finish():
        """If a stall wav is currently playing, wait for it to finish (no interruption)."""
        with stall_lock:
            p = stall_state["proc"]
        if p and p.poll() is None:
            p.wait()
        with stall_lock:
            p2 = stall_state["proc"]
            if p2 and p2.poll() is not None:
                stall_state["proc"] = None

    def stop_stall_audio_hard():
        """Hard stop used only for shutdown/error paths."""
        with stall_lock:
            p = stall_state["proc"]
            stall_state["proc"] = None
        if p and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass

    def play_stall_cat(cat: str):
        files = stall_wavs.get(cat) or []
        if not files:
            return
        with stall_lock:
            if stall_state["disabled"]:
                return
            p = stall_state["proc"]
            if p and p.poll() is None:
                return  # never overlap/interrupt
            wav = random.choice(files)
            stall_state["proc"] = aplay_nonblocking(wav, device=play_device)
        if stats:
            print(f"[audio] STALL: {cat}")

    def stall_thread(t0_wall: float):
        if not stall_enabled:
            return
        t1 = float(stall_opts.get("t1", 1.0))
        t2 = float(stall_opts.get("t2", 3.5))
        t3 = float(stall_opts.get("t3", 8.0))
        stall_max = int(stall_opts.get("max", 2))
        gap = float(stall_opts.get("gap", 0.6))
        gap_after_ack = float(stall_opts.get("gap_after_ack", 0.9))

        schedule = [("ack", t1), ("think", t2), ("working", t3)]
        plays = 0

        def sleep_checked(seconds: float) -> bool:
            end = time.time() + max(0.0, seconds)
            while time.time() < end:
                if stop_evt.is_set() or got_first_chunk_evt.is_set():
                    disable_future_stalls()
                    return True
                time.sleep(0.03)
            return False

        for cat, when in schedule:
            if plays >= stall_max:
                break

            # wait until threshold or first chunk arrives
            while True:
                if stop_evt.is_set() or got_first_chunk_evt.is_set():
                    disable_future_stalls()
                    return
                if (time.time() - t0_wall) >= when:
                    break
                time.sleep(0.03)

            if stop_evt.is_set() or got_first_chunk_evt.is_set():
                disable_future_stalls()
                return

            # if already playing a stall clip, wait for it to finish (no overlap)
            while _stall_proc_running():
                if stop_evt.is_set() or got_first_chunk_evt.is_set():
                    disable_future_stalls()
                    return
                time.sleep(0.03)

            play_stall_cat(cat)
            plays += 1

            # wait for clip to finish
            while _stall_proc_running():
                if stop_evt.is_set() or got_first_chunk_evt.is_set():
                    disable_future_stalls()
                    return
                time.sleep(0.03)

            # enforce gap after the clip finishes
            if sleep_checked(gap_after_ack if cat == "ack" else gap):
                return

    # --- stream reader ---
    msg_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=300)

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
                        msg_q.put({"type": "stream_disabled", "status": r.status_code, "detail": detail})
                    else:
                        msg_q.put({"type": "error", "status": r.status_code, "detail": detail, "text": r.text})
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

    # --- playback loop stats ---
    t_start = time.perf_counter()
    t0_wall = time.time()

    if stall_enabled:
        threading.Thread(target=stall_thread, args=(t0_wall,), daemon=True).start()

    threading.Thread(target=reader, daemon=True).start()

    meta: Dict[str, Any] = {}
    first_meta_at = None
    first_chunk_text_at = None
    first_audio_ready_at = None
    first_play_at = None
    total_tts_sec = 0.0
    total_play_sec = 0.0
    total_wav_bytes = 0

    def next_event() -> Dict[str, Any]:
        while True:
            msg = msg_q.get()
            mtype = msg.get("type")
            if mtype == "warn":
                if stats:
                    print(f"[audio] warn: {msg.get('text')}")
                continue
            return msg

    # Prime: meta then first chunk
    msg = next_event()
    if msg.get("type") == "stream_disabled":
        raise StreamingDisabledError(msg.get("detail") or "Streaming is disabled server-side")
    if msg.get("type") == "error":
        raise RuntimeError(f"stream error: {msg}")
    if msg.get("type") == "meta":
        first_meta_at = time.perf_counter()
        meta = msg
        msg = next_event()

    if msg.get("type") == "stream_disabled":
        raise StreamingDisabledError(msg.get("detail") or "Streaming is disabled server-side")
    if msg.get("type") == "error":
        raise RuntimeError(f"stream error: {msg}")
    if msg.get("type") == "done":
        return {"mode": "stream", "note": "done with no chunks", "meta": meta, "stream_url": stream_url, "tts_url": tts_url}
    if msg.get("type") != "chunk":
        raise RuntimeError(f"unexpected msg: {msg}")

    # First chunk arrived => stop scheduling stalls, but do not interrupt any currently playing clip.
    got_first_chunk_evt.set()
    disable_future_stalls()

    first_chunk_text_at = time.perf_counter()
    i0 = int(msg.get("i", 0))
    text0 = (msg.get("text") or "").strip()

    from concurrent.futures import ThreadPoolExecutor
    executor = ThreadPoolExecutor(max_workers=1)

    def tts_fetch(i: int, chunk_text: str) -> Tuple[int, str, bytes, Dict[str, Any]]:
        wav, tmeta = tts_text(server, chunk_text, voice_id, tts_path, sess=sess_tts)
        return i, chunk_text, wav, tmeta

    next_future = executor.submit(tts_fetch, i0, text0)

    try:
        while True:
            i, chunk_text, wav_bytes, tmeta = next_future.result()
            total_tts_sec += float(tmeta.get("total_sec") or 0.0)
            total_wav_bytes += len(wav_bytes)

            wav_path = work_dir / f"reply_chunk_{i:03d}.wav"
            wav_path.write_bytes(wav_bytes)

            if first_audio_ready_at is None:
                first_audio_ready_at = time.perf_counter()

            # Fetch next msg BEFORE playing (prefetch); this matches stream_test behavior.
            nxt = next_event()
            if nxt.get("type") == "stream_disabled":
                raise StreamingDisabledError(nxt.get("detail") or "Streaming is disabled server-side")
            if nxt.get("type") == "error":
                raise RuntimeError(f"stream error: {nxt}")

            if nxt.get("type") == "chunk":
                i_next = int(nxt.get("i", 0))
                text_next = (nxt.get("text") or "").strip()
                next_future = executor.submit(tts_fetch, i_next, text_next)
            elif nxt.get("type") == "done":
                next_future = None
            else:
                raise RuntimeError(f"unexpected msg: {nxt}")

            # Ensure any stall clip finishes naturally before real audio (no interruption).
            wait_stall_audio_to_finish()

            if stats:
                print(f"[audio] stream chunk {i} chars={len(chunk_text)} tts={tmeta.get('total_sec', 0):.2f}s bytes={len(wav_bytes)}")

            if first_play_at is None:
                first_play_at = time.perf_counter()

            t_play0 = time.perf_counter()
            aplay_blocking(wav_path, device=play_device)
            total_play_sec += (time.perf_counter() - t_play0)

            if next_future is None:
                break

    finally:
        stop_evt.set()
        try:
            executor.shutdown(wait=False)
        except Exception:
            pass
        # If we exit early due to error before first chunk playback, stop any stall audio.
        stop_stall_audio_hard()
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
        "stall_enabled": bool(stall_enabled),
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
    ap.add_argument("--voice-id", default=_none_if_empty(_env("VOICE_ID", "")),
                    help="Optional voice override (omit to let server choose default voice)")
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
    # --- add this arg in build_arg_parser() under the MQTT section ---
    ap.add_argument(
    "--mqtt-topic-transcript",
    default=_env("MQTT_TOPIC_TRANSCRIPT", "cosmo/audio/transcript"),
    help="Where to publish transcript events for cosmo-brain (default: cosmo/audio/transcript)",
    )

    ap.add_argument(
    "--mqtt-topic-brain-handled",
    default=_env("MQTT_TOPIC_BRAIN_HANDLED", "cosmo/brain/handled"),
    help="Brain ACK topic to suppress LLM when brain handles a command",
    )
    ap.add_argument(
        "--brain-ack-timeout-ms",
        type=int,
        default=_env_int("BRAIN_ACK_TIMEOUT_MS", 350),
        help="How long audio waits for brain ACK before calling LLM",
    )



    # Diagnostics + benchmarking
    ap.add_argument("--stats", action="store_true",
                    default=_truthy(_env("AUDIO_STATS", "false")),
                    help="Print per-turn summary timings")
    ap.add_argument("--text", default="",
                    help="One-shot: send text directly (bypass mic/VAD). Plays reply then exits.")
    ap.add_argument("--converse-mode", choices=["full", "stream"],
                    default=_env("CONVERSE_MODE", "full") or "full",
                    help="full=/converse_text_audio, stream=/converse_text_stream + /tts per chunk")

    # Stall audio (default ON)
    ap.add_argument("--stall", dest="stall", action="store_true", default=_truthy(_env("STALL_ENABLED", "true")),
                    help="Enable stall wavs while waiting for first chunk (default: on)")
    ap.add_argument("--no-stall", dest="stall", action="store_false", help="Disable stall wavs")
    ap.add_argument("--stall-dir", default=_env("STALL_WAV_DIR", "/home/cosmo/cosmo/assets/stall_wavs"),
                    help="Directory containing ack/ think/ working/ wav folders")
    ap.add_argument("--stall-t1", type=float, default=_env_float("STALL_T1", 1.0))
    ap.add_argument("--stall-t2", type=float, default=_env_float("STALL_T2", 3.5))
    ap.add_argument("--stall-t3", type=float, default=_env_float("STALL_T3", 8.0))
    ap.add_argument("--stall-max", type=int, default=_env_int("STALL_MAX", 2),
                    help="Max stall plays before first real chunk (default: 2; ack+think)")
    ap.add_argument("--stall-gap", type=float, default=_env_float("STALL_GAP", 0.6),
                    help="Minimum silence between stall clips (seconds)")
    ap.add_argument("--stall-gap-after-ack", type=float, default=_env_float("STALL_GAP_AFTER_ACK", 0.9),
                    help="Extra gap specifically after ack before next stall clip")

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

    stall_opts = {
        "enabled": bool(args.stall),
        "dir": args.stall_dir,
        "t1": float(args.stall_t1),
        "t2": float(args.stall_t2),
        "t3": float(args.stall_t3),
        "max": int(args.stall_max),
        "gap": float(args.stall_gap),
        "gap_after_ack": float(args.stall_gap_after_ack),
    }

    # One-shot benchmark mode (bypass mic/VAD)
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
                    stall_opts=stall_opts,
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
                aplay_blocking(reply_wav, device=args.play_device)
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
        aplay_blocking(reply_wav, device=args.play_device)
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
        client.subscribe(args.mqtt_topic_brain_handled, qos=0)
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
                aplay_blocking(wav_out, device=args.play_device)

            elif msg.topic == args.mqtt_topic_say:
                text = (payload.get("text") or "").strip()
                if not text:
                    return
                print(f"[audio] RX say text={text!r}")
                tts_say(args.server, text=text, out_wav=wav_out, voice_id=args.voice_id, tts_path=args.tts_path)
                set_mute_for_playback(wav_out)
                aplay_blocking(wav_out, device=args.play_device)

            elif msg.topic == args.mqtt_topic_brain_handled:
                req_id = (payload.get("request_id") or "").strip()
                if req_id:
                    ack_resolve(req_id, payload)
                return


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
    print(f"Stall audio: {'ON' if args.stall else 'OFF'}")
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
    buf = bytearray()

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
                buf = bytearray()
                continue

            is_speech = vad.is_speech(frame, args.sr)

            if not collecting:
                ring.append(frame)
                speech_run = speech_run + 1 if is_speech else 0
                if speech_run >= start_needed:
                    collecting = True
                    buf = bytearray().join(ring)
                    buf += frame
                    ring.clear()
                    silence_run = 0
            else:
                buf += frame
                silence_run = 0 if is_speech else (silence_run + 1)

                if silence_run >= end_needed:
                    write_wav(seg_wav, bytes(buf), sample_rate=args.sr)

                    # STT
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
                        buf = bytearray()
                        continue

                    if txt:
                        cmd = extract_command_after_wake(txt, args.wake_word)
                        if cmd is not None and cmd != "":
                            print(f"Command: {cmd}")

                            req_id = uuid.uuid4().hex[:12]
                            ack_register(req_id)

                            publish_transcript(
                                mqttc,
                                args.mqtt_topic_transcript,
                                text=cmd,
                                ts=int(time.time()),
                                raw_transcript=txt,
                                wake_word=args.wake_word,
                                session_id=args.session_id,
                                request_id=req_id,
                            )

                            ack = ack_wait(req_id, timeout_s=(args.brain_ack_timeout_ms / 1000.0))

                            if ack and bool(ack.get("handled")):
                                # Brain is going to respond via cosmo/audio/speech_say.
                                # Do NOT hard-mute forever; just a short guard window.
                                set_mute_for_seconds(0.8, include_cooldown=False)
                                collecting = False
                                speech_run = 0
                                silence_run = 0
                                buf = bytearray()
                                continue

                            # Not handled (or timed out) => proceed to LLM like before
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
                                        stall_opts=stall_opts,
                                    )
                                    # After stream playback ends, apply cooldown exactly once.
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
                                            "stall_enabled": out.get("stall_enabled"),
                                            "meta_req_id": meta.get("req_id"),
                                            "meta_llm_ms": meta.get("llm_ms"),
                                            "meta_first_token_ms": meta.get("first_token_ms"),
                                            "meta_num_chunks": meta.get("num_chunks"),
                                            "mode": "stream",
                                            "wall_sec": time.perf_counter() - t0,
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
                                    aplay_blocking(reply_wav, device=args.play_device)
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
                                    aplay_blocking(reply_wav, device=args.play_device)
                                    set_mute_for_playback(reply_wav)
                                    if args.stats:
                                        print_stats("fallback full", {"fallback": True, "mode": "full", "req_id": meta.get("req_id")})
                                except Exception as e2:
                                    print(f"[Converse fallback error] {e2}")

                            except Exception as e:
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
                                    aplay_blocking(reply_wav, device=args.play_device)
                                    set_mute_for_playback(reply_wav)
                                    if args.stats:
                                        print_stats("fallback full", {"fallback": True, "mode": "full", "req_id": meta.get("req_id")})
                                except Exception as e2:
                                    print(f"[Converse fallback error] {e2}")

                    collecting = False
                    speech_run = 0
                    silence_run = 0
                    buf = bytearray()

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
