import os
import io
import time
import base64
import asyncio
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any

import httpx
import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, Response
from faster_whisper import WhisperModel

# =========================
# Config (env-driven)
# =========================
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a concise, helpful robot assistant. Keep replies short unless asked."
)

# Conversation tuning
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "12"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "160"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.4"))
KEEP_ALIVE = os.getenv("KEEP_ALIVE", "10m")

# STT model
WHISPER_SIZE = os.getenv("WHISPER_SIZE", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# Audio expectations
TARGET_SR = 16000
TARGET_CH = 1

# TTS (Piper microservice)
TTS_TIMEOUT_SEC = float(os.getenv("TTS_TIMEOUT_SEC", "15"))
TTS_SERVER_URL = os.getenv("TTS_SERVER_URL", "http://127.0.0.1:9100").rstrip("/")
TTS_DEFAULT_VOICE = os.getenv("TTS_DEFAULT_VOICE", "en_GB-alba-medium")
DEFAULT_VOICE_NAME = TTS_DEFAULT_VOICE  # used by /health response

# Greetings (server-side phrase dictionary)
GREET_TEMPLATES_JSON = os.getenv(
    "GREET_TEMPLATES_JSON",
    '["Hi {name}.", "Hello {name}.", "Hey {name}, good to see you.", "What\'s up, {name}?", "Yo {name}."]'
)
GREET_FALLBACK_TEXT = os.getenv("GREET_FALLBACK_TEXT", "Hello there.")

# =========================
# Simple in-memory session store
# =========================
@dataclass
class SessionState:
    messages: List[Dict[str, str]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

SESSIONS: Dict[str, SessionState] = {}

# Serialize TTS so we don't overlap speech
tts_lock = asyncio.Lock()

# =========================
# Initialize app + engines
# =========================
app = FastAPI(title="Cosmo Robot Brain API (v1)", version="0.5.0")

whisper_model: Optional[WhisperModel] = None
tts_client: Optional[httpx.AsyncClient] = None


@app.on_event("startup")
async def _startup():
    global whisper_model, tts_client, _GREET_TEMPLATES

    whisper_model = WhisperModel(
        WHISPER_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE
    )

    SESSIONS.setdefault(
        "default",
        SessionState(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
    )

    # Load greeting templates once at startup (still env-driven)
    _GREET_TEMPLATES = _load_greet_templates()

    # Reuse a single HTTP client for TTS calls
    tts_client = httpx.AsyncClient(timeout=httpx.Timeout(TTS_TIMEOUT_SEC, connect=5.0))


@app.on_event("shutdown")
async def _shutdown():
    global tts_client
    if tts_client is not None:
        await tts_client.aclose()
        tts_client = None


# =========================
# Helpers
# =========================
def _now_ms() -> int:
    return int(time.time() * 1000)


def _header_safe(s: str, max_len: int = 220) -> str:
    s = (s or "").replace("\r", " ").replace("\n", " ").strip()
    s = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in s)
    return s[:max_len]


def ensure_session(session_id: str) -> SessionState:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = SessionState(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
    st = SESSIONS[session_id]
    st.updated_at = time.time()
    return st


def trim_history(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    if not messages:
        return [{"role": "system", "content": SYSTEM_PROMPT}]

    sys = messages[0] if messages[0].get("role") == "system" else {"role": "system", "content": SYSTEM_PROMPT}
    rest = [m for m in messages if m.get("role") != "system"]

    keep = rest[-2 * MAX_HISTORY_TURNS:]
    return [sys] + keep


async def decode_wav_16k_mono(upload: UploadFile) -> np.ndarray:
    raw = await upload.read()
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Audio decode failed. Send WAV PCM. Error: {e}")

    if data.shape[1] > 1:
        data = np.mean(data, axis=1, keepdims=True)
    data = data[:, 0]

    if sr != TARGET_SR:
        x_old = np.linspace(0, 1, num=len(data), endpoint=False)
        new_len = int(len(data) * (TARGET_SR / sr))
        x_new = np.linspace(0, 1, num=new_len, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)

    return data


def stt_transcribe(pcm16k: np.ndarray) -> str:
    global whisper_model
    if whisper_model is None:
        raise RuntimeError("Whisper model not loaded")

    segments, _info = whisper_model.transcribe(
        pcm16k,
        language="en",
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500}
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


async def ollama_chat(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
        "keep_alive": KEEP_ALIVE,
    }

    timeout = httpx.Timeout(120.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Ollama error: {r.status_code} {r.text}")
        return r.json()


async def tts_service_to_wav_bytes(text: str, voice_id: Optional[str]) -> bytes:
    """
    Calls the Piper TTS microservice:
      POST {TTS_SERVER_URL}/tts   (form fields: text, voice_id)
    Returns raw WAV bytes.
    """
    global tts_client
    if tts_client is None:
        raise RuntimeError("TTS HTTP client not initialized")

    data = {"text": text}
    if voice_id:
        data["voice_id"] = voice_id

    try:
        r = await tts_client.post(f"{TTS_SERVER_URL}/tts", data=data)
    except httpx.TimeoutException as e:
        raise HTTPException(status_code=504, detail=f"TTS timed out after {TTS_TIMEOUT_SEC}s") from e
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"TTS service not reachable: {e}") from e

    if r.status_code != 200:
        # try to surface useful errors from the TTS service
        detail = (r.text or "").strip()
        raise HTTPException(status_code=502, detail=f"TTS service error: {r.status_code} {detail}")

    return r.content


async def run_tts(text: str, voice_id: Optional[str]) -> bytes:
    # Keep serialization here to avoid overlapping speech output + to reduce burst load
    async with tts_lock:
        return await tts_service_to_wav_bytes(text, voice_id)


def _load_greet_templates() -> List[str]:
    """
    Loads greeting templates from GREET_TEMPLATES_JSON (JSON array).
    Templates may contain {name}. If not present, name will be appended.
    """
    try:
        templates = json.loads(GREET_TEMPLATES_JSON)
        if isinstance(templates, list):
            templates = [str(t).strip() for t in templates if str(t).strip()]
            if templates:
                return templates
    except Exception:
        pass
    return ["Hi {name}.", "Hello {name}.", "Hey {name}, good to see you."]


_GREET_TEMPLATES: List[str] = _load_greet_templates()


def make_random_greeting(name: Optional[str]) -> str:
    name = (name or "").strip()
    if not name:
        return GREET_FALLBACK_TEXT

    tmpl = random.choice(_GREET_TEMPLATES)
    if "{name}" in tmpl:
        return tmpl.format(name=name)

    if tmpl.endswith(("!", ".", "?")):
        return f"{tmpl[:-1]} {name}{tmpl[-1]}"
    return f"{tmpl} {name}"


# =========================
# Routes
# =========================
@app.get("/health")
async def health():
    t0 = time.time()
    tags_ok = False
    tags: List[str] = []
    err = None

    # Ollama reachability
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
            data = r.json()
            tags = [m.get("name") for m in data.get("models", [])]
            tags_ok = True
    except Exception as e:
        err = str(e)

    probe_ms = None
    if tags_ok:
        try:
            probe_start = time.time()
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.post(
                    f"{OLLAMA_URL}/api/generate",
                    json={"model": OLLAMA_MODEL, "prompt": "Reply with: pong", "stream": False, "keep_alive": KEEP_ALIVE},
                )
                r.raise_for_status()
            probe_ms = int((time.time() - probe_start) * 1000)
        except Exception as e:
            err = f"inference probe failed: {e}"

    # TTS service reachability (best-effort)
    tts_ok = False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{TTS_SERVER_URL}/health")
            tts_ok = (r.status_code == 200)
    except Exception:
        tts_ok = False

    return {
        "ok": True,
        "server_time_ms": _now_ms(),
        "ollama_url": OLLAMA_URL,
        "ollama_reachable": tags_ok,
        "configured_model": OLLAMA_MODEL,
        "available_models": tags,
        "latency_ms": int((time.time() - t0) * 1000),
        "inference_probe_ms": probe_ms,
        "stt_model": WHISPER_SIZE,
        "tts_backend": f"Piper TTS Service ({TTS_SERVER_URL})",
        "tts_service_reachable": tts_ok,
        "tts_voice_default": DEFAULT_VOICE_NAME,
        "tts_timeout_sec": TTS_TIMEOUT_SEC,
        "error": err,
    }


@app.post("/tts")
async def tts(
    text: str = Form(...),
    voice_id: Optional[str] = Form(None),
):
    txt = (text or "").strip()
    if not txt:
        raise HTTPException(status_code=400, detail="Empty text")

    wav_bytes = await run_tts(txt, voice_id)

    headers = {
        "X-TTS-Text": _header_safe(txt),
        "X-Voice-Id": _header_safe(voice_id or TTS_DEFAULT_VOICE, 64),
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


@app.post("/greet_tts")
async def greet_tts(
    name: str = Form(...),
    voice_id: Optional[str] = Form(None),
):
    nm = (name or "").strip()
    if not nm:
        raise HTTPException(status_code=400, detail="Empty name")

    greet_text = make_random_greeting(nm)
    wav_bytes = await run_tts(greet_text, voice_id)

    headers = {
        "X-Greet-Text": _header_safe(greet_text),
        "X-Name": _header_safe(nm, 64),
        "X-Voice-Id": _header_safe(voice_id or TTS_DEFAULT_VOICE, 64),
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


@app.post("/converse")
async def converse(
    audio: UploadFile = File(...),
    session_id: str = Form("default"),
    return_audio: bool = Form(True),
    voice_id: Optional[str] = Form(None),
):
    # 1) Decode / normalize
    t_decode0 = time.time()
    pcm16k = await decode_wav_16k_mono(audio)
    decode_ms = int((time.time() - t_decode0) * 1000)

    # 2) STT
    t_stt0 = time.time()
    transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
    stt_ms = int((time.time() - t_stt0) * 1000)

    if not transcript:
        raise HTTPException(status_code=400, detail="No speech detected. Try a longer clip or speak closer.")

    # 3) Session
    st = ensure_session(session_id)
    st.messages = trim_history(st.messages)
    st.messages.append({"role": "user", "content": transcript})

    # 4) LLM
    t_llm0 = time.time()
    chat_json = await ollama_chat(st.messages)
    llm_ms = int((time.time() - t_llm0) * 1000)

    assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"

    st.messages.append({"role": "assistant", "content": assistant_text})
    st.messages = trim_history(st.messages)

    # 5) Optional TTS (base64)
    tts_ms = None
    audio_b64 = None
    if return_audio:
        t_tts0 = time.time()
        wav_bytes = await run_tts(assistant_text, voice_id)
        tts_ms = int((time.time() - t_tts0) * 1000)
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

    return JSONResponse(
        {
            "session_id": session_id,
            "transcript": transcript,
            "assistant_text": assistant_text,
            "audio_wav_base64": audio_b64,
            "timings_ms": {
                "decode": decode_ms,
                "stt": stt_ms,
                "llm": llm_ms,
                "tts": tts_ms,
                "total": decode_ms + stt_ms + llm_ms + (tts_ms or 0),
            },
            "ollama_meta": {
                "model": chat_json.get("model"),
                "done_reason": chat_json.get("done_reason"),
            },
        }
    )


@app.post("/converse_audio")
async def converse_audio(
    audio: UploadFile = File(...),
    session_id: str = Form("default"),
    voice_id: Optional[str] = Form(None),
):
    pcm16k = await decode_wav_16k_mono(audio)

    transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
    if not transcript:
        raise HTTPException(status_code=400, detail="No speech detected. Try a longer clip or speak closer.")

    st = ensure_session(session_id)
    st.messages = trim_history(st.messages)
    st.messages.append({"role": "user", "content": transcript})

    chat_json = await ollama_chat(st.messages)
    assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"

    st.messages.append({"role": "assistant", "content": assistant_text})
    st.messages = trim_history(st.messages)

    wav_bytes = await run_tts(assistant_text, voice_id)

    headers = {
        "X-Session-Id": _header_safe(session_id, 64),
        "X-Transcript": _header_safe(transcript),
        "X-Assistant-Text": _header_safe(assistant_text),
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


@app.post("/vision")
async def vision_stub():
    raise HTTPException(status_code=501, detail="Vision endpoint not implemented yet (stub).")


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
):
    t0 = time.time()
    pcm16k = await decode_wav_16k_mono(audio)
    decode_ms = int((time.time() - t0) * 1000)

    t1 = time.time()
    transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
    stt_ms = int((time.time() - t1) * 1000)

    return {
        "transcript": transcript,
        "timings_ms": {"decode": decode_ms, "stt": stt_ms, "total": decode_ms + stt_ms},
    }


@app.post("/converse_text_audio")
async def converse_text_audio(
    text: str = Form(...),
    session_id: str = Form("default"),
    voice_id: Optional[str] = Form(None),
):
    st = ensure_session(session_id)
    st.messages = trim_history(st.messages)

    user_text = (text or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty text")
    st.messages.append({"role": "user", "content": user_text})

    chat_json = await ollama_chat(st.messages)
    assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
    st.messages.append({"role": "assistant", "content": assistant_text})
    st.messages = trim_history(st.messages)

    wav_bytes = await run_tts(assistant_text, voice_id)

    headers = {
        "X-Session-Id": _header_safe(session_id, 64),
        "X-User-Text": _header_safe(user_text),
        "X-Assistant-Text": _header_safe(assistant_text),
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
