import os
import re
import io
import time
import base64
import asyncio
import json
import random
from time import perf_counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple, AsyncIterator

import httpx
import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from faster_whisper import WhisperModel

# =========================
# Config (env-driven)
# =========================
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are Cosmo, a helpful robot assistant. Your output will be spoken aloud. "
    "Write conversational speech with short sentences and short paragraphs. "
    "No markdown. No bullet points. No numbering. No code blocks. No emojis. "
    "Use simple words. Avoid parentheticals. Avoid special characters like *, #, -, and /. "
    "If giving steps, say them as sentences like: 'First, ... Next, ... Finally, ...'. "
    "Keep answers under 6 sentences unless the user asks for more."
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

ENABLE_SERVER_VAD = os.getenv("ENABLE_SERVER_VAD", "false").strip().lower() in ("1", "true", "yes", "on")

# Existing flag name kept (it gates your streaming endpoints)
ENABLE_AUDIO_STREAMING = os.getenv("ENABLE_AUDIO_STREAMING", "true").strip().lower() in ("1", "true", "yes", "on")

# New: gate “true LLM streaming” inside /converse_text_stream
ENABLE_LLM_STREAMING = os.getenv("ENABLE_LLM_STREAMING", "true").strip().lower() in ("1", "true", "yes", "on")

# Streaming chunk tuning (text streaming)
STREAM_FIRST_MIN_CHARS = int(os.getenv("STREAM_FIRST_MIN_CHARS", "80"))
STREAM_MIN_CHARS = int(os.getenv("STREAM_MIN_CHARS", "200"))
STREAM_MAX_CHARS = int(os.getenv("STREAM_MAX_CHARS", "420"))

# Timing logs
ENABLE_TIMING_LOGS = os.getenv("ENABLE_TIMING_LOGS", "true").strip().lower() in ("1", "true", "yes", "on")


def _mk_req_id() -> str:
    return f"{int(time.time() * 1000)}-{random.randint(1000, 9999)}"


def _tlog(req_id: str, msg: str):
    if ENABLE_TIMING_LOGS:
        print(f"[timing][{req_id}] {msg}", flush=True)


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
app = FastAPI(title="Cosmo Robot Brain API (v1)", version="0.6.0")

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

    kwargs: Dict[str, Any] = {"language": "en"}

    if ENABLE_SERVER_VAD:
        kwargs["vad_filter"] = True
        kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
    else:
        kwargs["vad_filter"] = False

    segments, _info = whisper_model.transcribe(pcm16k, **kwargs)
    return " ".join(seg.text.strip() for seg in segments).strip()


async def ollama_chat(messages: List[Dict[str, str]], *, req_id: str = "") -> Dict[str, Any]:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
        "keep_alive": KEEP_ALIVE,
    }

    t0 = perf_counter()
    timeout = httpx.Timeout(120.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
    ms = int((perf_counter() - t0) * 1000)

    if r.status_code != 200:
        _tlog(req_id, f"ollama_chat ERROR status={r.status_code} ms={ms} body={r.text[:200]!r}")
        raise HTTPException(status_code=502, detail=f"Ollama error: {r.status_code} {r.text}")

    _tlog(req_id, f"ollama_chat OK ms={ms} msgs={len(messages)} model={OLLAMA_MODEL}")
    return r.json()


async def ollama_chat_stream(messages: List[Dict[str, str]], *, req_id: str = "") -> AsyncIterator[Tuple[str, Optional[Dict[str, Any]]]]:
    """
    Stream deltas from Ollama /api/chat (NDJSON).
    Yields (delta_text, done_obj_if_any). Final yield has done_obj != None.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,  # important
        "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
        "keep_alive": KEEP_ALIVE,
    }

    # IMPORTANT: allow long streaming reads
    timeout = httpx.Timeout(120.0, connect=10.0, read=None)
    t0 = perf_counter()

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as r:
            if r.status_code != 200:
                body = await r.aread()
                ms = int((perf_counter() - t0) * 1000)
                _tlog(req_id, f"ollama_stream ERROR status={r.status_code} ms={ms} body={body[:200]!r}")
                raise HTTPException(status_code=502, detail=f"Ollama error: {r.status_code} {body.decode('utf-8','ignore')}")

            first_line = True
            async for line in r.aiter_lines():
                if not line:
                    continue
                if first_line:
                    first_line = False
                    _tlog(req_id, "ollama_stream START receiving lines")

                try:
                    obj = json.loads(line)
                except Exception:
                    # keep going; bad line shouldn't kill the whole stream
                    _tlog(req_id, f"ollama_stream WARN bad_json_line={line[:120]!r}")
                    continue

                if obj.get("error"):
                    _tlog(req_id, f"ollama_stream ERROR obj_error={obj.get('error')!r}")
                    raise HTTPException(status_code=502, detail=f"Ollama stream error: {obj.get('error')}")

                delta = ((obj.get("message") or {}).get("content") or "")
                if delta:
                    yield delta, None

                if obj.get("done"):
                    ms = int((perf_counter() - t0) * 1000)
                    _tlog(req_id, f"ollama_stream DONE ms={ms} done_reason={obj.get('done_reason')!r}")
                    yield "", obj
                    return

            # If we exit loop unexpectedly, still end cleanly
            ms = int((perf_counter() - t0) * 1000)
            _tlog(req_id, f"ollama_stream END without done ms={ms}")
            yield "", {"done": True, "done_reason": "stream_ended"}


async def tts_service_to_wav_bytes(text: str, voice_id: Optional[str], *, req_id: str = "") -> bytes:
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
        _tlog(req_id, f"piper ERROR timeout after {TTS_TIMEOUT_SEC}s")
        raise HTTPException(status_code=504, detail=f"TTS timed out after {TTS_TIMEOUT_SEC}s") from e
    except httpx.RequestError as e:
        _tlog(req_id, f"piper ERROR request_error {e}")
        raise HTTPException(status_code=502, detail=f"TTS service not reachable: {e}") from e

    if r.status_code != 200:
        detail = (r.text or "").strip()
        _tlog(req_id, f"piper ERROR status={r.status_code} body={detail[:200]!r}")
        raise HTTPException(status_code=502, detail=f"TTS service error: {r.status_code} {detail}")

    return r.content


async def run_tts_timed(
    text: str,
    voice_id: Optional[str],
    *,
    req_id: str = "",
    label: str = ""
) -> Tuple[bytes, Dict[str, int]]:
    """
    Measures:
      - time waiting for the tts_lock
      - time spent in Piper service call
    """
    wait0 = perf_counter()
    async with tts_lock:
        lock_wait_ms = int((perf_counter() - wait0) * 1000)

        t0 = perf_counter()
        wav = await tts_service_to_wav_bytes(text, voice_id, req_id=req_id)
        piper_ms = int((perf_counter() - t0) * 1000)

    total_ms = lock_wait_ms + piper_ms
    _tlog(
        req_id,
        f"tts OK ms={total_ms} (lock_wait={lock_wait_ms} piper={piper_ms}) "
        f"chars={len(text)} voice={(voice_id or TTS_DEFAULT_VOICE)} label={label}"
    )
    return wav, {"tts_total": total_ms, "tts_lock_wait": lock_wait_ms, "tts_piper": piper_ms}


async def run_tts(text: str, voice_id: Optional[str], *, req_id: str = "", label: str = "") -> bytes:
    wav, _meta = await run_tts_timed(text, voice_id, req_id=req_id, label=label)
    return wav


def _load_greet_templates() -> List[str]:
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


def split_and_coalesce(text: str, *, min_chars: int = 120, max_chars: int = 280) -> List[str]:
    """
    Turn an LLM reply into speakable chunks:
    - sentence-ish split
    - then merge tiny fragments (like "1.") into bigger chunks
    """
    text = (text or "").strip()
    if not text:
        return []

    parts = re.split(r"(?<=[.!?])\s+", text)
    parts = [p.strip() for p in parts if p.strip()]

    chunks: List[str] = []
    buf = ""

    def flush():
        nonlocal buf
        if buf.strip():
            chunks.append(buf.strip())
        buf = ""

    for p in parts:
        if re.fullmatch(r"(\d+[\.\)]|[-•\*#])", p) or len(p) < 8:
            buf = (buf + " " + p).strip() if buf else p
            continue

        candidate = (buf + " " + p).strip() if buf else p
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf and len(buf) < min_chars:
                buf = candidate
            else:
                flush()
                buf = p

    flush()
    return chunks


# ---- incremental chunking for true LLM streaming ----
_SENT_END = re.compile(r"[.!?]\s")  # simple “sentence-ish” marker


def _cleanup_stream_text(s: str) -> str:
    # For TTS-friendly streaming: keep it simple, normalize whitespace.
    s = (s or "").replace("\r", " ").replace("\t", " ")
    # keep newlines as spaces for chunking; avoids odd mid-sentence splits on '\n'
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def pop_speakable_chunks(buf: str, *, min_chars: int, max_chars: int) -> Tuple[List[str], str]:
    """
    Given a growing buffer, return (chunks_to_emit, remainder).
    Strategy:
      - if we have >= min_chars, try to cut at last sentence end within max_chars
      - else if >= max_chars, cut at last whitespace (or hard cut)
    """
    chunks: List[str] = []
    s = buf or ""

    while True:
        s = s.lstrip()
        if len(s) < min_chars:
            break

        window = s[:max_chars]

        # prefer last sentence end within window
        last_end = None
        for m in _SENT_END.finditer(window):
            last_end = m.end()

        if last_end:
            chunk = s[:last_end].strip()
            if chunk:
                chunks.append(chunk)
            s = s[last_end:]
            continue

        # fallback: split if too long
        if len(s) >= max_chars:
            cut = window.rfind(" ")
            if cut < 40:
                cut = max_chars
            chunk = s[:cut].strip()
            if chunk:
                chunks.append(chunk)
            s = s[cut:]
            continue

        break

    return chunks, s


# =========================
# Routes
# =========================
@app.get("/health")
async def health():
    t0 = time.time()
    tags_ok = False
    tags: List[str] = []
    err = None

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
        "enable_audio_streaming": ENABLE_AUDIO_STREAMING,
        "enable_llm_streaming": ENABLE_LLM_STREAMING,
        "stream_chunking": {
            "first_min_chars": STREAM_FIRST_MIN_CHARS,
            "min_chars": STREAM_MIN_CHARS,
            "max_chars": STREAM_MAX_CHARS,
        },
        "error": err,
    }


@app.post("/tts")
async def tts(
    text: str = Form(...),
    voice_id: Optional[str] = Form(None),
    # Optional: allow client to pass a request id (useful to correlate logs across stream + tts)
    req_id: Optional[str] = Form(None),
    # Optional: allow client to label the call (e.g., chunk_0)
    label: Optional[str] = Form(None),
):
    rid = (req_id or "").strip() or _mk_req_id()
    t_req0 = perf_counter()

    txt = (text or "").strip()
    if not txt:
        raise HTTPException(status_code=400, detail="Empty text")

    _tlog(rid, f"/tts START chars={len(txt)} voice={(voice_id or TTS_DEFAULT_VOICE)} label={(label or '/tts')}")
    wav_bytes = await run_tts(txt, voice_id, req_id=rid, label=(label or "/tts"))

    headers = {
        "X-TTS-Text": _header_safe(txt),
        "X-Voice-Id": _header_safe(voice_id or TTS_DEFAULT_VOICE, 64),
        "X-Req-Id": _header_safe(rid, 64),
    }

    _tlog(rid, f"/tts END total_ms={int((perf_counter() - t_req0) * 1000)}")
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


@app.post("/greet_tts")
async def greet_tts(
    name: str = Form(...),
    voice_id: Optional[str] = Form(None),
):
    req_id = _mk_req_id()
    t_req0 = perf_counter()

    nm = (name or "").strip()
    if not nm:
        raise HTTPException(status_code=400, detail="Empty name")

    greet_text = make_random_greeting(nm)
    _tlog(req_id, f"/greet_tts START name={nm!r} chars={len(greet_text)} voice={(voice_id or TTS_DEFAULT_VOICE)}")

    wav_bytes = await run_tts(greet_text, voice_id, req_id=req_id, label="/greet_tts")

    headers = {
        "X-Greet-Text": _header_safe(greet_text),
        "X-Name": _header_safe(nm, 64),
        "X-Voice-Id": _header_safe(voice_id or TTS_DEFAULT_VOICE, 64),
        "X-Req-Id": _header_safe(req_id, 64),
    }

    _tlog(req_id, f"/greet_tts END total_ms={int((perf_counter() - t_req0) * 1000)}")
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


@app.post("/converse")
async def converse(
    audio: UploadFile = File(...),
    session_id: str = Form("default"),
    return_audio: bool = Form(True),
    voice_id: Optional[str] = Form(None),
):
    req_id = _mk_req_id()
    t_req0 = perf_counter()
    _tlog(req_id, f"/converse START session_id={session_id!r} return_audio={return_audio}")

    # 1) Decode / normalize
    t_decode0 = perf_counter()
    pcm16k = await decode_wav_16k_mono(audio)
    decode_ms = int((perf_counter() - t_decode0) * 1000)

    # 2) STT
    t_stt0 = perf_counter()
    transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
    stt_ms = int((perf_counter() - t_stt0) * 1000)

    if not transcript:
        _tlog(req_id, f"/converse END early (no transcript) total_ms={int((perf_counter()-t_req0)*1000)}")
        raise HTTPException(status_code=400, detail="No speech detected. Try a longer clip or speak closer.")

    # 3) Session
    st = ensure_session(session_id)
    st.messages = trim_history(st.messages)
    st.messages.append({"role": "user", "content": transcript})

    # 4) LLM (non-stream here)
    t_llm0 = perf_counter()
    chat_json = await ollama_chat(st.messages, req_id=req_id)
    llm_ms = int((perf_counter() - t_llm0) * 1000)

    assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
    assistant_text = _cleanup_stream_text(assistant_text)

    st.messages.append({"role": "assistant", "content": assistant_text})
    st.messages = trim_history(st.messages)

    # 5) Optional TTS (base64)
    tts_ms = None
    audio_b64 = None
    if return_audio:
        t_tts0 = perf_counter()
        wav_bytes = await run_tts(assistant_text, voice_id, req_id=req_id, label="/converse_full")
        tts_ms = int((perf_counter() - t_tts0) * 1000)
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

    total_ms = int((perf_counter() - t_req0) * 1000)
    _tlog(req_id, f"/converse END total_ms={total_ms} decode_ms={decode_ms} stt_ms={stt_ms} llm_ms={llm_ms} tts_ms={tts_ms}")

    return JSONResponse(
        {
            "req_id": req_id,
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
    req_id = _mk_req_id()
    t_req0 = perf_counter()
    _tlog(req_id, f"/converse_audio START session_id={session_id!r}")

    pcm16k = await decode_wav_16k_mono(audio)

    t_stt0 = perf_counter()
    transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
    stt_ms = int((perf_counter() - t_stt0) * 1000)
    if not transcript:
        _tlog(req_id, f"/converse_audio END early (no transcript) total_ms={int((perf_counter()-t_req0)*1000)}")
        raise HTTPException(status_code=400, detail="No speech detected. Try a longer clip or speak closer.")

    st = ensure_session(session_id)
    st.messages = trim_history(st.messages)
    st.messages.append({"role": "user", "content": transcript})

    t_llm0 = perf_counter()
    chat_json = await ollama_chat(st.messages, req_id=req_id)
    llm_ms = int((perf_counter() - t_llm0) * 1000)

    assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
    assistant_text = _cleanup_stream_text(assistant_text)

    st.messages.append({"role": "assistant", "content": assistant_text})
    st.messages = trim_history(st.messages)

    t_tts0 = perf_counter()
    wav_bytes = await run_tts(assistant_text, voice_id, req_id=req_id, label="/converse_audio")
    tts_ms = int((perf_counter() - t_tts0) * 1000)

    total_ms = int((perf_counter() - t_req0) * 1000)
    _tlog(req_id, f"/converse_audio END total_ms={total_ms} stt_ms={stt_ms} llm_ms={llm_ms} tts_ms={tts_ms}")

    headers = {
        "X-Req-Id": _header_safe(req_id, 64),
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
    req_id = _mk_req_id()
    t_req0 = perf_counter()

    t0 = perf_counter()
    pcm16k = await decode_wav_16k_mono(audio)
    decode_ms = int((perf_counter() - t0) * 1000)

    t1 = perf_counter()
    transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
    stt_ms = int((perf_counter() - t1) * 1000)

    total_ms = int((perf_counter() - t_req0) * 1000)
    _tlog(req_id, f"/transcribe END total_ms={total_ms} decode_ms={decode_ms} stt_ms={stt_ms} vad={ENABLE_SERVER_VAD}")

    return {
        "req_id": req_id,
        "transcript": transcript,
        "timings_ms": {"decode": decode_ms, "stt": stt_ms, "total": decode_ms + stt_ms},
    }


@app.post("/converse_text_audio")
async def converse_text_audio(
    text: str = Form(...),
    session_id: str = Form("default"),
    voice_id: Optional[str] = Form(None),
):
    req_id = _mk_req_id()
    t_req0 = perf_counter()

    st = ensure_session(session_id)
    st.messages = trim_history(st.messages)

    user_text = (text or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty text")

    _tlog(req_id, f"/converse_text_audio START session_id={session_id!r} user_chars={len(user_text)}")
    st.messages.append({"role": "user", "content": user_text})

    t_llm0 = perf_counter()
    chat_json = await ollama_chat(st.messages, req_id=req_id)
    llm_ms = int((perf_counter() - t_llm0) * 1000)

    assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
    assistant_text = _cleanup_stream_text(assistant_text)

    st.messages.append({"role": "assistant", "content": assistant_text})
    st.messages = trim_history(st.messages)

    t_tts0 = perf_counter()
    wav_bytes = await run_tts(assistant_text, voice_id, req_id=req_id, label="/converse_text_audio")
    tts_ms = int((perf_counter() - t_tts0) * 1000)

    total_ms = int((perf_counter() - t_req0) * 1000)
    _tlog(req_id, f"/converse_text_audio END total_ms={total_ms} llm_ms={llm_ms} tts_ms={tts_ms} reply_chars={len(assistant_text)}")

    headers = {
        "X-Req-Id": _header_safe(req_id, 64),
        "X-Session-Id": _header_safe(session_id, 64),
        "X-User-Text": _header_safe(user_text),
        "X-Assistant-Text": _header_safe(assistant_text),
    }
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


@app.post("/converse_text_audio_chunked")
async def converse_text_audio_chunked(
    text: str = Form(...),
    session_id: str = Form("default"),
    voice_id: Optional[str] = Form(None),
):
    if not ENABLE_AUDIO_STREAMING:
        raise HTTPException(status_code=404, detail="Chunked audio streaming is disabled (ENABLE_AUDIO_STREAMING=false)")

    req_id = _mk_req_id()
    t_req0 = perf_counter()

    user_text = (text or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty text")

    _tlog(req_id, f"/converse_text_audio_chunked START session_id={session_id!r} user_chars={len(user_text)} voice={(voice_id or TTS_DEFAULT_VOICE)}")

    st = ensure_session(session_id)
    st.messages = trim_history(st.messages)
    st.messages.append({"role": "user", "content": user_text})

    t_llm0 = perf_counter()
    chat_json = await ollama_chat(st.messages, req_id=req_id)
    llm_ms = int((perf_counter() - t_llm0) * 1000)

    assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
    assistant_text = _cleanup_stream_text(assistant_text)

    st.messages.append({"role": "assistant", "content": assistant_text})
    st.messages = trim_history(st.messages)

    t_split0 = perf_counter()
    chunks = split_and_coalesce(assistant_text, min_chars=200, max_chars=420)
    split_ms = int((perf_counter() - t_split0) * 1000)

    _tlog(req_id, f"/converse_text_audio_chunked prepared llm_ms={llm_ms} split_ms={split_ms} chunks={len(chunks)} reply_chars={len(assistant_text)}")

    async def event_stream():
        tts_total = 0
        try:
            header = {
                "type": "meta",
                "req_id": req_id,
                "session_id": session_id,
                "voice_id": voice_id,
                "num_chunks": len(chunks),
                "llm_ms": llm_ms,
                "split_ms": split_ms,
            }
            yield (json.dumps(header) + "\n").encode("utf-8")

            for i, chunk_text in enumerate(chunks):
                wav_bytes, tmeta = await run_tts_timed(chunk_text, voice_id, req_id=req_id, label=f"chunk_{i}")
                tts_total += tmeta["tts_total"]

                payload = {
                    "type": "chunk",
                    "i": i,
                    "text": chunk_text,
                    "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                    "tts_ms": tmeta["tts_total"],
                    "tts_lock_wait_ms": tmeta["tts_lock_wait"],
                    "tts_piper_ms": tmeta["tts_piper"],
                }
                yield (json.dumps(payload) + "\n").encode("utf-8")

            yield (json.dumps({"type": "done"}) + "\n").encode("utf-8")
        finally:
            total_ms = int((perf_counter() - t_req0) * 1000)
            _tlog(req_id, f"/converse_text_audio_chunked END total_ms={total_ms} llm_ms={llm_ms} tts_total_ms={tts_total}")

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.post("/converse_text_stream")
async def converse_text_stream(
    text: str = Form(...),
    session_id: str = Form("default"),
):
    """
    NDJSON text streaming endpoint.

    If ENABLE_LLM_STREAMING=true:
      - streams tokens from Ollama (/api/chat stream=true)
      - emits chunk events incrementally as soon as we have speakable text

    If ENABLE_LLM_STREAMING=false:
      - falls back to old behavior (full LLM -> split -> stream chunks)
    """
    if not ENABLE_AUDIO_STREAMING:
        raise HTTPException(status_code=404, detail="Streaming is disabled (ENABLE_AUDIO_STREAMING=false)")

    req_id = _mk_req_id()
    t_req0 = perf_counter()

    user_text = (text or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty text")

    _tlog(req_id, f"/converse_text_stream START session_id={session_id!r} user_chars={len(user_text)} llm_streaming={ENABLE_LLM_STREAMING}")

    st = ensure_session(session_id)
    st.messages = trim_history(st.messages)
    st.messages.append({"role": "user", "content": user_text})

    async def ndjson_stream_llm_streaming():
        llm_ms = None
        first_token_ms = None
        split_ms = None  # not used in streaming mode
        done_obj: Optional[Dict[str, Any]] = None
        i = 0

        # build assistant text incrementally (for session history)
        full_parts: List[str] = []
        buf = ""

        t_llm0 = perf_counter()
        first_delta_at: Optional[float] = None

        try:
            # Meta immediately (no waiting on LLM)
            yield (json.dumps({
                "type": "meta",
                "req_id": req_id,
                "session_id": session_id,
                "num_chunks": None,  # unknown until done
                "llm_streaming": True,
                "first_min_chars": STREAM_FIRST_MIN_CHARS,
                "min_chars": STREAM_MIN_CHARS,
                "max_chars": STREAM_MAX_CHARS,
            }) + "\n").encode("utf-8")

            async for delta, maybe_done in ollama_chat_stream(st.messages, req_id=req_id):
                if maybe_done is not None:
                    done_obj = maybe_done
                    break

                if not delta:
                    continue

                if first_delta_at is None:
                    first_delta_at = perf_counter()
                    first_token_ms = int((first_delta_at - t_llm0) * 1000)
                    _tlog(req_id, f"/converse_text_stream first_delta first_token_ms={first_token_ms}")

                # normalize delta for stream chunking + TTS friendliness
                delta_clean = _cleanup_stream_text(delta)
                if not delta_clean:
                    continue

                full_parts.append(delta_clean)
                buf = (buf + " " + delta_clean).strip()

                # pop chunks as soon as we have enough
                min_chars = STREAM_FIRST_MIN_CHARS if i == 0 else STREAM_MIN_CHARS
                out_chunks, buf = pop_speakable_chunks(buf, min_chars=min_chars, max_chars=STREAM_MAX_CHARS)
                for chunk_text in out_chunks:
                    yield (json.dumps({
                        "type": "chunk",
                        "i": i,
                        "text": chunk_text,
                    }) + "\n").encode("utf-8")
                    _tlog(req_id, f"/converse_text_stream EMIT chunk={i} chars={len(chunk_text)}")
                    i += 1

            # flush remainder
            tail = (buf or "").strip()
            if tail:
                yield (json.dumps({"type": "chunk", "i": i, "text": tail}) + "\n").encode("utf-8")
                _tlog(req_id, f"/converse_text_stream EMIT chunk={i} chars={len(tail)} (tail)")
                i += 1

            llm_ms = int((perf_counter() - t_llm0) * 1000)

            assistant_text = _cleanup_stream_text(" ".join(full_parts)).strip() or "(no response)"
            st.messages.append({"role": "assistant", "content": assistant_text})
            st.messages = trim_history(st.messages)

            yield (json.dumps({
                "type": "done",
                "req_id": req_id,
                "session_id": session_id,
                "num_chunks": i,
                "llm_ms": llm_ms,
                "first_token_ms": first_token_ms,
                "split_ms": split_ms,
                "reply_chars": len(assistant_text),
                "ollama_done_reason": (done_obj or {}).get("done_reason"),
                "ollama_eval_count": (done_obj or {}).get("eval_count"),
                "ollama_eval_duration_ns": (done_obj or {}).get("eval_duration"),
            }) + "\n").encode("utf-8")

        except asyncio.CancelledError:
            _tlog(req_id, "/converse_text_stream CANCELLED by client")
            raise
        finally:
            total_ms = int((perf_counter() - t_req0) * 1000)
            _tlog(req_id, f"/converse_text_stream END total_ms={total_ms} llm_ms={llm_ms} first_token_ms={first_token_ms}")

    async def ndjson_stream_fallback_full_then_split():
        # Old behavior (kept for easy comparison / rollback)
        llm_ms = None
        split_ms = None

        try:
            t_llm0 = perf_counter()
            chat_json = await ollama_chat(st.messages, req_id=req_id)
            llm_ms = int((perf_counter() - t_llm0) * 1000)

            assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
            assistant_text = _cleanup_stream_text(assistant_text)

            st.messages.append({"role": "assistant", "content": assistant_text})
            st.messages = trim_history(st.messages)

            t_split0 = perf_counter()
            chunks = split_and_coalesce(assistant_text)  # defaults for text streaming
            split_ms = int((perf_counter() - t_split0) * 1000)

            _tlog(req_id, f"/converse_text_stream prepared (fallback) llm_ms={llm_ms} split_ms={split_ms} chunks={len(chunks)} reply_chars={len(assistant_text)}")

            yield (json.dumps({
                "type": "meta",
                "req_id": req_id,
                "session_id": session_id,
                "num_chunks": len(chunks),
                "llm_ms": llm_ms,
                "split_ms": split_ms,
                "llm_streaming": False,
            }) + "\n").encode("utf-8")

            for i, chunk_text in enumerate(chunks):
                yield (json.dumps({"type": "chunk", "i": i, "text": chunk_text}) + "\n").encode("utf-8")

            yield (json.dumps({"type": "done"}) + "\n").encode("utf-8")

        finally:
            total_ms = int((perf_counter() - t_req0) * 1000)
            _tlog(req_id, f"/converse_text_stream END (fallback) total_ms={total_ms} llm_ms={llm_ms}")

    stream_fn = ndjson_stream_llm_streaming if ENABLE_LLM_STREAMING else ndjson_stream_fallback_full_then_split
    return StreamingResponse(stream_fn(), media_type="application/x-ndjson")



# import os
# import re
# import io
# import time
# import base64
# import asyncio
# import json
# import random
# from time import perf_counter
# from dataclasses import dataclass, field
# from typing import Dict, List, Optional, Any, Tuple

# import httpx
# import numpy as np
# import soundfile as sf
# from fastapi import FastAPI, UploadFile, File, Form, HTTPException
# from fastapi.responses import JSONResponse, Response, StreamingResponse
# from faster_whisper import WhisperModel

# # =========================
# # Config (env-driven)
# # =========================
# OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
# OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
# SYSTEM_PROMPT = os.getenv(
#     "SYSTEM_PROMPT",
#     "You are Cosmo, a helpful robot assistant. Your output will be spoken aloud. "
#     "Write conversational speech with short sentences and short paragraphs. "
#     "No markdown. No bullet points. No numbering. No code blocks. No emojis. "
#     "Use simple words. Avoid parentheticals. Avoid special characters like *, #, -, and /. "
#     "If giving steps, say them as sentences like: 'First, ... Next, ... Finally, ...'. "
#     "Keep answers under 6 sentences unless the user asks for more."
# )

# # Conversation tuning
# MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "12"))
# MAX_TOKENS = int(os.getenv("MAX_TOKENS", "160"))
# TEMPERATURE = float(os.getenv("TEMPERATURE", "0.4"))
# KEEP_ALIVE = os.getenv("KEEP_ALIVE", "10m")

# # STT model
# WHISPER_SIZE = os.getenv("WHISPER_SIZE", "base")
# WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
# WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# # Audio expectations
# TARGET_SR = 16000
# TARGET_CH = 1

# # TTS (Piper microservice)
# TTS_TIMEOUT_SEC = float(os.getenv("TTS_TIMEOUT_SEC", "15"))
# TTS_SERVER_URL = os.getenv("TTS_SERVER_URL", "http://127.0.0.1:9100").rstrip("/")
# TTS_DEFAULT_VOICE = os.getenv("TTS_DEFAULT_VOICE", "en_GB-alba-medium")
# DEFAULT_VOICE_NAME = TTS_DEFAULT_VOICE  # used by /health response

# # Greetings (server-side phrase dictionary)
# GREET_TEMPLATES_JSON = os.getenv(
#     "GREET_TEMPLATES_JSON",
#     '["Hi {name}.", "Hello {name}.", "Hey {name}, good to see you.", "What\'s up, {name}?", "Yo {name}."]'
# )
# GREET_FALLBACK_TEXT = os.getenv("GREET_FALLBACK_TEXT", "Hello there.")

# ENABLE_SERVER_VAD = os.getenv("ENABLE_SERVER_VAD", "false").strip().lower() in ("1", "true", "yes", "on")
# ENABLE_AUDIO_STREAMING = os.getenv("ENABLE_AUDIO_STREAMING", "true").strip().lower() in ("1", "true", "yes", "on")

# # Timing logs
# ENABLE_TIMING_LOGS = os.getenv("ENABLE_TIMING_LOGS", "true").strip().lower() in ("1", "true", "yes", "on")


# def _mk_req_id() -> str:
#     return f"{int(time.time() * 1000)}-{random.randint(1000, 9999)}"


# def _tlog(req_id: str, msg: str):
#     if ENABLE_TIMING_LOGS:
#         print(f"[timing][{req_id}] {msg}", flush=True)


# # =========================
# # Simple in-memory session store
# # =========================
# @dataclass
# class SessionState:
#     messages: List[Dict[str, str]] = field(default_factory=list)
#     updated_at: float = field(default_factory=time.time)


# SESSIONS: Dict[str, SessionState] = {}

# # Serialize TTS so we don't overlap speech
# tts_lock = asyncio.Lock()

# # =========================
# # Initialize app + engines
# # =========================
# app = FastAPI(title="Cosmo Robot Brain API (v1)", version="0.5.0")

# whisper_model: Optional[WhisperModel] = None
# tts_client: Optional[httpx.AsyncClient] = None


# @app.on_event("startup")
# async def _startup():
#     global whisper_model, tts_client, _GREET_TEMPLATES

#     whisper_model = WhisperModel(
#         WHISPER_SIZE,
#         device=WHISPER_DEVICE,
#         compute_type=WHISPER_COMPUTE_TYPE
#     )

#     SESSIONS.setdefault(
#         "default",
#         SessionState(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
#     )

#     _GREET_TEMPLATES = _load_greet_templates()

#     # Reuse a single HTTP client for TTS calls
#     tts_client = httpx.AsyncClient(timeout=httpx.Timeout(TTS_TIMEOUT_SEC, connect=5.0))


# @app.on_event("shutdown")
# async def _shutdown():
#     global tts_client
#     if tts_client is not None:
#         await tts_client.aclose()
#         tts_client = None


# # =========================
# # Helpers
# # =========================
# def _now_ms() -> int:
#     return int(time.time() * 1000)


# def _header_safe(s: str, max_len: int = 220) -> str:
#     s = (s or "").replace("\r", " ").replace("\n", " ").strip()
#     s = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in s)
#     return s[:max_len]


# def ensure_session(session_id: str) -> SessionState:
#     if session_id not in SESSIONS:
#         SESSIONS[session_id] = SessionState(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
#     st = SESSIONS[session_id]
#     st.updated_at = time.time()
#     return st


# def trim_history(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
#     if not messages:
#         return [{"role": "system", "content": SYSTEM_PROMPT}]

#     sys = messages[0] if messages[0].get("role") == "system" else {"role": "system", "content": SYSTEM_PROMPT}
#     rest = [m for m in messages if m.get("role") != "system"]
#     keep = rest[-2 * MAX_HISTORY_TURNS:]
#     return [sys] + keep


# async def decode_wav_16k_mono(upload: UploadFile) -> np.ndarray:
#     raw = await upload.read()
#     try:
#         data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Audio decode failed. Send WAV PCM. Error: {e}")

#     if data.shape[1] > 1:
#         data = np.mean(data, axis=1, keepdims=True)
#     data = data[:, 0]

#     if sr != TARGET_SR:
#         x_old = np.linspace(0, 1, num=len(data), endpoint=False)
#         new_len = int(len(data) * (TARGET_SR / sr))
#         x_new = np.linspace(0, 1, num=new_len, endpoint=False)
#         data = np.interp(x_new, x_old, data).astype(np.float32)

#     return data


# def stt_transcribe(pcm16k: np.ndarray) -> str:
#     global whisper_model
#     if whisper_model is None:
#         raise RuntimeError("Whisper model not loaded")

#     kwargs: Dict[str, Any] = {"language": "en"}

#     if ENABLE_SERVER_VAD:
#         kwargs["vad_filter"] = True
#         kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
#     else:
#         kwargs["vad_filter"] = False

#     segments, _info = whisper_model.transcribe(pcm16k, **kwargs)
#     return " ".join(seg.text.strip() for seg in segments).strip()


# async def ollama_chat(messages: List[Dict[str, str]], *, req_id: str = "") -> Dict[str, Any]:
#     payload = {
#         "model": OLLAMA_MODEL,
#         "messages": messages,
#         "stream": False,
#         "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
#         "keep_alive": KEEP_ALIVE,
#     }

#     t0 = perf_counter()
#     timeout = httpx.Timeout(120.0, connect=10.0)
#     async with httpx.AsyncClient(timeout=timeout) as client:
#         r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
#     ms = int((perf_counter() - t0) * 1000)

#     if r.status_code != 200:
#         _tlog(req_id, f"ollama_chat ERROR status={r.status_code} ms={ms} body={r.text[:200]!r}")
#         raise HTTPException(status_code=502, detail=f"Ollama error: {r.status_code} {r.text}")

#     _tlog(req_id, f"ollama_chat OK ms={ms} msgs={len(messages)} model={OLLAMA_MODEL}")
#     return r.json()


# async def tts_service_to_wav_bytes(text: str, voice_id: Optional[str], *, req_id: str = "") -> bytes:
#     """
#     Calls the Piper TTS microservice:
#       POST {TTS_SERVER_URL}/tts   (form fields: text, voice_id)
#     Returns raw WAV bytes.
#     """
#     global tts_client
#     if tts_client is None:
#         raise RuntimeError("TTS HTTP client not initialized")

#     data = {"text": text}
#     if voice_id:
#         data["voice_id"] = voice_id

#     try:
#         r = await tts_client.post(f"{TTS_SERVER_URL}/tts", data=data)
#     except httpx.TimeoutException as e:
#         _tlog(req_id, f"piper ERROR timeout after {TTS_TIMEOUT_SEC}s")
#         raise HTTPException(status_code=504, detail=f"TTS timed out after {TTS_TIMEOUT_SEC}s") from e
#     except httpx.RequestError as e:
#         _tlog(req_id, f"piper ERROR request_error {e}")
#         raise HTTPException(status_code=502, detail=f"TTS service not reachable: {e}") from e

#     if r.status_code != 200:
#         detail = (r.text or "").strip()
#         _tlog(req_id, f"piper ERROR status={r.status_code} body={detail[:200]!r}")
#         raise HTTPException(status_code=502, detail=f"TTS service error: {r.status_code} {detail}")

#     return r.content


# async def run_tts_timed(
#     text: str,
#     voice_id: Optional[str],
#     *,
#     req_id: str = "",
#     label: str = ""
# ) -> Tuple[bytes, Dict[str, int]]:
#     """
#     Measures:
#       - time waiting for the tts_lock
#       - time spent in Piper service call
#     """
#     wait0 = perf_counter()
#     async with tts_lock:
#         lock_wait_ms = int((perf_counter() - wait0) * 1000)

#         t0 = perf_counter()
#         wav = await tts_service_to_wav_bytes(text, voice_id, req_id=req_id)
#         piper_ms = int((perf_counter() - t0) * 1000)

#     total_ms = lock_wait_ms + piper_ms
#     _tlog(
#         req_id,
#         f"tts OK ms={total_ms} (lock_wait={lock_wait_ms} piper={piper_ms}) "
#         f"chars={len(text)} voice={(voice_id or TTS_DEFAULT_VOICE)} label={label}"
#     )
#     return wav, {"tts_total": total_ms, "tts_lock_wait": lock_wait_ms, "tts_piper": piper_ms}


# async def run_tts(text: str, voice_id: Optional[str], *, req_id: str = "", label: str = "") -> bytes:
#     wav, _meta = await run_tts_timed(text, voice_id, req_id=req_id, label=label)
#     return wav


# def _load_greet_templates() -> List[str]:
#     try:
#         templates = json.loads(GREET_TEMPLATES_JSON)
#         if isinstance(templates, list):
#             templates = [str(t).strip() for t in templates if str(t).strip()]
#             if templates:
#                 return templates
#     except Exception:
#         pass
#     return ["Hi {name}.", "Hello {name}.", "Hey {name}, good to see you."]


# _GREET_TEMPLATES: List[str] = _load_greet_templates()


# def make_random_greeting(name: Optional[str]) -> str:
#     name = (name or "").strip()
#     if not name:
#         return GREET_FALLBACK_TEXT

#     tmpl = random.choice(_GREET_TEMPLATES)
#     if "{name}" in tmpl:
#         return tmpl.format(name=name)

#     if tmpl.endswith(("!", ".", "?")):
#         return f"{tmpl[:-1]} {name}{tmpl[-1]}"
#     return f"{tmpl} {name}"


# def split_and_coalesce(text: str, *, min_chars: int = 120, max_chars: int = 280) -> List[str]:
#     """
#     Turn an LLM reply into speakable chunks:
#     - sentence-ish split
#     - then merge tiny fragments (like "1.") into bigger chunks
#     """
#     text = (text or "").strip()
#     if not text:
#         return []

#     parts = re.split(r"(?<=[.!?])\s+", text)
#     parts = [p.strip() for p in parts if p.strip()]

#     chunks: List[str] = []
#     buf = ""

#     def flush():
#         nonlocal buf
#         if buf.strip():
#             chunks.append(buf.strip())
#         buf = ""

#     for p in parts:
#         if re.fullmatch(r"(\d+[\.\)]|[-•\*#])", p) or len(p) < 8:
#             buf = (buf + " " + p).strip() if buf else p
#             continue

#         candidate = (buf + " " + p).strip() if buf else p
#         if len(candidate) <= max_chars:
#             buf = candidate
#         else:
#             if buf and len(buf) < min_chars:
#                 buf = candidate
#             else:
#                 flush()
#                 buf = p

#     flush()
#     return chunks


# # =========================
# # Routes
# # =========================
# @app.get("/health")
# async def health():
#     t0 = time.time()
#     tags_ok = False
#     tags: List[str] = []
#     err = None

#     try:
#         async with httpx.AsyncClient(timeout=10.0) as client:
#             r = await client.get(f"{OLLAMA_URL}/api/tags")
#             r.raise_for_status()
#             data = r.json()
#             tags = [m.get("name") for m in data.get("models", [])]
#             tags_ok = True
#     except Exception as e:
#         err = str(e)

#     probe_ms = None
#     if tags_ok:
#         try:
#             probe_start = time.time()
#             async with httpx.AsyncClient(timeout=30.0) as client:
#                 r = await client.post(
#                     f"{OLLAMA_URL}/api/generate",
#                     json={"model": OLLAMA_MODEL, "prompt": "Reply with: pong", "stream": False, "keep_alive": KEEP_ALIVE},
#                 )
#                 r.raise_for_status()
#             probe_ms = int((time.time() - probe_start) * 1000)
#         except Exception as e:
#             err = f"inference probe failed: {e}"

#     tts_ok = False
#     try:
#         async with httpx.AsyncClient(timeout=5.0) as client:
#             r = await client.get(f"{TTS_SERVER_URL}/health")
#             tts_ok = (r.status_code == 200)
#     except Exception:
#         tts_ok = False

#     return {
#         "ok": True,
#         "server_time_ms": _now_ms(),
#         "ollama_url": OLLAMA_URL,
#         "ollama_reachable": tags_ok,
#         "configured_model": OLLAMA_MODEL,
#         "available_models": tags,
#         "latency_ms": int((time.time() - t0) * 1000),
#         "inference_probe_ms": probe_ms,
#         "stt_model": WHISPER_SIZE,
#         "tts_backend": f"Piper TTS Service ({TTS_SERVER_URL})",
#         "tts_service_reachable": tts_ok,
#         "tts_voice_default": DEFAULT_VOICE_NAME,
#         "tts_timeout_sec": TTS_TIMEOUT_SEC,
#         "error": err,
#     }


# @app.post("/tts")
# async def tts(
#     text: str = Form(...),
#     voice_id: Optional[str] = Form(None),
# ):
#     req_id = _mk_req_id()
#     t_req0 = perf_counter()

#     txt = (text or "").strip()
#     if not txt:
#         raise HTTPException(status_code=400, detail="Empty text")

#     _tlog(req_id, f"/tts START chars={len(txt)} voice={(voice_id or TTS_DEFAULT_VOICE)}")
#     wav_bytes = await run_tts(txt, voice_id, req_id=req_id, label="/tts")

#     headers = {
#         "X-TTS-Text": _header_safe(txt),
#         "X-Voice-Id": _header_safe(voice_id or TTS_DEFAULT_VOICE, 64),
#         "X-Req-Id": _header_safe(req_id, 64),
#     }

#     _tlog(req_id, f"/tts END total_ms={int((perf_counter() - t_req0) * 1000)}")
#     return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


# @app.post("/greet_tts")
# async def greet_tts(
#     name: str = Form(...),
#     voice_id: Optional[str] = Form(None),
# ):
#     req_id = _mk_req_id()
#     t_req0 = perf_counter()

#     nm = (name or "").strip()
#     if not nm:
#         raise HTTPException(status_code=400, detail="Empty name")

#     greet_text = make_random_greeting(nm)
#     _tlog(req_id, f"/greet_tts START name={nm!r} chars={len(greet_text)} voice={(voice_id or TTS_DEFAULT_VOICE)}")

#     wav_bytes = await run_tts(greet_text, voice_id, req_id=req_id, label="/greet_tts")

#     headers = {
#         "X-Greet-Text": _header_safe(greet_text),
#         "X-Name": _header_safe(nm, 64),
#         "X-Voice-Id": _header_safe(voice_id or TTS_DEFAULT_VOICE, 64),
#         "X-Req-Id": _header_safe(req_id, 64),
#     }

#     _tlog(req_id, f"/greet_tts END total_ms={int((perf_counter() - t_req0) * 1000)}")
#     return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


# @app.post("/converse")
# async def converse(
#     audio: UploadFile = File(...),
#     session_id: str = Form("default"),
#     return_audio: bool = Form(True),
#     voice_id: Optional[str] = Form(None),
# ):
#     req_id = _mk_req_id()
#     t_req0 = perf_counter()
#     _tlog(req_id, f"/converse START session_id={session_id!r} return_audio={return_audio}")

#     # 1) Decode / normalize
#     t_decode0 = perf_counter()
#     pcm16k = await decode_wav_16k_mono(audio)
#     decode_ms = int((perf_counter() - t_decode0) * 1000)

#     # 2) STT
#     t_stt0 = perf_counter()
#     transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
#     stt_ms = int((perf_counter() - t_stt0) * 1000)

#     if not transcript:
#         _tlog(req_id, f"/converse END early (no transcript) total_ms={int((perf_counter()-t_req0)*1000)}")
#         raise HTTPException(status_code=400, detail="No speech detected. Try a longer clip or speak closer.")

#     # 3) Session
#     st = ensure_session(session_id)
#     st.messages = trim_history(st.messages)
#     st.messages.append({"role": "user", "content": transcript})

#     # 4) LLM
#     t_llm0 = perf_counter()
#     chat_json = await ollama_chat(st.messages, req_id=req_id)
#     llm_ms = int((perf_counter() - t_llm0) * 1000)

#     assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"

#     st.messages.append({"role": "assistant", "content": assistant_text})
#     st.messages = trim_history(st.messages)

#     # 5) Optional TTS (base64)
#     tts_ms = None
#     audio_b64 = None
#     if return_audio:
#         t_tts0 = perf_counter()
#         wav_bytes = await run_tts(assistant_text, voice_id, req_id=req_id, label="/converse_full")
#         tts_ms = int((perf_counter() - t_tts0) * 1000)
#         audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

#     total_ms = int((perf_counter() - t_req0) * 1000)
#     _tlog(req_id, f"/converse END total_ms={total_ms} decode_ms={decode_ms} stt_ms={stt_ms} llm_ms={llm_ms} tts_ms={tts_ms}")

#     return JSONResponse(
#         {
#             "req_id": req_id,
#             "session_id": session_id,
#             "transcript": transcript,
#             "assistant_text": assistant_text,
#             "audio_wav_base64": audio_b64,
#             "timings_ms": {
#                 "decode": decode_ms,
#                 "stt": stt_ms,
#                 "llm": llm_ms,
#                 "tts": tts_ms,
#                 "total": decode_ms + stt_ms + llm_ms + (tts_ms or 0),
#             },
#             "ollama_meta": {
#                 "model": chat_json.get("model"),
#                 "done_reason": chat_json.get("done_reason"),
#             },
#         }
#     )


# @app.post("/converse_audio")
# async def converse_audio(
#     audio: UploadFile = File(...),
#     session_id: str = Form("default"),
#     voice_id: Optional[str] = Form(None),
# ):
#     req_id = _mk_req_id()
#     t_req0 = perf_counter()
#     _tlog(req_id, f"/converse_audio START session_id={session_id!r}")

#     pcm16k = await decode_wav_16k_mono(audio)

#     t_stt0 = perf_counter()
#     transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
#     stt_ms = int((perf_counter() - t_stt0) * 1000)
#     if not transcript:
#         _tlog(req_id, f"/converse_audio END early (no transcript) total_ms={int((perf_counter()-t_req0)*1000)}")
#         raise HTTPException(status_code=400, detail="No speech detected. Try a longer clip or speak closer.")

#     st = ensure_session(session_id)
#     st.messages = trim_history(st.messages)
#     st.messages.append({"role": "user", "content": transcript})

#     t_llm0 = perf_counter()
#     chat_json = await ollama_chat(st.messages, req_id=req_id)
#     llm_ms = int((perf_counter() - t_llm0) * 1000)

#     assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"

#     st.messages.append({"role": "assistant", "content": assistant_text})
#     st.messages = trim_history(st.messages)

#     t_tts0 = perf_counter()
#     wav_bytes = await run_tts(assistant_text, voice_id, req_id=req_id, label="/converse_audio")
#     tts_ms = int((perf_counter() - t_tts0) * 1000)

#     total_ms = int((perf_counter() - t_req0) * 1000)
#     _tlog(req_id, f"/converse_audio END total_ms={total_ms} stt_ms={stt_ms} llm_ms={llm_ms} tts_ms={tts_ms}")

#     headers = {
#         "X-Req-Id": _header_safe(req_id, 64),
#         "X-Session-Id": _header_safe(session_id, 64),
#         "X-Transcript": _header_safe(transcript),
#         "X-Assistant-Text": _header_safe(assistant_text),
#     }
#     return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


# @app.post("/vision")
# async def vision_stub():
#     raise HTTPException(status_code=501, detail="Vision endpoint not implemented yet (stub).")


# @app.post("/transcribe")
# async def transcribe(
#     audio: UploadFile = File(...),
# ):
#     req_id = _mk_req_id()
#     t_req0 = perf_counter()

#     t0 = perf_counter()
#     pcm16k = await decode_wav_16k_mono(audio)
#     decode_ms = int((perf_counter() - t0) * 1000)

#     t1 = perf_counter()
#     transcript = await asyncio.to_thread(stt_transcribe, pcm16k)
#     stt_ms = int((perf_counter() - t1) * 1000)

#     total_ms = int((perf_counter() - t_req0) * 1000)
#     _tlog(req_id, f"/transcribe END total_ms={total_ms} decode_ms={decode_ms} stt_ms={stt_ms} vad={ENABLE_SERVER_VAD}")

#     return {
#         "req_id": req_id,
#         "transcript": transcript,
#         "timings_ms": {"decode": decode_ms, "stt": stt_ms, "total": decode_ms + stt_ms},
#     }


# @app.post("/converse_text_audio")
# async def converse_text_audio(
#     text: str = Form(...),
#     session_id: str = Form("default"),
#     voice_id: Optional[str] = Form(None),
# ):
#     req_id = _mk_req_id()
#     t_req0 = perf_counter()

#     st = ensure_session(session_id)
#     st.messages = trim_history(st.messages)

#     user_text = (text or "").strip()
#     if not user_text:
#         raise HTTPException(status_code=400, detail="Empty text")

#     _tlog(req_id, f"/converse_text_audio START session_id={session_id!r} user_chars={len(user_text)}")
#     st.messages.append({"role": "user", "content": user_text})

#     t_llm0 = perf_counter()
#     chat_json = await ollama_chat(st.messages, req_id=req_id)
#     llm_ms = int((perf_counter() - t_llm0) * 1000)

#     assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
#     st.messages.append({"role": "assistant", "content": assistant_text})
#     st.messages = trim_history(st.messages)

#     t_tts0 = perf_counter()
#     wav_bytes = await run_tts(assistant_text, voice_id, req_id=req_id, label="/converse_text_audio")
#     tts_ms = int((perf_counter() - t_tts0) * 1000)

#     total_ms = int((perf_counter() - t_req0) * 1000)
#     _tlog(req_id, f"/converse_text_audio END total_ms={total_ms} llm_ms={llm_ms} tts_ms={tts_ms} reply_chars={len(assistant_text)}")

#     headers = {
#         "X-Req-Id": _header_safe(req_id, 64),
#         "X-Session-Id": _header_safe(session_id, 64),
#         "X-User-Text": _header_safe(user_text),
#         "X-Assistant-Text": _header_safe(assistant_text),
#     }
#     return Response(content=wav_bytes, media_type="audio/wav", headers=headers)


# @app.post("/converse_text_audio_chunked")
# async def converse_text_audio_chunked(
#     text: str = Form(...),
#     session_id: str = Form("default"),
#     voice_id: Optional[str] = Form(None),
# ):
#     if not ENABLE_AUDIO_STREAMING:
#         raise HTTPException(status_code=404, detail="Chunked audio streaming is disabled (ENABLE_AUDIO_STREAMING=false)")

#     req_id = _mk_req_id()
#     t_req0 = perf_counter()

#     user_text = (text or "").strip()
#     if not user_text:
#         raise HTTPException(status_code=400, detail="Empty text")

#     _tlog(req_id, f"/converse_text_audio_chunked START session_id={session_id!r} user_chars={len(user_text)} voice={(voice_id or TTS_DEFAULT_VOICE)}")

#     st = ensure_session(session_id)
#     st.messages = trim_history(st.messages)
#     st.messages.append({"role": "user", "content": user_text})

#     t_llm0 = perf_counter()
#     chat_json = await ollama_chat(st.messages, req_id=req_id)
#     llm_ms = int((perf_counter() - t_llm0) * 1000)

#     assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
#     st.messages.append({"role": "assistant", "content": assistant_text})
#     st.messages = trim_history(st.messages)

#     t_split0 = perf_counter()
#     chunks = split_and_coalesce(assistant_text, min_chars=200, max_chars=420)
#     split_ms = int((perf_counter() - t_split0) * 1000)

#     _tlog(req_id, f"/converse_text_audio_chunked prepared llm_ms={llm_ms} split_ms={split_ms} chunks={len(chunks)} reply_chars={len(assistant_text)}")

#     async def event_stream():
#         tts_total = 0
#         try:
#             header = {
#                 "type": "meta",
#                 "req_id": req_id,
#                 "session_id": session_id,
#                 "voice_id": voice_id,
#                 "num_chunks": len(chunks),
#                 "llm_ms": llm_ms,
#                 "split_ms": split_ms,
#             }
#             yield (json.dumps(header) + "\n").encode("utf-8")

#             for i, chunk_text in enumerate(chunks):
#                 wav_bytes, tmeta = await run_tts_timed(chunk_text, voice_id, req_id=req_id, label=f"chunk_{i}")
#                 tts_total += tmeta["tts_total"]

#                 payload = {
#                     "type": "chunk",
#                     "i": i,
#                     "text": chunk_text,
#                     "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
#                     "tts_ms": tmeta["tts_total"],
#                     "tts_lock_wait_ms": tmeta["tts_lock_wait"],
#                     "tts_piper_ms": tmeta["tts_piper"],
#                 }
#                 yield (json.dumps(payload) + "\n").encode("utf-8")

#             yield (json.dumps({"type": "done"}) + "\n").encode("utf-8")
#         finally:
#             total_ms = int((perf_counter() - t_req0) * 1000)
#             _tlog(req_id, f"/converse_text_audio_chunked END total_ms={total_ms} llm_ms={llm_ms} tts_total_ms={tts_total}")

#     return StreamingResponse(event_stream(), media_type="application/x-ndjson")


# @app.post("/converse_text_stream")
# async def converse_text_stream(
#     text: str = Form(...),
#     session_id: str = Form("default"),
# ):
#     if not ENABLE_AUDIO_STREAMING:
#         raise HTTPException(status_code=404, detail="Streaming is disabled (ENABLE_AUDIO_STREAMING=false)")

#     req_id = _mk_req_id()
#     t_req0 = perf_counter()

#     user_text = (text or "").strip()
#     if not user_text:
#         raise HTTPException(status_code=400, detail="Empty text")

#     _tlog(req_id, f"/converse_text_stream START session_id={session_id!r} user_chars={len(user_text)}")

#     st = ensure_session(session_id)
#     st.messages = trim_history(st.messages)
#     st.messages.append({"role": "user", "content": user_text})

#     t_llm0 = perf_counter()
#     chat_json = await ollama_chat(st.messages, req_id=req_id)
#     llm_ms = int((perf_counter() - t_llm0) * 1000)

#     assistant_text = (chat_json.get("message") or {}).get("content", "").strip() or "(no response)"
#     st.messages.append({"role": "assistant", "content": assistant_text})
#     st.messages = trim_history(st.messages)

#     t_split0 = perf_counter()
#     chunks = split_and_coalesce(assistant_text)  # keep defaults for text streaming
#     split_ms = int((perf_counter() - t_split0) * 1000)

#     _tlog(req_id, f"/converse_text_stream prepared llm_ms={llm_ms} split_ms={split_ms} chunks={len(chunks)} reply_chars={len(assistant_text)}")

#     async def ndjson_stream():
#         try:
#             yield (json.dumps({
#                 "type": "meta",
#                 "req_id": req_id,
#                 "session_id": session_id,
#                 "num_chunks": len(chunks),
#                 "llm_ms": llm_ms,
#                 "split_ms": split_ms,
#             }) + "\n").encode("utf-8")

#             for i, chunk_text in enumerate(chunks):
#                 yield (json.dumps({
#                     "type": "chunk",
#                     "i": i,
#                     "text": chunk_text,
#                 }) + "\n").encode("utf-8")

#             yield (json.dumps({"type": "done"}) + "\n").encode("utf-8")
#         finally:
#             total_ms = int((perf_counter() - t_req0) * 1000)
#             _tlog(req_id, f"/converse_text_stream END total_ms={total_ms} llm_ms={llm_ms} (tts happens via /tts)")

#     return StreamingResponse(ndjson_stream(), media_type="application/x-ndjson")
