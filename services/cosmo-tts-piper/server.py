# services/cosmo-tts-piper/server.py
import os
import io
import json
import asyncio
import wave
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import Response

from piper.voice import PiperVoice


# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

PIPER_VOICE_DIR = Path(
    os.getenv("PIPER_VOICE_DIR", str(BASE_DIR / "assets" / "tts" / "piper-voices"))
)
PIPER_DEFAULT_VOICE = os.getenv("PIPER_DEFAULT_VOICE", "en_GB-alba-medium")

# Optional aliases: {"alba":"en_GB-alba-medium"}
try:
    PIPER_VOICE_ALIASES = json.loads(os.getenv("PIPER_VOICE_ALIASES_JSON", "{}")) or {}
except Exception:
    PIPER_VOICE_ALIASES = {}


# ------------------------------------------------------------
# App + warm cache
# ------------------------------------------------------------
app = FastAPI(title="Cosmo Piper TTS Service", version="0.1.0")

_voice_cache: Dict[str, PiperVoice] = {}
_tts_lock = asyncio.Lock()


def resolve_voice_stem(voice_id: Optional[str]) -> str:
    """Return the voice stem (filename without .onnx / .onnx.json)."""
    if not voice_id:
        return PIPER_DEFAULT_VOICE

    v = voice_id.strip()
    key = v.lower()

    # Alias support
    if key in PIPER_VOICE_ALIASES:
        v = str(PIPER_VOICE_ALIASES[key]).strip()

    # Strip extensions if provided
    if v.endswith(".onnx.json"):
        v = v[:-10]
    elif v.endswith(".onnx"):
        v = v[:-5]

    # Prevent path traversal
    return v.replace("\\", "/").split("/")[-1]


def load_voice(voice_stem: str) -> PiperVoice:
    """Load and cache a Piper voice (kept warm in memory)."""
    if voice_stem in _voice_cache:
        return _voice_cache[voice_stem]

    model_path = PIPER_VOICE_DIR / f"{voice_stem}.onnx"
    cfg_path = PIPER_VOICE_DIR / f"{voice_stem}.onnx.json"

    if not model_path.exists():
        raise HTTPException(status_code=400, detail=f"Missing model: {model_path}")
    if not cfg_path.exists():
        raise HTTPException(status_code=400, detail=f"Missing config: {cfg_path}")

    voice = PiperVoice.load(str(model_path))
    _voice_cache[voice_stem] = voice
    return voice


@app.on_event("startup")
def startup():
    """Warm-load the default voice at startup."""
    PIPER_VOICE_DIR.mkdir(parents=True, exist_ok=True)
    load_voice(PIPER_DEFAULT_VOICE)


@app.get("/health")
def health():
    return {
        "ok": True,
        "voice_dir": str(PIPER_VOICE_DIR),
        "default_voice": PIPER_DEFAULT_VOICE,
        "loaded_voices": sorted(_voice_cache.keys()),
    }


@app.post("/tts")
async def tts(text: str = Form(...), voice_id: Optional[str] = Form(None)):
    txt = (text or "").strip()
    if not txt:
        raise HTTPException(status_code=400, detail="Empty text")

    voice_stem = resolve_voice_stem(voice_id)

    async with _tts_lock:
        voice = load_voice(voice_stem)

        # Piper expects a wave.Wave_write object here (not a BytesIO directly)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)  # 16-bit PCM
            voice.synthesize_wav(txt, wav_file)

        wav_bytes = buf.getvalue()

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"X-Voice-Id": voice_stem},
    )
