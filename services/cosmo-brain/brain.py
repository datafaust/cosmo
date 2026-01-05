#!/usr/bin/env python3
"""
cosmo-brain (v2) — Option 2 (greet intent)

Responsibilities:
- Subscribe to MQTT events from vision/audio
- Maintain task memory (SQLite): last_seen_ts, last_greeted_ts
- Decide actions deterministically (greet cooldown, optional confidence gate)
- Publish actions back to MQTT:
    - Greetings: publish intent to cosmo/audio/greet (Option 2)
    - Other speech: publish to cosmo/audio/speech_say (kept for compatibility/future skills)

Compatible with paho-mqtt 2.x (Callback API v2).
"""

import json
import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv
import paho.mqtt.client as mqtt

from memory import connect, ensure_schema, get_person, upsert_person, log_task, now_ts
from skills import should_greet, make_greet_action


# ----------------------------
# Defaults (override via env)
# ----------------------------
DEFAULT_TOPIC_FACE_IDENTIFIED = "cosmo/vision/face_identified"
DEFAULT_TOPIC_FACE_LOST = "cosmo/vision/face_lost"
DEFAULT_TOPIC_TRANSCRIPT = "cosmo/audio/transcript"

DEFAULT_TOPIC_SPEECH_SAY = "cosmo/audio/speech_say"
DEFAULT_TOPIC_AUDIO_GREET = "cosmo/audio/greet"

DEFAULT_SUBSCRIBE_TOPIC = "cosmo/#"

# Greeting publish mode:
# - "intent" (recommended): publish to cosmo/audio/greet so cosmo-audio calls /greet_tts
# - "say" (legacy): publish text directly to cosmo/audio/speech_say
DEFAULT_GREET_PUBLISH_MODE = "intent"


# ----------------------------
# Env helpers
# ----------------------------
def getenv_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def getenv_float(name: str, default: float) -> float:
    v = os.getenv(name)
    if v is None or not v.strip():
        return default
    try:
        return float(v.strip())
    except Exception:
        return default


def getenv_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None or not v.strip():
        return default
    try:
        return int(v.strip())
    except Exception:
        return default


def _safe_preview(b: bytes, max_len: int = 200) -> str:
    try:
        return b[:max_len].decode("utf-8", errors="replace")
    except Exception:
        return repr(b[:max_len])


def _load_person_name_map(json_text: str) -> Dict[str, str]:
    """
    Optional mapping to control how names are spoken/displayed.
    Example env:
      PERSON_NAME_MAP_JSON={"fausto":"Fausto"}
    """
    if not json_text:
        return {}
    try:
        obj = json.loads(json_text)
        if isinstance(obj, dict):
            out: Dict[str, str] = {}
            for k, v in obj.items():
                ks = str(k).strip()
                vs = str(v).strip()
                if ks and vs:
                    out[ks] = vs
            return out
    except Exception:
        pass
    return {}


# ----------------------------
# Publishing helpers
# ----------------------------
def publish_json(client: mqtt.Client, topic: str, payload: Dict[str, Any]) -> None:
    info = client.publish(topic, json.dumps(payload), qos=0, retain=False)
    if info.rc != mqtt.MQTT_ERR_SUCCESS:
        print(f"[brain] WARN publish rc={info.rc} topic={topic}")


def publish_say(client: mqtt.Client, topic: str, text: str) -> None:
    publish_json(client, topic, {"text": text, "ts": now_ts()})


def publish_greet_intent(
    client: mqtt.Client,
    topic: str,
    *,
    person_id: str,
    display_name: str,
    ts: int,
    voice_id: Optional[str] = None,
) -> None:
    payload: Dict[str, Any] = {
        # wake_vad_loop.py expects "name" for /greet_tts
        "name": display_name,
        # keep person_id too (useful later)
        "person_id": person_id,
        "ts": ts,
    }
    if voice_id:
        payload["voice_id"] = voice_id
    publish_json(client, topic, payload)


# ----------------------------
# MQTT callbacks (Callback API v2)
# ----------------------------
def on_connect(client, userdata, flags, reason_code, properties):
    cfg = userdata["cfg"]
    print(f"[brain] MQTT connected reason_code={reason_code}")

    sub_topic = cfg["MQTT_SUBSCRIBE_TOPIC"]
    res, mid = client.subscribe(sub_topic, qos=0)
    print(f"[brain] subscribe '{sub_topic}' -> res={res} mid={mid}")

    # Optional explicit subscriptions (redundant but clearer in logs)
    for t in (cfg["TOPIC_FACE_IDENTIFIED"], cfg["TOPIC_FACE_LOST"], cfg["TOPIC_TRANSCRIPT"]):
        res2, mid2 = client.subscribe(t, qos=0)
        print(f"[brain] subscribe '{t}' -> res={res2} mid={mid2}")


def on_disconnect(client, userdata, reason_code, properties):
    print(f"[brain] MQTT disconnected reason_code={reason_code}")


def on_message(client, userdata, msg):
    db = userdata["db"]
    cfg = userdata["cfg"]

    raw = msg.payload or b""
    if cfg["DEBUG_PRINT_ALL_MESSAGES"]:
        print(f"[brain] RX topic={msg.topic} payload={_safe_preview(raw)}")

    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        print(f"[brain] Bad JSON on {msg.topic}: {raw[:120]!r}")
        return

    # --- Face identified ---
    if msg.topic == cfg["TOPIC_FACE_IDENTIFIED"]:
        person_id = str(payload.get("person_id", "unknown") or "unknown")
        ts = int(payload.get("ts", now_ts()))
        confidence = payload.get("confidence", None)

        # Update presence state (always)
        st = get_person(db, person_id)
        st.last_seen_ts = ts
        upsert_person(db, st)

        # Optional confidence gate
        min_conf = cfg["GREET_MIN_CONFIDENCE"]
        if confidence is not None:
            try:
                if float(confidence) < float(min_conf):
                    print(f"[brain] skip greet: confidence {confidence} < min {min_conf}")
                    return
            except Exception:
                # If confidence is weird type, don't block
                pass

        cooldown_h = float(cfg["GREET_COOLDOWN_HOURS"])
        ok = (person_id != "unknown") and should_greet(ts, st.last_greeted_ts, cooldown_h)

        if not ok:
            print(
                f"[brain] no-greet person_id={person_id} "
                f"last_greeted_ts={st.last_greeted_ts} cooldown_h={cooldown_h}"
            )
            return

        # Compute display name (for speech friendliness)
        display_name = cfg["PERSON_NAME_MAP"].get(person_id, person_id)
        if display_name == person_id:
            # simple formatting: "fausto" -> "Fausto"
            display_name = display_name.strip()
            if display_name.islower():
                display_name = display_name.title()

        mode = (cfg["GREET_PUBLISH_MODE"] or "intent").strip().lower()

        if mode == "say":
            # Legacy: publish text directly (kept for compatibility)
            action = make_greet_action(display_name)
            publish_say(client, cfg["TOPIC_SPEECH_SAY"], action.text)
        else:
            # Option 2: publish greet intent, audio service will call /greet_tts
            publish_greet_intent(
                client,
                cfg["TOPIC_AUDIO_GREET"],
                person_id=person_id,
                display_name=display_name,
                ts=ts,
                voice_id=cfg["VOICE_ID"] or None,
            )

        # Persist greet
        st.last_greeted_ts = ts
        upsert_person(db, st)

        log_task(
            db,
            "greet_person",
            ts=ts,
            person_id=person_id,
            meta_json=json.dumps(
                {
                    "source": "vision",
                    "confidence": confidence,
                    "mode": mode,
                    "display_name": display_name,
                }
            ),
        )

        print(f"[brain] greeted {person_id} as {display_name!r} mode={mode} conf={confidence}")
        return

    # --- Transcript (optional: future intent routing) ---
    if msg.topic == cfg["TOPIC_TRANSCRIPT"]:
        text = payload.get("text", "")
        ts = int(payload.get("ts", now_ts()))
        # Keep as debug print for now (doesn't change DB)
        print(f"[brain] transcript @ {ts}: {text!r}")
        return

    # --- Face lost (optional; future presence logic) ---
    if msg.topic == cfg["TOPIC_FACE_LOST"]:
        person_id = payload.get("person_id", "unknown")
        ts = int(payload.get("ts", now_ts()))
        track_id = payload.get("track_id", None)
        print(f"[brain] face_lost @ {ts}: person_id={person_id} track_id={track_id}")
        return


def main():
    # Load env
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=True)

    cfg = {
        # MQTT broker
        "MQTT_HOST": os.getenv("MQTT_HOST", "127.0.0.1"),
        "MQTT_PORT": int(os.getenv("MQTT_PORT", "1883")),
        "MQTT_USERNAME": os.getenv("MQTT_USERNAME", ""),
        "MQTT_PASSWORD": os.getenv("MQTT_PASSWORD", ""),

        # SQLite
        "SQLITE_PATH": os.getenv("SQLITE_PATH", "./cosmo_brain.db"),

        # Behavior knobs
        "GREET_COOLDOWN_HOURS": getenv_float("GREET_COOLDOWN_HOURS", 8.0),
        "GREET_MIN_CONFIDENCE": getenv_float("GREET_MIN_CONFIDENCE", 0.0),
        "GREET_PUBLISH_MODE": os.getenv("GREET_PUBLISH_MODE", DEFAULT_GREET_PUBLISH_MODE),

        # Optional: force a voice_id passed through to audio/server
        "VOICE_ID": os.getenv("VOICE_ID", "").strip(),

        # Topics
        "TOPIC_FACE_IDENTIFIED": os.getenv("MQTT_TOPIC_FACE_IDENTIFIED", DEFAULT_TOPIC_FACE_IDENTIFIED),
        "TOPIC_FACE_LOST": os.getenv("MQTT_TOPIC_FACE_LOST", DEFAULT_TOPIC_FACE_LOST),
        "TOPIC_TRANSCRIPT": os.getenv("MQTT_TOPIC_TRANSCRIPT", DEFAULT_TOPIC_TRANSCRIPT),

        "TOPIC_SPEECH_SAY": os.getenv("MQTT_TOPIC_SPEECH_SAY", DEFAULT_TOPIC_SPEECH_SAY),
        "TOPIC_AUDIO_GREET": os.getenv("MQTT_TOPIC_GREET", DEFAULT_TOPIC_AUDIO_GREET),

        # Subscription
        "MQTT_SUBSCRIBE_TOPIC": os.getenv("MQTT_SUBSCRIBE_TOPIC", DEFAULT_SUBSCRIBE_TOPIC),

        # Debug
        "DEBUG_PRINT_ALL_MESSAGES": getenv_bool("DEBUG_PRINT_ALL_MESSAGES", True),

        # Name formatting map
        "PERSON_NAME_MAP": _load_person_name_map(os.getenv("PERSON_NAME_MAP_JSON", "")),
    }

    db_path = os.path.abspath(cfg["SQLITE_PATH"])
    print(f"[brain] sqlite={db_path}")
    db = connect(db_path)
    ensure_schema(db)

    # paho-mqtt 2.x Callback API v2
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        userdata={"db": db, "cfg": cfg},
        client_id="cosmo-brain",
    )

    if cfg["MQTT_USERNAME"]:
        client.username_pw_set(cfg["MQTT_USERNAME"], cfg["MQTT_PASSWORD"])

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    print(f"[brain] greet_mode={cfg['GREET_PUBLISH_MODE']} greet_topic={cfg['TOPIC_AUDIO_GREET']}")
    print(f"[brain] connecting MQTT {cfg['MQTT_HOST']}:{cfg['MQTT_PORT']}")
    client.connect(cfg["MQTT_HOST"], cfg["MQTT_PORT"], keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
