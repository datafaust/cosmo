#!/usr/bin/env python3
"""
cosmo-brain (v2.1) — Option 2 (greet intent) + Telemetry for HUD

Responsibilities:
- Subscribe to MQTT events from vision/audio
- Maintain task memory (SQLite): last_seen_ts, last_greeted_ts
- Decide actions deterministically (greet cooldown, optional confidence gate)
- Publish actions back to MQTT:
    - Greetings: publish intent to cosmo/audio/greet (Option 2)
    - Other speech: publish to cosmo/audio/speech_say (compat/future skills)

Telemetry (for cosmo-hud overlay):
- cosmo/brain/status   (retained): version, uptime
- cosmo/brain/state    (retained): presence snapshot
- cosmo/brain/event    (non-retained): human-readable timeline
- cosmo/brain/decision (non-retained): decision reason/outcome

Compatible with paho-mqtt 2.x (Callback API v2).
"""

import json
import os
import time
import uuid
import threading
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

# Greet publish mode:
# - "intent" (recommended): publish to cosmo/audio/greet so cosmo-audio calls /greet_tts
# - "say" (legacy): publish text directly to cosmo/audio/speech_say
DEFAULT_GREET_PUBLISH_MODE = "intent"

# Telemetry topics
DEFAULT_TOPIC_BRAIN_STATUS = "cosmo/brain/status"
DEFAULT_TOPIC_BRAIN_STATE = "cosmo/brain/state"
DEFAULT_TOPIC_BRAIN_EVENT = "cosmo/brain/event"
DEFAULT_TOPIC_BRAIN_DECISION = "cosmo/brain/decision"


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
def publish_json(client: mqtt.Client, topic: str, payload: Dict[str, Any], *, retain: bool = False) -> None:
    info = client.publish(topic, json.dumps(payload), qos=0, retain=retain)
    if info.rc != mqtt.MQTT_ERR_SUCCESS:
        print(f"[brain] WARN publish rc={info.rc} topic={topic}")


def publish_say(client: mqtt.Client, topic: str, text: str) -> None:
    publish_json(client, topic, {"text": text, "ts": now_ts()}, retain=False)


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
        "name": display_name,     # wake_vad_loop / cosmo-audio uses for /greet_tts
        "person_id": person_id,   # keep for logging/debug
        "ts": ts,
    }
    if voice_id:
        payload["voice_id"] = voice_id
    publish_json(client, topic, payload, retain=False)


# ----------------------------
# Telemetry helpers
# ----------------------------
def _cooldown_remaining_s(now_ts_i: int, last_greeted_ts: Optional[int], cooldown_h: float) -> int:
    if not last_greeted_ts:
        return 0
    cd_s = int(float(cooldown_h) * 3600.0)
    rem = (int(last_greeted_ts) + cd_s) - int(now_ts_i)
    return max(0, rem)


def _make_event(*, event: str, summary: str, ts: int, corr_id: str, **extra) -> Dict[str, Any]:
    out = {"ts": ts, "event": event, "summary": summary, "corr_id": corr_id}
    out.update(extra)
    return out


def _make_decision(*, decision: str, outcome: str, reason: str, ts: int, corr_id: str, **extra) -> Dict[str, Any]:
    out = {"ts": ts, "decision": decision, "outcome": outcome, "reason": reason, "corr_id": corr_id}
    out.update(extra)
    return out


# ----------------------------
# In-memory presence cache for HUD
# ----------------------------
_presence_lock = threading.Lock()
_presence: Dict[str, Dict[str, Any]] = {}


def _presence_update(person_id: str, *, last_seen_ts: int, track_id: Optional[int], confidence: Optional[float]):
    with _presence_lock:
        p = _presence.get(person_id) or {}
        p["last_seen_ts"] = last_seen_ts
        if track_id is not None:
            p["last_track_id"] = track_id
        if confidence is not None:
            try:
                p["last_confidence"] = float(confidence)
            except Exception:
                pass
        _presence[person_id] = p


def _presence_mark_lost(person_id: str, ts: int, track_id: Optional[int]):
    with _presence_lock:
        p = _presence.get(person_id) or {}
        p["last_lost_ts"] = ts
        if track_id is not None:
            p["last_track_id"] = track_id
        _presence[person_id] = p


def _build_state_snapshot(db, cooldown_h: float) -> Dict[str, Any]:
    """
    Build a lightweight state snapshot suitable for HUD.
    We rely on the in-memory presence dict for "who is around",
    then enrich with last_greeted_ts from SQLite (source of truth).
    """
    now_i = int(now_ts())

    with _presence_lock:
        people = dict(_presence)

    presence_out: Dict[str, Any] = {}
    for person_id, p in people.items():
        try:
            st = get_person(db, person_id)
            last_greeted = getattr(st, "last_greeted_ts", None)
        except Exception:
            last_greeted = None

        last_seen = p.get("last_seen_ts")
        conf = p.get("last_confidence", None)
        track_id = p.get("last_track_id", None)

        presence_out[person_id] = {
            "last_seen_ts": last_seen,
            "last_greeted_ts": last_greeted,
            "cooldown_remaining_s": _cooldown_remaining_s(now_i, last_greeted, cooldown_h),
            "last_confidence": conf,
            "last_track_id": track_id,
        }

    return {"ts": now_i, "presence": presence_out}


def _publish_state_if_enabled(client: mqtt.Client, cfg: Dict[str, Any], db):
    if not cfg["BRAIN_TELEMETRY_ENABLE"]:
        return
    snap = _build_state_snapshot(db, cfg["GREET_COOLDOWN_HOURS"])
    publish_json(client, cfg["TOPIC_BRAIN_STATE"], snap, retain=cfg["BRAIN_TELEMETRY_RETAIN_STATE"])


def _publish_status_if_enabled(client: mqtt.Client, cfg: Dict[str, Any], started_ts: int):
    if not cfg["BRAIN_TELEMETRY_ENABLE"]:
        return
    now_i = int(now_ts())
    payload = {
        "ts": now_i,
        "version": cfg["BRAIN_VERSION"],
        "started_ts": started_ts,
        "uptime_s": int(time.time() - cfg["_START_MONO"]),
    }
    publish_json(client, cfg["TOPIC_BRAIN_STATUS"], payload, retain=True)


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

    # Publish retained status/state on connect
    _publish_status_if_enabled(client, cfg, cfg["BRAIN_STARTED_TS"])
    _publish_state_if_enabled(client, cfg, userdata["db"])

    # Start heartbeat thread once
    if cfg["BRAIN_TELEMETRY_ENABLE"] and not cfg["_HEARTBEAT_STARTED"]:
        cfg["_HEARTBEAT_STARTED"] = True

        def heartbeat():
            while True:
                try:
                    _publish_status_if_enabled(client, cfg, cfg["BRAIN_STARTED_TS"])
                except Exception:
                    pass
                time.sleep(cfg["BRAIN_STATUS_INTERVAL_S"])

        t = threading.Thread(target=heartbeat, daemon=True)
        t.start()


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
        corr_id = uuid.uuid4().hex[:12]

        person_id = str(payload.get("person_id", "unknown") or "unknown")
        ts = int(payload.get("ts", now_ts()))
        confidence = payload.get("confidence", None)
        track_id = payload.get("track_id", None)

        # update in-memory presence cache (for HUD)
        try:
            conf_f = float(confidence) if confidence is not None else None
        except Exception:
            conf_f = None
        try:
            track_i = int(track_id) if track_id is not None else None
        except Exception:
            track_i = None

        _presence_update(person_id, last_seen_ts=ts, track_id=track_i, confidence=conf_f)

        # update DB presence
        st = get_person(db, person_id)
        st.last_seen_ts = ts
        upsert_person(db, st)

        # telemetry event
        if cfg["BRAIN_TELEMETRY_ENABLE"]:
            ev = _make_event(
                event="face_identified",
                summary=f"face_identified {person_id} (track={track_i})",
                ts=ts,
                corr_id=corr_id,
                person_id=person_id,
                track_id=track_i,
                confidence=confidence,
            )
            publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)

        # confidence gate
        min_conf = cfg["GREET_MIN_CONFIDENCE"]
        if confidence is not None:
            try:
                if float(confidence) < float(min_conf):
                    if cfg["BRAIN_TELEMETRY_ENABLE"]:
                        dec = _make_decision(
                            decision="greet",
                            outcome="block",
                            reason=f"confidence<{min_conf}",
                            ts=ts,
                            corr_id=corr_id,
                            person_id=person_id,
                            confidence=confidence,
                            min_conf=min_conf,
                        )
                        publish_json(client, cfg["TOPIC_BRAIN_DECISION"], dec, retain=False)
                        _publish_state_if_enabled(client, cfg, db)
                    print(f"[brain] skip greet: confidence {confidence} < min {min_conf}")
                    return
            except Exception:
                pass

        cooldown_h = float(cfg["GREET_COOLDOWN_HOURS"])
        allowed = (person_id != "unknown") and should_greet(ts, st.last_greeted_ts, cooldown_h)

        if not allowed:
            rem = _cooldown_remaining_s(ts, st.last_greeted_ts, cooldown_h)
            if cfg["BRAIN_TELEMETRY_ENABLE"]:
                dec = _make_decision(
                    decision="greet",
                    outcome="block",
                    reason="cooldown",
                    ts=ts,
                    corr_id=corr_id,
                    person_id=person_id,
                    last_greeted_ts=st.last_greeted_ts,
                    cooldown_remaining_s=rem,
                    cooldown_h=cooldown_h,
                )
                publish_json(client, cfg["TOPIC_BRAIN_DECISION"], dec, retain=False)
                _publish_state_if_enabled(client, cfg, db)

            print(
                f"[brain] no-greet person_id={person_id} "
                f"last_greeted_ts={st.last_greeted_ts} cooldown_h={cooldown_h}"
            )
            return

        # display name map
        display_name = cfg["PERSON_NAME_MAP"].get(person_id, person_id)
        if display_name == person_id:
            dn = display_name.strip()
            if dn.islower():
                dn = dn.title()
            display_name = dn

        mode = (cfg["GREET_PUBLISH_MODE"] or "intent").strip().lower()

        # telemetry decision allow
        if cfg["BRAIN_TELEMETRY_ENABLE"]:
            dec = _make_decision(
                decision="greet",
                outcome="allow",
                reason="ok",
                ts=ts,
                corr_id=corr_id,
                person_id=person_id,
                display_name=display_name,
                confidence=confidence,
                mode=mode,
            )
            publish_json(client, cfg["TOPIC_BRAIN_DECISION"], dec, retain=False)

        # perform greet
        if mode == "say":
            action = make_greet_action(display_name)
            publish_say(client, cfg["TOPIC_SPEECH_SAY"], action.text)
        else:
            publish_greet_intent(
                client,
                cfg["TOPIC_AUDIO_GREET"],
                person_id=person_id,
                display_name=display_name,
                ts=ts,
                voice_id=cfg["VOICE_ID"] or None,
            )

        # persist greet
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
                    "corr_id": corr_id,
                }
            ),
        )

        # telemetry event + state snapshot
        if cfg["BRAIN_TELEMETRY_ENABLE"]:
            ev2 = _make_event(
                event="greet_fired",
                summary=f"greet_fired {person_id} as {display_name}",
                ts=ts,
                corr_id=corr_id,
                person_id=person_id,
                display_name=display_name,
                mode=mode,
            )
            publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev2, retain=False)
            _publish_state_if_enabled(client, cfg, db)

        print(f"[brain] greeted {person_id} as {display_name!r} mode={mode} conf={confidence}")
        return

    # --- Transcript (optional: future intent routing) ---
    if msg.topic == cfg["TOPIC_TRANSCRIPT"]:
        corr_id = uuid.uuid4().hex[:12]
        text = payload.get("text", "")
        ts = int(payload.get("ts", now_ts()))
        print(f"[brain] transcript @ {ts}: {text!r}")

        if cfg["BRAIN_TELEMETRY_ENABLE"]:
            ev = _make_event(
                event="transcript",
                summary=f"transcript: {str(text)[:60]}",
                ts=ts,
                corr_id=corr_id,
                text=text,
            )
            publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)
        return

    # --- Face lost (optional; future presence logic) ---
    if msg.topic == cfg["TOPIC_FACE_LOST"]:
        corr_id = uuid.uuid4().hex[:12]
        person_id = payload.get("person_id", "unknown")
        ts = int(payload.get("ts", now_ts()))
        track_id = payload.get("track_id", None)

        try:
            track_i = int(track_id) if track_id is not None else None
        except Exception:
            track_i = None

        _presence_mark_lost(person_id, ts, track_i)

        print(f"[brain] face_lost @ {ts}: person_id={person_id} track_id={track_id}")

        if cfg["BRAIN_TELEMETRY_ENABLE"]:
            ev = _make_event(
                event="face_lost",
                summary=f"face_lost {person_id} (track={track_i})",
                ts=ts,
                corr_id=corr_id,
                person_id=person_id,
                track_id=track_i,
            )
            publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)
            _publish_state_if_enabled(client, cfg, db)
        return


def main():
    # Load env
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=True)

    started_ts = int(now_ts())
    start_mono = time.time()

    cfg: Dict[str, Any] = {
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

        # Optional: force voice_id passed through to audio/server
        "VOICE_ID": os.getenv("VOICE_ID", "").strip(),

        # Topics (inputs)
        "TOPIC_FACE_IDENTIFIED": os.getenv("MQTT_TOPIC_FACE_IDENTIFIED", DEFAULT_TOPIC_FACE_IDENTIFIED),
        "TOPIC_FACE_LOST": os.getenv("MQTT_TOPIC_FACE_LOST", DEFAULT_TOPIC_FACE_LOST),
        "TOPIC_TRANSCRIPT": os.getenv("MQTT_TOPIC_TRANSCRIPT", DEFAULT_TOPIC_TRANSCRIPT),

        # Topics (actions)
        "TOPIC_SPEECH_SAY": os.getenv("MQTT_TOPIC_SPEECH_SAY", DEFAULT_TOPIC_SPEECH_SAY),
        "TOPIC_AUDIO_GREET": os.getenv("MQTT_TOPIC_GREET", DEFAULT_TOPIC_AUDIO_GREET),

        # Subscription
        "MQTT_SUBSCRIBE_TOPIC": os.getenv("MQTT_SUBSCRIBE_TOPIC", DEFAULT_SUBSCRIBE_TOPIC),

        # Debug
        "DEBUG_PRINT_ALL_MESSAGES": getenv_bool("DEBUG_PRINT_ALL_MESSAGES", True),

        # Name formatting map
        "PERSON_NAME_MAP": _load_person_name_map(os.getenv("PERSON_NAME_MAP_JSON", "")),

        # Telemetry config
        "BRAIN_TELEMETRY_ENABLE": getenv_bool("BRAIN_TELEMETRY_ENABLE", True),
        "BRAIN_TELEMETRY_RETAIN_STATE": getenv_bool("BRAIN_TELEMETRY_RETAIN_STATE", True),
        "BRAIN_STATUS_INTERVAL_S": getenv_int("BRAIN_STATUS_INTERVAL_S", 5),
        "BRAIN_VERSION": os.getenv("BRAIN_VERSION", "2.1.0"),

        "TOPIC_BRAIN_STATUS": os.getenv("MQTT_TOPIC_BRAIN_STATUS", DEFAULT_TOPIC_BRAIN_STATUS),
        "TOPIC_BRAIN_STATE": os.getenv("MQTT_TOPIC_BRAIN_STATE", DEFAULT_TOPIC_BRAIN_STATE),
        "TOPIC_BRAIN_EVENT": os.getenv("MQTT_TOPIC_BRAIN_EVENT", DEFAULT_TOPIC_BRAIN_EVENT),
        "TOPIC_BRAIN_DECISION": os.getenv("MQTT_TOPIC_BRAIN_DECISION", DEFAULT_TOPIC_BRAIN_DECISION),

        "BRAIN_STARTED_TS": started_ts,
        "_START_MONO": start_mono,
        "_HEARTBEAT_STARTED": False,
    }

    db_path = os.path.abspath(cfg["SQLITE_PATH"])
    print(f"[brain] sqlite={db_path}")
    db = connect(db_path)
    ensure_schema(db)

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
    if cfg["BRAIN_TELEMETRY_ENABLE"]:
        print(f"[brain] telemetry enabled status={cfg['TOPIC_BRAIN_STATUS']} state={cfg['TOPIC_BRAIN_STATE']}")
    else:
        print("[brain] telemetry disabled")

    print(f"[brain] connecting MQTT {cfg['MQTT_HOST']}:{cfg['MQTT_PORT']}")
    client.connect(cfg["MQTT_HOST"], cfg["MQTT_PORT"], keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
