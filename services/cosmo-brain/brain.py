#!/usr/bin/env python3
"""
services/cosmo-brain/brain.py

cosmo-brain (v2.3) — greet intent + HUD telemetry + simple fact memory via transcripts

Facts:
  Write (preferred / unambiguous):
    - "record fact fausto likes potato chips"
    - "forget fact fausto likes potato chips"

  Write (optional / bare statement, can be disabled):
    - "fausto likes potato chips"

  Ask:
    - "who likes potato chips?"
    - "what does fausto like?"
"""

import json
import os
import re
import time
import uuid
import threading
from typing import Any, Dict, Optional, List

from dotenv import load_dotenv
import paho.mqtt.client as mqtt

from memory import connect, ensure_schema, get_person, upsert_person, log_task, now_ts
from skills import should_greet, make_greet_action
from generic_fact_store import GenericFactStore


# ----------------------------
# Defaults (override via env)
# ----------------------------
DEFAULT_TOPIC_FACE_IDENTIFIED = "cosmo/vision/face_identified"
DEFAULT_TOPIC_FACE_LOST = "cosmo/vision/face_lost"
DEFAULT_TOPIC_TRANSCRIPT = "cosmo/audio/transcript"

DEFAULT_TOPIC_SPEECH_SAY = "cosmo/audio/speech_say"
DEFAULT_TOPIC_AUDIO_GREET = "cosmo/audio/greet"

DEFAULT_SUBSCRIBE_TOPIC = "cosmo/#"
DEFAULT_GREET_PUBLISH_MODE = "intent"

DEFAULT_TOPIC_BRAIN_STATUS = "cosmo/brain/status"
DEFAULT_TOPIC_BRAIN_STATE = "cosmo/brain/state"
DEFAULT_TOPIC_BRAIN_EVENT = "cosmo/brain/event"
DEFAULT_TOPIC_BRAIN_DECISION = "cosmo/brain/decision"
DEFAULT_TOPIC_BRAIN_HANDLED = "cosmo/brain/handled"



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
    if not json_text:
        return {}
    try:
        obj = json.loads(json_text)
        if isinstance(obj, dict):
            out: Dict[str, str] = {}
            for k, v in obj.items():
                ks = str(k).strip().lower()
                vs = str(v).strip()
                if ks and vs:
                    out[ks] = vs
            return out
    except Exception:
        pass
    return {}


def _display_name(subject_id: str, cfg: Dict[str, Any]) -> str:
    sid = (subject_id or "").strip().lower()
    mapped = (cfg.get("PERSON_NAME_MAP") or {}).get(sid)
    if mapped:
        return mapped
    return sid.title() if sid else sid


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
    payload: Dict[str, Any] = {"name": display_name, "person_id": person_id, "ts": ts}
    if voice_id:
        payload["voice_id"] = voice_id
    publish_json(client, topic, payload, retain=False)


def publish_handled(client: mqtt.Client, topic: str, *, request_id: str, handled: bool, handler: str, ts: int) -> None:
    publish_json(
        client,
        topic,
        {"request_id": request_id, "handled": bool(handled), "handler": handler, "ts": int(ts)},
        retain=False,
    )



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
# Presence cache for HUD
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

        presence_out[person_id] = {
            "last_seen_ts": p.get("last_seen_ts"),
            "last_greeted_ts": last_greeted,
            "cooldown_remaining_s": _cooldown_remaining_s(now_i, last_greeted, cooldown_h),
            "last_confidence": p.get("last_confidence"),
            "last_track_id": p.get("last_track_id"),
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
# Fact parsing (fixes "who likes X" bug + optional prefix)
# ----------------------------
_STRIP = " \t\r\n,.!?;:()[]{}\"'`"

def _clean_thing(s: str) -> str:
    return (s or "").strip().strip(_STRIP).strip()

def _norm_subject(s: str) -> str:
    return (s or "").strip().strip(_STRIP).strip().lower()

def _is_questionish(text: str) -> bool:
    t = (text or "").strip().lower()
    if t.endswith("?"):
        return True
    return t.startswith(("who ", "what ", "when ", "where ", "why ", "how "))

# Base statement (bare) - note: excludes "who/what/..." via (?!who\b|what\b|...)
_RE_FACT = re.compile(r"^\s*(?!who\b|what\b|when\b|where\b|why\b|how\b)([a-zA-Z][\w'-]*)\s+(likes|dislikes|prefers)\s+(.+?)\s*$", re.I)

# Queries FIRST (important)
_RE_WHO = re.compile(r"^\s*who\s+(likes|dislikes|prefers)\s+(.+?)\s*\??\s*$", re.I)
_RE_WHAT = re.compile(r"^\s*what\s+does\s+([a-zA-Z][\w'-]*)\s+(like|dislike|prefer)\s*\??\s*$", re.I)

# Explicit command wrappers
_RE_RECORD_PREFIX = re.compile(r"^\s*(record\s+fact|remember\s+that)\s+(.+?)\s*$", re.I)
_RE_FORGET_PREFIX = re.compile(r"^\s*(forget\s+fact|forget\s+that)\s+(.+?)\s*$", re.I)

def _try_parse_fact_intent(text: str, *, require_prefix: bool, allow_bare: bool) -> Optional[Dict[str, Any]]:
    t = (text or "").strip()

    # 1) Queries first (prevents "who likes X" being stored)
    m = _RE_WHO.match(t)
    if m:
        return {"type": "query_who", "predicate": m.group(1), "object": m.group(2)}

    m = _RE_WHAT.match(t)
    if m:
        base = m.group(2).lower()
        pred = {"like": "likes", "dislike": "dislikes", "prefer": "prefers"}[base]
        return {"type": "query_what", "subject": m.group(1), "predicate": pred}

    # 2) Explicit "forget ..." command
    m = _RE_FORGET_PREFIX.match(t)
    if m:
        rest = m.group(2)
        m2 = _RE_FACT.match(rest)
        if not m2:
            return {"type": "help_forget"}
        return {"type": "forget", "subject": m2.group(1), "predicate": m2.group(2), "object": m2.group(3)}

    # 3) Explicit "record fact ..." command
    m = _RE_RECORD_PREFIX.match(t)
    if m:
        rest = m.group(2)
        m2 = _RE_FACT.match(rest)
        if not m2:
            return {"type": "help_record"}
        return {"type": "remember", "subject": m2.group(1), "predicate": m2.group(2), "object": m2.group(3)}

    # 4) Bare statements (optional)
    if require_prefix:
        return None
    if not allow_bare:
        return None
    if _is_questionish(t):
        return None

    m = _RE_FACT.match(t)
    if m:
        return {"type": "remember", "subject": m.group(1), "predicate": m.group(2), "object": m.group(3)}

    return None


def handle_transcript_message(
    client: mqtt.Client,
    *,
    db,
    cfg: Dict[str, Any],
    facts: GenericFactStore,
    payload: Dict[str, Any],
) -> None:
    
    request_id = (payload.get("request_id") or "").strip()


    corr_id = uuid.uuid4().hex[:12]
    text = (payload.get("text") or "").strip()
    ts = int(payload.get("ts") or now_ts())

    if not text:
        return

    raw_transcript = payload.get("raw_transcript")
    wake_word = payload.get("wake_word")
    source = (payload.get("source") or "unknown").strip()
    session_id = payload.get("session_id")

    print(f"[brain] transcript @ {ts} source={source} session={session_id!r}: {text!r}")

    # audit log (best-effort)
    try:
        meta = {
            "text": text,
            "raw_transcript": raw_transcript,
            "wake_word": wake_word,
            "source": source,
            "session_id": session_id,
            "corr_id": corr_id,
        }
        log_task(db, "audio_transcript", ts=ts, person_id="", meta_json=json.dumps(meta))
    except Exception as e:
        print(f"[brain] WARN could not log transcript: {e}")

    # HUD telemetry
    if cfg.get("BRAIN_TELEMETRY_ENABLE", False):
        ev = _make_event(
            event="transcript",
            summary=f"transcript: {text[:60]}",
            ts=ts,
            corr_id=corr_id,
            text=text,
            source=source,
            session_id=session_id,
            wake_word=wake_word,
        )
        publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)

    intent = _try_parse_fact_intent(
        text,
        require_prefix=cfg["FACT_REQUIRE_PREFIX"],
        allow_bare=cfg["FACT_ALLOW_BARE_STATEMENTS"],
    )
    if not intent:
        if request_id:
            publish_handled(client, cfg["TOPIC_BRAIN_HANDLED"], request_id=request_id, handled=False, handler="none", ts=ts)
        return


    itype = intent["type"]

    # quick guidance
    if itype in ("help_record", "help_forget"):
        publish_say(
            client,
            cfg["TOPIC_SPEECH_SAY"],
            "Say: record fact fausto likes potato chips. Or ask: who likes potato chips?",
        )
        return

    try:
        if itype == "remember":
            subject_id = _norm_subject(intent["subject"])
            predicate = (intent["predicate"] or "").strip().lower()
            obj = _clean_thing(intent["object"]).lower()

            facts.remember(subject_id=subject_id, predicate=predicate, object_value=obj, tags=["explicit"])
            speak_name = _display_name(subject_id, cfg)

            publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"Got it. I will remember that {speak_name} {predicate} {obj}.")
            log_task(db, "fact_remember", ts=ts, person_id=subject_id, meta_json=json.dumps(intent))
            return

        if itype == "forget":
            subject_id = _norm_subject(intent["subject"])
            predicate = (intent["predicate"] or "").strip().lower()
            obj = _clean_thing(intent["object"]).lower()

            facts.retract(subject_id=subject_id, predicate=predicate, object_value=obj)
            speak_name = _display_name(subject_id, cfg)

            publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"Okay. I will forget that {speak_name} {predicate} {obj}.")
            log_task(db, "fact_forget", ts=ts, person_id=subject_id, meta_json=json.dumps(intent))
            return

        if itype == "query_who":
            predicate = (intent["predicate"] or "").strip().lower()
            obj = _clean_thing(intent["object"]).lower()

            subjects = facts.find_subjects(predicate=predicate, object_value=obj, limit=10)
            if not subjects:
                publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"I do not know who {predicate} {obj} yet.")
                return

            names = [_display_name(s, cfg) for s in subjects]
            if len(names) == 1:
                answer = f"{names[0]} {predicate} {obj}."
            else:
                answer = f"{', '.join(names[:-1])}, and {names[-1]} {predicate} {obj}."
            publish_say(client, cfg["TOPIC_SPEECH_SAY"], answer)
            return

        if itype == "query_what":
            subject_id = _norm_subject(intent["subject"])
            predicate = (intent["predicate"] or "").strip().lower()

            items = facts.find_objects(subject_id=subject_id, predicate=predicate, limit=10)
            speak_name = _display_name(subject_id, cfg)

            if not items:
                publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"I do not know what {speak_name} {predicate} yet.")
                return

            if len(items) == 1:
                publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"{speak_name} {predicate} {items[0]}.")
            else:
                publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"{speak_name} {predicate} {', '.join(items[:-1])}, and {items[-1]}.")
            return

    except Exception as e:
        print(f"[brain] fact intent error: {e}")
        publish_say(client, cfg["TOPIC_SPEECH_SAY"], "Sorry. I could not do that.")


# ----------------------------
# MQTT callbacks
# ----------------------------
def on_connect(client, userdata, flags, reason_code, properties):
    cfg = userdata["cfg"]
    print(f"[brain] MQTT connected reason_code={reason_code}")

    sub_topic = cfg["MQTT_SUBSCRIBE_TOPIC"]
    res, mid = client.subscribe(sub_topic, qos=0)
    print(f"[brain] subscribe '{sub_topic}' -> res={res} mid={mid}")

    for t in (cfg["TOPIC_FACE_IDENTIFIED"], cfg["TOPIC_FACE_LOST"], cfg["TOPIC_TRANSCRIPT"]):
        res2, mid2 = client.subscribe(t, qos=0)
        print(f"[brain] subscribe '{t}' -> res={res2} mid={mid2}")

    _publish_status_if_enabled(client, cfg, cfg["BRAIN_STARTED_TS"])
    _publish_state_if_enabled(client, cfg, userdata["db"])

    if cfg["BRAIN_TELEMETRY_ENABLE"] and not cfg["_HEARTBEAT_STARTED"]:
        cfg["_HEARTBEAT_STARTED"] = True

        def heartbeat():
            while True:
                try:
                    _publish_status_if_enabled(client, cfg, cfg["BRAIN_STARTED_TS"])
                except Exception:
                    pass
                time.sleep(cfg["BRAIN_STATUS_INTERVAL_S"])

        threading.Thread(target=heartbeat, daemon=True).start()


def on_disconnect(client, userdata, reason_code, properties):
    print(f"[brain] MQTT disconnected reason_code={reason_code}")


def on_message(client, userdata, msg):
    db = userdata["db"]
    cfg = userdata["cfg"]
    facts: GenericFactStore = userdata["facts"]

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

        try:
            conf_f = float(confidence) if confidence is not None else None
        except Exception:
            conf_f = None
        try:
            track_i = int(track_id) if track_id is not None else None
        except Exception:
            track_i = None

        _presence_update(person_id, last_seen_ts=ts, track_id=track_i, confidence=conf_f)

        st = get_person(db, person_id)
        st.last_seen_ts = ts
        upsert_person(db, st)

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

            print(f"[brain] no-greet person_id={person_id} last_greeted_ts={st.last_greeted_ts} cooldown_h={cooldown_h}")
            return

        display_name = _display_name(person_id, cfg)
        mode = (cfg["GREET_PUBLISH_MODE"] or "intent").strip().lower()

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

        st.last_greeted_ts = ts
        upsert_person(db, st)

        log_task(
            db,
            "greet_person",
            ts=ts,
            person_id=person_id,
            meta_json=json.dumps({"source": "vision", "confidence": confidence, "mode": mode, "display_name": display_name, "corr_id": corr_id}),
        )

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

    # --- Transcript => facts ---
    if msg.topic == cfg["TOPIC_TRANSCRIPT"]:
        handle_transcript_message(client, db=db, cfg=cfg, facts=facts, payload=payload)
        return

    # --- Face lost ---
    if msg.topic == cfg["TOPIC_FACE_LOST"]:
        corr_id = uuid.uuid4().hex[:12]
        person_id = str(payload.get("person_id", "unknown") or "unknown")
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
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=True)

    started_ts = int(now_ts())
    start_mono = time.time()

    cfg: Dict[str, Any] = {
        "MQTT_HOST": os.getenv("MQTT_HOST", "127.0.0.1"),
        "MQTT_PORT": int(os.getenv("MQTT_PORT", "1883")),
        "MQTT_USERNAME": os.getenv("MQTT_USERNAME", ""),
        "MQTT_PASSWORD": os.getenv("MQTT_PASSWORD", ""),

        "SQLITE_PATH": os.getenv("SQLITE_PATH", "./cosmo_brain.db"),

        "GREET_COOLDOWN_HOURS": getenv_float("GREET_COOLDOWN_HOURS", 8.0),
        "GREET_MIN_CONFIDENCE": getenv_float("GREET_MIN_CONFIDENCE", 0.0),
        "GREET_PUBLISH_MODE": os.getenv("GREET_PUBLISH_MODE", DEFAULT_GREET_PUBLISH_MODE),
        "VOICE_ID": os.getenv("VOICE_ID", "").strip(),

        "TOPIC_FACE_IDENTIFIED": os.getenv("MQTT_TOPIC_FACE_IDENTIFIED", DEFAULT_TOPIC_FACE_IDENTIFIED),
        "TOPIC_FACE_LOST": os.getenv("MQTT_TOPIC_FACE_LOST", DEFAULT_TOPIC_FACE_LOST),
        "TOPIC_TRANSCRIPT": os.getenv("MQTT_TOPIC_TRANSCRIPT", DEFAULT_TOPIC_TRANSCRIPT),

        "TOPIC_SPEECH_SAY": os.getenv("MQTT_TOPIC_SPEECH_SAY", DEFAULT_TOPIC_SPEECH_SAY),
        "TOPIC_AUDIO_GREET": os.getenv("MQTT_TOPIC_GREET", DEFAULT_TOPIC_AUDIO_GREET),

        "MQTT_SUBSCRIBE_TOPIC": os.getenv("MQTT_SUBSCRIBE_TOPIC", DEFAULT_SUBSCRIBE_TOPIC),

        "DEBUG_PRINT_ALL_MESSAGES": getenv_bool("DEBUG_PRINT_ALL_MESSAGES", True),

        "PERSON_NAME_MAP": _load_person_name_map(os.getenv("PERSON_NAME_MAP_JSON", "")),

        "BRAIN_TELEMETRY_ENABLE": getenv_bool("BRAIN_TELEMETRY_ENABLE", True),
        "BRAIN_TELEMETRY_RETAIN_STATE": getenv_bool("BRAIN_TELEMETRY_RETAIN_STATE", True),
        "BRAIN_STATUS_INTERVAL_S": getenv_int("BRAIN_STATUS_INTERVAL_S", 5),
        "BRAIN_VERSION": os.getenv("BRAIN_VERSION", "2.3.0"),

        "TOPIC_BRAIN_STATUS": os.getenv("MQTT_TOPIC_BRAIN_STATUS", DEFAULT_TOPIC_BRAIN_STATUS),
        "TOPIC_BRAIN_STATE": os.getenv("MQTT_TOPIC_BRAIN_STATE", DEFAULT_TOPIC_BRAIN_STATE),
        "TOPIC_BRAIN_EVENT": os.getenv("MQTT_TOPIC_BRAIN_EVENT", DEFAULT_TOPIC_BRAIN_EVENT),
        "TOPIC_BRAIN_DECISION": os.getenv("MQTT_TOPIC_BRAIN_DECISION", DEFAULT_TOPIC_BRAIN_DECISION),

        "TOPIC_BRAIN_HANDLED": os.getenv("MQTT_TOPIC_BRAIN_HANDLED", DEFAULT_TOPIC_BRAIN_HANDLED),


        # Fact controls
        # If true: only "record fact ..." and "forget fact ..." can write.
        "FACT_REQUIRE_PREFIX": getenv_bool("FACT_REQUIRE_PREFIX", True),
        # If true and FACT_REQUIRE_PREFIX is false: allow "fausto likes X" as a write.
        "FACT_ALLOW_BARE_STATEMENTS": getenv_bool("FACT_ALLOW_BARE_STATEMENTS", False),

        "BRAIN_STARTED_TS": started_ts,
        "_START_MONO": start_mono,
        "_HEARTBEAT_STARTED": False,
    }

    db_path = os.path.abspath(cfg["SQLITE_PATH"])
    print(f"[brain] sqlite={db_path}")

    db = connect(db_path)
    ensure_schema(db)

    facts = GenericFactStore(db_path)

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        userdata={"db": db, "cfg": cfg, "facts": facts},
        client_id="cosmo-brain",
    )

    if cfg["MQTT_USERNAME"]:
        client.username_pw_set(cfg["MQTT_USERNAME"], cfg["MQTT_PASSWORD"])

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    print(f"[brain] fact_require_prefix={cfg['FACT_REQUIRE_PREFIX']} fact_allow_bare={cfg['FACT_ALLOW_BARE_STATEMENTS']}")
    print(f"[brain] greet_mode={cfg['GREET_PUBLISH_MODE']} greet_topic={cfg['TOPIC_AUDIO_GREET']}")
    print(f"[brain] connecting MQTT {cfg['MQTT_HOST']}:{cfg['MQTT_PORT']}")

    client.connect(cfg["MQTT_HOST"], cfg["MQTT_PORT"], keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()


# #!/usr/bin/env python3
# """
# cosmo-brain (v2.2) — Option 2 (greet intent) + Telemetry for HUD + Explicit Fact Memory

# Responsibilities:
# - Subscribe to MQTT events from vision/audio
# - Maintain task memory (SQLite): last_seen_ts, last_greeted_ts
# - Decide actions deterministically (greet cooldown, optional confidence gate)
# - Publish actions back to MQTT:
#     - Greetings: publish intent to cosmo/audio/greet (Option 2)
#     - Other speech: publish to cosmo/audio/speech_say

# Fact memory (explicit subject):
# - "Fausto likes potato chips"
# - "John dislikes cilantro"
# - "Mary prefers tea"
# - "forget Fausto likes potato chips"
# - "what does Fausto like?"
# - "who likes potato chips?"   (reverse lookup)

# Telemetry (for cosmo-hud overlay):
# - cosmo/brain/status   (retained): version, uptime
# - cosmo/brain/state    (retained): presence snapshot
# - cosmo/brain/event    (non-retained): human-readable timeline
# - cosmo/brain/decision (non-retained): decision reason/outcome

# Compatible with paho-mqtt 2.x (Callback API v2).
# """

# from __future__ import annotations

# import json
# import os
# import re
# import time
# import uuid
# import threading
# from typing import Any, Dict, Optional, List, Tuple

# from dotenv import load_dotenv
# import paho.mqtt.client as mqtt

# from memory import connect, ensure_schema, get_person, upsert_person, log_task, now_ts
# from skills import should_greet, make_greet_action

# from generic_fact_store import GenericFactStore


# # ----------------------------
# # Defaults (override via env)
# # ----------------------------
# DEFAULT_TOPIC_FACE_IDENTIFIED = "cosmo/vision/face_identified"
# DEFAULT_TOPIC_FACE_LOST = "cosmo/vision/face_lost"
# DEFAULT_TOPIC_TRANSCRIPT = "cosmo/audio/transcript"

# DEFAULT_TOPIC_SPEECH_SAY = "cosmo/audio/speech_say"
# DEFAULT_TOPIC_AUDIO_GREET = "cosmo/audio/greet"

# DEFAULT_SUBSCRIBE_TOPIC = "cosmo/#"

# # Greet publish mode:
# # - "intent" (recommended): publish to cosmo/audio/greet so cosmo-audio calls /greet_tts
# # - "say" (legacy): publish text directly to cosmo/audio/speech_say
# DEFAULT_GREET_PUBLISH_MODE = "intent"

# # Telemetry topics
# DEFAULT_TOPIC_BRAIN_STATUS = "cosmo/brain/status"
# DEFAULT_TOPIC_BRAIN_STATE = "cosmo/brain/state"
# DEFAULT_TOPIC_BRAIN_EVENT = "cosmo/brain/event"
# DEFAULT_TOPIC_BRAIN_DECISION = "cosmo/brain/decision"


# # ----------------------------
# # Env helpers
# # ----------------------------
# def getenv_bool(name: str, default: bool) -> bool:
#     v = os.getenv(name)
#     if v is None:
#         return default
#     return v.strip().lower() in ("1", "true", "yes", "y", "on")


# def getenv_float(name: str, default: float) -> float:
#     v = os.getenv(name)
#     if v is None or not v.strip():
#         return default
#     try:
#         return float(v.strip())
#     except Exception:
#         return default


# def getenv_int(name: str, default: int) -> int:
#     v = os.getenv(name)
#     if v is None or not v.strip():
#         return default
#     try:
#         return int(v.strip())
#     except Exception:
#         return default


# def _safe_preview(b: bytes, max_len: int = 200) -> str:
#     try:
#         return b[:max_len].decode("utf-8", errors="replace")
#     except Exception:
#         return repr(b[:max_len])


# def _load_person_name_map(json_text: str) -> Dict[str, str]:
#     """
#     Optional mapping to control how names are spoken/displayed.
#     Example env:
#       PERSON_NAME_MAP_JSON={"fausto":"Fausto","john":"John"}
#     """
#     if not json_text:
#         return {}
#     try:
#         obj = json.loads(json_text)
#         if isinstance(obj, dict):
#             out: Dict[str, str] = {}
#             for k, v in obj.items():
#                 ks = str(k).strip()
#                 vs = str(v).strip()
#                 if ks and vs:
#                     out[ks] = vs
#             return out
#     except Exception:
#         pass
#     return {}


# # ----------------------------
# # Publishing helpers
# # ----------------------------
# def publish_json(client: mqtt.Client, topic: str, payload: Dict[str, Any], *, retain: bool = False) -> None:
#     info = client.publish(topic, json.dumps(payload), qos=0, retain=retain)
#     if info.rc != mqtt.MQTT_ERR_SUCCESS:
#         print(f"[brain] WARN publish rc={info.rc} topic={topic}")


# def publish_say(client: mqtt.Client, topic: str, text: str) -> None:
#     publish_json(client, topic, {"text": text, "ts": int(now_ts())}, retain=False)


# def publish_greet_intent(
#     client: mqtt.Client,
#     topic: str,
#     *,
#     person_id: str,
#     display_name: str,
#     ts: int,
#     voice_id: Optional[str] = None,
# ) -> None:
#     payload: Dict[str, Any] = {
#         "name": display_name,     # cosmo-audio uses for /greet_tts
#         "person_id": person_id,   # keep for logging/debug
#         "ts": ts,
#     }
#     if voice_id:
#         payload["voice_id"] = voice_id
#     publish_json(client, topic, payload, retain=False)


# # ----------------------------
# # Telemetry helpers
# # ----------------------------
# def _cooldown_remaining_s(now_ts_i: int, last_greeted_ts: Optional[int], cooldown_h: float) -> int:
#     if not last_greeted_ts:
#         return 0
#     cd_s = int(float(cooldown_h) * 3600.0)
#     rem = (int(last_greeted_ts) + cd_s) - int(now_ts_i)
#     return max(0, rem)


# def _make_event(*, event: str, summary: str, ts: int, corr_id: str, **extra) -> Dict[str, Any]:
#     out = {"ts": ts, "event": event, "summary": summary, "corr_id": corr_id}
#     out.update(extra)
#     return out


# def _make_decision(*, decision: str, outcome: str, reason: str, ts: int, corr_id: str, **extra) -> Dict[str, Any]:
#     out = {"ts": ts, "decision": decision, "outcome": outcome, "reason": reason, "corr_id": corr_id}
#     out.update(extra)
#     return out


# # ----------------------------
# # Fact memory parsing + routing
# # ----------------------------
# _RE_FACT_SET = re.compile(
#     r"^\s*(?:remember\s+)?(?:that\s+)?"
#     r"(?P<subject>[a-zA-Z0-9 _'\-]+?)\s+"
#     r"(?P<pred>likes|dislikes|prefers)\s+"
#     r"(?P<obj>.+?)\s*[.!?]?\s*$",
#     re.IGNORECASE,
# )

# _RE_FACT_FORGET = re.compile(
#     r"^\s*(?:forget|remove)\s+(?:that\s+)?"
#     r"(?P<subject>[a-zA-Z0-9 _'\-]+?)\s+"
#     r"(?P<pred>likes|dislikes|prefers)\s+"
#     r"(?P<obj>.+?)\s*[.!?]?\s*$",
#     re.IGNORECASE,
# )

# _RE_FACT_LIST = re.compile(
#     r"^\s*(?:what\s+does|list)\s+"
#     r"(?P<subject>[a-zA-Z0-9 _'\-]+?)\s+"
#     r"(?P<pred>like|dislike|prefer)s?\s*\??\s*$",
#     re.IGNORECASE,
# )

# _RE_FACT_WHO = re.compile(
#     r"^\s*(?:who\s+)(?P<pred>likes|dislikes|prefers)\s+(?P<obj>.+?)\s*\??\s*$",
#     re.IGNORECASE,
# )


# def _norm_subject_id(s: str) -> str:
#     """
#     Normalize subject_id for storage keys:
#       'John Doe' -> 'john_doe'
#       'Fausto'   -> 'fausto'
#     """
#     s = (s or "").strip().lower()
#     s = re.sub(r"[^\w\s\-']", "", s)  # keep word chars, spaces, hyphen, apostrophe
#     s = re.sub(r"\s+", " ", s).strip()
#     s = s.replace(" ", "_")
#     return s or "unknown"


# def _display_subject(cfg: Dict[str, Any], subject_id: str, raw_subject: str) -> str:
#     # Prefer PERSON_NAME_MAP_JSON mapping if present
#     name_map = cfg.get("PERSON_NAME_MAP") or {}
#     mapped = name_map.get(subject_id)
#     if mapped:
#         return mapped
#     # Otherwise title-case the raw subject
#     rs = (raw_subject or subject_id).strip()
#     return rs.title() if rs else subject_id


# def _canon_pred(pred: str) -> str:
#     p = (pred or "").strip().lower()
#     if p.startswith("dislike"):
#         return "dislikes"
#     if p.startswith("prefer"):
#         return "prefers"
#     return "likes"


# def _clean_obj(obj: str) -> str:
#     return (obj or "").strip().rstrip(" .!?\t\r\n")


# def _fact_tag_defaults(pred: str) -> List[str]:
#     # Keep v0 tags minimal; you can expand later
#     if pred == "likes":
#         return ["likes"]
#     if pred == "dislikes":
#         return ["dislikes"]
#     if pred == "prefers":
#         return ["prefers"]
#     return []


# def _fact_store_list_subject_pred(facts: GenericFactStore, subject_id: str, pred: str, limit: int = 25) -> List[str]:
#     rows = facts.list_facts(subject_id=subject_id, predicate=pred, status="active", limit=limit)
#     return [r.object_value for r in rows]


# def _fact_store_who_pred_obj(facts: GenericFactStore, pred: str, obj: str, limit: int = 25) -> List[str]:
#     """
#     Reverse lookup: who <pred> <obj>?
#     We keep it simple and hit sqlite directly via GenericFactStore internals.
#     """
#     obj_n = obj.strip().lower()
#     pred_n = pred.strip().lower()
#     out: List[str] = []
#     try:
#         with facts._connect() as conn:  # intentionally using existing helper
#             rows = conn.execute(
#                 """
#                 SELECT subject_id
#                 FROM generic_facts
#                 WHERE predicate=? AND object_value=? AND status='active'
#                 ORDER BY updated_ts DESC
#                 LIMIT ?;
#                 """,
#                 (pred_n, obj_n, int(limit)),
#             ).fetchall()
#         out = [str(r["subject_id"]) for r in rows]
#     except Exception:
#         out = []
#     return out


# def maybe_handle_fact_memory_from_text(
#     client: mqtt.Client,
#     *,
#     db,
#     cfg: Dict[str, Any],
#     facts: GenericFactStore,
#     text: str,
#     ts: int,
#     source: str,
#     session_id: Optional[str],
# ) -> Tuple[bool, str]:
#     """
#     Returns (handled, action_name)

#     action_name in {"fact_set","fact_forget","fact_list","fact_who"} for telemetry/logging
#     """
#     t = (text or "").strip()
#     if not t:
#         return False, ""

#     # WHO (reverse lookup)
#     m = _RE_FACT_WHO.match(t)
#     if m:
#         pred = _canon_pred(m.group("pred"))
#         obj = _clean_obj(m.group("obj"))

#         subject_ids = _fact_store_who_pred_obj(facts, pred, obj, limit=25)
#         if not subject_ids:
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"I do not know anyone who {pred} {obj}.")
#         else:
#             # map ids to display names if available
#             name_map = cfg.get("PERSON_NAME_MAP") or {}
#             names = [name_map.get(sid, sid.replace("_", " ").title()) for sid in subject_ids[:10]]
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"{', '.join(names)} {pred} {obj}.")
#         return True, "fact_who"

#     # LIST
#     m = _RE_FACT_LIST.match(t)
#     if m:
#         raw_subject = (m.group("subject") or "").strip()
#         subject_id = _norm_subject_id(raw_subject)
#         pred = _canon_pred(m.group("pred"))

#         items = _fact_store_list_subject_pred(facts, subject_id, pred, limit=25)
#         disp = _display_subject(cfg, subject_id, raw_subject)

#         if not items:
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"I do not have any {pred} stored for {disp}.")
#         else:
#             joined = ", ".join(items[:10])
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"{disp} {pred} {joined}.")
#         return True, "fact_list"

#     # FORGET / REMOVE
#     m = _RE_FACT_FORGET.match(t)
#     if m:
#         raw_subject = (m.group("subject") or "").strip()
#         subject_id = _norm_subject_id(raw_subject)
#         pred = _canon_pred(m.group("pred"))
#         obj = _clean_obj(m.group("obj"))

#         disp = _display_subject(cfg, subject_id, raw_subject)

#         try:
#             facts.retract(
#                 subject_id=subject_id,
#                 predicate=pred,
#                 object_value=obj,
#                 source="explicit",
#                 confidence="explicit",
#             )
#             log_task(
#                 db,
#                 "retract_fact",
#                 ts=ts,
#                 person_id=subject_id,
#                 meta_json=json.dumps(
#                     {"predicate": pred, "object_value": obj, "source": source, "session_id": session_id}
#                 ),
#             )
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"Okay. I forgot that {disp} {pred} {obj}.")
#         except Exception as e:
#             print(f"[brain] retract_fact error: {e}")
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], "I could not forget that.")
#         return True, "fact_forget"

#     # SET (remember/store)
#     m = _RE_FACT_SET.match(t)
#     if m:
#         raw_subject = (m.group("subject") or "").strip()
#         subject_id = _norm_subject_id(raw_subject)
#         pred = _canon_pred(m.group("pred"))
#         obj = _clean_obj(m.group("obj"))

#         disp = _display_subject(cfg, subject_id, raw_subject)

#         try:
#             facts.remember(
#                 subject_id=subject_id,
#                 predicate=pred,
#                 object_value=obj,
#                 tags=_fact_tag_defaults(pred),
#                 source="explicit",
#                 confidence="explicit",
#             )
#             log_task(
#                 db,
#                 "remember_fact",
#                 ts=ts,
#                 person_id=subject_id,
#                 meta_json=json.dumps(
#                     {"predicate": pred, "object_value": obj, "source": source, "session_id": session_id}
#                 ),
#             )
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"Got it. I will remember that {disp} {pred} {obj}.")
#         except Exception as e:
#             print(f"[brain] remember_fact error: {e}")
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], "I could not store that.")
#         return True, "fact_set"

#     return False, ""


# def handle_transcript_message(
#     client: mqtt.Client,
#     *,
#     db,
#     cfg: Dict[str, Any],
#     facts: Optional[GenericFactStore],
#     payload: Dict[str, Any],
# ) -> None:
#     """
#     Handle cosmo/audio/transcript messages published by cosmo-audio.

#     Expected payload from wake_vad_loop.py:
#       {
#         "text": "...",              # command text (post-wake)
#         "ts": 1234567890,
#         "source": "wake_vad",
#         "raw_transcript": "...",    # optional: original STT (pre-normalize)
#         "wake_word": "cosmo",       # optional
#         "session_id": "default"     # optional
#       }
#     """
#     corr_id = uuid.uuid4().hex[:12]

#     text = (payload.get("text") or "").strip()
#     ts = int(payload.get("ts") or now_ts())

#     raw_transcript = payload.get("raw_transcript")
#     wake_word = payload.get("wake_word")
#     source = (payload.get("source") or "unknown").strip()
#     session_id = (payload.get("session_id") or "").strip() or None

#     if not text:
#         if cfg.get("DEBUG_PRINT_ALL_MESSAGES", False):
#             print(f"[brain] transcript empty @ {ts} (source={source})")
#         return

#     print(f"[brain] transcript @ {ts} source={source} session={session_id!r}: {text!r}")

#     # Persist for audit/debug (best-effort; won't crash brain)
#     try:
#         meta = {
#             "text": text,
#             "raw_transcript": raw_transcript,
#             "wake_word": wake_word,
#             "source": source,
#             "session_id": session_id,
#             "corr_id": corr_id,
#         }
#         log_task(db, "audio_transcript", ts=ts, person_id="", meta_json=json.dumps(meta))
#     except Exception as e:
#         print(f"[brain] WARN could not log transcript: {e}")

#     # NEW: Fact memory commands (handled locally; no LLM required)
#     if facts is not None:
#         handled, action = maybe_handle_fact_memory_from_text(
#             client,
#             db=db,
#             cfg=cfg,
#             facts=facts,
#             text=text,
#             ts=ts,
#             source=source,
#             session_id=session_id,
#         )
#         if handled:
#             if cfg.get("BRAIN_TELEMETRY_ENABLE", False):
#                 ev = _make_event(
#                     event="fact_memory",
#                     summary=f"{action}: {text[:60]}",
#                     ts=ts,
#                     corr_id=corr_id,
#                     action=action,
#                     text=text,
#                     source=source,
#                     session_id=session_id,
#                 )
#                 publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)
#             return

#     # Telemetry event for HUD timeline/debug (normal transcript)
#     if cfg.get("BRAIN_TELEMETRY_ENABLE", False):
#         ev = _make_event(
#             event="transcript",
#             summary=f"transcript: {text[:60]}",
#             ts=ts,
#             corr_id=corr_id,
#             text=text,
#             source=source,
#             session_id=session_id,
#             wake_word=wake_word,
#         )
#         publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)


# # ----------------------------
# # In-memory presence cache for HUD
# # ----------------------------
# _presence_lock = threading.Lock()
# _presence: Dict[str, Dict[str, Any]] = {}


# def _presence_update(person_id: str, *, last_seen_ts: int, track_id: Optional[int], confidence: Optional[float]):
#     with _presence_lock:
#         p = _presence.get(person_id) or {}
#         p["last_seen_ts"] = last_seen_ts
#         if track_id is not None:
#             p["last_track_id"] = track_id
#         if confidence is not None:
#             try:
#                 p["last_confidence"] = float(confidence)
#             except Exception:
#                 pass
#         _presence[person_id] = p


# def _presence_mark_lost(person_id: str, ts: int, track_id: Optional[int]):
#     with _presence_lock:
#         p = _presence.get(person_id) or {}
#         p["last_lost_ts"] = ts
#         if track_id is not None:
#             p["last_track_id"] = track_id
#         _presence[person_id] = p


# def _build_state_snapshot(db, cooldown_h: float) -> Dict[str, Any]:
#     """
#     Build a lightweight state snapshot suitable for HUD.
#     We rely on the in-memory presence dict for "who is around",
#     then enrich with last_greeted_ts from SQLite (source of truth).
#     """
#     now_i = int(now_ts())

#     with _presence_lock:
#         people = dict(_presence)

#     presence_out: Dict[str, Any] = {}
#     for person_id, p in people.items():
#         try:
#             st = get_person(db, person_id)
#             last_greeted = getattr(st, "last_greeted_ts", None)
#         except Exception:
#             last_greeted = None

#         last_seen = p.get("last_seen_ts")
#         conf = p.get("last_confidence", None)
#         track_id = p.get("last_track_id", None)

#         presence_out[person_id] = {
#             "last_seen_ts": last_seen,
#             "last_greeted_ts": last_greeted,
#             "cooldown_remaining_s": _cooldown_remaining_s(now_i, last_greeted, cooldown_h),
#             "last_confidence": conf,
#             "last_track_id": track_id,
#         }

#     return {"ts": now_i, "presence": presence_out}


# def _publish_state_if_enabled(client: mqtt.Client, cfg: Dict[str, Any], db):
#     if not cfg["BRAIN_TELEMETRY_ENABLE"]:
#         return
#     snap = _build_state_snapshot(db, cfg["GREET_COOLDOWN_HOURS"])
#     publish_json(client, cfg["TOPIC_BRAIN_STATE"], snap, retain=cfg["BRAIN_TELEMETRY_RETAIN_STATE"])


# def _publish_status_if_enabled(client: mqtt.Client, cfg: Dict[str, Any], started_ts: int):
#     if not cfg["BRAIN_TELEMETRY_ENABLE"]:
#         return
#     now_i = int(now_ts())
#     payload = {
#         "ts": now_i,
#         "version": cfg["BRAIN_VERSION"],
#         "started_ts": started_ts,
#         "uptime_s": int(time.time() - cfg["_START_MONO"]),
#     }
#     publish_json(client, cfg["TOPIC_BRAIN_STATUS"], payload, retain=True)


# # ----------------------------
# # MQTT callbacks (Callback API v2)
# # ----------------------------
# def on_connect(client, userdata, flags, reason_code, properties):
#     cfg = userdata["cfg"]
#     print(f"[brain] MQTT connected reason_code={reason_code}")

#     sub_topic = cfg["MQTT_SUBSCRIBE_TOPIC"]
#     res, mid = client.subscribe(sub_topic, qos=0)
#     print(f"[brain] subscribe '{sub_topic}' -> res={res} mid={mid}")

#     # Explicit subscriptions (redundant but clearer in logs)
#     for t in (cfg["TOPIC_FACE_IDENTIFIED"], cfg["TOPIC_FACE_LOST"], cfg["TOPIC_TRANSCRIPT"]):
#         res2, mid2 = client.subscribe(t, qos=0)
#         print(f"[brain] subscribe '{t}' -> res={res2} mid={mid2}")

#     # Publish retained status/state on connect
#     _publish_status_if_enabled(client, cfg, cfg["BRAIN_STARTED_TS"])
#     _publish_state_if_enabled(client, cfg, userdata["db"])

#     # Start heartbeat thread once
#     if cfg["BRAIN_TELEMETRY_ENABLE"] and not cfg["_HEARTBEAT_STARTED"]:
#         cfg["_HEARTBEAT_STARTED"] = True

#         def heartbeat():
#             while True:
#                 try:
#                     _publish_status_if_enabled(client, cfg, cfg["BRAIN_STARTED_TS"])
#                 except Exception:
#                     pass
#                 time.sleep(cfg["BRAIN_STATUS_INTERVAL_S"])

#         threading.Thread(target=heartbeat, daemon=True).start()


# def on_disconnect(client, userdata, reason_code, properties):
#     print(f"[brain] MQTT disconnected reason_code={reason_code}")


# def on_message(client, userdata, msg):
#     db = userdata["db"]
#     cfg = userdata["cfg"]
#     facts: Optional[GenericFactStore] = userdata.get("facts")

#     raw = msg.payload or b""
#     if cfg["DEBUG_PRINT_ALL_MESSAGES"]:
#         print(f"[brain] RX topic={msg.topic} payload={_safe_preview(raw)}")

#     try:
#         payload = json.loads(raw.decode("utf-8"))
#     except Exception:
#         print(f"[brain] Bad JSON on {msg.topic}: {raw[:120]!r}")
#         return

#     # --- Face identified ---
#     if msg.topic == cfg["TOPIC_FACE_IDENTIFIED"]:
#         corr_id = uuid.uuid4().hex[:12]

#         person_id = str(payload.get("person_id", "unknown") or "unknown")
#         ts = int(payload.get("ts", now_ts()))
#         confidence = payload.get("confidence", None)
#         track_id = payload.get("track_id", None)

#         # update in-memory presence cache (for HUD)
#         try:
#             conf_f = float(confidence) if confidence is not None else None
#         except Exception:
#             conf_f = None
#         try:
#             track_i = int(track_id) if track_id is not None else None
#         except Exception:
#             track_i = None

#         _presence_update(person_id, last_seen_ts=ts, track_id=track_i, confidence=conf_f)

#         # update DB presence
#         st = get_person(db, person_id)
#         st.last_seen_ts = ts
#         upsert_person(db, st)

#         # telemetry event
#         if cfg["BRAIN_TELEMETRY_ENABLE"]:
#             ev = _make_event(
#                 event="face_identified",
#                 summary=f"face_identified {person_id} (track={track_i})",
#                 ts=ts,
#                 corr_id=corr_id,
#                 person_id=person_id,
#                 track_id=track_i,
#                 confidence=confidence,
#             )
#             publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)

#         # confidence gate
#         min_conf = cfg["GREET_MIN_CONFIDENCE"]
#         if confidence is not None:
#             try:
#                 if float(confidence) < float(min_conf):
#                     if cfg["BRAIN_TELEMETRY_ENABLE"]:
#                         dec = _make_decision(
#                             decision="greet",
#                             outcome="block",
#                             reason=f"confidence<{min_conf}",
#                             ts=ts,
#                             corr_id=corr_id,
#                             person_id=person_id,
#                             confidence=confidence,
#                             min_conf=min_conf,
#                         )
#                         publish_json(client, cfg["TOPIC_BRAIN_DECISION"], dec, retain=False)
#                         _publish_state_if_enabled(client, cfg, db)
#                     print(f"[brain] skip greet: confidence {confidence} < min {min_conf}")
#                     return
#             except Exception:
#                 pass

#         cooldown_h = float(cfg["GREET_COOLDOWN_HOURS"])
#         allowed = (person_id != "unknown") and should_greet(ts, st.last_greeted_ts, cooldown_h)

#         if not allowed:
#             rem = _cooldown_remaining_s(ts, st.last_greeted_ts, cooldown_h)
#             if cfg["BRAIN_TELEMETRY_ENABLE"]:
#                 dec = _make_decision(
#                     decision="greet",
#                     outcome="block",
#                     reason="cooldown",
#                     ts=ts,
#                     corr_id=corr_id,
#                     person_id=person_id,
#                     last_greeted_ts=st.last_greeted_ts,
#                     cooldown_remaining_s=rem,
#                     cooldown_h=cooldown_h,
#                 )
#                 publish_json(client, cfg["TOPIC_BRAIN_DECISION"], dec, retain=False)
#                 _publish_state_if_enabled(client, cfg, db)

#             print(
#                 f"[brain] no-greet person_id={person_id} "
#                 f"last_greeted_ts={st.last_greeted_ts} cooldown_h={cooldown_h}"
#             )
#             return

#         # display name map
#         display_name = (cfg["PERSON_NAME_MAP"] or {}).get(person_id, person_id)
#         if display_name == person_id:
#             dn = display_name.strip()
#             if dn.islower():
#                 dn = dn.title()
#             display_name = dn

#         mode = (cfg["GREET_PUBLISH_MODE"] or "intent").strip().lower()

#         # telemetry decision allow
#         if cfg["BRAIN_TELEMETRY_ENABLE"]:
#             dec = _make_decision(
#                 decision="greet",
#                 outcome="allow",
#                 reason="ok",
#                 ts=ts,
#                 corr_id=corr_id,
#                 person_id=person_id,
#                 display_name=display_name,
#                 confidence=confidence,
#                 mode=mode,
#             )
#             publish_json(client, cfg["TOPIC_BRAIN_DECISION"], dec, retain=False)

#         # perform greet
#         if mode == "say":
#             action = make_greet_action(display_name)
#             publish_say(client, cfg["TOPIC_SPEECH_SAY"], action.text)
#         else:
#             publish_greet_intent(
#                 client,
#                 cfg["TOPIC_AUDIO_GREET"],
#                 person_id=person_id,
#                 display_name=display_name,
#                 ts=ts,
#                 voice_id=cfg["VOICE_ID"] or None,
#             )

#         # persist greet
#         st.last_greeted_ts = ts
#         upsert_person(db, st)

#         log_task(
#             db,
#             "greet_person",
#             ts=ts,
#             person_id=person_id,
#             meta_json=json.dumps(
#                 {
#                     "source": "vision",
#                     "confidence": confidence,
#                     "mode": mode,
#                     "display_name": display_name,
#                     "corr_id": corr_id,
#                 }
#             ),
#         )

#         # telemetry event + state snapshot
#         if cfg["BRAIN_TELEMETRY_ENABLE"]:
#             ev2 = _make_event(
#                 event="greet_fired",
#                 summary=f"greet_fired {person_id} as {display_name}",
#                 ts=ts,
#                 corr_id=corr_id,
#                 person_id=person_id,
#                 display_name=display_name,
#                 mode=mode,
#             )
#             publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev2, retain=False)
#             _publish_state_if_enabled(client, cfg, db)

#         print(f"[brain] greeted {person_id} as {display_name!r} mode={mode} conf={confidence}")
#         return

#     # --- Transcript (fact memory + telemetry) ---
#     if msg.topic == cfg["TOPIC_TRANSCRIPT"]:
#         handle_transcript_message(client, db=db, cfg=cfg, facts=facts, payload=payload)
#         return

#     # --- Face lost (optional; future presence logic) ---
#     if msg.topic == cfg["TOPIC_FACE_LOST"]:
#         corr_id = uuid.uuid4().hex[:12]
#         person_id = payload.get("person_id", "unknown")
#         ts = int(payload.get("ts", now_ts()))
#         track_id = payload.get("track_id", None)

#         try:
#             track_i = int(track_id) if track_id is not None else None
#         except Exception:
#             track_i = None

#         _presence_mark_lost(person_id, ts, track_i)

#         print(f"[brain] face_lost @ {ts}: person_id={person_id} track_id={track_id}")

#         if cfg["BRAIN_TELEMETRY_ENABLE"]:
#             ev = _make_event(
#                 event="face_lost",
#                 summary=f"face_lost {person_id} (track={track_i})",
#                 ts=ts,
#                 corr_id=corr_id,
#                 person_id=person_id,
#                 track_id=track_i,
#             )
#             publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)
#             _publish_state_if_enabled(client, cfg, db)
#         return


# def main():
#     # Load env
#     for fn in ("config.env", ".env"):
#         if os.path.exists(fn):
#             load_dotenv(fn, override=True)

#     started_ts = int(now_ts())
#     start_mono = time.time()

#     cfg: Dict[str, Any] = {
#         # MQTT broker
#         "MQTT_HOST": os.getenv("MQTT_HOST", "127.0.0.1"),
#         "MQTT_PORT": int(os.getenv("MQTT_PORT", "1883")),
#         "MQTT_USERNAME": os.getenv("MQTT_USERNAME", ""),
#         "MQTT_PASSWORD": os.getenv("MQTT_PASSWORD", ""),

#         # SQLite
#         "SQLITE_PATH": os.getenv("SQLITE_PATH", "./cosmo_brain.db"),

#         # Behavior knobs
#         "GREET_COOLDOWN_HOURS": getenv_float("GREET_COOLDOWN_HOURS", 8.0),
#         "GREET_MIN_CONFIDENCE": getenv_float("GREET_MIN_CONFIDENCE", 0.0),
#         "GREET_PUBLISH_MODE": os.getenv("GREET_PUBLISH_MODE", DEFAULT_GREET_PUBLISH_MODE),

#         # Optional: force voice_id passed through to audio/server
#         "VOICE_ID": os.getenv("VOICE_ID", "").strip(),

#         # Topics (inputs)
#         "TOPIC_FACE_IDENTIFIED": os.getenv("MQTT_TOPIC_FACE_IDENTIFIED", DEFAULT_TOPIC_FACE_IDENTIFIED),
#         "TOPIC_FACE_LOST": os.getenv("MQTT_TOPIC_FACE_LOST", DEFAULT_TOPIC_FACE_LOST),
#         "TOPIC_TRANSCRIPT": os.getenv("MQTT_TOPIC_TRANSCRIPT", DEFAULT_TOPIC_TRANSCRIPT),

#         # Topics (actions)
#         "TOPIC_SPEECH_SAY": os.getenv("MQTT_TOPIC_SPEECH_SAY", DEFAULT_TOPIC_SPEECH_SAY),
#         "TOPIC_AUDIO_GREET": os.getenv("MQTT_TOPIC_GREET", DEFAULT_TOPIC_AUDIO_GREET),

#         # Subscription
#         "MQTT_SUBSCRIBE_TOPIC": os.getenv("MQTT_SUBSCRIBE_TOPIC", DEFAULT_SUBSCRIBE_TOPIC),

#         # Debug
#         "DEBUG_PRINT_ALL_MESSAGES": getenv_bool("DEBUG_PRINT_ALL_MESSAGES", True),

#         # Name formatting map
#         "PERSON_NAME_MAP": _load_person_name_map(os.getenv("PERSON_NAME_MAP_JSON", "")),

#         # Telemetry config
#         "BRAIN_TELEMETRY_ENABLE": getenv_bool("BRAIN_TELEMETRY_ENABLE", True),
#         "BRAIN_TELEMETRY_RETAIN_STATE": getenv_bool("BRAIN_TELEMETRY_RETAIN_STATE", True),
#         "BRAIN_STATUS_INTERVAL_S": getenv_int("BRAIN_STATUS_INTERVAL_S", 5),
#         "BRAIN_VERSION": os.getenv("BRAIN_VERSION", "2.2.0"),

#         "TOPIC_BRAIN_STATUS": os.getenv("MQTT_TOPIC_BRAIN_STATUS", DEFAULT_TOPIC_BRAIN_STATUS),
#         "TOPIC_BRAIN_STATE": os.getenv("MQTT_TOPIC_BRAIN_STATE", DEFAULT_TOPIC_BRAIN_STATE),
#         "TOPIC_BRAIN_EVENT": os.getenv("MQTT_TOPIC_BRAIN_EVENT", DEFAULT_TOPIC_BRAIN_EVENT),
#         "TOPIC_BRAIN_DECISION": os.getenv("MQTT_TOPIC_BRAIN_DECISION", DEFAULT_TOPIC_BRAIN_DECISION),

#         "BRAIN_STARTED_TS": started_ts,
#         "_START_MONO": start_mono,
#         "_HEARTBEAT_STARTED": False,
#     }

#     db_path = os.path.abspath(cfg["SQLITE_PATH"])
#     print(f"[brain] sqlite={db_path}")

#     db = connect(db_path)
#     ensure_schema(db)

#     # Facts live in the same sqlite file (generic_facts table)
#     fact_store = GenericFactStore(db_path)

#     client = mqtt.Client(
#         mqtt.CallbackAPIVersion.VERSION2,
#         userdata={"db": db, "cfg": cfg, "facts": fact_store},
#         client_id="cosmo-brain",
#     )

#     if cfg["MQTT_USERNAME"]:
#         client.username_pw_set(cfg["MQTT_USERNAME"], cfg["MQTT_PASSWORD"])

#     client.on_connect = on_connect
#     client.on_disconnect = on_disconnect
#     client.on_message = on_message

#     print(f"[brain] greet_mode={cfg['GREET_PUBLISH_MODE']} greet_topic={cfg['TOPIC_AUDIO_GREET']}")
#     if cfg["BRAIN_TELEMETRY_ENABLE"]:
#         print(f"[brain] telemetry enabled status={cfg['TOPIC_BRAIN_STATUS']} state={cfg['TOPIC_BRAIN_STATE']}")
#     else:
#         print("[brain] telemetry disabled")

#     print(f"[brain] connecting MQTT {cfg['MQTT_HOST']}:{cfg['MQTT_PORT']}")
#     client.connect(cfg["MQTT_HOST"], cfg["MQTT_PORT"], keepalive=60)
#     client.loop_forever()


# if __name__ == "__main__":
#     main()
