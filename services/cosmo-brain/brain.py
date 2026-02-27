#!/usr/bin/env python3
"""
services/cosmo-brain/brain.py

cosmo-brain (v2.4) — greet intent + HUD telemetry + simple fact memory via transcripts

Facts (when FACT_REQUIRE_PREFIX=true):
  Write:
    - "record fact fausto likes potato chips"
    - "remember fact fausto likes potato chips"
    - "store fact fausto likes potato chips"
    - "save fact fausto likes potato chips"
    - "remember that fausto likes potato chips"

  Forget:
    - "forget fact fausto likes potato chips"
    - "forget that fausto likes potato chips"
    - "retract fact fausto likes potato chips"
    - "delete fact fausto likes potato chips"

  Ask:
    - "who likes potato chips?"
    - "what does fausto like?"

Integration note:
  - wake_vad_loop publishes request_id in transcript payload
  - brain MUST publish cosmo/brain/handled with the same request_id and handled=true
    whenever it handles a fact intent, so audio suppresses LLM fallback.
"""

import json
import os
import re
import time
import uuid
import threading
from typing import Any, Dict, Optional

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
DEFAULT_TOPIC_VISION_ENROLL_REQUEST = "cosmo/vision/enroll_request"
DEFAULT_TOPIC_VISION_MODE = "cosmo/vision/mode"
DEFAULT_TOPIC_VISION_TRACK_STATUS = "cosmo/vision/track_status"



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
    
def _norm_person_id(name: str) -> str:
    # "Juan Perez" -> "juan_perez"
    pid = _norm_subject(name)
    pid = re.sub(r"\s+", "_", pid)
    pid = re.sub(r"[^a-z0-9_\-']", "", pid)
    return pid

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

def publish_enroll_request(
    client: mqtt.Client,
    topic: str,
    *,
    person_id: str,
    display_name: str,
    ts: int,
    request_id: Optional[str] = None,
    session_id: Optional[str] = None,
    corr_id: Optional[str] = None,
) -> None:
    payload: Dict[str, Any] = {
        "ts": int(ts),
        "person_id": person_id,
        "display_name": display_name,
    }
    if request_id:
        payload["request_id"] = request_id
    if session_id:
        payload["session_id"] = session_id
    if corr_id:
        payload["corr_id"] = corr_id

    publish_json(client, topic, payload, retain=False)

def publish_vision_mode(
    client: mqtt.Client,
    topic: str,
    *,
    mode: str,
    enabled: bool,
    ts: int,
    request_id: Optional[str] = None,
    session_id: Optional[str] = None,
    corr_id: Optional[str] = None,
    target: Optional[str] = None,
    target_kind: Optional[str] = None,
) -> None:
    payload: Dict[str, Any] = {
        "ts": int(ts),
        "mode": str(mode),
        "enabled": bool(enabled),
    }
    if request_id:
        payload["request_id"] = request_id
    if session_id:
        payload["session_id"] = session_id
    if corr_id:
        payload["corr_id"] = corr_id
    if target:
        payload["target"] = target
    if target_kind:
        payload["target_kind"] = target_kind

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
# Fact parsing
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


def _strip_leading_wake(text: str, wake_word: Optional[str]) -> str:
    """
    Handles STT artifacts like:
      "cosmo record fact diana likes apples"
      "cosmo cosmo record fact diana likes apples"
    Removes one or more leading wake tokens + punctuation.
    """
    t = (text or "").strip()
    ww = (wake_word or "cosmo").strip().lower()
    if not ww:
        return t

    # remove repeated leading wake word tokens
    pat = re.compile(rf"^\s*(?:{re.escape(ww)}\b[\s,.:;!\-]*)+", re.I)
    t2 = pat.sub("", t).strip()
    return t2


# Base statement (bare) - excludes who/what/when/where/why/how
_RE_FACT = re.compile(
    r"^\s*(?!who\b|what\b|when\b|where\b|why\b|how\b)([a-zA-Z][\w'-]*)\s+(likes|dislikes|prefers)\s+(.+?)\s*$",
    re.I,
)

# Queries FIRST (important)
_RE_WHO = re.compile(r"^\s*who\s+(likes|dislikes|prefers)\s+(.+?)\s*\??\s*$", re.I)
_RE_WHAT = re.compile(r"^\s*what\s+does\s+([a-zA-Z][\w'-]*)\s+(like|dislike|prefer)\s*\??\s*$", re.I)

# Allow punctuation between the command prefix and the rest, e.g.:
# "record fact, diana likes apples"
# "forget fact: diana likes apples"
# "remember that - diana likes apples"
_CMD_SEP = r"[\s,.:;!\-]+"

_RE_RECORD_PREFIX = re.compile(
    rf"^\s*(record\s+fact|remember\s+(?:that|fact)|store\s+fact|save\s+fact)\s*(?:{_CMD_SEP})\s*(.+?)\s*$",
    re.I,
)

_RE_FORGET_PREFIX = re.compile(
    rf"^\s*(forget\s+fact|forget\s+that|retract\s+fact|delete\s+fact)\s*(?:{_CMD_SEP})\s*(.+?)\s*$",
    re.I,
)

_RE_ENROLL = re.compile(r"^\s*([a-zA-Z][a-zA-Z\s'-]{0,63})\s*$")
_RE_ENROLL_PREFIX = re.compile(
    rf"^\s*(?:enroll|new)\s+person(?:{_CMD_SEP})\s*(.+?)\s*$",
    re.I,
)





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

    # 3) Explicit "record/remember/store/save ..." command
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


def _try_parse_enroll_intent(text: str) -> Optional[Dict[str, Any]]:
    t = (text or "").strip()

    m = _RE_ENROLL_PREFIX.match(t)
    if not m:
        return None

    rest = m.group(1)          # name candidate after "enroll person"
    m2 = _RE_ENROLL.match(rest)
    if not m2:
        return {"type": "help_enroll"}

    return {"type": "enroll", "name": (m2.group(1) or "").strip()}


# ----------------------------
# track mode parsing (VAD-friendly)
# ----------------------------
_RE_TRACK_ON = re.compile(
    r"^\s*start\s+track(?:ing)?(?:\s+mode)?(?:\s+(?P<target>.+?))?\s*$",
    re.I
)
_RE_TRACK_OBJECT_ON = re.compile(
    r"^\s*start\s+track(?:ing)?(?:\s+mode)?\s+object\s+(?P<target>.+?)\s*$",
    re.I,
)
_RE_TRACK_OFF = re.compile(
    r"^\s*stop\s+track(?:ing)?(?:\s+mode)?\s*$",
    re.I
)

def _try_parse_track_mode_intent(text: str) -> Optional[Dict[str, Any]]:
    t = (text or "").strip()
    m_obj_on = _RE_TRACK_OBJECT_ON.match(t)
    if m_obj_on:
        target = (m_obj_on.group("target") or "").strip().lower()
        if not target:
            return {"type": "track_mode", "enabled": True, "error": "missing_target"}
        return {
            "type": "track_mode",
            "enabled": True,
            "target": target,
            "target_kind": "object_label",
        }

    m_on = _RE_TRACK_ON.match(t)
    if m_on:
        raw = m_on.group("target")
        target = raw.strip().lower() if raw else None
        if not target:
            return {"type": "track_mode", "enabled": True, "error": "missing_target"}
        payload: Dict[str, Any] = {"type": "track_mode", "enabled": True, "target_kind": "person_name"}
        if target:  # only include if non-empty
            payload["target"] = target
        return payload

    if _RE_TRACK_OFF.match(t):
        return {"type": "track_mode", "enabled": False}

    return None


# ----------------------------
# Search mode parsing (VAD-friendly)
# ----------------------------
_RE_SEARCH_ON  = re.compile(r"^\s*start\s+search(?:\s+mode)?\s*$", re.I)
_RE_SEARCH_OFF = re.compile(r"^\s*stop\s+search(?:\s+mode)?\s*$", re.I)

def _try_parse_search_mode_intent(text: str) -> Optional[Dict[str, Any]]:
    t = (text or "").strip()
    if _RE_SEARCH_ON.match(t):
        return {"type": "search_mode", "enabled": True}
    if _RE_SEARCH_OFF.match(t):
        return {"type": "search_mode", "enabled": False}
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

    raw_text = (payload.get("text") or "").strip()
    ts = int(payload.get("ts") or now_ts())
    if not raw_text:
        return

    raw_transcript = payload.get("raw_transcript")
    wake_word = payload.get("wake_word")  # may be None
    source = (payload.get("source") or "unknown").strip()
    session_id = payload.get("session_id")

    # Important: strip accidental leading wake word(s) before parsing
    text = _strip_leading_wake(raw_text, wake_word or "cosmo")

    rid_note = f" request_id={request_id}" if request_id else ""
    print(f"[brain] transcript @ {ts} source={source} session={session_id!r}:{rid_note} text={text!r}")

    def ack_handled(handled: bool, handler: str) -> None:
        if request_id:
            publish_handled(
                client,
                cfg["TOPIC_BRAIN_HANDLED"],
                request_id=request_id,
                handled=handled,
                handler=handler,
                ts=ts,
            )

    # audit log (best-effort)
    try:
        meta = {
            "text": text,
            "raw_text": raw_text,
            "raw_transcript": raw_transcript,
            "wake_word": wake_word,
            "source": source,
            "session_id": session_id,
            "corr_id": corr_id,
            "request_id": request_id,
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
            request_id=request_id or None,
        )
        publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)

    # ------------------------------------------------------------
    # 1) Try ENROLL skill first (do NOT ack false yet)
    # ------------------------------------------------------------
    enroll_intent = _try_parse_enroll_intent(text)
    if enroll_intent:
        etype = enroll_intent.get("type", "unknown")

        # From here on, brain is handling this transcript
        ack_handled(True, f"enroll_{etype}")

        if etype == "help_enroll":
            publish_say(
                client,
                cfg["TOPIC_SPEECH_SAY"],
                "Say: new person Juan.",
            )
            return

        if etype == "enroll":
            name = (enroll_intent.get("name") or "").strip()
            if not name:
                # Defensive: if parser ever yields empty name, guide instead
                publish_say(client, cfg["TOPIC_SPEECH_SAY"], "Say: new person Juan.")
                return

            person_id = _norm_person_id(name)
            display_name = name.strip()

            publish_enroll_request(
                client,
                cfg["TOPIC_VISION_ENROLL_REQUEST"],
                person_id=person_id,
                display_name=display_name,
                ts=ts,
                request_id=request_id or None,
                session_id=session_id or None,
                corr_id=corr_id,
            )

            publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"Okay. Adding new person {display_name}.")
            log_task(
                db,
                "vision_enroll_request",
                ts=ts,
                person_id=person_id,
                meta_json=json.dumps(
                    {
                        "source": "audio_transcript",
                        "display_name": display_name,
                        "request_id": request_id,
                        "session_id": session_id,
                        "corr_id": corr_id,
                    }
                ),
            )
            return



        # Unknown enroll intent type: fail closed (still handled)
        publish_say(client, cfg["TOPIC_SPEECH_SAY"], "Sorry. I did not understand that enrollment request.")
        return

    #---------
    #) TRY TRACK MODE TOGGLE (do NOT ack false yet)
    # --------
    track_intent = _try_parse_track_mode_intent(text)
    if track_intent:
        if track_intent.get("error") == "missing_target":
            ack_handled(True, "vision_track_mode_missing_target")
            publish_say(client, cfg["TOPIC_SPEECH_SAY"], "Who should I track?")
            return

        target = track_intent.get("target")
        target_kind = (track_intent.get("target_kind") or "person_name").strip()
        enabled = bool(track_intent.get("enabled", False))
        ack_handled(True, "vision_track_mode_on" if enabled else "vision_track_mode_off")

        # publish control message for vision service(s)
        publish_vision_mode(
            client,
            cfg["TOPIC_VISION_MODE"],
            mode="track",
            enabled=enabled,
            ts=ts,
            request_id=request_id or None,
            session_id=session_id or None,
            corr_id=corr_id,
            target=target if enabled else None,
            target_kind=target_kind if enabled else None,
        )

        publish_say(
            client,
            cfg["TOPIC_SPEECH_SAY"],
            "Okay. Track mode started." if enabled else "Okay. Track mode stopped.",) 
        
        try:
            meta = {
                "mode": "track",
                "enabled": enabled,
                "request_id": request_id,
                "session_id": session_id,
                "corr_id": corr_id,
            }
            if target:
                meta["target"] = target
            if target_kind:
                meta["target_kind"] = target_kind
            log_task(
                db,
                "vision_mode",
                ts=ts,
                person_id="",
                meta_json=json.dumps(meta),
            )
        except Exception:
            pass

        return
    


    # ------------------------------------------------------------
    # 2) Try SEARCH MODE toggle next (do NOT ack false yet)
    # ------------------------------------------------------------
    search_intent = _try_parse_search_mode_intent(text)
    if search_intent:
        enabled = bool(search_intent.get("enabled", False))
        ack_handled(True, "vision_search_mode_on" if enabled else "vision_search_mode_off")

        # publish control message for vision service(s)
        publish_vision_mode(
            client,
            cfg["TOPIC_VISION_MODE"],
            mode="search",
            enabled=enabled,
            ts=ts,
            request_id=request_id or None,
            session_id=session_id or None,
            corr_id=corr_id,
        )

        # say confirmation (short + clear)
        publish_say(
            client,
            cfg["TOPIC_SPEECH_SAY"],
            "Okay. Search mode started." if enabled else "Okay. Search mode stopped.",
        )

        # log (best-effort)
        try:
            log_task(
                db,
                "vision_mode",
                ts=ts,
                person_id="",
                meta_json=json.dumps(
                    {
                        "mode": "search",
                        "enabled": enabled,
                        "request_id": request_id,
                        "session_id": session_id,
                        "corr_id": corr_id,
                        "source": "audio_transcript",
                        "text": text,
                    }
                ),
            )
        except Exception:
            pass

        return
    

    # ------------------------------------------------------------
    # 2) Try FACTS skill next
    # ------------------------------------------------------------
    fact_intent = _try_parse_fact_intent(
        text,
        require_prefix=cfg["FACT_REQUIRE_PREFIX"],
        allow_bare=cfg["FACT_ALLOW_BARE_STATEMENTS"],
    )

    if not fact_intent:
        # Only now we know nothing handled it -> allow LLM fallback
        ack_handled(False, "none")
        return

    ftype = fact_intent["type"]

    # Brain is handling this transcript (and will speak),
    # so ACK handled=True to suppress wake_vad_loop LLM fallback.
    ack_handled(True, f"facts_{ftype}")

    # quick guidance
    if ftype in ("help_record", "help_forget"):
        publish_say(
            client,
            cfg["TOPIC_SPEECH_SAY"],
            "Say: record fact fausto likes potato chips. Or ask: who likes potato chips?",
        )
        return

    try:
        if ftype == "remember":
            subject_id = _norm_subject(fact_intent["subject"])
            predicate = (fact_intent["predicate"] or "").strip().lower()
            obj = _clean_thing(fact_intent["object"]).lower()

            facts.remember(subject_id=subject_id, predicate=predicate, object_value=obj, tags=["explicit"])
            speak_name = _display_name(subject_id, cfg)

            publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"Got it. I will remember that {speak_name} {predicate} {obj}.")
            log_task(db, "fact_remember", ts=ts, person_id=subject_id, meta_json=json.dumps(fact_intent))
            return

        if ftype == "forget":
            subject_id = _norm_subject(fact_intent["subject"])
            predicate = (fact_intent["predicate"] or "").strip().lower()
            obj = _clean_thing(fact_intent["object"]).lower()

            facts.retract(subject_id=subject_id, predicate=predicate, object_value=obj)
            speak_name = _display_name(subject_id, cfg)

            publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"Okay. I will forget that {speak_name} {predicate} {obj}.")
            log_task(db, "fact_forget", ts=ts, person_id=subject_id, meta_json=json.dumps(fact_intent))
            return

        if ftype == "query_who":
            predicate = (fact_intent["predicate"] or "").strip().lower()
            obj = _clean_thing(fact_intent["object"]).lower()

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

        if ftype == "query_what":
            subject_id = _norm_subject(fact_intent["subject"])
            predicate = (fact_intent["predicate"] or "").strip().lower()

            items = facts.find_objects(subject_id=subject_id, predicate=predicate, limit=10)
            speak_name = _display_name(subject_id, cfg)

            if not items:
                publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"I do not know what {speak_name} {predicate} yet.")
                return

            if len(items) == 1:
                publish_say(client, cfg["TOPIC_SPEECH_SAY"], f"{speak_name} {predicate} {items[0]}.")
            else:
                publish_say(
                    client,
                    cfg["TOPIC_SPEECH_SAY"],
                    f"{speak_name} {predicate} {', '.join(items[:-1])}, and {items[-1]}.",
                )
            return

        print(f"[brain] WARN unknown fact intent type: {ftype!r}")
        # (Optional) you could ack_handled(False, "unknown_intent") here, but you already claimed it.
        publish_say(client, cfg["TOPIC_SPEECH_SAY"], "Sorry. I could not do that.")
        return

    except Exception as e:
        print(f"[brain] fact intent error: {e}")
        publish_say(client, cfg["TOPIC_SPEECH_SAY"], "Sorry. I could not do that.")
        # We already acked handled=True for this request_id; keep it that way.
        return


# ----------------------------
# MQTT callbacks
# ----------------------------
def on_connect(client, userdata, flags, reason_code, properties):
    cfg = userdata["cfg"]
    print(f"[brain] MQTT connected reason_code={reason_code}")

    sub_topic = cfg["MQTT_SUBSCRIBE_TOPIC"]
    res, mid = client.subscribe(sub_topic, qos=0)
    print(f"[brain] subscribe '{sub_topic}' -> res={res} mid={mid}")

    for t in (
        cfg["TOPIC_FACE_IDENTIFIED"],
        cfg["TOPIC_FACE_LOST"],
        cfg["TOPIC_TRANSCRIPT"],
        cfg["TOPIC_VISION_TRACK_STATUS"],
    ):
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
            meta_json=json.dumps(
                {"source": "vision", "confidence": confidence, "mode": mode, "display_name": display_name, "corr_id": corr_id}
            ),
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

    # --- Vision track status ---
    if msg.topic == cfg["TOPIC_VISION_TRACK_STATUS"]:
        corr_id = uuid.uuid4().hex[:12]
        state = str(payload.get("state", "unknown") or "unknown")
        target = payload.get("target")
        reason = payload.get("reason")
        ts = int(payload.get("ts", now_ts()))

        print(f"[brain] track_status @ {ts}: state={state} target={target} reason={reason}")

        if cfg["BRAIN_TELEMETRY_ENABLE"]:
            ev = _make_event(
                event="vision_track_status",
                summary=f"track_status {state} target={target}",
                ts=ts,
                corr_id=corr_id,
                state=state,
                target=target,
                reason=reason,
            )
            publish_json(client, cfg["TOPIC_BRAIN_EVENT"], ev, retain=False)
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
        "BRAIN_VERSION": os.getenv("BRAIN_VERSION", "2.4.0"),
        "TOPIC_BRAIN_STATUS": os.getenv("MQTT_TOPIC_BRAIN_STATUS", DEFAULT_TOPIC_BRAIN_STATUS),
        "TOPIC_BRAIN_STATE": os.getenv("MQTT_TOPIC_BRAIN_STATE", DEFAULT_TOPIC_BRAIN_STATE),
        "TOPIC_BRAIN_EVENT": os.getenv("MQTT_TOPIC_BRAIN_EVENT", DEFAULT_TOPIC_BRAIN_EVENT),
        "TOPIC_BRAIN_DECISION": os.getenv("MQTT_TOPIC_BRAIN_DECISION", DEFAULT_TOPIC_BRAIN_DECISION),
        "TOPIC_BRAIN_HANDLED": os.getenv("MQTT_TOPIC_BRAIN_HANDLED", DEFAULT_TOPIC_BRAIN_HANDLED),
        "TOPIC_VISION_ENROLL_REQUEST" : os.getenv("MQTT_TOPIC_VISION_ENROLL_REQUEST", DEFAULT_TOPIC_VISION_ENROLL_REQUEST),
        "TOPIC_VISION_MODE": os.getenv("MQTT_TOPIC_VISION_MODE", DEFAULT_TOPIC_VISION_MODE),
        "TOPIC_VISION_TRACK_STATUS": os.getenv("MQTT_TOPIC_VISION_TRACK_STATUS", DEFAULT_TOPIC_VISION_TRACK_STATUS),
        # Fact controls
        "FACT_REQUIRE_PREFIX": getenv_bool("FACT_REQUIRE_PREFIX", True),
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
    print(f"[brain] handled_topic={cfg['TOPIC_BRAIN_HANDLED']} transcript_topic={cfg['TOPIC_TRANSCRIPT']}")
    print(f"[brain] greet_mode={cfg['GREET_PUBLISH_MODE']} greet_topic={cfg['TOPIC_AUDIO_GREET']}")
    print(f"[brain] connecting MQTT {cfg['MQTT_HOST']}:{cfg['MQTT_PORT']}")
    print(f"[brain] enroll_topic={cfg['TOPIC_VISION_ENROLL_REQUEST']}")
    print(f"[brain] vision_mode_topic={cfg['TOPIC_VISION_MODE']}")
    print(f"[brain] vision_track_status_topic={cfg['TOPIC_VISION_TRACK_STATUS']}")



    client.connect(cfg["MQTT_HOST"], cfg["MQTT_PORT"], keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
