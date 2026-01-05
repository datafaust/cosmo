#!/usr/bin/env python3
"""
cosmo-hud (v1)

- Subscribes to telemetry topics (cosmo/brain/#, cosmo/skill/#, cosmo/audio/#)
- Maintains in-memory snapshot + last-N events/decisions
- Exposes HTTP endpoint that vision can poll to overlay "robot thinking"
"""

import json
import os
import time
import threading
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import paho.mqtt.client as mqtt
from fastapi import FastAPI
from fastapi.responses import JSONResponse


# --------------------------
# Env helpers
# --------------------------
def _load_env():
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=True)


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


def _env_bool(name: str, default: bool) -> bool:
    v = _env(name, "")
    if not v:
        return default
    return v.lower() in ("1", "true", "yes", "y", "on")


def _now_ts() -> int:
    return int(time.time())


# --------------------------
# State
# --------------------------
_lock = threading.Lock()

_latest_status: Optional[Dict[str, Any]] = None
_latest_state: Optional[Dict[str, Any]] = None

_events = deque(maxlen=25)     # populated after env load
_decisions = deque(maxlen=15)  # populated after env load

_last_msg_ts: int = 0


def _set_deque_sizes(max_events: int, max_decisions: int):
    global _events, _decisions
    _events = deque(_events, maxlen=max_events)
    _decisions = deque(_decisions, maxlen=max_decisions)


def _push_event(evt: Dict[str, Any]):
    _events.append(evt)


def _push_decision(dec: Dict[str, Any]):
    _decisions.append(dec)


def _age_str(ts: Optional[int]) -> str:
    if not ts:
        return "n/a"
    age = _now_ts() - int(ts)
    return f"{age}s"


def build_hud_lines(show_age: bool = True) -> List[str]:
    """
    Turn raw state + timeline into a small set of overlay lines
    (keep it short; the preview has limited space).
    """
    lines: List[str] = []

    st = _latest_state or {}
    status = _latest_status or {}

    # Header
    ver = status.get("version", "?")
    up = status.get("uptime_s", None)
    if up is not None:
        lines.append(f"brain v{ver} | up {int(up)}s")
    else:
        lines.append(f"brain v{ver}")

    # Presence summary
    presence = (st.get("presence") or {})
    if presence:
        lines.append("presence:")
        # show at most 3 people to avoid clutter
        count = 0
        for person_id, p in presence.items():
            if count >= 3:
                break
            last_seen = p.get("last_seen_ts")
            last_greeted = p.get("last_greeted_ts")
            cd = p.get("cooldown_remaining_s", None)

            seen = _age_str(last_seen) if show_age else str(last_seen)
            greeted = _age_str(last_greeted) if show_age else str(last_greeted)

            if cd is not None:
                lines.append(f" - {person_id}: seen {seen}, greet_cd {int(cd)}s")
            else:
                lines.append(f" - {person_id}: seen {seen}, last_greet {greeted}")
            count += 1
    else:
        lines.append("presence: (none)")

    # Latest decision
    if _decisions:
        d = _decisions[-1]
        decision = d.get("decision", "?")
        outcome = d.get("outcome", "?")
        reason = d.get("reason", "")
        who = d.get("person_id", "")
        lines.append(f"decision: {decision} -> {outcome} {who} {reason}".strip())

    # Latest events (last 5)
    lines.append("events:")
    for e in list(_events)[-5:]:
        summary = e.get("summary") or e.get("event") or "event"
        ts = e.get("ts")
        if show_age:
            lines.append(f" - {_age_str(ts)} {summary}")
        else:
            lines.append(f" - {ts} {summary}")

    return lines


# --------------------------
# MQTT callbacks
# --------------------------
def on_connect(client, userdata, flags, reason_code, properties):
    cfg = userdata["cfg"]
    topics = cfg["HUD_SUBSCRIBE_TOPICS"]
    print(f"[hud] MQTT connected reason_code={reason_code}")

    for t in topics:
        res, mid = client.subscribe(t, qos=0)
        print(f"[hud] subscribe '{t}' -> res={res} mid={mid}")


def on_message(client, userdata, msg):
    global _latest_status, _latest_state, _last_msg_ts

    raw = msg.payload
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        return

    with _lock:
        _last_msg_ts = _now_ts()

        if msg.topic == "cosmo/brain/status":
            _latest_status = payload
            return

        if msg.topic == "cosmo/brain/state":
            _latest_state = payload
            return

        if msg.topic == "cosmo/brain/event" or msg.topic.startswith("cosmo/skill/event") or msg.topic.startswith("cosmo/audio/event"):
            _push_event(payload)
            return

        if msg.topic == "cosmo/brain/decision":
            _push_decision(payload)
            return


# --------------------------
# FastAPI app
# --------------------------
app = FastAPI(title="cosmo-hud", version="1.0.0")


@app.get("/health")
def health():
    with _lock:
        return {
            "ok": True,
            "now_ts": _now_ts(),
            "last_msg_age_s": (_now_ts() - _last_msg_ts) if _last_msg_ts else None,
            "events_cached": len(_events),
            "decisions_cached": len(_decisions),
            "has_state": _latest_state is not None,
            "has_status": _latest_status is not None,
        }


@app.get("/hud")
def hud():
    with _lock:
        show_age = _env_bool("HUD_SHOW_AGE_SECONDS", True)
        lines = build_hud_lines(show_age=show_age)
        return JSONResponse(
            {
                "ts": _now_ts(),
                "lines": lines,
                "status": _latest_status,
                "state": _latest_state,
                "events": list(_events),
                "decisions": list(_decisions),
            }
        )


@app.get("/hud/lines")
def hud_lines():
    with _lock:
        show_age = _env_bool("HUD_SHOW_AGE_SECONDS", True)
        lines = build_hud_lines(show_age=show_age)
        return {"lines": lines}


def main():
    _load_env()

    max_events = _env_int("HUD_MAX_EVENTS", 25)
    max_decisions = _env_int("HUD_MAX_DECISIONS", 15)
    _set_deque_sizes(max_events, max_decisions)

    mqtt_host = _env("MQTT_HOST", "127.0.0.1")
    mqtt_port = _env_int("MQTT_PORT", 1883)
    mqtt_user = _env("MQTT_USERNAME", "")
    mqtt_pass = _env("MQTT_PASSWORD", "")

    sub = _env("HUD_SUBSCRIBE_TOPICS", "cosmo/brain/#,cosmo/skill/#,cosmo/audio/#")
    topics = [t.strip() for t in sub.split(",") if t.strip()]

    http_host = _env("HUD_HTTP_HOST", "127.0.0.1")
    http_port = _env_int("HUD_HTTP_PORT", 8090)

    cfg = {
        "HUD_SUBSCRIBE_TOPICS": topics,
        "HTTP_HOST": http_host,
        "HTTP_PORT": http_port,
    }

    # Start MQTT background loop
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, userdata={"cfg": cfg}, client_id="cosmo-hud")
    client.on_connect = on_connect
    client.on_message = on_message
    if mqtt_user:
        client.username_pw_set(mqtt_user, mqtt_pass)

    print(f"[hud] connecting MQTT {mqtt_host}:{mqtt_port}")
    client.connect(mqtt_host, mqtt_port, keepalive=60)
    client.loop_start()

    # Run HTTP server (uvicorn)
    import uvicorn
    print(f"[hud] HTTP on http://{http_host}:{http_port}")
    uvicorn.run(app, host=http_host, port=http_port, log_level="info")


if __name__ == "__main__":
    main()
