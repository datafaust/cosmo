"""
cosmo-brain (v1)

Behavior Manager responsibilities:
- Subscribe to MQTT events from vision/audio
- Maintain task memory (SQLite): last_seen, last_greeted
- Decide actions deterministically (e.g., greet cooldown)
- Publish actions back to MQTT (e.g., speech/say)

This version is hardened for paho-mqtt 2.x (Callback API v2) and
prints received messages for debugging.
"""

import json
import os
from dotenv import load_dotenv
import paho.mqtt.client as mqtt

from memory import connect, ensure_schema, get_person, upsert_person, log_task, now_ts
from skills import should_greet, make_greet_action


# Defaults (can be overridden by config.env)
DEFAULT_TOPIC_FACE_IDENTIFIED = "cosmo/vision/face_identified"
DEFAULT_TOPIC_FACE_LOST = "cosmo/vision/face_lost"
DEFAULT_TOPIC_TRANSCRIPT = "cosmo/audio/transcript"
DEFAULT_TOPIC_SPEECH_SAY = "cosmo/audio/speech_say"
DEFAULT_SUBSCRIBE_TOPIC = "cosmo/#"


def getenv_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def publish_say(client: mqtt.Client, topic: str, text: str):
    payload = {"text": text, "ts": now_ts()}
    info = client.publish(topic, json.dumps(payload), qos=0, retain=False)
    # publish() is async; info.rc is still useful for quick sanity checks
    if info.rc != mqtt.MQTT_ERR_SUCCESS:
        print(f"[brain] WARN publish rc={info.rc} topic={topic}")


def on_connect(client, userdata, flags, reason_code, properties):
    cfg = userdata["cfg"]
    print(f"[brain] MQTT connected reason_code={reason_code}")

    sub_topic = cfg["MQTT_SUBSCRIBE_TOPIC"]
    res, mid = client.subscribe(sub_topic, qos=0)
    print(f"[brain] subscribe '{sub_topic}' -> res={res} mid={mid}")

    # Optional: also subscribe explicitly (harmless redundancy; helps clarity)
    for t in (cfg["TOPIC_FACE_IDENTIFIED"], cfg["TOPIC_FACE_LOST"], cfg["TOPIC_TRANSCRIPT"]):
        res2, mid2 = client.subscribe(t, qos=0)
        print(f"[brain] subscribe '{t}' -> res={res2} mid={mid2}")


def on_disconnect(client, userdata, reason_code, properties):
    print(f"[brain] MQTT disconnected reason_code={reason_code}")


def on_message(client, userdata, msg):
    db = userdata["db"]
    cfg = userdata["cfg"]

    raw = msg.payload
    if cfg["DEBUG_PRINT_ALL_MESSAGES"]:
        # Print a safe preview of payload to confirm delivery
        preview = raw[:200]
        try:
            preview = preview.decode("utf-8", errors="replace")
        except Exception:
            preview = repr(preview)
        print(f"[brain] RX topic={msg.topic} payload={preview}")

    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        print(f"[brain] Bad JSON on {msg.topic}: {raw[:120]!r}")
        return

    # --- Face identified ---
    if msg.topic == cfg["TOPIC_FACE_IDENTIFIED"]:
        person_id = payload.get("person_id", "unknown")
        ts = int(payload.get("ts", now_ts()))
        confidence = payload.get("confidence", None)

        # Update presence state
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
                pass  # if weird type, don't block

        cooldown_h = float(cfg["GREET_COOLDOWN_HOURS"])
        ok = (person_id != "unknown") and should_greet(ts, st.last_greeted_ts, cooldown_h)

        if not ok:
            # Useful to see why it didn’t greet
            print(
                f"[brain] no-greet person_id={person_id} "
                f"last_greeted_ts={st.last_greeted_ts} cooldown_h={cooldown_h}"
            )
            return

        # Do greet
        action = make_greet_action(person_id)
        publish_say(client, cfg["TOPIC_SPEECH_SAY"], action.text)

        st.last_greeted_ts = ts
        upsert_person(db, st)
        log_task(
            db,
            "greet_person",
            ts=ts,
            person_id=person_id,
            meta_json=json.dumps({"source": "vision", "confidence": confidence}),
        )
        print(f"[brain] greeted {person_id} (confidence={confidence})")
        return

    # --- Transcript (optional for future intent routing) ---
    if msg.topic == cfg["TOPIC_TRANSCRIPT"]:
        text = payload.get("text", "")
        ts = int(payload.get("ts", now_ts()))
        print(f"[brain] transcript @ {ts}: {text!r}")
        return

    # --- Face lost (optional; for future presence logic) ---
    if msg.topic == cfg["TOPIC_FACE_LOST"]:
        person_id = payload.get("person_id", "unknown")
        ts = int(payload.get("ts", now_ts()))
        track_id = payload.get("track_id", None)
        print(f"[brain] face_lost @ {ts}: person_id={person_id} track_id={track_id}")
        return


def main():
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=True)

    cfg = {
        "MQTT_HOST": os.getenv("MQTT_HOST", "127.0.0.1"),
        "MQTT_PORT": int(os.getenv("MQTT_PORT", "1883")),
        "MQTT_USERNAME": os.getenv("MQTT_USERNAME", ""),
        "MQTT_PASSWORD": os.getenv("MQTT_PASSWORD", ""),

        "SQLITE_PATH": os.getenv("SQLITE_PATH", "./cosmo_brain.db"),
        "GREET_COOLDOWN_HOURS": float(os.getenv("GREET_COOLDOWN_HOURS", "0.0166667")),

        "TOPIC_FACE_IDENTIFIED": os.getenv("MQTT_TOPIC_FACE_IDENTIFIED", DEFAULT_TOPIC_FACE_IDENTIFIED),
        "TOPIC_FACE_LOST": os.getenv("MQTT_TOPIC_FACE_LOST", DEFAULT_TOPIC_FACE_LOST),
        "TOPIC_TRANSCRIPT": os.getenv("MQTT_TOPIC_TRANSCRIPT", DEFAULT_TOPIC_TRANSCRIPT),
        "TOPIC_SPEECH_SAY": os.getenv("MQTT_TOPIC_SPEECH_SAY", DEFAULT_TOPIC_SPEECH_SAY),

        "MQTT_SUBSCRIBE_TOPIC": os.getenv("MQTT_SUBSCRIBE_TOPIC", DEFAULT_SUBSCRIBE_TOPIC),

        # Debug/behavior knobs
        "DEBUG_PRINT_ALL_MESSAGES": getenv_bool("DEBUG_PRINT_ALL_MESSAGES", True),
        "GREET_MIN_CONFIDENCE": float(os.getenv("GREET_MIN_CONFIDENCE", "0.0")),
    }

    db_path = os.path.abspath(cfg["SQLITE_PATH"])
    print(f"[brain] sqlite={db_path}")
    db = connect(db_path)
    ensure_schema(db)

    # IMPORTANT: Callback API v2
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        userdata={"db": db, "cfg": cfg},
        client_id="cosmo-brain",
    )

    # auth if set
    if cfg["MQTT_USERNAME"]:
        client.username_pw_set(cfg["MQTT_USERNAME"], cfg["MQTT_PASSWORD"])

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    print(f"[brain] connecting MQTT {cfg['MQTT_HOST']}:{cfg['MQTT_PORT']}")
    client.connect(cfg["MQTT_HOST"], cfg["MQTT_PORT"], keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
