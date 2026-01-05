"""cosmo-brain (v1)

Behavior Manager responsibilities:
- Subscribe to MQTT events from vision/audio
- Maintain task memory (SQLite): last_seen, last_greeted
- Decide actions deterministically (e.g., greet cooldown)
- Publish actions back to MQTT (e.g., speech/say)

This is a minimal scaffold to validate wiring and logging.
"""

import json
import os
from dotenv import load_dotenv
import paho.mqtt.client as mqtt

from memory import connect, ensure_schema, get_person, upsert_person, log_task, now_ts
from skills import should_greet, make_greet_action

TOPIC_FACE_IDENTIFIED = "cosmo/vision/face_identified"
TOPIC_FACE_LOST = "cosmo/vision/face_lost"
TOPIC_TRANSCRIPT = "cosmo/audio/transcript"
TOPIC_SPEECH_SAY = "cosmo/audio/speech_say"

def getenv_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")

def on_connect(client, userdata, flags, rc):
    print(f"[brain] MQTT connected rc={rc}")
    client.subscribe([
        (TOPIC_FACE_IDENTIFIED, 0),
        (TOPIC_FACE_LOST, 0),
        (TOPIC_TRANSCRIPT, 0),
    ])

def publish_say(client: mqtt.Client, text: str):
    payload = {"text": text, "ts": now_ts()}
    client.publish(TOPIC_SPEECH_SAY, json.dumps(payload), qos=0)

def on_message(client, userdata, msg):
    db = userdata["db"]
    cfg = userdata["cfg"]

    try:
        payload = json.loads(msg.payload.decode("utf-8"))
    except Exception:
        print(f"[brain] Bad JSON on {msg.topic}: {msg.payload[:120]!r}")
        return

    if msg.topic == TOPIC_FACE_IDENTIFIED:
        person_id = payload.get("person_id", "unknown")
        ts = int(payload.get("ts", now_ts()))

        st = get_person(db, person_id)
        st.last_seen_ts = ts
        upsert_person(db, st)

        cooldown_h = float(cfg["GREET_COOLDOWN_HOURS"])
        if person_id != "unknown" and should_greet(ts, st.last_greeted_ts, cooldown_h):
            action = make_greet_action(person_id)
            publish_say(client, action.text)

            st.last_greeted_ts = ts
            upsert_person(db, st)
            log_task(db, "greet_person", ts=ts, person_id=person_id, meta_json=json.dumps({"source": "vision"}))
            print(f"[brain] greeted {person_id}")

    elif msg.topic == TOPIC_TRANSCRIPT:
        text = payload.get("text", "")
        ts = int(payload.get("ts", now_ts()))
        print(f"[brain] transcript @ {ts}: {text!r}")

def main():
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=True)

    cfg = {
        "MQTT_HOST": os.getenv("MQTT_HOST", "127.0.0.1"),
        "MQTT_PORT": int(os.getenv("MQTT_PORT", "1883")),
        "SQLITE_PATH": os.getenv("SQLITE_PATH", "./cosmo_brain.db"),
        "GREET_COOLDOWN_HOURS": float(os.getenv("GREET_COOLDOWN_HOURS", "0.0166667")),
        "PRESENCE_TIMEOUT_SECONDS": int(os.getenv("PRESENCE_TIMEOUT_SECONDS", "20")),
        "ALLOW_GREET_WHILE_LISTENING": getenv_bool("ALLOW_GREET_WHILE_LISTENING", False),
    }

    db = connect(cfg["SQLITE_PATH"])
    ensure_schema(db)

    client = mqtt.Client(userdata={"db": db, "cfg": cfg})
    client.on_connect = on_connect
    client.on_message = on_message

    print(f"[brain] connecting MQTT {cfg['MQTT_HOST']}:{cfg['MQTT_PORT']}")
    client.connect(cfg["MQTT_HOST"], cfg["MQTT_PORT"], keepalive=60)
    client.loop_forever()

if __name__ == "__main__":
    main()
