"""
cosmo-brain (v1)

Behavior Manager responsibilities:
- Subscribe to MQTT events from vision/audio
- Maintain task memory (SQLite): last_seen, last_greeted
- Decide actions deterministically (e.g., greet cooldown)
- Publish actions back to MQTT (e.g., speech/say)

This file is written to be compatible with paho-mqtt 2.x (Callback API v2),
which avoids silent callback signature mismatches.
"""

import json
import os

from dotenv import load_dotenv
import paho.mqtt.client as mqtt

from memory import connect, ensure_schema, get_person, upsert_person, log_task, now_ts
from skills import should_greet, make_greet_action

# Default topics (can be overridden by env)
TOPIC_FACE_IDENTIFIED_DEFAULT = "cosmo/vision/face_identified"
TOPIC_FACE_LOST_DEFAULT = "cosmo/vision/face_lost"
TOPIC_TRANSCRIPT_DEFAULT = "cosmo/audio/transcript"
TOPIC_SPEECH_SAY_DEFAULT = "cosmo/audio/speech_say"


def getenv_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


def publish_say(client: mqtt.Client, topic_speech_say: str, text: str):
    payload = {"text": text, "ts": now_ts()}
    client.publish(topic_speech_say, json.dumps(payload), qos=0, retain=False)


def on_connect(client, userdata, flags, reason_code, properties):
    cfg = userdata["cfg"]
    print(f"[brain] MQTT connected reason_code={reason_code}")

    subs = [
        (cfg["TOPIC_FACE_IDENTIFIED"], 0),
        (cfg["TOPIC_FACE_LOST"], 0),
        (cfg["TOPIC_TRANSCRIPT"], 0),
    ]
    client.subscribe(subs)
    print(f"[brain] subscribed to: {[t for (t, _) in subs]}")


def on_disconnect(client, userdata, reason_code, properties):
    print(f"[brain] MQTT disconnected reason_code={reason_code}")


def on_message(client, userdata, msg):
    db = userdata["db"]
    cfg = userdata["cfg"]

    try:
        payload = json.loads(msg.payload.decode("utf-8"))
    except Exception:
        print(f"[brain] Bad JSON on {msg.topic}: {msg.payload[:120]!r}")
        return

    if msg.topic == cfg["TOPIC_FACE_IDENTIFIED"]:
        person_id = payload.get("person_id", "unknown")
        ts = int(payload.get("ts", now_ts()))
        confidence = payload.get("confidence", None)

        st = get_person(db, person_id)
        st.last_seen_ts = ts
        upsert_person(db, st)

        cooldown_h = float(cfg["GREET_COOLDOWN_HOURS"])

        if person_id != "unknown" and should_greet(ts, st.last_greeted_ts, cooldown_h):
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

    elif msg.topic == cfg["TOPIC_TRANSCRIPT"]:
        text = payload.get("text", "")
        ts = int(payload.get("ts", now_ts()))
        print(f"[brain] transcript @ {ts}: {text!r}")

    elif msg.topic == cfg["TOPIC_FACE_LOST"]:
        # Optional: useful for debugging / future presence logic
        person_id = payload.get("person_id", "unknown")
        ts = int(payload.get("ts", now_ts()))
        track_id = payload.get("track_id", None)
        print(f"[brain] face_lost @ {ts}: person_id={person_id} track_id={track_id}")


def main():
    # Load env from local service directory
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

        # Topics (override-able)
        "TOPIC_FACE_IDENTIFIED": os.getenv("MQTT_TOPIC_FACE_IDENTIFIED", TOPIC_FACE_IDENTIFIED_DEFAULT),
        "TOPIC_FACE_LOST": os.getenv("MQTT_TOPIC_FACE_LOST", TOPIC_FACE_LOST_DEFAULT),
        "TOPIC_TRANSCRIPT": os.getenv("MQTT_TOPIC_TRANSCRIPT", TOPIC_TRANSCRIPT_DEFAULT),
        "TOPIC_SPEECH_SAY": os.getenv("MQTT_TOPIC_SPEECH_SAY", TOPIC_SPEECH_SAY_DEFAULT),
    }

    db = connect(cfg["SQLITE_PATH"])
    ensure_schema(db)

    # IMPORTANT: Callback API v2 to match paho-mqtt 2.x signatures
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        userdata={"db": db, "cfg": cfg},
        client_id="cosmo-brain",
    )

    # Helpful debug logging (shows subscription/connect issues)
    client.enable_logger()

    # Optional auth
    user = os.getenv("MQTT_USERNAME", "")
    pw = os.getenv("MQTT_PASSWORD", "")
    if user:
        client.username_pw_set(user, pw)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    print(f"[brain] sqlite={os.path.abspath(cfg['SQLITE_PATH'])}")
    print(f"[brain] connecting MQTT {cfg['MQTT_HOST']}:{cfg['MQTT_PORT']}")
    client.connect(cfg["MQTT_HOST"], cfg["MQTT_PORT"], keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
