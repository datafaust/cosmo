import json
import paho.mqtt.client as mqtt
from typing import Callable, Dict, Any
from .utilities import env_str, env_int, env_float, env_bool
from time import monotonic, sleep
import threading

class MqttPublisher:
    def __init__(self, client: mqtt.Client, topics: Dict[str, str], publish_interval_s: float = 0.0):
        self.client = client
        self.topics = topics
        self.publish_interval_s = float(publish_interval_s or 0.0)

        # optional: throttle state (use later if you want)
        self._lock = threading.Lock()
        self._last_pub: Dict[str, float] = {}

    @classmethod
    def from_env(cls) -> "MqttPublisher":
        host = env_str("MQTT_HOST", "127.0.0.1")
        port = env_int("MQTT_PORT", 1883)
        user = env_str("MQTT_USERNAME", "")
        pw = env_str("MQTT_PASSWORD", "")

        topics = {
            "face_ident": env_str("MQTT_TOPIC_FACE_IDENTIFIED", "cosmo/vision/face_identified"),
            "face_lost": env_str("MQTT_TOPIC_FACE_LOST", "cosmo/vision/face_lost"),
            "obj_dets": env_str("MQTT_TOPIC_OBJECT_DETECTIONS", "cosmo/vision/object_detections"),
            "vision_mode": env_str("MQTT_TOPIC_VISION_MODE", "cosmo/vision/mode"),
            "vision_track_status": env_str("MQTT_TOPIC_VISION_TRACK_STATUS", "cosmo/vision/track_status"),
            "motion_cmd": env_str("MQTT_TOPIC_MOTION_CMD", "cosmo/motion/cmd"),
        }
        publish_interval = env_float("PUBLISH_INTERVAL_SECONDS", 0.0)

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="cosmo-vision")
        if user:
            client.username_pw_set(user, pw)

        client.connect(host, port, keepalive=30)
        client.loop_start()

        print(f"[MQTT] connected {host}:{port} topics={topics}")
        return cls(client=client, topics=topics, publish_interval_s=publish_interval)

    def publish(self, topic: str, payload: Dict[str, Any]) -> None:
        # topic can be an actual topic string OR a key like "face_ident"
        t = self.topics.get(topic, topic)
        try:
            self.client.publish(t, json.dumps(payload), qos=0, retain=False)
        except Exception:
            # keep it minimal: swallow publish errors so vision loop stays alive
            pass

    def close(self) -> None:
        try:
            self.client.loop_stop()
        except Exception:
            pass
        try:
            self.client.disconnect()
        except Exception:
            pass


class MqttBus(MqttPublisher):
    def __init__(self, client: mqtt.Client, topics: Dict[str, str], publish_interval_s: float = 0.0):
        super().__init__(client, topics, publish_interval_s)
        self._handlers: Dict[str, Callable[[Dict[str, Any]], None]] = {}
        self._subs: set[str] = set()

        # attach callbacks
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

    def subscribe(self, topic_key_or_topic: str, handler: Callable[[Dict[str, Any]], None], qos: int = 0):
        t = self.topics.get(topic_key_or_topic, topic_key_or_topic)
        self._handlers[t] = handler
        self._subs.add(t)
        # if already connected, subscribe now too (safe)
        try:
            self.client.subscribe(t, qos=qos)
        except Exception:
            pass

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        # resubscribe on reconnect
        for t in list(self._subs):
            try:
                client.subscribe(t, qos=0)
            except Exception:
                pass

    def _on_message(self, client, userdata, msg):
        h = self._handlers.get(msg.topic)
        if not h:
            return
        try:
            p = json.loads((msg.payload or b"").decode("utf-8"))
            if isinstance(p, dict):
                h(p)
        except Exception:
            return
