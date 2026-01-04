from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

@dataclass
class SpeakAction:
    text: str

def greeting_text(person_id: str) -> str:
    friendly = person_id.replace("_", " ").title()
    return f"Hey {friendly}, good to see you."

def should_greet(now_ts: int, last_greeted_ts: Optional[int], cooldown_hours: float) -> bool:
    if last_greeted_ts is None:
        return True
    cooldown_s = int(cooldown_hours * 3600)
    return (now_ts - last_greeted_ts) >= cooldown_s

def make_greet_action(person_id: str) -> SpeakAction:
    return SpeakAction(text=greeting_text(person_id))
