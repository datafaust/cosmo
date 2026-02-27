from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain import _try_parse_track_mode_intent  # noqa: E402


def test_parse_track_object_intent_sets_object_target_kind():
    intent = _try_parse_track_mode_intent("start tracking object cat")
    assert intent == {
        "type": "track_mode",
        "enabled": True,
        "target": "cat",
        "target_kind": "object_label",
    }


def test_parse_track_person_intent_defaults_to_person_name_kind():
    intent = _try_parse_track_mode_intent("start tracking fausto")
    assert intent == {
        "type": "track_mode",
        "enabled": True,
        "target": "fausto",
        "target_kind": "person_name",
    }

