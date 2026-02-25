from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cosmo_vision.utilities import (  # noqa: E402
    draw_labels,
    encode_jpeg,
    env_bool,
    env_float,
    env_int,
    env_str,
    overlay_hud_lines,
    overlay_jpeg,
)


def _make_det(x1=10, y1=10, x2=40, y2=40, label="person"):
    box = SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2)
    return SimpleNamespace(label=label, box=box)


def test_env_str_returns_default_when_missing(monkeypatch):
    monkeypatch.delenv("TEST_ENV_STR", raising=False)
    assert env_str("TEST_ENV_STR", "fallback") == "fallback"


def test_env_str_returns_value(monkeypatch):
    monkeypatch.setenv("TEST_ENV_STR", "hello")
    assert env_str("TEST_ENV_STR", "fallback") == "hello"


def test_env_int_parses_valid(monkeypatch):
    monkeypatch.setenv("TEST_ENV_INT", "12")
    assert env_int("TEST_ENV_INT", 1) == 12


def test_env_int_falls_back_on_invalid(monkeypatch):
    monkeypatch.setenv("TEST_ENV_INT", "abc")
    assert env_int("TEST_ENV_INT", 7) == 7


def test_env_float_parses_valid(monkeypatch):
    monkeypatch.setenv("TEST_ENV_FLOAT", "1.25")
    assert env_float("TEST_ENV_FLOAT", 0.5) == 1.25


def test_env_float_falls_back_on_invalid(monkeypatch):
    monkeypatch.setenv("TEST_ENV_FLOAT", "x")
    assert env_float("TEST_ENV_FLOAT", 0.5) == 0.5


def test_env_bool_parses_truthy_and_falsy(monkeypatch):
    monkeypatch.setenv("TEST_ENV_BOOL", "yes")
    assert env_bool("TEST_ENV_BOOL", False) is True
    monkeypatch.setenv("TEST_ENV_BOOL", "off")
    assert env_bool("TEST_ENV_BOOL", True) is False


def test_env_bool_returns_default_when_missing(monkeypatch):
    monkeypatch.delenv("TEST_ENV_BOOL", raising=False)
    assert env_bool("TEST_ENV_BOOL", True) is True


def test_encode_jpeg_returns_none_for_none():
    assert encode_jpeg(None) is None


def test_encode_jpeg_returns_bytes_for_valid_image():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    out = encode_jpeg(frame)
    assert isinstance(out, (bytes, bytearray))
    assert len(out) > 0


def test_draw_labels_modifies_frame():
    frame = np.zeros((80, 80, 3), dtype=np.uint8)
    before = frame.copy()
    out = draw_labels(frame, [_make_det()])
    assert out.shape == before.shape
    assert not np.array_equal(out, before)


def test_overlay_jpeg_returns_none_when_no_dets():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    jpg = encode_jpeg(frame)
    assert overlay_jpeg(jpg, [], quality=80) is None


def test_overlay_jpeg_returns_modified_bytes():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    jpg = encode_jpeg(frame)
    out = overlay_jpeg(jpg, [_make_det()], quality=80)
    assert isinstance(out, (bytes, bytearray))
    assert len(out) > 0
    assert out != jpg
    decoded = cv2.imdecode(np.frombuffer(out, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None


def test_overlay_hud_lines_returns_none_when_no_lines():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    jpg = encode_jpeg(frame)
    assert overlay_hud_lines(jpg, [], quality=80) is None


def test_overlay_hud_lines_returns_modified_bytes():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    jpg = encode_jpeg(frame)
    out = overlay_hud_lines(jpg, ["line 1", "line 2"], quality=80)
    assert isinstance(out, (bytes, bytearray))
    assert len(out) > 0
    assert out != jpg
    decoded = cv2.imdecode(np.frombuffer(out, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
