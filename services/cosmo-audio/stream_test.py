#!/usr/bin/env python3
"""
Option A (minimal change): Prefetch next chunk TTS while current chunk plays.

DIAGNOSTICS ADDED:
- time to first chunk text
- per-chunk TTS time
- per-chunk disk write time
- per-chunk playback (aplay) blocking time
- "gap" between chunks (silence you perceive)
- whether prefetch completed before playback ended
"""

import argparse
import json
import os
import subprocess
import time
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

import requests
from dotenv import load_dotenv


def _load_env():
    for fn in ("config.env", ".env"):
        if os.path.exists(fn):
            load_dotenv(fn, override=False)


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name, default) or "").strip()


def _none_if_empty(s: Optional[str]) -> Optional[str]:
    s = (s or "").strip()
    return s if s else None


def aplay(path: Path, device: Optional[str] = None):
    cmd = ["aplay"]
    if device:
        cmd += ["-D", device]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)


def main():
    _load_env()

    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=_env("LLM_SERVER_URL", ""), help="Brain base URL (LLM_SERVER_URL)")
    ap.add_argument("--stream-path", default=_env("LLM_CONVERSE_TEXT_STREAM_PATH", "/converse_text_stream"))
    ap.add_argument("--tts-path", default=_env("LLM_TTS_PATH", "/tts"))
    ap.add_argument("--session-id", default=_env("SESSION_ID", "default"))
    ap.add_argument("--voice-id", default=_none_if_empty(_env("VOICE_ID", "")),
                    help="Optional voice override (omit to let server choose)")
    ap.add_argument("--play-device", default=_none_if_empty(_env("PLAY_DEVICE", "")))
    ap.add_argument("--text", default="", help="If empty, you’ll be prompted")
    args = ap.parse_args()

    if not args.server:
        ap.error("Missing --server or LLM_SERVER_URL in config.env")

    text = (args.text or "").strip()
    if not text:
        text = input("Type your message to Cosmo: ").strip()
    if not text:
        print("Empty text, exiting.")
        return

    work = Path("/tmp/cosmo_stream_test")
    work.mkdir(parents=True, exist_ok=True)

    stream_url = args.server.rstrip("/") + args.stream_path
    tts_url = args.server.rstrip("/") + args.tts_path

    print(f"[pi] stream_url: {stream_url}")
    print(f"[pi] tts_url:    {tts_url}")
    print(f"[pi] session_id: {args.session_id}")
    print(f"[pi] voice_id:   {args.voice_id or '(server default)'}")
    print()

    t0 = time.time()
    first_audio_at = None
    first_chunk_text_at = None

    # ---- queue for streamed NDJSON messages ----
    msg_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=100)

    def reader_thread():
        sess_stream = requests.Session()
        try:
            with sess_stream.post(
                stream_url,
                data={"text": text, "session_id": args.session_id},
                stream=True,
                timeout=(5, 180),
            ) as r:
                if r.status_code != 200:
                    msg_q.put({"type": "error", "status": r.status_code, "text": r.text})
                    return

                for raw_line in r.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        msg = json.loads(raw_line)
                    except Exception:
                        msg_q.put({"type": "warn", "text": f"bad json: {raw_line[:200]!r}"})
                        continue
                    msg_q.put(msg)

                    if msg.get("type") == "done":
                        return
        except Exception as e:
            msg_q.put({"type": "error", "status": None, "text": str(e)})

    rt = threading.Thread(target=reader_thread, daemon=True)
    rt.start()

    # ---- TTS worker (one thread) with its own keep-alive Session ----
    def tts_fetch(i: int, chunk_text: str) -> Tuple[int, str, bytes, float]:
        sess_tts = getattr(tts_fetch, "_sess", None)
        if sess_tts is None:
            sess_tts = requests.Session()
            setattr(tts_fetch, "_sess", sess_tts)

        form = {"text": chunk_text}
        if args.voice_id:
            form["voice_id"] = args.voice_id

        t_start = time.time()
        tr = sess_tts.post(tts_url, data=form, timeout=(5, 60))
        t_end = time.time()

        if tr.status_code != 200:
            raise RuntimeError(f"TTS {tr.status_code}: {tr.text}")
        return i, chunk_text, tr.content, (t_end - t_start)

    executor = ThreadPoolExecutor(max_workers=1)

    def get_next_chunk_msg() -> Optional[Dict[str, Any]]:
        while True:
            msg = msg_q.get()
            mtype = msg.get("type")
            if mtype == "meta":
                dt = time.time() - t0
                print(f"[pi] meta in {dt:.2f}s: {msg}")
                continue
            if mtype == "warn":
                print(f"[pi] warn: {msg.get('text')}")
                continue
            return msg

    # ---- diagnostics state ----
    prev_play_end = None  # end time of previous aplay
    total_tts_time = 0.0
    total_play_time = 0.0
    total_write_time = 0.0

    next_future = None

    # Prime: wait for first chunk, schedule its TTS
    msg = get_next_chunk_msg()
    if not msg:
        print("[pi] no messages")
        return
    if msg.get("type") == "error":
        print(f"[pi] stream error: {msg}")
        return
    if msg.get("type") == "done":
        print("[pi] done (no chunks)")
        return

    assert msg.get("type") == "chunk"
    i0 = int(msg.get("i", 0))
    t0_text = (msg.get("text") or "").strip()
    if first_chunk_text_at is None:
        first_chunk_text_at = time.time()
        print(f"[pi] first chunk text at {first_chunk_text_at - t0:.2f}s")

    next_future = executor.submit(tts_fetch, i0, t0_text)

    try:
        while True:
            # Wait for current chunk audio
            try:
                i, chunk_text, wav_bytes, tts_sec = next_future.result()
            except Exception as e:
                print(f"[pi] TTS worker error: {e}")
                return

            total_tts_time += tts_sec

            # Write WAV and time it
            t_write0 = time.time()
            wav_path = work / f"chunk_{i:03d}.wav"
            wav_path.write_bytes(wav_bytes)
            write_sec = time.time() - t_write0
            total_write_time += write_sec

            if first_audio_at is None:
                first_audio_at = time.time()
                print(f"[pi] first audio ready at {first_audio_at - t0:.2f}s")

            # Pull next message BEFORE playing (so we can prefetch)
            msg = get_next_chunk_msg()
            if msg is None:
                print("[pi] stream ended unexpectedly")
                return

            if msg.get("type") == "error":
                print(f"[pi] stream error: {msg}")
                return

            # Calculate gap since previous playback ended
            now = time.time()
            if prev_play_end is not None:
                gap = now - prev_play_end
                if gap > 0.02:
                    print(f"[pi] GAP before chunk {i}: {gap:.3f}s")

            # Print current chunk + timings
            print(f"\n[pi] chunk {i}: {chunk_text[:80]}{'...' if len(chunk_text) > 80 else ''}")
            print(f"[pi] timings chunk {i}: tts={tts_sec:.2f}s write={write_sec*1000:.1f}ms")

            if msg.get("type") == "done":
                # No next chunk: play last and exit
                print(f"[pi] playing last chunk {i}...")
                t_play0 = time.time()
                aplay(wav_path, device=args.play_device)
                play_sec = time.time() - t_play0
                total_play_time += play_sec
                prev_play_end = time.time()
                print(f"[pi] play chunk {i}: {play_sec:.2f}s")
                print("\n[pi] done")
                break

            # Next chunk exists: schedule its TTS now (overlaps playback)
            assert msg.get("type") == "chunk"
            i_next = int(msg.get("i", 0))
            text_next = (msg.get("text") or "").strip()
            if first_chunk_text_at is None:
                first_chunk_text_at = time.time()

            # schedule next TTS
            print(f"[pi] prefetching chunk {i_next} while playing chunk {i}...")
            next_future = executor.submit(tts_fetch, i_next, text_next)

            # Play current chunk (blocks)
            t_play0 = time.time()
            aplay(wav_path, device=args.play_device)
            play_sec = time.time() - t_play0
            total_play_time += play_sec
            prev_play_end = time.time()
            print(f"[pi] play chunk {i}: {play_sec:.2f}s")

            # Was prefetch finished already? (if yes, next chunk should start with near-zero gap)
            if next_future.done():
                print(f"[pi] prefetch status: next chunk {i_next} READY before playback ended ✅")
            else:
                print(f"[pi] prefetch status: next chunk {i_next} NOT ready by playback end ❌")

    finally:
        executor.shutdown(wait=False)

    total = time.time() - t0
    print("\n========== SUMMARY ==========")
    print(f"[pi] total time: {total:.2f}s")
    if first_audio_at:
        print(f"[pi] time-to-first-audio: {first_audio_at - t0:.2f}s")
    if first_chunk_text_at:
        print(f"[pi] time-to-first-chunk-text: {first_chunk_text_at - t0:.2f}s")
    print(f"[pi] total_tts_time:   {total_tts_time:.2f}s")
    print(f"[pi] total_play_time:  {total_play_time:.2f}s")
    print(f"[pi] total_write_time: {total_write_time*1000:.1f}ms")
    print("=============================\n")


if __name__ == "__main__":
    main()
