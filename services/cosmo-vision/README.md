# Cosmo Vision Service (cosmo-vision)

This service is the current “single-process vision loop” for Cosmo. It captures camera frames, publishes them into a shared in-memory buffer, optionally serves a live MJPEG preview over HTTP, and runs MediaPipe object detection in a background consumer thread.

The design is intentionally simple:
- **One producer** (camera capture loop)
- **One shared buffer** (latest frames + latest encoded JPEG)
- **Optional HTTP preview server** (reads JPEG bytes from the buffer)
- **One detection consumer** (reads latest frames from the buffer, runs inference)

---

## Directory layout
cosmo-vision/
cosmo_vision/
main.py
framebuffer.py
serve_http.py


---

## High-level architecture

### Threads
When `threaded_run=True`, `main.py` runs:

1. **Producer thread** (`frame_producer`)
   - Captures frames from camera (Pi or desktop)
   - Publishes frames into `FrameBuffer`
   - Encodes JPEG frames only when needed (preview watchers active or recent activity)

2. **Detection thread** (`run_detection_consumer` → `detection_consumer`)
   - Waits for newest frame in `FrameBuffer`
   - Converts to RGB if needed (desktop path)
   - Runs MediaPipe SSD MobileNet v2 inference (`detect_for_video`)
   - Converts results into lightweight `CosmoDetection` objects
   - Logs performance metrics periodically

3. **Optional dummy consumer thread** (`latest_consumer`)
   - Reads frames from the buffer (currently does nothing with them)
   - Useful as a placeholder for future consumers

4. **Optional HTTP server thread** (`start_preview_server`)
   - Serves `index.html`, `/snapshot.jpg`, and `/stream.mjpg`
   - Streams the **latest encoded JPEG** from `FrameBuffer`

---

## Module responsibilities

### `cosmo_vision/framebuffer.py`
The shared data structures used by all modules.

#### `Frame`
A single captured frame plus timestamps:

- `framed_id`: monotonically increasing frame counter
- `capture_time`: timestamp in **milliseconds** (used by MediaPipe video mode)
- `capture_pc`: `perf_counter()` timestamp right after capture (used for “age” metrics)
- `latest_frame`: numpy array holding the raw frame
  - Pi path returns RGB arrays (Picamera2 configured as RGB888)
  - Desktop path returns BGR arrays (OpenCV default)

#### `FrameBuffer`
A small ring buffer for **recent frames** and an in-memory slot for the **latest JPEG**.

Frame-side APIs:
- `publish_frame(frame)` — push a new `Frame`, increment `frame_seq`, notify waiters
- `wait_latest_frame(last_seq, timeout)` — block until `frame_seq` advances
- `read_latest_frame()` — fetch most recent frame without blocking

HTTP/JPEG-side APIs:
- `update(jpg_bytes)` — store latest encoded JPEG and increment `seq`
- `wait_for_new(last_seq, timeout)` — block until new JPEG is available

Watcher/encoding gating:
- `add_watcher(delta)` — increments/decrements active stream clients
- `touch()` — updates last access time
- `should_encode()` — returns True when:
  - at least one watcher is connected, **or**
  - the preview was accessed recently (within `idle_seconds`)

This gating is what keeps JPEG encoding from burning CPU when nobody is watching.

#### Detection types
- `ObjBBOX`: integer bounding box
- `CosmoDetection`: label, score, and bounding box

---

### `cosmo_vision/serve_http.py`
The lightweight preview server.

Endpoints:
- `GET /` or `GET /index.html`
  - Serves a tiny HTML page with an `<img>` pointing to `/stream.mjpg`
- `GET /snapshot.jpg`
  - Returns the latest JPEG once
- `GET /stream.mjpg`
  - MJPEG stream: keeps connection open and pushes frames as multipart chunks

How streaming works:
- When `/stream.mjpg` is connected, the handler calls `framebuf.add_watcher(+1)`
- It then loops on `framebuf.wait_for_new(...)` and writes each JPEG to the client
- On disconnect, `framebuf.add_watcher(-1)` runs in `finally`

Server startup:
- `start_preview_server(framebuf, host, port)` creates a `ThreadingHTTPServer`
- Runs `server.serve_forever()` in a daemon thread
- Prints the URL on startup

---

### `cosmo_vision/main.py`
The orchestration + main runtime.

#### MediaPipe detector configuration
- Loads `models/ssd_mobilenet_v2.tflite`
- Uses MediaPipe `ObjectDetectorOptions`
- Uses **VIDEO** running mode:
  - inference call: `detector.detect_for_video(mp_image, frame_ts_ms)`
  - `frame_ts_ms` is derived from monotonic time since start

Category allowlist:
```python
["person", "cat", "stove", "refrigerator", "oven", "microwave"]


## Producer: `frame_producer(store, platf, stop)`

- Calls `make_camera_capture(platf)` once, which returns:
  - `cap`: camera object/handle
  - `read_frame()`: closure to read one frame
  - `close()`: closure to clean up resources

### Main loop
1. `frame = read_frame()`
2. `store.publish_frame(Frame(..., latest_frame=frame))`
3. If `store.should_encode()` is `True`:
   - `encode_frame(frame, store.update)` → updates JPEG bytes for the HTTP stream
4. Updates perf counters + logs periodically

### Cleanup
- Always calls `close()` in a `finally:` block.

This pattern avoids scattering platform-specific conditionals throughout the producer loop.

---

## Detection consumer: `run_detection_consumer(...)`

- Creates the MediaPipe object detector using your configured options
- Enters the `detection_consumer(...)` loop

### `detection_consumer(...)` loop
1. `store.wait_latest_frame(...)` to process only the newest available frame
2. If not on Linux, converts `BGR → RGB`
3. Runs inference
4. Converts detections into a list of `CosmoDetection`
5. Logs performance every `LOG_EVERY_N` detections

---

## Optional preview server

Controlled by:

```python
HTTP_SERVER = False

How to run
`python -m cosmo_vision.main`