# Cosmo Vision Service (`cosmo-vision`)

This service is Cosmo’s current **single-process vision loop**. It captures camera frames, publishes them into a shared in-memory buffer, optionally serves a live MJPEG preview over HTTP, and runs MediaPipe object detection in a background consumer thread.

The design is intentionally simple:

- **One producer** (camera capture loop)
- **One shared buffer** (latest frames + latest encoded JPEG)
- **Optional HTTP preview server** (reads JPEG bytes from the buffer)
- **One detection worker** (reads latest frames from the buffer, runs inference)

---

## Directory layout

```text
cosmo-vision/
  cosmo_vision/
    main.py
    framebuffer.py
    serve_http.py
    detect_worker.py
    perf.py
```

---

## High-level architecture

### Threads (when `threaded_run=True`)
`main.py` launches:

1. **Producer thread** (`frame_producer`)
   - Captures frames from the camera (Pi or desktop)
   - Publishes frames into `FrameBuffer`
   - Encodes JPEG frames only when needed (watchers active or recent activity)

2. **Detection thread** (`detect_worker.run_detection_consumer` → `detection_consumer`)
   - Waits for the newest frame in `FrameBuffer`
   - Converts to RGB if needed (desktop path)
   - Runs MediaPipe SSD MobileNet v2 inference (`detect_for_video`)
   - Converts results into lightweight `CosmoDetection` objects
   - Logs detection performance periodically

3. **Optional dummy consumer thread** (`latest_consumer`)
   - Reads frames from the buffer (currently does nothing)
   - Placeholder for future consumers (tracking, navigation hooks, etc.)

4. **Optional HTTP server thread** (`start_preview_server`)
   - Serves `/`, `/snapshot.jpg`, and `/stream.mjpg`
   - Streams the **latest encoded JPEG** stored in `FrameBuffer`

---

## Module responsibilities

### `cosmo_vision/framebuffer.py`
Shared types and shared memory between producer, detection, and HTTP preview.

#### `Frame`
A single captured frame plus timestamps:

- `framed_id`: monotonically increasing frame counter
- `capture_time`: timestamp in **milliseconds** (used by MediaPipe VIDEO mode)
- `capture_pc`: `perf_counter()` timestamp right after capture (used for “age” metrics)
- `latest_frame`: numpy array holding the raw frame
  - **Pi** path returns RGB arrays (Picamera2 configured as `RGB888`)
  - **Desktop** path returns BGR arrays (OpenCV default)

#### `FrameBuffer`
A small ring buffer for **recent frames**, plus an in-memory slot for the **latest JPEG**.

Frame-side APIs:
- `publish_frame(frame)` — push a new `Frame`, increment `frame_seq`, notify waiters
- `wait_latest_frame(last_seq, timeout)` — block until `frame_seq` advances
- `read_latest_frame()` — fetch most recent frame without blocking

HTTP/JPEG-side APIs:
- `update(jpg_bytes)` — store latest encoded JPEG and increment `seq`
- `wait_for_new(last_seq, timeout)` — block until a new JPEG is available

Watcher/encoding gating:
- `add_watcher(delta)` — increments/decrements active stream clients
- `touch()` — updates last access time
- `should_encode()` — returns True when:
  - at least one watcher is connected, **or**
  - preview was accessed recently (within `idle_seconds`)

This gating keeps JPEG encoding from burning CPU when nobody is watching.

#### Detection types
- `ObjBBOX`: integer bounding box (`x1,y1,x2,y2`)
- `CosmoDetection`: `label`, `score`, and `box`

---

### `cosmo_vision/serve_http.py`
Lightweight MJPEG preview server.

Endpoints:
- `GET /` or `GET /index.html`
  - Serves a tiny HTML page with an `<img>` pointing to `/stream.mjpg`
- `GET /snapshot.jpg`
  - Returns the latest JPEG once
- `GET /stream.mjpg`
  - MJPEG stream: keeps the connection open and pushes frames as multipart chunks

Streaming behavior:
- On `/stream.mjpg` connect: `framebuf.add_watcher(+1)`
- Loop: `framebuf.wait_for_new(...)` → write JPEG chunks
- On disconnect: `framebuf.add_watcher(-1)` in `finally`

Server startup:
- `start_preview_server(framebuf, host, port)` creates a `ThreadingHTTPServer`
- Runs `server.serve_forever()` in a daemon thread
- Prints the URL on startup

---

### `cosmo_vision/detect_worker.py`
MediaPipe object detection worker logic.

Responsibilities:
- Loads `models/ssd_mobilenet_v2.tflite`
- Defines `ObjectDetectorOptions` (VIDEO mode + allowlist)
- Implements:
  - `run_detection_consumer(store, stop, platf)`
  - `detection_consumer(store, stop, detector, platf)`
- Converts raw MediaPipe detections into `CosmoDetection` objects
- Logs detection performance every `LOG_EVERY_N` detections

Notes:
- **Pi** path: frame is already RGB (`Picamera2` configured as `RGB888`)
- **Desktop** path: converts `BGR → RGB` before inference

---

### `cosmo_vision/perf.py`
Shared performance window helper for the producer loop.

Responsibilities:
- Accumulates timing buckets (`capture`, `publish`, `encode`, `loop`, etc.)
- Logs a periodic summary every `LOG_EVERY_N` frames
- Resets counters each logging window

This keeps performance tracking reusable and out of the main runtime logic.

---

### `cosmo_vision/main.py`
Orchestration + main runtime entry.

Key responsibilities:
- Initializes:
  - `FrameBuffer` (shared memory)
  - stop `Event`
- Starts the optional preview server
- Launches threads:
  - producer: `frame_producer(...)`
  - detection: `detect_worker.run_detection_consumer(...)`
  - optional dummy consumer: `latest_consumer(...)`

#### Camera abstraction (`make_camera_capture`)
`make_camera_capture(platf)` is called once by the producer and returns:

- `cap`: camera object/handle
- `read_frame()`: closure that returns one frame
- `close()`: closure that cleans up resources

This keeps the producer loop platform-agnostic (no repeated `if Linux ... else ...` inside the loop).

#### Producer loop (`frame_producer`)
High level flow:

1. `cap, read_frame, close = make_camera_capture(platf)`
2. Loop:
   - `frame = read_frame()`
   - `store.publish_frame(Frame(..., latest_frame=frame))`
   - If `store.should_encode()`:
     - `encode_frame(frame, store.update)` (updates latest JPEG bytes)
   - Update perf counters and periodically log via `Perf`
3. Always calls `close()` in `finally`

---

## Optional preview server

Controlled by `HTTP_SERVER` in `main.py`:

```python
HTTP_SERVER = False
```

When enabled:
- Host is `0.0.0.0` on Linux (Pi)
- Host is `127.0.0.1` on non-Linux (desktop)

Preview URLs:
- `http://<pi-ip>:8000/`
- `http://<pi-ip>:8000/stream.mjpg`
- `http://<pi-ip>:8000/snapshot.jpg`

---

## How to run

From the `cosmo-vision/` directory (the one containing `cosmo_vision/`):

```bash
python -m cosmo_vision.main
```

### Archived camera navigation prototype with optional ToF

The prototype keeps its camera floor and edge decisions. With `--tof-enable`,
it reads full 8×8 VL53L5CX frames over the existing ESP32 UART connection.
Forward motion stops on a candidate obstacle or when frames are unavailable,
stale, or invalid. A confirmed obstacle, or a credible nearby return that stays
unreferenced for 500 ms, can trigger the short escape sequence when escape is
enabled. Missing data does not trigger reverse. This Pi check is not an
independent hardware collision safeguard. The feature is disabled by default.

```bash
python archive/navigation/navigation_prototype.py --uart-enable --tof-enable \
  --escape-enable --csv nav_logs/tof_frames.csv --csv-mode overwrite
```

For a short center-coverage investigation, add
`--tof-diag-csv nav_logs/tof_coverage_events.csv`. This optional CSV records the
last observed sensor frame before each `insufficient_center_coverage` transition,
the invalid frame, and the first ready frame afterward, even between decimated
vision decisions. Each sensor row includes the 32 center zones in `center_zones`
and all 64 zones in `grid_zones` as JSON entries
`[zone_index, status, distance_mm, accepted]`. The full grid includes side cells
used for floor references. `uart_sent` rows record the first full UART write
observed after each transition. A very brief transition can
recover before the next write, leaving no `uart_sent` row for the invalid state.
The added column changes the CSV header; use `--csv-mode overwrite` or a new
`--tof-diag-csv` path when upgrading an existing diagnostic file.
The regular navigation CSV and motor behavior are unchanged.

`--tof-max-mm` (350) limits the detection range. `--tof-floor-margin-mm` (80)
requires a central zone to be closer than the same row's side floor estimate;
`--tof-bottom-margin-mm` (40) does the same for row 8, where a short obstacle
may appear. `--tof-min-zones` (2) sets the connected cluster size,
`--tof-confirm-frames` (2) sets consecutive distinct frames for escape,
and `--tof-stale-ms` (500) sets the maximum Pi-side frame age.
`--tof-escape-cooldown-ms` (900) limits repeat escapes. Distances are in mm and
times in ms. These defaults are conservative starting points, not calibrated
floor distances; validate them on the robot before relying on ToF navigation.
When side zones cannot establish a floor reference, a fresh frame can still
permit forward motion if all 32 central zones have valid returns beyond
`--tof-max-mm`. Otherwise, at least two rows need side floor references and
eight central zones need valid returns. Nearby returns require a same-row floor
reference; missing returns do not count toward clearance. Insufficient coverage
remains invalid and stops forward motion. The classifier assumes array row 8
points toward the floor; verify this against the sensor's physical mounting.

---

## Notes and current behavior

### Frame buffer behavior
- `FrameBuffer` keeps only the most recent `max_size` frames (default `3`)
- The HTTP stream uses a separate “latest JPEG” slot, not the raw frames

### CPU gating
- JPEG encoding is gated by `FrameBuffer.should_encode()`
- When no one is watching, encoding will largely stop (after idle timeout)

### Inference rate
- Detection runs as fast as it can consume **latest frames**
- If inference is the bottleneck, it will skip intermediate frames and always process the newest one

---

## Next refactor targets (optional)
- Add a shared “latest detections” state so the preview can draw bounding boxes
- Add an explicit detection cadence (e.g. 1 Hz “awareness mode”) to reduce CPU
- Add resizing (e.g. `256x256` for SSD MobileNet v2) before inference for speed
- Move overlay drawing into its own module once detections are shared back to the producer/preview
