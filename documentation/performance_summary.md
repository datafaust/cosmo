# Performance Summary — OG vs Refactor (Audio Enabled)

Date: 2026-02-24  
Host: Raspberry Pi (Debian 12 bookworm, kernel 6.12.62+rpt-rpi-v8)  
Capture: 60s @ 1s interval  
Scope: **OG pipeline (raspivid/rpicam-vid external capture) vs Refactor (Picamera2 in-process) with audio loop enabled**

---

## High-level conclusion

**The refactor is currently ahead of the OG process on CPU load, scheduler pressure (load average), thermals, and clocking behavior — even with audio re-enabled.**  
**Tradeoff:** the refactor uses **more RAM**, primarily concentrated in the main Python process (consistent with Picamera2 + in-process frame buffers).

---

## CPU + Load

### System-wide CPU utilization (`cpu_pct`)
- **OG:** typically **12–19%**, with repeated spikes up to **30.5%**
- **Refactor + audio:** after startup, mostly **10–12%**, with a single early spike up to **24.5%**

**Takeaway:** Refactor is **lower average CPU** and **significantly less spiky**.

### Scheduler pressure (`load1`)
- **OG:** rises and peaks around **0.72**
- **Refactor + audio:** mostly **0.29–0.47**, peaks around **0.47**

**Takeaway:** Refactor is creating **less runnable contention** / queueing.

---

## Where the CPU is going (Top processes)

### OG (external camera process)
- `python`: **~37.5% CPU**
- `rpicam-vid`: **~20.7% CPU**
- `arecord`: **~0.1% CPU**
- other python helpers: small (1–3%)

### Refactor (Picamera2 in-process)
- main `python`: **~44.4% CPU**
- helper `python`: **~2.8%**, **~1.7%**
- `arecord`: **~0.1% CPU**

**Takeaway:** OG pays a visible “camera process tax” (`rpicam-vid`).  
Refactor folds camera work into Python, so Python looks larger, but overall pipeline CPU is **lower and smoother**.

---

## Memory

### System used memory (`mem_used`)
- **OG:** ~**330–339 MB** steady (min ~310 MB, max ~339 MB)
- **Refactor + audio:** ~**349–353 MB** steady (min ~324 MB, max ~353 MB)

**Delta:** roughly **+15–25 MB** higher system-used memory in the refactor.

### Per-process footprint (from `top (mem)`)
- **OG main python:** **~7.2% MEM** (~130 MB of 1.8 GB)
- **Refactor main python:** **~12.4% MEM** (~230 MB of 1.8 GB)

**Takeaway:** Refactor concentrates more memory inside the main Python process, consistent with Picamera2 buffering / in-process frame handling. Memory looks **stable over the minute** (no leak signal from this capture).

---

## Thermals + Frequency

### Temperature
- **OG:** typically **60–63°C** (max **63.3°C**)
- **Refactor + audio:** typically **56–58°C** (max **60.3°C**, early)

**Takeaway:** Refactor runs **cooler**.

### CPU frequency behavior
- **OG:** mostly **1800 MHz** (pinned high)
- **Refactor + audio:** after startup, mostly **800–1000 MHz**

**Takeaway:** Refactor has **more idle slack**, allowing the governor to downclock → better efficiency/thermals.

---

## Throttling flag

Both runs show `throttled=0x50000` (indicates the Pi has experienced some throttling condition since boot; not necessarily during capture). In-capture temps/freq patterns look more like normal governor behavior than active thermal throttling.

---

## Where the refactor stands right now

✅ **Better than OG** on:
- average CPU and CPU stability (fewer spikes)
- load1 / scheduler pressure
- thermals
- ability to downclock (efficiency headroom)

⚠️ **Worse than OG** on:
- steady-state RAM (notably higher main Python RSS)

---

## Next steps to “lock in” the conclusion (recommended)

1. Confirm **camera settings match** between pipelines:
   - resolution, FPS, pixel format, buffer count, preview/encode path
2. Run one more set with **fixed governor** (optional):
   - temporarily set `performance` to remove clock variability as a confounder
3. If memory matters, tune Picamera2 footprint:
   - reduce buffer count / resolution / format conversions; avoid unnecessary frame copies

---

*This summary reflects only the provided perf captures; if camera configs differ (FPS/resolution/format), CPU/memory conclusions should be revalidated under matched settings.*
