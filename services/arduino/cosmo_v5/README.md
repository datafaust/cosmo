# VL53L5CX diagnostics

Install **SparkFun VL53L5CX Arduino Library** and use the ESP32 board package.
Connect the Qwiic sensor to 3.3 V, GND, SDA GPIO21, and SCL GPIO22. The firmware
uses address 0x29, 400 kHz I²C, 8×8 resolution, and 10 Hz ranging. USB serial
prints one summary per second; `http://192.168.4.1/tof` returns `state`, `ageMs`,
`validZones`, `minMm`, `distanceMm`, and `targetStatus`. The last two fields are
8×8 arrays of raw millimetre distances and matching status codes, with rows
top-to-bottom and columns in camera-style left-to-right order. Before the first
frame, both arrays and `ageMs` are `null`; stale arrays remain available as the
last received frame and must be interpreted with `state` and `ageMs`. Status 5 is
accepted, as are lower-confidence statuses 6 and 9; zero distances are rejected.
`minMm: -1` or a state other than `READY` means there is no current usable
distance. The minimum may include the floor and is **not** an obstacle decision.
No ToF reading changes motor output or UART commands. The legacy UART `STAT`
fields continue to report sonar disabled.

Sensor initialization can take several seconds and happens during startup after
the motors are stopped. Full-frame I²C reads run on the other ESP32 core so they
do not block the 50 ms motor PI loop. An absent or failed sensor stays unavailable;
if frames stop for over 500 ms, the state becomes stale. The sensor is not retried
until reboot. To verify on hardware, boot with the wheels lifted, check `/tof`
and the serial summary with and without the sensor, then confirm `DRV`, `STOP`,
the 400 ms command timeout, and encoder feedback behave as before.

# Encoder stall safeguard

`cosmo_v5.ino` enables encoder stall detection by default. Automatic recovery is
disabled by default (`USE_STALL_RECOVERY = false`): a confirmed stall stops both
motors and latches `FAULT`. Set that flag to `true` and reflash only after checking
encoder signs and calibrating the wheel diameter, track width, and travel on the
actual robot. ToF is diagnostic only.

Detection requires a current forward command with both wheel targets at least
30 RPM, followed by 500 ms of startup grace and 400 ms with **both** measured
wheel speeds below 5 RPM. One stopped wheel is diagnostic only. Recovery backs
up 100 mm and turns about 30 degrees using encoder counts from both wheels;
each step has a 2500 ms timeout. The turn direction alternates between events.
At most two recoveries are allowed until both wheels sustain at least 20 RPM of
forward motion for 1000 ms. All values are initial calibration settings in the
firmware's encoder collision safeguard block.

During recovery, only fresh commands from the source that triggered it renew the
400 ms lease; their movement values are discarded. `STOP` over UART or
`/cmd?t=0&r=0` over HTTP stops recovery immediately. A lease timeout or failed
recovery latches `FAULT`. Clear it with UART `CLEAR_FAULT` or HTTP
`/clear_fault`, then send a new drive command. A normal `DRV` or `/cmd` command
cannot clear a fault. After a successful turn, the robot remains stopped for
the 1000 ms cooldown and needs a fresh drive command afterward. `/debug`
reports state, attempts, timers, and fault reason.

Validation before enabling recovery on hardware: lift the wheels, confirm
positive encoder counts for forward motion and negative counts for reverse,
then check STOP and lease expiry during both recovery steps. Test distance and
turn on a clear floor at low speed before relying on the feature near obstacles.
