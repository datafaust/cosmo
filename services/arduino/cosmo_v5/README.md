# Encoder stall safeguard

`cosmo_v5.ino` enables encoder stall detection by default. Automatic recovery is
disabled by default (`USE_STALL_RECOVERY = false`): a confirmed stall stops both
motors and latches `FAULT`. Set that flag to `true` and reflash only after checking
encoder signs and calibrating the wheel diameter, track width, and travel on the
actual robot. Sonar remains disabled.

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
