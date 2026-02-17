import time

TARGET_HZ = 5.0
period = 1.0 / TARGET_HZ

next_t = time.monotonic()  # first tick runs immediately

while True:
    now = time.monotonic()

    if now < next_t:
        time.sleep(next_t - now)
        continue

    # If we're late, skip ahead so we don't run a bunch of back-to-back ticks
    if now - next_t > period:
        missed = int((now - next_t) // period)
        next_t += missed * period

    # Schedule the next tick
    next_t += period

    # --- do your tick work here (capture + detect) ---

