#!/usr/bin/env python3
"""Cosmo v5 RPM and turning test; independent HTTP command + telemetry loops.

Python 3 standard library only. Secure robot and ensure clear test space before running.
No firmware changes; ESP32's 400 ms failsafe is intentionally unchanged.
"""
import argparse
import csv
import json
import math
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

FIELDS = [
    'elapsed_s', 'utc', 'phase', 'requested_throttle', 'requested_turn',
    'reported_throttle', 'reported_turn',
    'cmd_source', 'last_cmd_age_ms', 'closed_loop_enabled',
    'target_rpm_left', 'target_rpm_right', 'actual_rpm_left', 'actual_rpm_right',
    'pwm_left', 'pwm_right', 'encoder_counts_left', 'encoder_counts_right',
    'cmd_attempts', 'cmd_successes', 'cmd_failures', 'cmd_consecutive_failures',
    'ms_since_cmd_success', 'last_cmd_rtt_ms', 'max_cmd_rtt_ms',
    'max_cmd_success_gap_ms', 'debug_rtt_ms', 'debug_error',
]


def read_debug(base, timeout):
    with urlopen(f'{base}/debug', timeout=timeout) as response:
        return json.load(response)


def send_command(base, throttle, turn, timeout):
    query = urlencode({'t': f'{throttle:.3f}', 'r': f'{turn:.3f}'})
    with urlopen(f'{base}/cmd?{query}', timeout=timeout) as response:
        response.read()


def phase_at(elapsed, baseline, duration, commands):
    if elapsed < baseline:
        return ('baseline', 0.0, 0.0)
    index = int((elapsed - baseline) / duration)
    if index >= len(commands):
        return ('finished', 0.0, 0.0)
    name, throttle, turn = commands[index]
    return (name, throttle, turn)


def main():
    parser = argparse.ArgumentParser(description='Cosmo v5 split-loop RPM / turn test')
    parser.add_argument('--host', default='http://192.168.4.1')
    parser.add_argument('--output', help='Output CSV (default timestamped)')
    parser.add_argument('--start-delay', type=float, default=3.0)
    parser.add_argument('--duration', type=float, default=None)
    parser.add_argument('--rpms', type=float, nargs='+', metavar='RPM',
                        help='RPM targets per phase (default: 60 80 60); incompatible with turning mode')
    parser.add_argument('--throttle', type=float,
                        help='Turning mode: normalized forward/reverse command [-1,1]; 0 for in-place turn')
    parser.add_argument('--turn', type=float,
                        help='Turning mode: normalized steering command [-1,1]; positive/negative turn direction')
    parser.add_argument('--debug-period', type=float, default=0.5,
                        help='Seconds between /debug polls (default 0.5 = 2 Hz)')
    args = parser.parse_args()
    if args.duration is None:
        args.duration = 2.0 if (args.throttle is not None or args.turn is not None) else 8.0
    if args.start_delay < 0 or args.duration <= 0 or args.debug_period < 0.2:
        parser.error('start-delay >= 0, duration > 0, debug-period >= 0.2 required')

    turning = args.throttle is not None or args.turn is not None
    if turning:
        if args.rpms is not None:
            parser.error('--rpms cannot be combined with --throttle or --turn')
        if args.throttle is None or args.turn is None:
            parser.error('turning mode requires both --throttle and --turn (use 0 for either)')
        t, r = args.throttle, args.turn
        if not all(math.isfinite(v) and -1 <= v <= 1 for v in (t, r)):
            parser.error('throttle and turn must be finite numbers in [-1,1]')
        if abs(t) + abs(r) > 1.0:
            parser.error('abs(throttle) + abs(turn) must be <= 1 to avoid wheel-command clipping')
        # Turning experiments should stay brief, especially with a dragging caster.
        if args.duration > 5:
            parser.error('turning tests are limited to 5 seconds per run')
        commands = [('turn_test', t, r)]
    else:
        rpms = [60.0, 80.0, 60.0] if args.rpms is None else args.rpms
        if any(not (-100.0 <= rpm <= 100.0) or not math.isfinite(rpm) for rpm in rpms):
            parser.error('RPM targets must be finite numbers between -100 and 100')
        commands = [(f'{rpm:g}_rpm_{i + 1}', rpm / 100.0, 0.0)
                    for i, rpm in enumerate(rpms)]

    base = args.host.rstrip('/')
    output = Path(args.output or f"cosmo_motion_test_v5_{datetime.now():%Y%m%d_%H%M%S}.csv")
    print(f'Checking {base}/debug ...', flush=True)
    try:
        status = read_debug(base, 1.5)
    except (URLError, HTTPError, TimeoutError, ValueError, OSError) as exc:
        print(f'Cannot reach /debug: {exc}', file=sys.stderr)
        return 1
    if not status.get('closedLoopEnabled', False):
        print('ABORT: /debug reports closedLoopEnabled=false', file=sys.stderr)
        return 1

    print('Closed-loop enabled. Keep power switch accessible; secure robot / clear travel path.')
    print('Only this script should issue drive commands during the test.')
    sequence = ' -> '.join([f'0 ({args.start_delay:g} s)'] +
                           [f'{name} (t={t:+.2f}, r={r:+.2f}, {args.duration:g} s)'
                            for name, t, r in commands] + ['STOP'])
    print(f'Sequence: {sequence}')
    print(f'CSV: {output.resolve()}')
    print('Ctrl+C to interrupt. ESP32 400 ms command failsafe remains active.\n', flush=True)

    stop = threading.Event()
    lock = threading.Lock()
    started = time.monotonic()
    deadline = started + args.start_delay + len(commands) * args.duration
    telemetry = {
        'attempts': 0, 'successes': 0, 'failures': 0, 'consecutive': 0,
        'last_ok': started, 'last_rtt_ms': 0.0, 'max_rtt_ms': 0.0,
        'max_gap_ms': 0.0, 'reason': '',
    }

    def command_worker():
        period = 0.10
        request_timeout = 0.20
        next_send = time.monotonic()
        last_phase = None
        while not stop.is_set():
            now = time.monotonic()
            if now >= deadline:
                stop.set()
                break
            phase, throttle, turn = phase_at(now - started, args.start_delay, args.duration, commands)
            if phase != last_phase:
                print(f'[{now - started:5.1f}s] Phase {phase}: throttle={throttle:.2f}, turn={turn:.2f}', flush=True)
                last_phase = phase
            if now < next_send:
                stop.wait(min(next_send - now, 0.025))
                continue
            t0 = time.monotonic()
            failure = None
            try:
                send_command(base, throttle, turn, request_timeout)
            except (URLError, HTTPError, TimeoutError, OSError) as exc:
                failure = str(exc)
            completed = time.monotonic()
            rtt = (completed - t0) * 1000.0
            with lock:
                telemetry['attempts'] += 1
                telemetry['last_rtt_ms'] = rtt
                telemetry['max_rtt_ms'] = max(telemetry['max_rtt_ms'], rtt)
                if failure is None:
                    gap_ms = (completed - telemetry['last_ok']) * 1000.0
                    telemetry['max_gap_ms'] = max(telemetry['max_gap_ms'], gap_ms)
                    telemetry['successes'] += 1
                    telemetry['last_ok'] = completed
                    telemetry['consecutive'] = 0
                else:
                    telemetry['failures'] += 1
                    telemetry['consecutive'] += 1
                age = completed - telemetry['last_ok']
            if failure is not None:
                print(f'[{completed-started:5.1f}s] /cmd delayed/failed ({rtt:.0f}ms): '
                      f'{failure}', file=sys.stderr, flush=True)
            if age >= 0.35:
                with lock:
                    telemetry['reason'] = f'no acknowledged /cmd for {age:.3f}s'
                print(f'ABORT: command link stale for {age:.3f}s', file=sys.stderr, flush=True)
                stop.set()
                break
            # Fixed-rate schedule, skipping missed slots. No catch-up burst.
            next_send += period
            if next_send < completed:
                next_send = completed

    worker = threading.Thread(target=command_worker, name='cosmo-command', daemon=True)
    worker.start()
    previous_phase = None
    telemetry_errors = 0
    next_debug = time.monotonic()
    exit_code = 0
    try:
        with output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            while not stop.is_set():
                now = time.monotonic()
                if now < next_debug:
                    stop.wait(min(0.025, next_debug - now))
                    continue
                phase, throttle, turn = phase_at(now - started, args.start_delay, args.duration, commands)
                t0 = time.monotonic()
                s, error = {}, ''
                try:
                    s = read_debug(base, timeout=0.25)
                    telemetry_errors = 0
                except (URLError, HTTPError, TimeoutError, ValueError, OSError) as exc:
                    error = str(exc)
                    telemetry_errors += 1
                    print(f'[{time.monotonic()-started:5.1f}s] /debug error: {error}',
                          file=sys.stderr, flush=True)
                read_end = time.monotonic()
                with lock:
                    stats = dict(telemetry)
                enc = s.get('encoders', {})
                writer.writerow({
                    'elapsed_s': f'{read_end-started:.3f}',
                    'utc': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                    'phase': phase,
                    'requested_throttle': f'{throttle:.3f}',
                    'requested_turn': f'{turn:.3f}',
                    'reported_throttle': s.get('t', ''),
                    'reported_turn': s.get('r', ''),
                    'cmd_source': s.get('cmdSrc', ''),
                    'last_cmd_age_ms': s.get('lastCmdAgeMs', ''),
                    'closed_loop_enabled': s.get('closedLoopEnabled', ''),
                    'target_rpm_left': s.get('targetRpmLeft', ''),
                    'target_rpm_right': s.get('targetRpmRight', ''),
                    'actual_rpm_left': enc.get('leftRpm', ''),
                    'actual_rpm_right': enc.get('rightRpm', ''),
                    'pwm_left': s.get('leftPwm', ''),
                    'pwm_right': s.get('rightPwm', ''),
                    'encoder_counts_left': enc.get('leftCounts', ''),
                    'encoder_counts_right': enc.get('rightCounts', ''),
                    'cmd_attempts': stats['attempts'],
                    'cmd_successes': stats['successes'],
                    'cmd_failures': stats['failures'],
                    'cmd_consecutive_failures': stats['consecutive'],
                    'ms_since_cmd_success': round((read_end-stats['last_ok'])*1000, 1),
                    'last_cmd_rtt_ms': round(stats['last_rtt_ms'], 1),
                    'max_cmd_rtt_ms': round(stats['max_rtt_ms'], 1),
                    'max_cmd_success_gap_ms': round(stats['max_gap_ms'], 1),
                    'debug_rtt_ms': round((read_end-t0)*1000, 1),
                    'debug_error': error,
                })
                f.flush()
                if telemetry_errors >= 4:
                    with lock:
                        telemetry['reason'] = 'four consecutive /debug errors'
                    print('ABORT: debug endpoint repeatedly unavailable', file=sys.stderr)
                    exit_code = 3
                    stop.set()
                next_debug = max(next_debug + args.debug_period, time.monotonic() + 0.01)
    except KeyboardInterrupt:
        print('\nInterrupted by Ctrl+C.', flush=True)
        exit_code = 130
        stop.set()
    finally:
        stop.set()
        worker.join(timeout=0.5)
        # Never leave a live worker sending nonzero commands after STOP.
        # urllib calls have a 0.20s timeout, so this join normally completes.
        if worker.is_alive():
            print('WARNING: command worker did not finish; switch off motor power.',
                  file=sys.stderr, flush=True)
        stopped = False
        for _ in range(3):
            try:
                send_command(base, 0.0, 0.0, timeout=0.35)
                stopped = True
                break
            except (URLError, HTTPError, TimeoutError, OSError):
                pass
        with lock:
            stats = dict(telemetry)
        print(f"Commands: {stats['successes']}/{stats['attempts']} acknowledged; "
              f"failures={stats['failures']}; max RTT={stats['max_rtt_ms']:.0f}ms; "
              f"max acknowledged gap={stats['max_gap_ms']:.0f}ms")
        if stats['reason']:
            print(f"Stopped early: {stats['reason']}")
            exit_code = exit_code or 2
        print('Zero command acknowledged.' if stopped else
              'STOP not acknowledged; ESP32 failsafe should stop after 400ms. Verify wheels stopped.')
        print(f'Log: {output.resolve()}', flush=True)
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
