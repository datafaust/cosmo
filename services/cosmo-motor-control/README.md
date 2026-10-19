# cosmo-motor-control

Minimal MQTT -> UART gateway for ESP32 motor commands.

## Run
```bash
cd services/cosmo-motor-control
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m cosmo_motor_control
```

## Config (env)
- `MQTT_HOST` (default `127.0.0.1`)
- `MQTT_PORT` (default `1883`)
- `MQTT_USERNAME`, `MQTT_PASSWORD` (optional)
- `MQTT_TOPIC_MOTION_CMD` (default `cosmo/motion/cmd`)
- `MQTT_TOPIC_MOTION_GATEWAY_STATUS` (default `cosmo/motion/gateway_status`)
- `STATUS_HZ` (default `1.0`, set `0` to disable)

- `UART_PORT` (default `/dev/serial0`)
- `UART_BAUD` (default `115200`)
- `UART_HZ` (default `50`)
- `UART_RETRY_S` (default `2.0`)
- `UART_DRIVE_FMT` (default `DRV,{v:.2f},{omega:.2f}`; `v` and `omega` placeholders receive normalized ESP32 throttle and turn)
- `UART_STOP_CMD` (default `STOP`)

- `CMD_TTL_MS` (default `400`)
- `V_MAX` (default `0.10`)
- `W_MAX` (default `0.35`)
- `WHEEL_DIAMETER_M` (default `0.067`)
- `WHEEL_TRACK_WIDTH_M` (default `0.158`; effective turning track width)
- `MAX_WHEEL_RPM` (default `100.0`; ESP32 full-scale wheel RPM)

Incoming MQTT `v` (m/s) and `omega` (rad/s) are limited by `V_MAX` and `W_MAX`, then converted to wheel RPM. If either wheel exceeds `MAX_WHEEL_RPM`, both are scaled proportionally before formatting the UART command. Positive `omega` becomes negative ESP32 turn.

Create a `config.env` in this folder if you want dotenv loading.
