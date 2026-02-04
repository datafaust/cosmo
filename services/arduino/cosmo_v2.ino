/* 
  cosmo_v2 (ESP32 DevKit) — AP-mode phone control + arcade drive
  + L298N-mini / MX1508-style 4-IN driver (2 channels)
  + OPTIONAL HC-SR04 "front bumper" brake (hard toggle)
  + UART link to Raspberry Pi (Serial2 on GPIO16/17) + echo + command parse
  + Web OTA firmware update (AP-mode friendly) at /update  (Basic Auth)

  Motor driver inputs:
    IN1 = GPIO25
    IN2 = GPIO26
    IN3 = GPIO32
    IN4 = GPIO33

  HC-SR04 (optional):
    TRIG = GPIO27
    ECHO = GPIO34 (input-only; ideal)  <-- through divider

  UART (Pi <-> ESP32):
    ESP32 RX2 = GPIO16  (connect to Pi TXD GPIO14, pin 8)
    ESP32 TX2 = GPIO17  (connect to Pi RXD GPIO15, pin 10)
    GND shared

  OTA:
    http://192.168.4.1/update
    user/pass below
    Upload the compiled .bin (Sketch -> Export compiled binary)
    IMPORTANT: Tools -> Partition Scheme must support OTA (avoid "Huge APP")

  Targets Arduino-ESP32 core 3.x:
    ledcAttach(pin, freq, bits)
    ledcWrite(pin, duty)
*/

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Update.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

// ===================== HARD FEATURE TOGGLES =====================
static const bool USE_SONAR = false;   // enable HC-SR04 bumper logic
static const bool USE_PWM   = true;   // PWM motor drive (recommended)
static const bool USE_UART  = true;   // Serial2 Pi link + echo + parse
static const bool USE_OTA   = true;   // /update web OTA
// ================================================================

// UART behavior toggles (keeps your existing test scripts working)
static const bool UART_ECHO_RAW_BYTES = true;  // keep echo test working
static const bool UART_PARSE_LINES    = true;  // enables DRV/STOP parsing

// ---------------- Wi-Fi AP settings ----------------
static const char* AP_SSID = "COSMO_V2";
static const char* AP_PASS = "mule12345";

// ---------------- OTA auth ----------------
static const char* OTA_USER = "cosmo";
static const char* OTA_PASS = "cosmo12345";  // change me

// ---------------- UART (Pi link) ----------------
static const int UART_RX = 16;   // ESP32 RX2
static const int UART_TX = 17;   // ESP32 TX2
static const uint32_t UART_BAUD = 115200;

// ---------------- Motor pin map ----------------
static const int A_IN1 = 25;   // Left channel IN1
static const int A_IN2 = 26;   // Left channel IN2
static const int B_IN3 = 32;   // Right channel IN3
static const int B_IN4 = 33;   // Right channel IN4

// If forward/back or L/R are reversed, these are the knobs:
static const bool INVERT_LEFT  = true;
static const bool INVERT_RIGHT = true;

// ---------------- HC-SR04 pin map ----------------
static const int SONAR_TRIG = 27;
static const int SONAR_ECHO = 34; // input-only pin

// ---------------- Control tuning ----------------
static const uint32_t PWM_FREQ_HZ   = 1000;
static const uint8_t  PWM_RES_BITS  = 12;    // 0..4095
static const uint32_t PWM_MAX       = (1UL << PWM_RES_BITS) - 1;

static const float    DEADBAND        = 0.04f;
static const uint32_t FAILSAFE_MS     = 400;
static const float    SLEW_PER_UPDATE = 0.08f;

// Sonar behavior (bumper)
static const float    STOP_CM          = 25.0f;
static const float    MIN_VALID_CM     = 3.0f;     // ignore “touching sensor” weirdness
static const uint32_t SONAR_PERIOD_MS  = 80;
static const uint32_t SONAR_TIMEOUT_US = 12000;    // ~2m max; keeps control responsive

// ---------------- Web server ----------------
WebServer server(80);

// ===================== GLOBAL STATE =====================
enum CmdSource : uint8_t { SRC_NONE=0, SRC_WEB=1, SRC_UART=2 };

volatile float    targetThrottle = 0.0f; // -1..+1
volatile float    targetTurn     = 0.0f; // -1..+1
volatile uint32_t lastCmdMs      = 0;
volatile uint8_t  lastCmdSrc     = SRC_NONE;

// Slewed motor commands actually applied
float leftApplied  = 0.0f;
float rightApplied = 0.0f;

// Sonar state
float    lastDistanceCm = -1.0f;   // smoothed
float    lastRawCm      = -1.0f;   // last raw
uint32_t lastPulseUs    = 0;
uint32_t lastSonarMs    = 0;
uint8_t  sonarMisses    = 0;
char     sonarStatus[32] = "disabled";

// UART debug state
static uint32_t uartRxBytes = 0;
static uint32_t uartTxBytes = 0;
static uint32_t lastUartRxMs = 0;
static char     lastUartLine[96] = {0};
static uint8_t  lastUartLineLen = 0;

// UART line buffer (parse)
static char     uartLineBuf[96] = {0};
static uint8_t  uartLineLen = 0;

// OTA state
static volatile bool otaInProgress = false;

// ===================== HELPERS =====================
static inline float clampf(float v, float lo, float hi) {
  return (v < lo) ? lo : (v > hi) ? hi : v;
}

static inline float applyDeadband(float v, float db) {
  return (fabsf(v) < db) ? 0.0f : v;
}

static inline float slewToward(float current, float target, float step) {
  if (current < target) return (current + step > target) ? target : current + step;
  if (current > target) return (current - step < target) ? target : current - step;
  return current;
}

static const char* srcToStr(uint8_t s) {
  switch (s) {
    case SRC_WEB:  return "web";
    case SRC_UART: return "uart";
    default:       return "none";
  }
}

// Basic JSON-safe string (escapes quotes + backslash; replaces control chars)
static String jsonEscape(const char* s) {
  String out;
  while (*s) {
    char c = *s++;
    if (c == '\"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if ((uint8_t)c < 0x20) out += ' ';
    else out += c;
  }
  return out;
}

// ===================== PWM MOTOR DRIVE =====================
static void setupPwmPin(uint8_t pin) {
  if (!USE_PWM) {
    pinMode(pin, OUTPUT);
    digitalWrite(pin, LOW);
    return;
  }

  bool ok = ledcAttach(pin, PWM_FREQ_HZ, PWM_RES_BITS);
  if (!ok) {
    Serial.printf("[PWM] ledcAttach failed on GPIO %u\n", pin);
  }
  ledcWrite(pin, 0);
}

static void writeOut(int pin, uint32_t duty) {
  if (!USE_PWM) {
    digitalWrite(pin, (duty > 0) ? HIGH : LOW);
    return;
  }
  ledcWrite(pin, duty); // core 3.x pin-based PWM write
}

static void driveMotor2Pin(int pinFwd, int pinRev, float cmd) {
  cmd = clampf(cmd, -1.0f, 1.0f);
  cmd = applyDeadband(cmd, DEADBAND);

  uint32_t pwm = (uint32_t)(fabsf(cmd) * (float)PWM_MAX);

  if (cmd > 0.0f) {
    writeOut(pinFwd, pwm);
    writeOut(pinRev, 0);
  } else if (cmd < 0.0f) {
    writeOut(pinFwd, 0);
    writeOut(pinRev, pwm);
  } else {
    writeOut(pinFwd, 0);
    writeOut(pinRev, 0);
  }
}

static void stopAllMotorsNow() {
  driveMotor2Pin(A_IN1, A_IN2, 0);
  driveMotor2Pin(B_IN3, B_IN4, 0);

  targetThrottle = 0.0f;
  targetTurn     = 0.0f;
  lastCmdMs      = millis();
  lastCmdSrc     = SRC_NONE;
}

// ===================== SONAR =====================
static float readSonarCmOnce(uint32_t* outPulseUs, int* preLevel, int* postLevel) {
  if (preLevel) *preLevel = digitalRead(SONAR_ECHO);

  digitalWrite(SONAR_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(SONAR_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(SONAR_TRIG, LOW);

  uint32_t dur = pulseIn(SONAR_ECHO, HIGH, SONAR_TIMEOUT_US);
  if (outPulseUs) *outPulseUs = dur;

  if (postLevel) *postLevel = digitalRead(SONAR_ECHO);

  if (dur == 0) return -1.0f;
  return (float)dur / 58.0f;
}

static void classifySonar(float rawCm, uint32_t pulseUs, int /*pre*/, int post) {
  if (!USE_SONAR) {
    strncpy(sonarStatus, "disabled", sizeof(sonarStatus));
    return;
  }

  if (pulseUs == 0) {
    if (post == 1) strncpy(sonarStatus, "no_echo_but_pin_high", sizeof(sonarStatus));
    else           strncpy(sonarStatus, "no_echo_timeout", sizeof(sonarStatus));
    return;
  }

  if (rawCm > 0 && rawCm < MIN_VALID_CM) {
    strncpy(sonarStatus, "too_close_or_weird_target", sizeof(sonarStatus));
    return;
  }

  strncpy(sonarStatus, "ok", sizeof(sonarStatus));
}

static void updateSonarIfNeeded(bool forwardIntent) {
  if (!USE_SONAR) return;
  if (!forwardIntent) return;

  uint32_t now = millis();
  if (now - lastSonarMs < SONAR_PERIOD_MS) return;
  lastSonarMs = now;

  int pre = 0, post = 0;
  uint32_t pulseUs = 0;
  float raw = readSonarCmOnce(&pulseUs, &pre, &post);

  lastPulseUs = pulseUs;
  lastRawCm   = raw;

  classifySonar(raw, pulseUs, pre, post);

  if (raw > 0 && raw >= MIN_VALID_CM) {
    if (lastDistanceCm > 0) lastDistanceCm = 0.7f * lastDistanceCm + 0.3f * raw;
    else lastDistanceCm = raw;
    sonarMisses = 0;
  } else {
    lastDistanceCm = -1.0f;
    if (sonarMisses < 255) sonarMisses++;
  }
}

static void forceSonarSampleNow(int &pre, int &post) {
  if (!USE_SONAR) return;

  lastSonarMs = millis();
  uint32_t pulseUs = 0;
  float raw = readSonarCmOnce(&pulseUs, &pre, &post);

  lastPulseUs = pulseUs;
  lastRawCm   = raw;

  classifySonar(raw, pulseUs, pre, post);

  if (raw > 0 && raw >= MIN_VALID_CM) {
    if (lastDistanceCm > 0) lastDistanceCm = 0.7f * lastDistanceCm + 0.3f * raw;
    else lastDistanceCm = raw;
    sonarMisses = 0;
  } else {
    lastDistanceCm = -1.0f;
    if (sonarMisses < 255) sonarMisses++;
  }
}

static bool sonarBrakeActive(bool forwardIntent) {
  if (!USE_SONAR) return false;
  if (!forwardIntent) return false;

  bool close = (lastDistanceCm > 0 && lastDistanceCm < STOP_CM);
  bool repeatedMiss = (sonarMisses >= 2);
  return close || repeatedMiss;
}

// ===================== UART =====================
// Small trim helpers
static char* ltrim(char* s) {
  while (*s == ' ' || *s == '\t') s++;
  return s;
}
static void rtrim_inplace(char* s) {
  size_t n = strlen(s);
  while (n > 0 && (s[n-1] == ' ' || s[n-1] == '\t' || s[n-1] == '\r' || s[n-1] == '\n')) {
    s[n-1] = 0;
    n--;
  }
}

static void uartWriteLine(const char* line) {
  if (!USE_UART) return;
  size_t n = strlen(line);
  Serial2.write((const uint8_t*)line, n);
  Serial2.write('\n');
  uartTxBytes += (uint32_t)(n + 1);
}

static void handleUartLine(char* line) {
  // line is mutable buffer
  rtrim_inplace(line);
  char* s = ltrim(line);
  if (*s == 0) return;

  // capture for /debug
  strncpy(lastUartLine, s, sizeof(lastUartLine) - 1);
  lastUartLine[sizeof(lastUartLine) - 1] = 0;
  lastUartLineLen = (uint8_t)min((size_t)95, strlen(lastUartLine));

  // Commands:
  //   DRV,<t>,<r>   OR  DRV <t> <r>
  //   STOP
  //   PING
  // (case-sensitive as shown; you can add lower-case support later if you want)
  if (strncmp(s, "STOP", 4) == 0) {
    stopAllMotorsNow();
    uartWriteLine("OK STOP");
    return;
  }

  if (strncmp(s, "PING", 4) == 0) {
    uartWriteLine("PONG");
    return;
  }

  if (strncmp(s, "DRV", 3) == 0) {
    // Move pointer after "DRV"
    char* p = s + 3;

    // skip separators: spaces/commas
    while (*p == ' ' || *p == '\t' || *p == ',') p++;

    // parse throttle
    char* end1 = nullptr;
    float t = (float)strtod(p, &end1);
    if (end1 == p) {
      uartWriteLine("ERR DRV bad_throttle");
      return;
    }

    p = end1;
    while (*p == ' ' || *p == '\t' || *p == ',') p++;

    // parse turn
    char* end2 = nullptr;
    float r = (float)strtod(p, &end2);
    if (end2 == p) {
      uartWriteLine("ERR DRV bad_turn");
      return;
    }

    // apply
    targetThrottle = clampf(t, -1.0f, 1.0f);
    targetTurn     = clampf(r, -1.0f, 1.0f);
    lastCmdMs      = millis();
    lastCmdSrc     = SRC_UART;

    char ack[48];
    snprintf(ack, sizeof(ack), "OK DRV %.2f %.2f", (double)targetThrottle, (double)targetTurn);
    uartWriteLine(ack);
    return;
  }

  uartWriteLine("ERR unknown");
}

static void setupUart() {
  if (!USE_UART) return;

  Serial.printf("[UART] Starting Serial2 @ %lu (RX=%d TX=%d)\n",
                (unsigned long)UART_BAUD, UART_RX, UART_TX);

  Serial2.begin(UART_BAUD, SERIAL_8N1, UART_RX, UART_TX);

  // Let the Pi detect resets/boots
  uartWriteLine("READY");
}

static void uartRxLoop() {
  if (!USE_UART) return;

  while (Serial2.available()) {
    int c = Serial2.read();
    if (c < 0) break;

    uartRxBytes++;
    lastUartRxMs = millis();

    // Keep your old echo behavior for test scripts
    if (UART_ECHO_RAW_BYTES) {
      Serial2.write((uint8_t)c);
      uartTxBytes++;
    }

    // Mirror to USB serial monitor (optional)
    Serial.write((uint8_t)c);

    // Build a line for parsing
    if (UART_PARSE_LINES) {
      if (c == '\r') continue;

      if (c == '\n') {
        uartLineBuf[uartLineLen] = 0;
        if (uartLineLen > 0) {
          handleUartLine(uartLineBuf);
        }
        uartLineLen = 0;
        uartLineBuf[0] = 0;
      } else {
        if (uartLineLen < sizeof(uartLineBuf) - 1) {
          uartLineBuf[uartLineLen++] = (char)c;
          uartLineBuf[uartLineLen] = 0;
        } else {
          // overflow: reset line
          uartLineLen = 0;
          uartLineBuf[0] = 0;
          uartWriteLine("ERR line_too_long");
        }
      }
    }
  }
}

// ===================== WEB UI (CONTROL PAGE) =====================
const char CONTROL_PAGE_HTML[] PROGMEM = R"HTML(
<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no"/>
  <style>
    body { font-family: sans-serif; text-align: center; margin: 0; padding: 12px; }
    h2 { margin: 8px 0 12px; }
    .row { display:flex; justify-content:center; gap:12px; margin: 10px 0; }
    button { width: 120px; height: 70px; font-size: 18px; border-radius: 14px; border: 1px solid #888; background: #f5f5f5; }
    .stop { width: 260px; height: 70px; font-size: 22px; background: #ffecec; }
    .panel { max-width: 320px; margin: 0 auto; border: 1px solid #ddd; border-radius: 16px; padding: 12px; }
    input[type="range"] { width: 280px; }
    .small { font-size: 14px; color: #555; }
    .status { margin-top: 10px; font-size: 14px; color: #333; }
  </style>
</head>
<body>
  <h2>Cosmo v2 Control</h2>
  <div class="panel">
    <div class="small">Hold buttons to drive. Release to stop.</div>

    <div class="row"><button id="fwd">Forward</button></div>
    <div class="row">
      <button id="left">Left</button>
      <button id="right">Right</button>
    </div>
    <div class="row"><button id="back">Back</button></div>

    <div class="row"><button class="stop" id="stop">STOP</button></div>

    <div class="small">Speed limit</div>
    <input id="speed" type="range" min="0" max="100" value="80"/>

    <div class="status" id="status">Disconnected</div>
  </div>

<script>
  let throttle = 0.0;
  let turn = 0.0;
  let timer = null;

  function speedScale(){
    return (parseInt(document.getElementById('speed').value, 10) / 100.0);
  }

  async function sendOnce(){
    const s = speedScale();
    const t = (throttle * s).toFixed(2);
    const r = (turn * s).toFixed(2);
    try {
      await fetch(`/cmd?t=${t}&r=${r}`, {cache:"no-store"});
      document.getElementById('status').textContent = `OK  t=${t} r=${r}`;
    } catch(e) {
      document.getElementById('status').textContent = 'Disconnected';
    }
  }

  function startSending(){
    if (timer) return;
    sendOnce();
    timer = setInterval(sendOnce, 120);
  }

  function stopSending(){
    if (!timer) return;
    clearInterval(timer);
    timer = null;
    throttle = 0; turn = 0;
    sendOnce();
  }

  function bindHold(btnId, t, r){
    const el = document.getElementById(btnId);
    const down = (e)=>{ e.preventDefault(); throttle=t; turn=r; startSending(); };
    const up   = (e)=>{ e.preventDefault(); stopSending(); };

    el.addEventListener('mousedown', down);
    el.addEventListener('mouseup', up);
    el.addEventListener('mouseleave', up);

    el.addEventListener('touchstart', down, {passive:false});
    el.addEventListener('touchend', up, {passive:false});
    el.addEventListener('touchcancel', up, {passive:false});
  }

  bindHold('fwd',  1.0,  0.0);
  bindHold('back', -0.8, 0.0);
  bindHold('left', 0.0, -0.8);
  bindHold('right',0.0,  0.8);

  document.getElementById('stop').addEventListener('click', (e)=>{ e.preventDefault(); stopSending(); });
</script>
</body>
</html>
)HTML";

// ===================== OTA PAGE =====================
const char OTA_PAGE_HTML[] PROGMEM = R"HTML(
<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>cosmo_v2 OTA</title>
  <style>
    body{font-family:sans-serif;max-width:520px;margin:24px auto;padding:0 12px}
    .box{border:1px solid #ddd;border-radius:12px;padding:16px}
    button{padding:10px 14px;border-radius:10px;border:1px solid #888;background:#f5f5f5}
    input{width:100%}
    .small{color:#555;font-size:14px}
  </style>
</head>
<body>
  <h2>cosmo_v2 OTA Update</h2>
  <div class="box">
    <p class="small">Upload the compiled firmware <b>.bin</b>. Motors will be stopped during update.</p>
    <form method="POST" action="/update" enctype="multipart/form-data">
      <input type="file" name="update" accept=".bin" required>
      <p></p>
      <button type="submit">Upload & Flash</button>
    </form>
  </div>
</body>
</html>
)HTML";

// ===================== SETUP HELPERS =====================
static void setupPins() {
  setupPwmPin(A_IN1);
  setupPwmPin(A_IN2);
  setupPwmPin(B_IN3);
  setupPwmPin(B_IN4);

  stopAllMotorsNow();

  if (USE_SONAR) {
    pinMode(SONAR_TRIG, OUTPUT);
    digitalWrite(SONAR_TRIG, LOW);
    delay(50);
    pinMode(SONAR_ECHO, INPUT);
  }
}

static void setupAP() {
  WiFi.mode(WIFI_AP);
  IPAddress ip(192,168,4,1), gw(192,168,4,1), mask(255,255,255,0);
  WiFi.softAPConfig(ip, gw, mask);
  WiFi.softAP(AP_SSID, AP_PASS);

  Serial.print("[AP] SSID: "); Serial.println(AP_SSID);
  Serial.print("[AP] IP:   "); Serial.println(WiFi.softAPIP());
}

// ===================== WEB ROUTES =====================
static void setupWeb() {
  server.on("/", []() {
    server.send(200, "text/html", CONTROL_PAGE_HTML);
  });

  server.on("/sonartest", []() {
    String j;
    j.reserve(760);

    uint32_t now = millis();
    uint32_t age = (USE_SONAR && lastSonarMs > 0) ? (now - lastSonarMs) : 999999;

    float leftTarget  = clampf(targetThrottle + targetTurn, -1.0f, 1.0f);
    float rightTarget = clampf(targetThrottle - targetTurn, -1.0f, 1.0f);
    bool forwardIntent = (leftTarget > 0.05f) || (rightTarget > 0.05f);
    bool brake = sonarBrakeActive(forwardIntent);

    j += "{";
    j += "\"enabled\":"; j += (USE_SONAR ? "true" : "false"); j += ",";
    j += "\"status\":\""; j += sonarStatus; j += "\",";
    j += "\"rawCm\":";    j += (lastRawCm > 0 ? String(lastRawCm, 1) : String(-1)); j += ",";
    j += "\"cm\":";       j += (lastDistanceCm > 0 ? String(lastDistanceCm, 1) : String(-1)); j += ",";
    j += "\"pulseUs\":";  j += String((unsigned long)lastPulseUs); j += ",";
    j += "\"misses\":";   j += String(sonarMisses); j += ",";
    j += "\"ageMs\":";    j += String((unsigned long)age); j += ",";
    j += "\"brake\":";    j += (brake ? "true" : "false"); j += ",";

    j += "\"cmd\":{";
    j += "\"t\":"; j += String(targetThrottle, 2); j += ",";
    j += "\"r\":"; j += String(targetTurn, 2); j += ",";
    j += "\"src\":\""; j += srcToStr(lastCmdSrc); j += "\"";
    j += "},";

    j += "\"mix\":{";
    j += "\"leftTargetPhys\":";  j += String(leftTarget, 2); j += ",";
    j += "\"rightTargetPhys\":"; j += String(rightTarget, 2); j += ",";
    j += "\"forwardIntent\":";   j += (forwardIntent ? "true" : "false");
    j += "},";

    j += "\"applied\":{";
    j += "\"leftApplied\":";  j += String(leftApplied, 2); j += ",";
    j += "\"rightApplied\":"; j += String(rightApplied, 2);
    j += "},";

    j += "\"pwm\":{";
    j += "\"usePwm\":"; j += (USE_PWM ? "true" : "false"); j += ",";
    j += "\"freq\":";   j += String((unsigned long)PWM_FREQ_HZ); j += ",";
    j += "\"bits\":";   j += String(PWM_RES_BITS); j += ",";
    j += "\"max\":";    j += String((unsigned long)PWM_MAX);
    j += "}";

    j += "}";
    server.send(200, "application/json", j);
  });

  server.on("/sonaronce", []() {
    if (!USE_SONAR) { server.send(200, "application/json", "{\"enabled\":false}"); return; }
    int pre = 0, post = 0;
    forceSonarSampleNow(pre, post);

    String j;
    j.reserve(380);
    j += "{";
    j += "\"enabled\":true,";
    j += "\"status\":\""; j += sonarStatus; j += "\",";
    j += "\"preLevel\":"; j += pre; j += ",";
    j += "\"postLevel\":"; j += post; j += ",";
    j += "\"pulseUs\":"; j += String((unsigned long)lastPulseUs); j += ",";
    j += "\"rawCm\":";   j += (lastRawCm > 0 ? String(lastRawCm, 1) : String(-1)); j += ",";
    j += "\"cm\":";      j += (lastDistanceCm > 0 ? String(lastDistanceCm, 1) : String(-1)); j += ",";
    j += "\"misses\":";  j += String(sonarMisses);
    j += "}";
    server.send(200, "application/json", j);
  });

  server.on("/debug", []() {
    uint32_t uartAge = (USE_UART && lastUartRxMs > 0) ? (millis() - lastUartRxMs) : 999999;

    String j;
    j.reserve(620);
    j += "{";
    j += "\"t\":"; j += String(targetThrottle, 2); j += ",";
    j += "\"r\":"; j += String(targetTurn, 2); j += ",";
    j += "\"cmdSrc\":\""; j += srcToStr(lastCmdSrc); j += "\",";
    j += "\"lastCmdAgeMs\":"; j += String((unsigned long)(millis() - lastCmdMs)); j += ",";
    j += "\"leftApplied\":"; j += String(leftApplied, 2); j += ",";
    j += "\"rightApplied\":"; j += String(rightApplied, 2); j += ",";

    j += "\"uart\":{";
    j += "\"enabled\":"; j += (USE_UART ? "true" : "false"); j += ",";
    j += "\"baud\":"; j += String((unsigned long)UART_BAUD); j += ",";
    j += "\"rxBytes\":"; j += String((unsigned long)uartRxBytes); j += ",";
    j += "\"txBytes\":"; j += String((unsigned long)uartTxBytes); j += ",";
    j += "\"lastRxAgeMs\":"; j += String((unsigned long)uartAge); j += ",";
    j += "\"lastLine\":\""; j += jsonEscape(lastUartLine); j += "\"";
    j += "}";

    j += "}";
    server.send(200, "application/json", j);
  });

  // Commands from web UI
  server.on("/cmd", []() {
    float t = server.hasArg("t") ? server.arg("t").toFloat() : 0.0f;
    float r = server.hasArg("r") ? server.arg("r").toFloat() : 0.0f;

    targetThrottle = clampf(t, -1.0f, 1.0f);
    targetTurn     = clampf(r, -1.0f, 1.0f);
    lastCmdMs      = millis();
    lastCmdSrc     = SRC_WEB;

    server.send(200, "text/plain", "OK");
  });

  server.on("/motortest", []() {
    targetThrottle = 0.6f;
    targetTurn = 0.0f;
    lastCmdMs = millis();
    lastCmdSrc = SRC_WEB;
    server.send(200, "text/plain", "OK - motors forward 1s");
    delay(1000);
    stopAllMotorsNow();
  });

  // ---------- OTA (Web-based) ----------
  if (USE_OTA) {
    server.on("/update", HTTP_GET, []() {
      if (!server.authenticate(OTA_USER, OTA_PASS)) {
        return server.requestAuthentication();
      }
      server.send(200, "text/html", OTA_PAGE_HTML);
    });

    server.on(
      "/update",
      HTTP_POST,
      []() {
        if (!server.authenticate(OTA_USER, OTA_PASS)) {
          return server.requestAuthentication();
        }

        bool ok = !Update.hasError();
        server.sendHeader("Connection", "close");
        server.send(200, "text/plain", ok ? "OK: Rebooting..." : "FAIL: Update error");

        delay(250);
        ESP.restart();
      },
      []() {
        if (!server.authenticate(OTA_USER, OTA_PASS)) {
          return;
        }

        HTTPUpload& upload = server.upload();

        if (upload.status == UPLOAD_FILE_START) {
          otaInProgress = true;
          stopAllMotorsNow();

          Serial.printf("[OTA] Start: %s\n", upload.filename.c_str());

          if (!Update.begin(UPDATE_SIZE_UNKNOWN)) {
            Update.printError(Serial);
            otaInProgress = false;
          }

        } else if (upload.status == UPLOAD_FILE_WRITE) {
          if (otaInProgress) {
            size_t written = Update.write(upload.buf, upload.currentSize);
            if (written != upload.currentSize) {
              Update.printError(Serial);
            }
          }

        } else if (upload.status == UPLOAD_FILE_END) {
          if (otaInProgress) {
            if (Update.end(true)) {
              Serial.printf("[OTA] Success: %u bytes\n", (unsigned)upload.totalSize);
              // keep otaInProgress true until reboot
            } else {
              Update.printError(Serial);
              otaInProgress = false;
            }
          }

        } else if (upload.status == UPLOAD_FILE_ABORTED) {
          Update.end();
          Serial.println("[OTA] Aborted");
          otaInProgress = false;
        }
      }
    );
  }

  server.begin();
  Serial.println("[WEB] Server started");
}

// ===================== DRIVE LOOP =====================
static void updateDrive() {
  // failsafe
  if (millis() - lastCmdMs > FAILSAFE_MS) {
    targetThrottle = 0.0f;
    targetTurn = 0.0f;
    lastCmdSrc = SRC_NONE;
  }

  float leftTarget  = clampf(targetThrottle + targetTurn, -1.0f, 1.0f);
  float rightTarget = clampf(targetThrottle - targetTurn, -1.0f, 1.0f);
  bool forwardIntent = (leftTarget > 0.05f) || (rightTarget > 0.05f);

  updateSonarIfNeeded(forwardIntent);

  if (sonarBrakeActive(forwardIntent)) {
    if (leftTarget  > 0) leftTarget  = 0;
    if (rightTarget > 0) rightTarget = 0;
  }

  if (INVERT_LEFT)  leftTarget  = -leftTarget;
  if (INVERT_RIGHT) rightTarget = -rightTarget;

  leftApplied  = slewToward(leftApplied,  leftTarget,  SLEW_PER_UPDATE);
  rightApplied = slewToward(rightApplied, rightTarget, SLEW_PER_UPDATE);

  driveMotor2Pin(A_IN1, A_IN2, leftApplied);
  driveMotor2Pin(B_IN3, B_IN4, rightApplied);
}

// ===================== ARDUINO ENTRY =====================
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println();
  Serial.println("cosmo_v2 starting (WiFi AP + motors + sonar + UART parse + OTA)...");

  setupPins();
  setupUart();
  setupAP();
  setupWeb();

  lastCmdMs = millis();
}

void loop() {
  server.handleClient();

  // UART is always safe to read; during OTA we still stop motors and skip driving
  uartRxLoop();

  if (otaInProgress) {
    stopAllMotorsNow();
    delay(1);
    return;
  }

  updateDrive();
  delay(1);
}
