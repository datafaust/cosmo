/* 
  cosmo_v5 release 5.2.2 (ESP32 DevKit) — AP-mode phone control + arcade drive
  + L298N-mini / MX1508-style 4-IN driver (2 channels)
  + OPTIONAL HC-SR04 "front bumper" brake (robust / non-blocking)
  + UART link to Raspberry Pi (Serial2 on GPIO16/17) + echo + command parse
  + Web OTA firmware update (AP-mode friendly) at /update  (Basic Auth)

  Motor driver inputs / physical wheel mapping:
    IN1 = GPIO25   -> driver Motor A -> physical RIGHT wheel
    IN2 = GPIO26   -> driver Motor A -> physical RIGHT wheel
    IN3 = GPIO32   -> driver Motor B -> physical LEFT wheel
    IN4 = GPIO33   -> driver Motor B -> physical LEFT wheel

  HC-SR04 (optional):
    TRIG = GPIO27
    ECHO = GPIO34 (input-only; ideal)  <-- through divider

  UART (Pi <-> ESP32):
    ESP32 RX2 = GPIO16  (connect to Pi TXD GPIO14, pin 8)
    ESP32 TX2 = GPIO17  (connect to Pi RXD GPIO15, pin 10)
    GND shared

  OTA:
    http://192.168.4.1/update
*/

#include "soc/soc.h"
#include "soc/gpio_reg.h"
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Update.h>
#include <Preferences.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

// ===================== HARD FEATURE TOGGLES =====================
static const bool USE_SONAR = false;   // enable HC-SR04 bumper logic
static const bool USE_PWM   = true;   // PWM motor drive (recommended)
static const bool USE_UART  = true;   // Serial2 Pi link + echo + parse
static const bool USE_OTA   = true;   // /update web OTA
static const bool USE_PREFS = true;   // persist trim/gains in NVS
static const bool CLOSED_LOOP_ENABLED = true; // recompile to enable encoder RPM control
// ================================================================

// UART behavior toggles
static const bool UART_ECHO_RAW_BYTES = false;
static const bool UART_PARSE_LINES    = true;

// ---------------- Wi-Fi AP settings ----------------
static const char* AP_SSID = "COSMO_V2";
static const char* AP_PASS = "mule12345";

// ---------------- OTA auth ----------------
static const char* OTA_USER = "cosmo";
static const char* OTA_PASS = "cosmo12345";

// ---------------- UART (Pi link) ----------------
static const int UART_RX = 16;   // ESP32 RX2
static const int UART_TX = 17;   // ESP32 TX2
static const uint32_t UART_BAUD = 115200;

// ---------------- Motor pin map ----------------
// Physical wiring on the current mule:
//   Driver Motor A (IN1/IN2) -> RIGHT wheel
//   Driver Motor B (IN3/IN4) -> LEFT wheel
static const int A_IN1 = 25;   // physical RIGHT wheel
static const int A_IN2 = 26;   // physical RIGHT wheel
static const int B_IN3 = 32;   // physical LEFT wheel
static const int B_IN4 = 33;   // physical LEFT wheel

static const bool INVERT_LEFT  = true;
static const bool INVERT_RIGHT = true;

// ---------------- Wheel encoders (2x decoding on A CHANGE) ----------------
static const int ENCODER_LEFT_A  = 13;
static const int ENCODER_LEFT_B  = 14;
static const int ENCODER_RIGHT_A = 18;
static const int ENCODER_RIGHT_B = 23;
static const float ENCODER_COUNTS_PER_REV = 1380.0f;
static const uint32_t ENCODER_SAMPLE_MS = 200;

// ---------------- HC-SR04 pin map ----------------
static const int SONAR_TRIG = 27;
static const int SONAR_ECHO = 34; // input-only pin

// ---------------- Control tuning ----------------
static const uint32_t PWM_FREQ_HZ   = 1000;
static const uint8_t  PWM_RES_BITS  = 12;
static const uint32_t PWM_MAX       = (1UL << PWM_RES_BITS) - 1;

static const float    DEADBAND        = 0.04f;
static const uint32_t FAILSAFE_MS     = 400;
static const float    SLEW_PER_UPDATE = 0.08f;
static const float    TARGET_RPM_MAX  = 100.0f; // reference for a full-scale command
static const float    SPEED_KP        = 0.004f; // PWM fraction per RPM
static const float    SPEED_KI        = 0.006f; // PWM fraction per RPM-second
static const float    SPEED_FF        = 0.45f;  // PWM fraction at TARGET_RPM_MAX
static const float    START_PWM       = 0.75f;  // brief boost for motor dead zone
static const float    INTEGRAL_LIMIT  = 0.45f;  // maximum integral PWM contribution

// ---------------- Encoder collision safeguard (initial calibration) ----------------
static const bool USE_STALL_DETECTION = true;
static const bool USE_STALL_RECOVERY = false; // enable only after hardware calibration
static const float STALL_MIN_TARGET_RPM = 30.0f;
static const float STALL_MAX_ACTUAL_RPM = 5.0f;
static const uint32_t STALL_DURATION_MS = 400;
static const uint32_t STALL_STARTUP_GRACE_MS = 500;
static const float RECOVERY_BACKUP_MM = 100.0f;
static const float RECOVERY_TURN_DEG = 30.0f;
static const float RECOVERY_TARGET_RPM = 40.0f;
static const uint32_t RECOVERY_STEP_TIMEOUT_MS = 2500;
static const uint32_t RECOVERY_COOLDOWN_MS = 1000;
static const uint8_t RECOVERY_MAX_ATTEMPTS = 2;
static const float RECOVERY_WHEEL_DIAMETER_MM = 67.0f;
static const float RECOVERY_TRACK_WIDTH_MM = 158.0f;
// Both wheels must show sustained forward feedback before attempts reset.
static const float RECOVERY_SUCCESS_RPM = 20.0f;
static const uint32_t RECOVERY_SUCCESS_MS = 1000;

// ---------------- Motor imbalance compensation ----------------
// If mule drifts RIGHT, usually LEFT motor is stronger => reduce LEFT gain first (e.g. 0.95).
// You can change at runtime:  /trim?l=0.95&r=1.00&turn=0.00
static float leftGain  = 1.00f;   // 0.50 .. 1.50
static float rightGain = 1.00f;   // 0.50 .. 1.50
static float turnTrim  = 0.00f;   // -0.30 .. +0.30 (optional bias)

// ---------------- Sonar behavior (bumper) ----------------
// Distance policy
static const float    STOP_CM          = 25.0f;
static const float    MIN_VALID_CM     = 3.0f;

// Sampling policy
static const uint32_t SONAR_PERIOD_MS  = 80;
static const uint32_t SONAR_TIMEOUT_US = 12000; // ~2m max range capture

// Robust "miss" handling
static const uint8_t  SONAR_MISS_LIMIT         = 10;   // require many consecutive misses
static const uint32_t SONAR_STALE_MS           = 350;  // must be stale before braking on misses
static const uint8_t  SONAR_CLOSE_CONFIRM      = 2;    // require 2 consecutive "close" hits
static const uint32_t SONAR_STARTUP_GRACE_MS   = 1200; // grace at boot

// --- UART telemetry (ESP32 -> Pi) ---
static const uint32_t UART_STAT_PERIOD_MS = 200; // 5 Hz
static uint32_t lastUartStatMs = 0;
static bool lastBrakeSent = false;
static bool lastFaultSent = false;


// ---------------- Web server ----------------
WebServer server(80);
Preferences prefs;

// ===================== GLOBAL STATE =====================
enum CmdSource : uint8_t { SRC_NONE=0, SRC_WEB=1, SRC_UART=2 };

volatile float    targetThrottle = 0.0f; // -1..+1
volatile float    targetTurn     = 0.0f; // -1..+1
volatile uint32_t lastCmdMs      = 0;
volatile uint8_t  lastCmdSrc     = SRC_NONE;

// Slewed motor commands actually applied
float leftApplied  = 0.0f;
float rightApplied = 0.0f;
static float leftSpeedCmd = 0.0f, rightSpeedCmd = 0.0f;
static float targetRpmLeft = 0.0f, targetRpmRight = 0.0f;
static float leftIntegral = 0.0f, rightIntegral = 0.0f;
static float leftPrevTarget = 0.0f, rightPrevTarget = 0.0f;
static uint32_t leftStartMs = 0, rightStartMs = 0;
static uint32_t leftFeedbackMs = 0, rightFeedbackMs = 0;
static uint32_t lastControlMs = 0;

// Raw counts are written only by the encoder ISRs. Physical forward is negative on the right.
static volatile int32_t encoderLeftRawCount = 0;
static volatile int32_t encoderRightRawCount = 0;
static int32_t encoderLeftCounts = 0;
static int32_t encoderRightCounts = 0;
static int32_t encoderPrevLeftCounts = 0;
static int32_t encoderPrevRightCounts = 0;
static float encoderLeftCountsPerSecond = 0.0f;
static float encoderRightCountsPerSecond = 0.0f;
static float encoderLeftRpm = 0.0f;
static float encoderRightRpm = 0.0f;
static uint32_t encoderLastSampleMs = 0;

enum class RecoveryState : uint8_t { NORMAL, BACKUP, TURN, COOLDOWN, FAULT };
static RecoveryState recoveryState = RecoveryState::NORMAL;
static uint8_t recoveryAttempts = 0;
static uint8_t recoverySource = SRC_NONE;
static bool recoveryTurnClockwise = false;
static bool nextTurnClockwise = true;
static bool singleWheelStalled = false;
static const char* faultReason = "";
static uint32_t forwardEligibleMs = 0, stallStartMs = 0, forwardSuccessMs = 0;
static uint32_t recoveryStepMs = 0, cooldownStartMs = 0;
static int32_t recoveryLeftStart = 0, recoveryRightStart = 0;

// Sonar state (public-facing)
float    lastDistanceCm = -1.0f;   // EMA smoothed
float    lastRawCm      = -1.0f;   // last raw
uint32_t lastPulseUs    = 0;
uint32_t lastSonarMs    = 0;       // last time we TRIGGERED
char     sonarStatus[32] = "disabled";

// Robust bookkeeping
uint32_t sonarLastGoodMs      = 0;  // last valid reading time
uint8_t  sonarConsecMisses    = 0;  // consecutive invalid samples
uint8_t  sonarConsecCloseHits = 0;  // consecutive close confirmations

// Non-blocking capture state
static volatile bool     sonarInFlight     = false;
static volatile bool     sonarPulseReady   = false;
static volatile bool     sonarAwaitFall    = false;
static volatile uint32_t sonarRiseUs       = 0;
static volatile uint32_t sonarPulseWidthUs = 0;
static volatile uint32_t sonarDeadlineUs   = 0;
static volatile uint8_t  sonarPreLevel     = 0;
static volatile uint8_t  sonarPostLevel    = 0;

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

static inline float applyGain(float cmd, float gain) {
  return clampf(cmd * gain, -1.0f, 1.0f);
}

static void loadTrimFromPrefs() {
  if (!USE_PREFS) return;
  prefs.begin("cosmo_v2", true);
  leftGain  = prefs.getFloat("lg", leftGain);
  rightGain = prefs.getFloat("rg", rightGain);
  turnTrim  = prefs.getFloat("tt", turnTrim);
  prefs.end();

  leftGain  = clampf(leftGain,  0.50f, 1.50f);
  rightGain = clampf(rightGain, 0.50f, 1.50f);
  turnTrim  = clampf(turnTrim, -0.30f, 0.30f);
}

static void saveTrimToPrefs() {
  if (!USE_PREFS) return;
  prefs.begin("cosmo_v2", false);
  prefs.putFloat("lg", leftGain);
  prefs.putFloat("rg", rightGain);
  prefs.putFloat("tt", turnTrim);
  prefs.end();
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
  ledcWrite(pin, duty);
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
static void haltDriveOutputs() {
  driveMotor2Pin(A_IN1, A_IN2, 0);
  driveMotor2Pin(B_IN3, B_IN4, 0);
  leftApplied = rightApplied = 0.0f;
  leftSpeedCmd = rightSpeedCmd = 0.0f;
  targetRpmLeft = targetRpmRight = 0.0f;
  leftIntegral = rightIntegral = 0.0f;
  leftPrevTarget = rightPrevTarget = 0.0f;
  leftStartMs = rightStartMs = 0;
  lastControlMs = encoderLastSampleMs;
}
static void stopAllMotorsNow() {
  haltDriveOutputs();
  targetThrottle = targetTurn = 0.0f;
  lastCmdMs = millis();
  lastCmdSrc = SRC_NONE;
}

static void resetStallTimers() {
  forwardEligibleMs = stallStartMs = forwardSuccessMs = 0;
  singleWheelStalled = false;
}

static void enterRecoveryFault(const char* reason) {
  stopAllMotorsNow();
  resetStallTimers();
  recoveryState = RecoveryState::FAULT;
  faultReason = reason;
  Serial.printf("[STALL] Fault entered: %s\n", reason);
}

static void abortRecoveryStop() {
  if (recoveryState == RecoveryState::BACKUP || recoveryState == RecoveryState::TURN) {
    Serial.println("[STALL] Recovery aborted by STOP");
    recoveryState = RecoveryState::NORMAL;
  }
  stopAllMotorsNow();
  resetStallTimers();
}

static void clearRecoveryFault() {
  if (recoveryState != RecoveryState::FAULT) return;
  stopAllMotorsNow();
  recoveryState = RecoveryState::NORMAL;
  recoveryAttempts = 0;
  faultReason = "";
  resetStallTimers();
  Serial.println("[STALL] Fault cleared");
}

// Only the source that triggered recovery may renew its command lease.
static bool acceptDriveCommand(uint8_t source, float throttle, float turn) {
  if (throttle == 0.0f && turn == 0.0f) {
    abortRecoveryStop();
    return true;
  }
  if (recoveryState == RecoveryState::FAULT || recoveryState == RecoveryState::COOLDOWN) return false;
  if (recoveryState == RecoveryState::BACKUP || recoveryState == RecoveryState::TURN) {
    if (source != recoverySource) return false;
    lastCmdMs = millis();
    return true; // renew lease, but never buffer motion for after recovery
  }
  targetThrottle = throttle;
  targetTurn = turn;
  lastCmdMs = millis();
  lastCmdSrc = source;
  return true;
}

// ===================== ENCODERS =====================
void IRAM_ATTR leftEncoderIsr() {
  const uint32_t levels = REG_READ(GPIO_IN_REG);
  encoderLeftRawCount += (((levels >> ENCODER_LEFT_A) & 1U) ==
                          ((levels >> ENCODER_LEFT_B) & 1U)) ? 1 : -1;
}

void IRAM_ATTR rightEncoderIsr() {
  const uint32_t levels = REG_READ(GPIO_IN_REG);
  encoderRightRawCount += (((levels >> ENCODER_RIGHT_A) & 1U) ==
                           ((levels >> ENCODER_RIGHT_B) & 1U)) ? 1 : -1;
}

static bool sampleEncoders() {
  const uint32_t nowMs = millis();
  const uint32_t elapsedMs = nowMs - encoderLastSampleMs;
  if (elapsedMs < (CLOSED_LOOP_ENABLED ? 50U : ENCODER_SAMPLE_MS)) return false;

  int32_t leftRaw, rightRaw;
  noInterrupts();
  leftRaw = encoderLeftRawCount;
  rightRaw = encoderRightRawCount;
  interrupts();

  encoderLeftCounts = leftRaw;
  encoderRightCounts = -rightRaw;
  encoderLeftCountsPerSecond = (float)(encoderLeftCounts - encoderPrevLeftCounts) * 1000.0f / elapsedMs;
  encoderRightCountsPerSecond = (float)(encoderRightCounts - encoderPrevRightCounts) * 1000.0f / elapsedMs;
  encoderLeftRpm = encoderLeftCountsPerSecond * 60.0f / ENCODER_COUNTS_PER_REV;
  encoderRightRpm = encoderRightCountsPerSecond * 60.0f / ENCODER_COUNTS_PER_REV;
  encoderPrevLeftCounts = encoderLeftCounts;
  encoderPrevRightCounts = encoderRightCounts;
  encoderLastSampleMs = nowMs;
  return true;
}

// Signed target and feedback are in physical-forward wheel RPM; output is a PWM fraction.
static float speedPi(float target, float measured, float dt, uint32_t now,
                     float& integral, float& previousTarget,
                     uint32_t& startMs, uint32_t& feedbackMs, bool startupBoost = true) {
  if (target == 0.0f) {
    integral = previousTarget = 0.0f;
    startMs = 0;
    return 0.0f;
  }
  if (target * previousTarget <= 0.0f) {
    integral = 0.0f;
    startMs = feedbackMs = now;
  }
  previousTarget = target;
  if (measured != 0.0f) feedbackMs = now;

  const float sign = (target > 0.0f) ? 1.0f : -1.0f;
  const float error = fabsf(target) - sign * measured;
  const bool feedbackFresh = (now - feedbackMs) < 500U;
  float pwm = SPEED_FF * fabsf(target) / TARGET_RPM_MAX + SPEED_KP * error;
  if (feedbackFresh) {
    const float nextIntegral = clampf(integral + SPEED_KI * error * dt, -INTEGRAL_LIMIT, INTEGRAL_LIMIT);
    if (!((pwm + nextIntegral > 1.0f && error > 0.0f) ||
          (pwm + nextIntegral < 0.0f && error < 0.0f)))
      integral = nextIntegral;
  } else integral = 0.0f;
  pwm += integral;
  if (startupBoost && now - startMs < 250U && fabsf(target) >= 30.0f && fabsf(measured) < 5.0f)
    pwm = max(pwm, START_PWM);
  if (!feedbackFresh) pwm = min(pwm, START_PWM); // missing pulses cannot wind up the drive
  return sign * clampf(pwm, 0.0f, 1.0f);
}

static const char* recoveryStateName() {
  switch (recoveryState) {
    case RecoveryState::NORMAL: return "normal";
    case RecoveryState::BACKUP: return "backup";
    case RecoveryState::TURN: return "turn";
    case RecoveryState::COOLDOWN: return "cooldown";
    case RecoveryState::FAULT: return "fault";
  }
  return "unknown";
}

static float recoveryCountsForMm(float mm) {
  return mm * ENCODER_COUNTS_PER_REV / (PI * RECOVERY_WHEEL_DIAMETER_MM);
}

static bool updateRecovery(uint32_t now, bool encoderSampled, float& leftTarget, float& rightTarget) {
  if (recoveryState == RecoveryState::COOLDOWN) {
    if (now - cooldownStartMs >= RECOVERY_COOLDOWN_MS) {
      recoveryState = RecoveryState::NORMAL;
      Serial.println("[STALL] Recovery completed");
    }
    return true;
  }
  if (recoveryState == RecoveryState::FAULT) return true;
  if (recoveryState != RecoveryState::BACKUP && recoveryState != RecoveryState::TURN) return false;

  if (now - recoveryStepMs >= RECOVERY_STEP_TIMEOUT_MS) {
    Serial.printf("[STALL] Recovery timeout: %s\n", recoveryStateName());
    enterRecoveryFault(recoveryState == RecoveryState::BACKUP ? "backup_timeout" : "turn_timeout");
    return true;
  }
  if (encoderSampled) {
    const int32_t leftDelta = encoderLeftCounts - recoveryLeftStart;
    const int32_t rightDelta = encoderRightCounts - recoveryRightStart;
    if (recoveryState == RecoveryState::BACKUP &&
        -leftDelta >= recoveryCountsForMm(RECOVERY_BACKUP_MM) &&
        -rightDelta >= recoveryCountsForMm(RECOVERY_BACKUP_MM)) {
      Serial.println("[STALL] Backup completed");
      haltDriveOutputs();
      recoveryState = RecoveryState::TURN;
      recoveryStepMs = now;
      recoveryLeftStart = encoderLeftCounts;
      recoveryRightStart = encoderRightCounts;
    } else if (recoveryState == RecoveryState::TURN) {
      const float turnArcMm = PI * RECOVERY_TRACK_WIDTH_MM * RECOVERY_TURN_DEG / 360.0f;
      const float turnCounts = recoveryCountsForMm(turnArcMm);
      const int sign = recoveryTurnClockwise ? 1 : -1;
      if (sign * leftDelta >= turnCounts && -sign * rightDelta >= turnCounts) {
        Serial.println("[STALL] Turn completed");
        stopAllMotorsNow(); // discard every command received during recovery
        recoveryState = RecoveryState::COOLDOWN;
        cooldownStartMs = now;
        return true;
      }
    }
  }
  const float speed = RECOVERY_TARGET_RPM / TARGET_RPM_MAX;
  leftTarget = (recoveryState == RecoveryState::BACKUP) ? -speed : (recoveryTurnClockwise ? speed : -speed);
  rightTarget = (recoveryState == RecoveryState::BACKUP) ? -speed : -leftTarget;
  return false;
}

static bool checkForwardStall(uint32_t now) {
  const bool eligible = USE_STALL_DETECTION && CLOSED_LOOP_ENABLED && lastCmdSrc != SRC_NONE &&
      now - lastCmdMs <= FAILSAFE_MS && targetRpmLeft >= STALL_MIN_TARGET_RPM &&
      targetRpmRight >= STALL_MIN_TARGET_RPM;
  if (!eligible) { resetStallTimers(); return false; }
  if (forwardEligibleMs == 0) forwardEligibleMs = now;
  const bool leftStopped = fabsf(encoderLeftRpm) < STALL_MAX_ACTUAL_RPM;
  const bool rightStopped = fabsf(encoderRightRpm) < STALL_MAX_ACTUAL_RPM;
  singleWheelStalled = leftStopped != rightStopped;

  if (encoderLeftRpm >= RECOVERY_SUCCESS_RPM && encoderRightRpm >= RECOVERY_SUCCESS_RPM) {
    if (forwardSuccessMs == 0) forwardSuccessMs = now;
    if (now - forwardSuccessMs >= RECOVERY_SUCCESS_MS) recoveryAttempts = 0;
  } else forwardSuccessMs = 0;

  if (now - forwardEligibleMs < STALL_STARTUP_GRACE_MS || !leftStopped || !rightStopped) {
    stallStartMs = 0;
    return false;
  }
  if (stallStartMs == 0) stallStartMs = now;
  if (now - stallStartMs < STALL_DURATION_MS) return false;

  Serial.printf("[STALL] Both wheels stalled at targets %.1f/%.1f RPM\n", targetRpmLeft, targetRpmRight);
  recoverySource = lastCmdSrc;
  haltDriveOutputs();
  targetThrottle = targetTurn = 0.0f;
  resetStallTimers();
  if (!USE_STALL_RECOVERY) enterRecoveryFault("stall_recovery_disabled");
  else if (recoveryAttempts >= RECOVERY_MAX_ATTEMPTS) enterRecoveryFault("attempt_limit");
  else {
    recoveryAttempts++;
    recoveryTurnClockwise = nextTurnClockwise;
    nextTurnClockwise = !nextTurnClockwise;
    recoveryState = RecoveryState::BACKUP;
    recoveryStepMs = now;
    recoveryLeftStart = encoderLeftCounts;
    recoveryRightStart = encoderRightCounts;
    Serial.printf("[STALL] Recovery started: attempt %u, turn %s\n",
                  recoveryAttempts, recoveryTurnClockwise ? "clockwise" : "counterclockwise");
  }
  return true;
}

// ===================== SONAR (NON-BLOCKING) =====================
// Fast read for GPIO34 via register (GPIO34 is in GPIO_IN1: pins 32..39)
static inline uint8_t fastReadEcho() {
  uint32_t in1 = REG_READ(GPIO_IN1_REG);
  return (in1 >> (SONAR_ECHO - 32)) & 0x1;
}

void IRAM_ATTR sonarEchoIsr() {
  uint32_t now = micros();
  uint8_t lvl = fastReadEcho();

  if (lvl) {
    sonarRiseUs = now;
    sonarAwaitFall = true;
  } else {
    if (sonarAwaitFall) {
      sonarPulseWidthUs = now - sonarRiseUs;
      sonarPulseReady = true;
      sonarAwaitFall = false;
    }
  }
}

static void classifySonar(float rawCm, uint32_t pulseUs, uint8_t /*pre*/, uint8_t post) {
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

static void sonarProcessResult(uint32_t pulseUs, uint8_t pre, uint8_t post) {
  lastPulseUs = pulseUs;

  float raw = -1.0f;
  if (pulseUs > 0) raw = (float)pulseUs / 58.0f;
  lastRawCm = raw;

  classifySonar(raw, pulseUs, pre, post);

  uint32_t nowMs = millis();
  const bool valid = (raw > 0 && raw >= MIN_VALID_CM);

  if (valid) {
    if (lastDistanceCm > 0) lastDistanceCm = 0.7f * lastDistanceCm + 0.3f * raw;
    else lastDistanceCm = raw;

    sonarLastGoodMs = nowMs;
    sonarConsecMisses = 0;

    if (lastDistanceCm > 0 && lastDistanceCm < STOP_CM) {
      if (sonarConsecCloseHits < 255) sonarConsecCloseHits++;
    } else {
      sonarConsecCloseHits = 0;
    }
  } else {
    if (sonarConsecMisses < 255) sonarConsecMisses++;
    sonarConsecCloseHits = 0;
  }
}

static void sonarKickIfNeeded(bool forwardIntent) {
  if (!USE_SONAR) return;
  if (!forwardIntent) return;

  uint32_t nowMs = millis();
  if (nowMs - lastSonarMs < SONAR_PERIOD_MS) return;
  lastSonarMs = nowMs;

  if (sonarInFlight) return;

  sonarInFlight   = true;
  sonarPulseReady = false;
  sonarAwaitFall  = false;

  sonarPreLevel   = fastReadEcho();
  sonarPostLevel  = sonarPreLevel;

  uint32_t nowUs  = micros();
  sonarDeadlineUs = nowUs + SONAR_TIMEOUT_US;

  digitalWrite(SONAR_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(SONAR_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(SONAR_TRIG, LOW);
}

static void sonarPoll() {
  if (!USE_SONAR) return;
  if (!sonarInFlight) return;

  if (sonarPulseReady) {
    uint32_t pulse;

    noInterrupts();
    pulse = sonarPulseWidthUs;
    sonarPulseReady = false;
    interrupts();

    uint8_t pre  = sonarPreLevel;
    uint8_t post = fastReadEcho();
    sonarPostLevel = post;

    sonarInFlight = false;
    sonarProcessResult(pulse, pre, post);
    return;
  }

  uint32_t nowUs = micros();
  if ((int32_t)(nowUs - (uint32_t)sonarDeadlineUs) >= 0) {
    uint8_t pre  = sonarPreLevel;
    uint8_t post = fastReadEcho();
    sonarPostLevel = post;

    sonarInFlight = false;
    sonarProcessResult(0, pre, post);
  }
}

static bool sonarBrakeActive(bool forwardIntent) {
  if (!USE_SONAR) return false;
  if (!forwardIntent) return false;

  const uint32_t nowMs = millis();
  if (nowMs < SONAR_STARTUP_GRACE_MS) return false;

  const uint32_t goodAgeMs = (sonarLastGoodMs > 0) ? (nowMs - sonarLastGoodMs) : 999999;

  const bool closeConfirmed =
      (lastDistanceCm > 0 && lastDistanceCm < STOP_CM && sonarConsecCloseHits >= SONAR_CLOSE_CONFIRM);

  const bool blind =
      (goodAgeMs > SONAR_STALE_MS && sonarConsecMisses >= SONAR_MISS_LIMIT);

  return closeConfirmed || blind;
}

static void forceSonarSampleNow(uint32_t waitUsMax) {
  if (!USE_SONAR) return;
  if (sonarInFlight) return;

  sonarInFlight   = true;
  sonarPulseReady = false;
  sonarAwaitFall  = false;

  sonarPreLevel   = fastReadEcho();
  sonarPostLevel  = sonarPreLevel;

  uint32_t startUs = micros();
  uint32_t maxWait = (waitUsMax < SONAR_TIMEOUT_US) ? waitUsMax : SONAR_TIMEOUT_US;
  sonarDeadlineUs  = startUs + maxWait;

  digitalWrite(SONAR_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(SONAR_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(SONAR_TRIG, LOW);

  while (sonarInFlight) {
    sonarPoll();
    if (!sonarInFlight) break;
    if ((uint32_t)(micros() - startUs) >= waitUsMax) break;
    delayMicroseconds(200);
    yield();
  }
}

// ===================== UART =====================
static char* ltrim(char* s) { while (*s == ' ' || *s == '\t') s++; return s; }
static void rtrim_inplace(char* s) {
  size_t n = strlen(s);
  while (n > 0 && (s[n-1] == ' ' || s[n-1] == '\t' || s[n-1] == '\r' || s[n-1] == '\n')) { s[n-1] = 0; n--; }
}
static void uartWriteLine(const char* line) {
  if (!USE_UART) return;
  size_t n = strlen(line);
  Serial2.write((const uint8_t*)line, n);
  Serial2.write('\n');
  uartTxBytes += (uint32_t)(n + 1);
}

static void uartSendStatMaybe(bool brakeActive) {
  if (!USE_UART) return;

  const uint32_t now = millis();
  const bool stallFault = recoveryState == RecoveryState::FAULT;
  const bool timeOk  = (now - lastUartStatMs) >= UART_STAT_PERIOD_MS;
  const bool changed = (brakeActive != lastBrakeSent) || (stallFault != lastFaultSent);

  if (!timeOk && !changed) return;

  lastUartStatMs = now;
  lastBrakeSent  = brakeActive;
  lastFaultSent  = stallFault;

  float cm = lastDistanceCm;
  if (!(cm > 0.0f)) cm = -1.0f;

  // Extended but still positional. First 3 fields match the old parser:
  //   STAT,<brake>,<cm>
  // Extras are optional for richer debugging:
  //   STAT,<brake>,<cm>,<status>,<miss>,<close>,fault=<STALL|NONE>
  const char* st = sonarStatus;
  uint32_t miss  = (uint32_t)sonarConsecMisses;
  uint32_t close = (uint32_t)sonarConsecCloseHits;

  char line[96];
  snprintf(line, sizeof(line), "STAT,%d,%.1f,%s,%lu,%lu,fault=%s",
           brakeActive ? 1 : 0,
           (double)cm,
           st ? st : "na",
           (unsigned long)miss,
           (unsigned long)close,
           stallFault ? "STALL" : "NONE");

  uartWriteLine(line);
}


static void handleUartLine(char* line) {
  rtrim_inplace(line);
  char* s = ltrim(line);
  if (*s == 0) return;

  strncpy(lastUartLine, s, sizeof(lastUartLine) - 1);
  lastUartLine[sizeof(lastUartLine) - 1] = 0;
  lastUartLineLen = (uint8_t)min((size_t)95, strlen(lastUartLine));

  if (strcmp(s, "STOP") == 0) { abortRecoveryStop(); uartWriteLine("OK STOP"); return; }
  if (strcmp(s, "CLEAR_FAULT") == 0) { clearRecoveryFault(); uartWriteLine("OK CLEAR_FAULT"); return; }
  if (strncmp(s, "PING", 4) == 0) { uartWriteLine("PONG"); return; }

  if (strncmp(s, "DRV", 3) == 0) {
    char* p = s + 3; while (*p == ' ' || *p == '\t' || *p == ',') p++;
    char* end1 = nullptr;
    float t = (float)strtod(p, &end1);
    if (end1 == p) { uartWriteLine("ERR DRV bad_throttle"); return; }

    p = end1; while (*p == ' ' || *p == '\t' || *p == ',') p++;
    char* end2 = nullptr;
    float r = (float)strtod(p, &end2);
    if (end2 == p) { uartWriteLine("ERR DRV bad_turn"); return; }

    if (!acceptDriveCommand(SRC_UART, clampf(t, -1.0f, 1.0f), clampf(r, -1.0f, 1.0f))) {
      uartWriteLine("ERR DRV recovery_or_fault");
      return;
    }

    char ack[64];
    snprintf(ack, sizeof(ack), "OK DRV %.2f %.2f", (double)targetThrottle, (double)targetTurn);
    uartWriteLine(ack);
    return;
  }

  uartWriteLine("ERR unknown");
}
static void setupUart() {
  if (!USE_UART) return;
  Serial.printf("[UART] Starting Serial2 @ %lu (RX=%d TX=%d)\n", (unsigned long)UART_BAUD, UART_RX, UART_TX);
  Serial2.begin(UART_BAUD, SERIAL_8N1, UART_RX, UART_TX);
  uartWriteLine("READY");
}
static void uartRxLoop() {
  if (!USE_UART) return;
  while (Serial2.available()) {
    int c = Serial2.read();
    if (c < 0) break;

    uartRxBytes++;
    lastUartRxMs = millis();

    if (UART_ECHO_RAW_BYTES) { Serial2.write((uint8_t)c); uartTxBytes++; }
    Serial.write((uint8_t)c);

    if (UART_PARSE_LINES) {
      if (c == '\r') continue;
      if (c == '\n') {
        uartLineBuf[uartLineLen] = 0;
        if (uartLineLen > 0) handleUartLine(uartLineBuf);
        uartLineLen = 0;
        uartLineBuf[0] = 0;
      } else {
        if (uartLineLen < sizeof(uartLineBuf) - 1) {
          uartLineBuf[uartLineLen++] = (char)c;
          uartLineBuf[uartLineLen] = 0;
        } else {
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

  pinMode(ENCODER_LEFT_A, INPUT_PULLUP);
  pinMode(ENCODER_LEFT_B, INPUT_PULLUP);
  pinMode(ENCODER_RIGHT_A, INPUT_PULLUP);
  pinMode(ENCODER_RIGHT_B, INPUT_PULLUP);
  encoderLastSampleMs = millis();
  attachInterrupt(digitalPinToInterrupt(ENCODER_LEFT_A), leftEncoderIsr, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENCODER_RIGHT_A), rightEncoderIsr, CHANGE);

  if (USE_SONAR) {
    pinMode(SONAR_TRIG, OUTPUT);
    digitalWrite(SONAR_TRIG, LOW);
    delay(50);
    pinMode(SONAR_ECHO, INPUT);
    attachInterrupt(digitalPinToInterrupt(SONAR_ECHO), sonarEchoIsr, CHANGE);
    strncpy(sonarStatus, "armed", sizeof(sonarStatus));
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
static void sendTrimJson() {
  String j;
  j.reserve(220);
  j += "{";
  j += "\"leftGain\":";  j += String(leftGain, 3);  j += ",";
  j += "\"rightGain\":"; j += String(rightGain, 3); j += ",";
  j += "\"turnTrim\":";  j += String(turnTrim, 3);  j += ",";
  j += "\"persist\":";   j += (USE_PREFS ? "true" : "false");
  j += "}";
  server.send(200, "application/json", j);
}

static void setupWeb() {
  server.on("/", []() {
    server.send(200, "text/html", CONTROL_PAGE_HTML);
  });

  // ----- Motor trim/gain tuning -----
  // GET /trim               -> read current
  // GET /trim?l=0.95&r=1.00&turn=0.00 -> set + persist
  server.on("/trim", []() {
    bool changed = false;

    if (server.hasArg("l")) {
      leftGain = clampf(server.arg("l").toFloat(), 0.50f, 1.50f);
      changed = true;
    }
    if (server.hasArg("r")) {
      rightGain = clampf(server.arg("r").toFloat(), 0.50f, 1.50f);
      changed = true;
    }
    if (server.hasArg("turn")) {
      turnTrim = clampf(server.arg("turn").toFloat(), -0.30f, 0.30f);
      changed = true;
    }

    if (changed) {
      saveTrimToPrefs();
    }
    sendTrimJson();
  });

  server.on("/sonartest", []() {
    String j;
    j.reserve(980);

    uint32_t now = millis();
    uint32_t ageTrig = (USE_SONAR && lastSonarMs > 0) ? (now - lastSonarMs) : 999999;
    uint32_t goodAge = (USE_SONAR && sonarLastGoodMs > 0) ? (now - sonarLastGoodMs) : 999999;

    float turnCmd = clampf(targetTurn + turnTrim, -1.0f, 1.0f);
    float leftTarget  = clampf(targetThrottle + turnCmd, -1.0f, 1.0f);
    float rightTarget = clampf(targetThrottle - turnCmd, -1.0f, 1.0f);
    bool forwardIntent = (leftTarget > 0.05f) || (rightTarget > 0.05f);
    bool brake = sonarBrakeActive(forwardIntent);

    j += "{";
    j += "\"enabled\":"; j += (USE_SONAR ? "true" : "false"); j += ",";
    j += "\"status\":\""; j += sonarStatus; j += "\",";
    j += "\"rawCm\":";    j += (lastRawCm > 0 ? String(lastRawCm, 1) : String(-1)); j += ",";
    j += "\"cm\":";       j += (lastDistanceCm > 0 ? String(lastDistanceCm, 1) : String(-1)); j += ",";
    j += "\"pulseUs\":";  j += String((unsigned long)lastPulseUs); j += ",";
    j += "\"consecMisses\":"; j += String(sonarConsecMisses); j += ",";
    j += "\"closeHits\":"; j += String(sonarConsecCloseHits); j += ",";
    j += "\"ageSinceTrigMs\":"; j += String((unsigned long)ageTrig); j += ",";
    j += "\"ageSinceGoodMs\":"; j += String((unsigned long)goodAge); j += ",";
    j += "\"inflight\":"; j += (sonarInFlight ? "true" : "false"); j += ",";
    j += "\"preLevel\":"; j += String(sonarPreLevel); j += ",";
    j += "\"postLevel\":"; j += String(sonarPostLevel); j += ",";
    j += "\"brake\":";    j += (brake ? "true" : "false"); j += ",";

    j += "\"trim\":{";
    j += "\"leftGain\":"; j += String(leftGain, 3); j += ",";
    j += "\"rightGain\":"; j += String(rightGain, 3); j += ",";
    j += "\"turnTrim\":"; j += String(turnTrim, 3);
    j += "},";

    j += "\"cmd\":{";
    j += "\"t\":"; j += String(targetThrottle, 2); j += ",";
    j += "\"r\":"; j += String(targetTurn, 2); j += ",";
    j += "\"src\":\""; j += srcToStr(lastCmdSrc); j += "\"";
    j += "},";

    j += "\"applied\":{";
    j += "\"leftApplied\":";  j += String(leftApplied, 2); j += ",";
    j += "\"rightApplied\":"; j += String(rightApplied, 2);
    j += "}";

    j += "}";
    server.send(200, "application/json", j);
  });

  server.on("/sonaronce", []() {
    if (!USE_SONAR) { server.send(200, "application/json", "{\"enabled\":false}"); return; }
    if (!sonarInFlight) forceSonarSampleNow(SONAR_TIMEOUT_US);

    String j;
    j.reserve(560);
    j += "{";
    j += "\"enabled\":true,";
    j += "\"inflight\":"; j += (sonarInFlight ? "true" : "false"); j += ",";
    j += "\"status\":\""; j += sonarStatus; j += "\",";
    j += "\"preLevel\":"; j += String(sonarPreLevel); j += ",";
    j += "\"postLevel\":"; j += String(sonarPostLevel); j += ",";
    j += "\"pulseUs\":"; j += String((unsigned long)lastPulseUs); j += ",";
    j += "\"rawCm\":";   j += (lastRawCm > 0 ? String(lastRawCm, 1) : String(-1)); j += ",";
    j += "\"cm\":";      j += (lastDistanceCm > 0 ? String(lastDistanceCm, 1) : String(-1)); j += ",";
    j += "\"consecMisses\":"; j += String(sonarConsecMisses); j += ",";
    j += "\"closeHits\":"; j += String(sonarConsecCloseHits);
    j += "}";
    server.send(200, "application/json", j);
  });

  server.on("/debug", []() {
    const uint32_t now = millis();
    uint32_t uartAge = (USE_UART && lastUartRxMs > 0) ? (millis() - lastUartRxMs) : 999999;

    String j;
    j.reserve(1020);
    j += "{";
    j += "\"t\":"; j += String(targetThrottle, 2); j += ",";
    j += "\"r\":"; j += String(targetTurn, 2); j += ",";
    j += "\"cmdSrc\":\""; j += srcToStr(lastCmdSrc); j += "\",";
    j += "\"lastCmdAgeMs\":"; j += String((unsigned long)(millis() - lastCmdMs)); j += ",";
    j += "\"leftApplied\":"; j += String(leftApplied, 2); j += ",";
    j += "\"rightApplied\":"; j += String(rightApplied, 2); j += ",";
    j += "\"closedLoopEnabled\":"; j += (CLOSED_LOOP_ENABLED ? "true" : "false"); j += ",";
    j += "\"targetRpmLeft\":"; j += String(targetRpmLeft, 1); j += ",";
    j += "\"targetRpmRight\":"; j += String(targetRpmRight, 1); j += ",";
    j += "\"leftPwm\":"; j += String((int)(fabsf(leftApplied) * PWM_MAX)); j += ",";
    j += "\"rightPwm\":"; j += String((int)(fabsf(rightApplied) * PWM_MAX)); j += ",";
    j += "\"stall_active\":"; j += (stallStartMs != 0 ? "true" : "false"); j += ",";
    j += "\"singleWheelStalled\":"; j += (singleWheelStalled ? "true" : "false"); j += ",";
    j += "\"stall_elapsed_ms\":"; j += String((unsigned long)(stallStartMs ? now - stallStartMs : 0)); j += ",";
    j += "\"recovery_state\":\""; j += recoveryStateName(); j += "\",";
    j += "\"recovery_attempts\":"; j += String(recoveryAttempts); j += ",";
    j += "\"recovery_elapsed_ms\":";
    j += String((unsigned long)((recoveryState == RecoveryState::BACKUP || recoveryState == RecoveryState::TURN) ? now - recoveryStepMs : 0)); j += ",";
    j += "\"recovery_enabled\":"; j += (USE_STALL_RECOVERY ? "true" : "false"); j += ",";
    j += "\"fault_reason\":\""; j += faultReason; j += "\",";

    j += "\"encoders\":{";
    j += "\"leftCounts\":"; j += String((long)encoderLeftCounts); j += ",";
    j += "\"rightCounts\":"; j += String((long)encoderRightCounts); j += ",";
    j += "\"leftCountsPerSecond\":"; j += String(encoderLeftCountsPerSecond, 1); j += ",";
    j += "\"rightCountsPerSecond\":"; j += String(encoderRightCountsPerSecond, 1); j += ",";
    j += "\"leftRpm\":"; j += String(encoderLeftRpm, 1); j += ",";
    j += "\"rightRpm\":"; j += String(encoderRightRpm, 1);
    j += "},";

    j += "\"uart\":{";
    j += "\"enabled\":"; j += (USE_UART ? "true" : "false"); j += ",";
    j += "\"baud\":"; j += String((unsigned long)UART_BAUD); j += ",";
    j += "\"rxBytes\":"; j += String((unsigned long)uartRxBytes); j += ",";
    j += "\"txBytes\":"; j += String((unsigned long)uartTxBytes); j += ",";
    j += "\"lastRxAgeMs\":"; j += String((unsigned long)uartAge); j += ",";
    j += "\"lastLine\":\""; j += jsonEscape(lastUartLine); j += "\"";
    j += "},";

    j += "\"trim\":{";
    j += "\"leftGain\":";  j += String(leftGain, 3);  j += ",";
    j += "\"rightGain\":"; j += String(rightGain, 3); j += ",";
    j += "\"turnTrim\":";  j += String(turnTrim, 3);
    j += "}";

    j += "}";
    server.send(200, "application/json", j);
  });

  server.on("/cmd", []() {
    float t = server.hasArg("t") ? server.arg("t").toFloat() : 0.0f;
    float r = server.hasArg("r") ? server.arg("r").toFloat() : 0.0f;

    const bool accepted = acceptDriveCommand(SRC_WEB, clampf(t, -1.0f, 1.0f), clampf(r, -1.0f, 1.0f));
    server.send(accepted ? 200 : 409, "text/plain", accepted ? "OK" : "recovery_or_fault");
  });

  server.on("/clear_fault", []() {
    clearRecoveryFault();
    server.send(200, "text/plain", "OK");
  });

  server.on("/motortest", []() {
    if (recoveryState != RecoveryState::NORMAL) {
      server.send(409, "text/plain", "recovery_or_fault");
      return;
    }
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
      if (!server.authenticate(OTA_USER, OTA_PASS)) return server.requestAuthentication();
      server.send(200, "text/html", OTA_PAGE_HTML);
    });

    server.on(
      "/update",
      HTTP_POST,
      []() {
        if (!server.authenticate(OTA_USER, OTA_PASS)) return server.requestAuthentication();

        bool ok = !Update.hasError();
        server.sendHeader("Connection", "close");
        server.send(200, "text/plain", ok ? "OK: Rebooting..." : "FAIL: Update error");

        delay(250);
        ESP.restart();
      },
      []() {
        if (!server.authenticate(OTA_USER, OTA_PASS)) return;

        HTTPUpload& upload = server.upload();

        if (upload.status == UPLOAD_FILE_START) {
          otaInProgress = true;
          recoveryState = RecoveryState::NORMAL;
          stopAllMotorsNow();
          Serial.printf("[OTA] Start: %s\n", upload.filename.c_str());

          if (!Update.begin(UPDATE_SIZE_UNKNOWN)) {
            Update.printError(Serial);
            otaInProgress = false;
          }
        } else if (upload.status == UPLOAD_FILE_WRITE) {
          if (otaInProgress) {
            size_t written = Update.write(upload.buf, upload.currentSize);
            if (written != upload.currentSize) Update.printError(Serial);
          }
        } else if (upload.status == UPLOAD_FILE_END) {
          if (otaInProgress) {
            if (Update.end(true)) {
              Serial.printf("[OTA] Success: %u bytes\n", (unsigned)upload.totalSize);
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
static void updateDrive(bool encoderSampled) {
  // keep sonar state machine moving
  sonarPoll();

  // failsafe
  const uint32_t now = millis();
  if ((recoveryState == RecoveryState::BACKUP || recoveryState == RecoveryState::TURN) &&
      now - lastCmdMs > FAILSAFE_MS) {
    Serial.println("[STALL] Recovery aborted by command timeout");
    enterRecoveryFault("command_timeout");
    uartSendStatMaybe(false);
    return;
  }
  if (recoveryState == RecoveryState::FAULT || recoveryState == RecoveryState::COOLDOWN) {
    float unusedLeft = 0.0f, unusedRight = 0.0f;
    updateRecovery(now, encoderSampled, unusedLeft, unusedRight);
    uartSendStatMaybe(false);
    return;
  }
  const bool recovering = recoveryState == RecoveryState::BACKUP || recoveryState == RecoveryState::TURN;
  if (!recovering && now - lastCmdMs > FAILSAFE_MS) {
    stopAllMotorsNow();
    resetStallTimers();
    uartSendStatMaybe(false);
    return;
  }
  if (!recovering && targetThrottle == 0.0f && targetTurn == 0.0f) {
    stopAllMotorsNow();
    resetStallTimers();
    uartSendStatMaybe(false);
    return;
  }

  float leftTarget = 0.0f, rightTarget = 0.0f;
  if (recovering) {
    if (updateRecovery(now, encoderSampled, leftTarget, rightTarget)) return;
    uartSendStatMaybe(false);
  } else {
    // Normal arcade mix and optional sonar brake.
    const float turnCmd = clampf(targetTurn + turnTrim, -1.0f, 1.0f);
    leftTarget  = clampf(targetThrottle + turnCmd, -1.0f, 1.0f);
    rightTarget = clampf(targetThrottle - turnCmd, -1.0f, 1.0f);
    const bool forwardIntent = (leftTarget > 0.05f) || (rightTarget > 0.05f);
    sonarKickIfNeeded(forwardIntent);
    const bool brake = sonarBrakeActive(forwardIntent);
    uartSendStatMaybe(brake);
    if (brake) {
      if (leftTarget > 0) leftTarget = 0;
      if (rightTarget > 0) rightTarget = 0;
    }
  }

  if (CLOSED_LOOP_ENABLED) {
    // A zero command stops immediately; otherwise slew the requested wheel speeds.
    if (leftTarget == 0.0f && rightTarget == 0.0f) {
      stopAllMotorsNow();
      return;
    }
    if (!encoderSampled) return;
    const float dt = (encoderLastSampleMs - lastControlMs) * 0.001f;
    lastControlMs = encoderLastSampleMs;
    leftSpeedCmd = recovering ? leftTarget :
        (leftTarget == 0.0f ? 0.0f : slewToward(leftSpeedCmd, leftTarget, SLEW_PER_UPDATE));
    rightSpeedCmd = recovering ? rightTarget :
        (rightTarget == 0.0f ? 0.0f : slewToward(rightSpeedCmd, rightTarget, SLEW_PER_UPDATE));
    targetRpmLeft = leftSpeedCmd * TARGET_RPM_MAX;
    targetRpmRight = rightSpeedCmd * TARGET_RPM_MAX;
    if (!recovering && checkForwardStall(now)) return;
    leftApplied = speedPi(targetRpmLeft, encoderLeftRpm, dt, now,
                          leftIntegral, leftPrevTarget, leftStartMs, leftFeedbackMs, !recovering);
    rightApplied = speedPi(targetRpmRight, encoderRightRpm, dt, now,
                           rightIntegral, rightPrevTarget, rightStartMs, rightFeedbackMs, !recovering);
    if (INVERT_LEFT) leftApplied = -leftApplied;
    if (INVERT_RIGHT) rightApplied = -rightApplied;
    leftApplied = applyGain(leftApplied, leftGain);
    rightApplied = applyGain(rightApplied, rightGain);
  } else {
    // Map logical forward to your physical wiring
    if (INVERT_LEFT)  leftTarget  = -leftTarget;
    if (INVERT_RIGHT) rightTarget = -rightTarget;

    // Apply per-motor gain (THIS fixes drift without encoders)
    leftTarget  = applyGain(leftTarget,  leftGain);
    rightTarget = applyGain(rightTarget, rightGain);

    // Slew + drive
    leftApplied  = slewToward(leftApplied,  leftTarget,  SLEW_PER_UPDATE);
    rightApplied = slewToward(rightApplied, rightTarget, SLEW_PER_UPDATE);
  }

  // Route logical LEFT/RIGHT commands to the wheels they physically drive.
  // Driver A is wired to the physical RIGHT wheel.
  // Driver B is wired to the physical LEFT wheel.
  driveMotor2Pin(B_IN3, B_IN4, leftApplied);
  driveMotor2Pin(A_IN1, A_IN2, rightApplied);
}

// ===================== ARDUINO ENTRY =====================
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println();
  Serial.println("cosmo_v2 starting (WiFi AP + motors + sonar(non-blocking) + UART + OTA)...");

  loadTrimFromPrefs();
  Serial.printf("[TRIM] leftGain=%.3f rightGain=%.3f turnTrim=%.3f\n", leftGain, rightGain, turnTrim);

  setupPins();
  setupUart();
  setupAP();
  setupWeb();

  lastCmdMs = millis();
}

void loop() {
  server.handleClient();
  uartRxLoop();
  const bool encoderSampled = sampleEncoders();

  if (otaInProgress) {
    stopAllMotorsNow();
    delay(1);
    return;
  }

  updateDrive(encoderSampled);
  delay(1);
}
