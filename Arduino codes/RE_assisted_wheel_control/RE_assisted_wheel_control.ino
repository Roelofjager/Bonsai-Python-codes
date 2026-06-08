#include <AccelStepper.h>

// =====================================================
// --- PIN ASSIGNMENTS ---
// =====================================================
const int PIN_STEP   = 2;
const int PIN_DIR    = 3;
const int PIN_EN     = 8;

const int ENC_A      = 19;
const int ENC_B      = 18;

const int PIN_BUZZER = 9;   // Active-low buzzer I/O
const int PIN_RELAY  = 10;  // reward relay control

const bool RELAY_ACTIVE_LOW = false;
const bool EN_ACTIVE_LOW    = true;
const bool DIR_INVERTED     = false;

// =====================================================
// --- REWARD PARAMETERS ---
// =====================================================
const unsigned int REWARD_MS = 55;
const unsigned long REWARD_COOLDOWN_MS = 200;

// =====================================================
// --- STEPPER PARAMETERS ---
// =====================================================
const long  STEP_CHUNK = 800;
const float MAX_SPEED  = 3000;
const float ACCEL      = 6000;

// =====================================================
// --- TRAVEL LIMITS (logical units)
// =====================================================
const long MAX_TRAVEL = 30;
const long HOME_POSITION = 0;

// =====================================================
// --- ENCODER THRESHOLDS ---
// =====================================================
// Small threshold: any slight wheel movement counts as engagement
const int ASSIST_REQUIRED_DELTA = 4;

// =====================================================
// --- CONTROL MODE ---
// =====================================================
enum ControlMode { MODE_ENCODER, MODE_BMI, MODE_LOCK };
ControlMode control_mode = MODE_LOCK;

// =====================================================
// --- STEPPER ---
// =====================================================
AccelStepper stepper(AccelStepper::DRIVER, PIN_STEP, PIN_DIR);

// =====================================================
// --- POSITION TRACKING ---
// =====================================================
long logical_position = 0;
long last_reported_pos = 0;
bool motor_moving = false;

// =====================================================
// --- ROTARY ENCODER ---
// =====================================================
volatile long encoder_pos = 0;
long last_encoder_pos = 0;
long encoder_accumulator = 0;

// =====================================================
// --- REWARD STATE ---
// =====================================================
bool reward_on = false;
unsigned long reward_off_time_ms = 0;
unsigned long last_reward_time_ms = 0;
bool pending_exit_beep = false;
bool pending_enter_beep = false;

// Prevent repeated reward spam while staying at home
bool reward_given_at_home = false;

// =====================================================
// --- ENABLE CONTROL ---
// =====================================================
void setEnable(bool enable) {
  if (PIN_EN < 0) return;
  digitalWrite(
    PIN_EN,
    EN_ACTIVE_LOW ? (enable ? LOW : HIGH)
                  : (enable ? HIGH : LOW)
  );
}

// =====================================================
// --- BUZZER ---
// =====================================================
void beep(unsigned int duration_ms) {
  digitalWrite(PIN_BUZZER, LOW);   // ON
  delay(duration_ms);
  digitalWrite(PIN_BUZZER, HIGH);  // OFF
}

void playExitBeep() {
  beep(200);
  delay(60);
  beep(200);
}

// =====================================================
// --- ROTARY ENCODER ISRs ---
// =====================================================
void encoderA_ISR() {
  bool a = digitalRead(ENC_A);
  bool b = digitalRead(ENC_B);
  encoder_pos += (a == b) ? 1 : -1;
}

void encoderB_ISR() {
  bool a = digitalRead(ENC_A);
  bool b = digitalRead(ENC_B);
  encoder_pos += (a != b) ? 1 : -1;
}

// =====================================================
// --- HELPERS ---
// =====================================================
bool isValidPosition(long pos) {
  return (pos >= -MAX_TRAVEL && pos <= MAX_TRAVEL);
}

void reportPositionIfChanged() {
  if (logical_position != last_reported_pos) {
    Serial.print("POS:");
    Serial.println(logical_position);
    last_reported_pos = logical_position;
  }
}

void announceLimit(long dir) {
  Serial.print("LIMIT:");
  Serial.println(dir > 0 ? "+" : "-");
}

bool startMove(long dir, const char* src) {
  if (motor_moving) return false;

  long next_pos = logical_position + dir;
  if (!isValidPosition(next_pos)) {
    announceLimit(dir);
    return false;
  }

  stepper.move(dir * STEP_CHUNK);
  logical_position = next_pos;
  motor_moving = true;

  Serial.print("STEP:");
  Serial.print(dir);
  Serial.print(" POS:");
  Serial.print(logical_position);
  Serial.print(" SRC:");
  Serial.println(src);

  return true;
}

bool startMoveToPosition(long target_pos, const char* src) {
  if (motor_moving) return false;
  if (!isValidPosition(target_pos)) {
    Serial.println("TARGET_INVALID");
    return false;
  }
  if (target_pos == logical_position) {
    Serial.println("ALREADY_AT_TARGET");
    return false;
  }

  long delta_units = target_pos - logical_position;
  long delta_steps = delta_units * STEP_CHUNK;

  stepper.move(delta_steps);
  logical_position = target_pos;
  motor_moving = true;

  Serial.print("MOVE_TO:");
  Serial.print(target_pos);
  Serial.print(" SRC:");
  Serial.println(src);

  return true;
}

void setRelay(bool on) {
  digitalWrite(PIN_RELAY, RELAY_ACTIVE_LOW ? (on ? LOW : HIGH)
                                          : (on ? HIGH : LOW));
}

void triggerRewardPulse() {
  unsigned long now = millis();

  if (reward_on) {
    Serial.println("REWARD_BUSY");
    return;
  }

  if (now - last_reward_time_ms < REWARD_COOLDOWN_MS) {
    Serial.println("REWARD_BLOCKED");
    return;
  }

  last_reward_time_ms = now;
  reward_on = true;
  reward_off_time_ms = now + REWARD_MS;
  setRelay(true);

  Serial.print("REWARD:");
  Serial.println(REWARD_MS);
}

// Move exactly one logical step toward home (0)
bool startMoveTowardHome(const char* src) {
  if (motor_moving) return false;
  if (logical_position == HOME_POSITION) return false;

  if (logical_position < HOME_POSITION) {
    return startMove(+1, src);   // e.g. -5 -> -4
  } else {
    return startMove(-1, src);   // e.g. +5 -> +4
  }
}

// =====================================================
// --- MODE SWITCHING ---
// =====================================================
void setMode(ControlMode new_mode) {
  if (control_mode == MODE_ENCODER && new_mode != MODE_ENCODER) {
    if (reward_on) {
      pending_exit_beep = true;
    } else {
      playExitBeep();
    }
  }

  control_mode = new_mode;

  encoder_accumulator = 0;
  last_encoder_pos = encoder_pos;

  stepper.stop();
  motor_moving = false;

  if (new_mode == MODE_ENCODER) {
    Serial.println("MODE:ENCODER_ASSIST_HOME");
    if (reward_on) pending_enter_beep = true;
    else beep(500);
  }
  else if (new_mode == MODE_BMI) {
    Serial.println("MODE:BMI");
  }
  else {
    Serial.println("MODE:LOCK");
  }
}

// =====================================================
// --- SERIAL INTEGER PARSER ---
// Usage examples: G-10, G8
// =====================================================
bool readSerialInt(long &value_out) {
  String s = "";
  unsigned long t0 = millis();

  while (millis() - t0 < 100) {
    while (Serial.available() > 0) {
      char c = Serial.peek();
      if ((c >= '0' && c <= '9') || c == '-') {
        s += (char)Serial.read();
      } else {
        break;
      }
    }
    if (s.length() > 0) break;
  }

  if (s.length() == 0) return false;

  value_out = s.toInt();
  return true;
}

// =====================================================
// --- SETUP ---
// =====================================================
void setup() {
  Serial.begin(115200);
  delay(200);

  pinMode(PIN_EN, OUTPUT);
  setEnable(true);

  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, HIGH);   // silent at start

  pinMode(PIN_RELAY, OUTPUT);
  setRelay(false);

  if (DIR_INVERTED) {
    stepper.setPinsInverted(false, true, false);
  }

  stepper.setMaxSpeed(MAX_SPEED);
  stepper.setAcceleration(ACCEL);

  pinMode(ENC_A, INPUT_PULLUP);
  pinMode(ENC_B, INPUT_PULLUP);

  attachInterrupt(digitalPinToInterrupt(ENC_A), encoderA_ISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B), encoderB_ISR, CHANGE);

  Serial.println("READY");
  Serial.println("Commands:");
  Serial.println("  R = encoder assisted-toward-home mode");
  Serial.println("  N = BMI mode");
  Serial.println("  T = lock mode");
  Serial.println("  W = reward");
  Serial.println("  G<number> = move port to new start position, e.g. G-10 or G8");
  Serial.println("  F/B = BMI move +/- 1 logical position");
  Serial.println("In encoder mode: any wheel movement moves the port one step toward home (0).");
  Serial.println("Reward is delivered immediately when home (0) is reached.");

  setMode(MODE_LOCK);
}

// =====================================================
// --- MAIN LOOP ---
// =====================================================
void loop() {
  stepper.run();

  unsigned long now_ms = millis();

  if (reward_on && (long)(now_ms - reward_off_time_ms) >= 0) {
    reward_on = false;
    setRelay(false);
    Serial.println("REWARD_DONE");
  }

  if (!reward_on && pending_exit_beep) {
    pending_exit_beep = false;
    playExitBeep();
  }

  if (!reward_on && pending_enter_beep) {
    pending_enter_beep = false;
    beep(500);
  }

  if (motor_moving && stepper.distanceToGo() == 0) {
    motor_moving = false;
    reportPositionIfChanged();
    Serial.println("MOVE_DONE");

    if (logical_position == HOME_POSITION && !reward_given_at_home) {
      Serial.println("HOME_REACHED:TRIGGER_REWARD");
      triggerRewardPulse();
      reward_given_at_home = true;
    }
  }

  // If the port is moved away from home again, allow a new reward on next return
  if (logical_position != HOME_POSITION) {
    reward_given_at_home = false;
  }

  // =====================================================
  // --- ENCODER ASSISTED CONTROL ---
  // Any wheel movement in either direction moves one step toward home
  // =====================================================
  if (control_mode == MODE_ENCODER) {
    long delta = encoder_pos - last_encoder_pos;

    if (delta != 0) {
      encoder_accumulator += delta;

      // Keep accumulator aligned with latest direction change
      if ((encoder_accumulator > 0 && delta < 0) ||
          (encoder_accumulator < 0 && delta > 0)) {
        encoder_accumulator = delta;
      }

      if (!motor_moving && !reward_on && logical_position != HOME_POSITION) {
        if (abs(encoder_accumulator) >= ASSIST_REQUIRED_DELTA) {
          startMoveTowardHome("ENC_ASSIST_HOME");
          encoder_accumulator = 0;
        }
      }

      last_encoder_pos = encoder_pos;
    }
  }

  // =====================================================
  // --- SERIAL COMMANDS ---
  // =====================================================
  while (Serial.available() > 0) {
    char c = Serial.read();

    if (c == 'R') {
      setMode(MODE_ENCODER);
    }
    else if (c == 'N') {
      setMode(MODE_BMI);
    }
    else if (c == 'T') {
      setMode(MODE_LOCK);
    }
    else if (c == 'A') {
      if (reward_on) pending_enter_beep = true;
      else beep(500);
    }
    else if (c == 'a') {
      if (reward_on) pending_exit_beep = true;
      else playExitBeep();
    }
    else if (c == 'W') {
      triggerRewardPulse();
    }
    else if (c == 'F' && control_mode == MODE_BMI) {
      startMove(+1, "BMI");
    }
    else if (c == 'B' && control_mode == MODE_BMI) {
      startMove(-1, "BMI");
    }
    else if (c == 'G') {
      long newPos;
      if (readSerialInt(newPos) && isValidPosition(newPos)) {
        if (startMoveToPosition(newPos, "SERIAL_GOTO")) {
          reward_given_at_home = (newPos == HOME_POSITION);
        }
      } else {
        Serial.println("INVALID_G_COMMAND");
      }
    }
  }
}