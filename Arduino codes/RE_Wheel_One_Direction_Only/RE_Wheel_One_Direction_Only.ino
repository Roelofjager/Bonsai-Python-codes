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
// --- ENCODER THRESHOLD ---
// =====================================================
// Number of encoder counts needed to register one wheel action.
const int REQUIRED_DELTA = 20;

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

// =====================================================
// --- DIRECTIONAL CONTINGENCY HELPERS ---
// =====================================================
// If position is negative, the correct move toward home is +1.
// If position is positive, the correct move toward home is -1.
int requiredDirectionTowardHome() {
  if (logical_position < HOME_POSITION) return +1;
  if (logical_position > HOME_POSITION) return -1;
  return 0;
}

bool moveOneStepTowardHome(const char* src) {
  int dir = requiredDirectionTowardHome();
  if (dir == 0) return false;
  return startMove(dir, src);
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
    Serial.println("MODE:ENCODER_DIRECTIONAL");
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
// --- SERIAL COMMAND HANDLER ---
// Use Serial Monitor line ending = Newline or Both NL & CR
// Examples:
//   G-5
//   G10
//   R
// =====================================================
void handleCommand(String cmd) {
  cmd.trim();

  if (cmd.length() == 0) return;

  if (cmd == "R") {
    setMode(MODE_ENCODER);
  }
  else if (cmd == "N") {
    setMode(MODE_BMI);
  }
  else if (cmd == "T") {
    setMode(MODE_LOCK);
  }
  else if (cmd == "A") {
    if (reward_on) pending_enter_beep = true;
    else beep(500);
  }
  else if (cmd == "a") {
    if (reward_on) pending_exit_beep = true;
    else playExitBeep();
  }
  else if (cmd == "W") {
    triggerRewardPulse();
  }
  else if (cmd == "F" && control_mode == MODE_BMI) {
    startMove(+1, "BMI");
  }
  else if (cmd == "B" && control_mode == MODE_BMI) {
    startMove(-1, "BMI");
  }
  else if (cmd.startsWith("G")) {
    String numStr = cmd.substring(1);
    numStr.trim();

    if (numStr.length() == 0) {
      Serial.println("INVALID_G_COMMAND");
      return;
    }

    long newPos = numStr.toInt();

    // Reject malformed strings that convert to 0 accidentally
    if (newPos == 0 && numStr != "0" && numStr != "+0" && numStr != "-0") {
      Serial.println("INVALID_G_COMMAND");
      return;
    }

    if (!isValidPosition(newPos)) {
      Serial.println("INVALID_G_COMMAND");
      return;
    }

    if (startMoveToPosition(newPos, "SERIAL_GOTO")) {
      reward_given_at_home = (newPos == HOME_POSITION);
      encoder_accumulator = 0;
      last_encoder_pos = encoder_pos;
    }
  }
  else {
    Serial.print("UNKNOWN_COMMAND:");
    Serial.println(cmd);
  }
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

  Serial.setTimeout(50);

  Serial.println("READY");
  Serial.println("Commands:");
  Serial.println("  R = encoder directional-contingent mode");
  Serial.println("  N = BMI mode");
  Serial.println("  T = lock mode");
  Serial.println("  W = reward");
  Serial.println("  G<number> = move port to start position, e.g. G-5 or G10");
  Serial.println("  F/B = BMI move +/-1 logical position");
  Serial.println("In encoder mode:");
  Serial.println("  correct wheel direction -> one step toward home (0)");
  Serial.println("  wrong wheel direction   -> no movement");
  Serial.println("  reward at position 0");
  Serial.println("Set Serial Monitor line ending to Newline or Both NL & CR.");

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

  if (logical_position != HOME_POSITION) {
    reward_given_at_home = false;
  }

  // =====================================================
  // --- ENCODER DIRECTIONAL CONTROL ---
  // Only the wheel direction that corresponds to movement
  // toward home is allowed to move the port.
  // Wrong direction produces no movement.
  // =====================================================
  if (control_mode == MODE_ENCODER) {
    long delta = encoder_pos - last_encoder_pos;

    if (delta != 0) {
      encoder_accumulator += delta;

      // Keep accumulator aligned with latest turn direction
      if ((encoder_accumulator > 0 && delta < 0) ||
          (encoder_accumulator < 0 && delta > 0)) {
        encoder_accumulator = delta;
      }

      if (!motor_moving && !reward_on && logical_position != HOME_POSITION) {
        if (encoder_accumulator >= REQUIRED_DELTA) {
          // Positive wheel turn corresponds to +1 logical step
          if (requiredDirectionTowardHome() == +1) {
            moveOneStepTowardHome("ENC_CORRECT_POS");
            Serial.println("CORRECT_TURN:POS");
          } else {
            Serial.println("WRONG_TURN:POS:NO_MOVE");
          }
          encoder_accumulator = 0;
        }
        else if (encoder_accumulator <= -REQUIRED_DELTA) {
          // Negative wheel turn corresponds to -1 logical step
          if (requiredDirectionTowardHome() == -1) {
            moveOneStepTowardHome("ENC_CORRECT_NEG");
            Serial.println("CORRECT_TURN:NEG");
          } else {
            Serial.println("WRONG_TURN:NEG:NO_MOVE");
          }
          encoder_accumulator = 0;
        }
      }

      last_encoder_pos = encoder_pos;
    }
  }

  // =====================================================
  // --- SERIAL INPUT ---
  // Read whole line so commands like G-5 and G10 work
  // =====================================================
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    handleCommand(cmd);
  }
}