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

const int PIN_RELAY = 10;
const bool RELAY_ACTIVE_LOW = false;

// =====================================================
// --- REWARD SETTINGS ---
// =====================================================
const unsigned int REWARD_MS = 55;
const unsigned long REWARD_COOLDOWN_MS = 200;

// =====================================================
// --- STEPPER PARAMETERS ---
// =====================================================
const long  STEP_CHUNK = 800;

// If zero drift continues, test lower values, for example:
// const float MAX_SPEED = 1500;
// const float ACCEL     = 3000;
const float MAX_SPEED  = 3000;
const float ACCEL      = 5000;

const bool EN_ACTIVE_LOW = true;
const bool DIR_INVERTED  = false;

// =====================================================
// --- TRAVEL LIMITS (logical units)
// =====================================================
const long MAX_TRAVEL = 10;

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
// logical_position is only updated after the movement is physically complete.
// target_position stores the intended logical position during a move.
long logical_position = 0;
long target_position = 0;
long last_reported_pos = 0;
bool motor_moving = false;

// =====================================================
// --- ROTARY ENCODER ---
// =====================================================
volatile long encoder_pos = 0;
long last_encoder_pos = 0;
long encoder_accumulator = 0;

const int REQUIRED_DELTA = 50;

// =====================================================
// --- REWARD STATE ---
// =====================================================
bool reward_on = false;
unsigned long reward_off_time_ms = 0;
unsigned long last_reward_time_ms = 0;

bool pending_exit_beep = false;
bool pending_enter_beep = false;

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
// --- BUZZER (ACTIVE-LOW)
// =====================================================
void beep(unsigned int duration_ms) {
  digitalWrite(PIN_BUZZER, LOW);
  delay(duration_ms);
  digitalWrite(PIN_BUZZER, HIGH);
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
void reportPositionIfChanged() {
  if (logical_position != last_reported_pos) {
    Serial.print("POS:");
    Serial.println(logical_position);
    last_reported_pos = logical_position;
  }
}

bool wouldHitLimitFrom(long current_pos, long dir) {
  long next_pos = current_pos + dir;
  return (next_pos > MAX_TRAVEL) || (next_pos < -MAX_TRAVEL);
}

bool isValidPosition(long pos) {
  return (pos >= -MAX_TRAVEL) && (pos <= MAX_TRAVEL);
}

void announceLimit(long dir) {
  Serial.print("LIMIT:");
  Serial.println(dir > 0 ? "+" : "-");
}

// =====================================================
// --- RELATIVE MOVE: ONE DISCRETE STEP ---
// =====================================================
bool startMove(long dir, const char* src) {
  if (motor_moving) {
    Serial.println("MOVE_BUSY");
    return false;
  }

  if (wouldHitLimitFrom(logical_position, dir)) {
    announceLimit(dir);
    return false;
  }

  target_position = logical_position + dir;

  stepper.move(dir * STEP_CHUNK);
  motor_moving = true;

  Serial.print("STEP:");
  Serial.print(dir);
  Serial.print(" POS:");
  Serial.print(target_position);
  Serial.print(" SRC:");
  Serial.println(src);

  return true;
}

// =====================================================
// --- ABSOLUTE MOVE: GOTO LOGICAL POSITION ---
// =====================================================
bool startMoveToPosition(long target_pos, const char* src) {
  if (motor_moving) {
    Serial.println("GOTO_BUSY");
    return false;
  }

  if (!isValidPosition(target_pos)) {
    Serial.println("TARGET_INVALID");
    return false;
  }

  if (target_pos == logical_position) {
    Serial.println("ALREADY_AT_TARGET");
    Serial.print("POS:");
    Serial.println(logical_position);
    return false;
  }

  long delta_units = target_pos - logical_position;
  long delta_steps = delta_units * STEP_CHUNK;

  target_position = target_pos;

  stepper.move(delta_steps);
  motor_moving = true;

  Serial.print("MOVE_TO:");
  Serial.print(target_pos);
  Serial.print(" SRC:");
  Serial.println(src);

  return true;
}

// =====================================================
// --- RELAY / REWARD ---
// =====================================================
void setRelay(bool on) {
  digitalWrite(
    PIN_RELAY,
    RELAY_ACTIVE_LOW ? (on ? LOW : HIGH)
                     : (on ? HIGH : LOW)
  );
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
// --- MODE SWITCHING ---
// =====================================================
void setMode(ControlMode new_mode) {
  // Important:
  // Do not allow mode switching while a movement is still in progress.
  // This prevents stepper.stop() from interrupting a move after the target
  // has already been assigned internally.
  if (motor_moving) {
    Serial.println("MODE_CHANGE_BLOCKED:MOTOR_MOVING");
    return;
  }

  // Leaving encoder active mode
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

  // This is now only called when motor_moving == false.
  stepper.stop();

  if (new_mode == MODE_ENCODER) {
    Serial.println("MODE:ENCODER");

    if (reward_on) {
      pending_enter_beep = true;
    } else {
      beep(500);
    }
  }
  else if (new_mode == MODE_BMI) {
    Serial.println("MODE:BMI");
  }
  else {
    Serial.println("MODE:LOCK");
  }
}

// =====================================================
// --- MANUAL ZERO RESET ---
// =====================================================
void setCurrentPositionAsZero() {
  if (motor_moving) {
    Serial.println("ZERO_SET_BLOCKED:MOTOR_MOVING");
    return;
  }

  logical_position = 0;
  target_position = 0;
  last_reported_pos = 0;

  stepper.setCurrentPosition(0);

  Serial.println("ZERO_SET");
  Serial.println("POS:0");
}

// =====================================================
// --- SERIAL COMMAND HANDLER ---
//
// Commands:
//   R      encoder mode
//   N      BMI mode
//   T      lock mode
//   A      active-enter cue
//   a      active-exit cue
//   W      reward pulse
//   F      BMI forward step
//   B      BMI backward step
//   G-5    absolute goto
//   G10    absolute goto
//   Z      set current physical position as software zero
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

  // ACTIVE-phase cues
  else if (cmd == "A") {
    if (reward_on) {
      pending_enter_beep = true;
    } else {
      beep(500);
    }
  }
  else if (cmd == "a") {
    if (reward_on) {
      pending_exit_beep = true;
    } else {
      playExitBeep();
    }
  }

  else if (cmd == "W") {
    triggerRewardPulse();
  }

  else if (cmd == "Z") {
    setCurrentPositionAsZero();
  }

  // Discrete movement commands for BMI only
  else if (cmd == "F" && control_mode == MODE_BMI) {
    startMove(+1, "BMI");
  }
  else if (cmd == "B" && control_mode == MODE_BMI) {
    startMove(-1, "BMI");
  }

  // Absolute positioning command for Python/manual control
  else if (cmd.startsWith("G")) {
    String numStr = cmd.substring(1);
    numStr.trim();

    if (numStr.length() == 0) {
      Serial.println("INVALID_G_COMMAND");
      return;
    }

    long newPos = numStr.toInt();

    // Prevent malformed commands like Gabc from silently becoming 0
    if (newPos == 0 && numStr != "0" && numStr != "+0" && numStr != "-0") {
      Serial.println("INVALID_G_COMMAND");
      return;
    }

    if (!isValidPosition(newPos)) {
      Serial.println("TARGET_INVALID");
      return;
    }

    startMoveToPosition(newPos, "SERIAL_GOTO");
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
  digitalWrite(PIN_BUZZER, HIGH);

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
  Serial.println("Commands: R=ENC, N=BMI, T=LOCK, A=ACTIVE_ENTER, a=ACTIVE_EXIT, W=REWARD");
  Serial.println("BMI discrete control: F, B");
  Serial.println("Absolute positioning for Python/manual control: G<number> e.g. G-5, G10");
  Serial.println("Manual zero command: Z");
  Serial.println("Use newline-terminated commands.");

  setMode(MODE_LOCK);
}

// =====================================================
// --- MAIN LOOP ---
// =====================================================
void loop() {
  stepper.run();

  unsigned long now_ms = millis();

  // Finish reward pulse
  if (reward_on && (long)(now_ms - reward_off_time_ms) >= 0) {
    reward_on = false;
    setRelay(false);
    Serial.println("REWARD_DONE");
  }

  // Deferred beeps after reward
  if (!reward_on && pending_exit_beep) {
    pending_exit_beep = false;
    playExitBeep();
  }

  if (!reward_on && pending_enter_beep) {
    pending_enter_beep = false;
    beep(500);
  }

  // Finish motor movement
  if (motor_moving && stepper.distanceToGo() == 0) {
    motor_moving = false;

    // Only now do we commit the logical position.
    logical_position = target_position;
    reportPositionIfChanged();

    Serial.println("MOVE_DONE");

    // Reward when the confirmed logical position is zero.
    if (logical_position == 0) {
      Serial.println("ZERO_REACHED:TRIGGER_REWARD");
      triggerRewardPulse();

      // This is safe because motor_moving has already been set to false.
      setMode(MODE_LOCK);
    }
  }

  // Rotary encoder mode
  if (control_mode == MODE_ENCODER) {
    long delta = encoder_pos - last_encoder_pos;

    if (delta != 0) {
      encoder_accumulator += delta;

      if ((encoder_accumulator > 0 && delta < 0) ||
          (encoder_accumulator < 0 && delta > 0)) {
        encoder_accumulator = delta;
      }

      if (!motor_moving) {
        if (encoder_accumulator >= REQUIRED_DELTA) {
          startMove(+1, "ENC");
          encoder_accumulator = 0;
        }
        else if (encoder_accumulator <= -REQUIRED_DELTA) {
          startMove(-1, "ENC");
          encoder_accumulator = 0;
        }
      }

      last_encoder_pos = encoder_pos;
    }
  }

  // Full-line serial commands so G-5 and G10 work correctly
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    handleCommand(cmd);
  }
}