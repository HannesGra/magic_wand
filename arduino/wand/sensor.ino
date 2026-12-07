/*
  sensor.ino - LED, motion sensor and recording a 2-second window
*/

// ============================================================
// RGB LED (active LOW: LOW = on, HIGH = off)
// ============================================================
void setLed(bool red, bool green, bool blue) {
  digitalWrite(LEDR, red   ? LOW : HIGH);
  digitalWrite(LEDG, green ? LOW : HIGH);
  digitalWrite(LEDB, blue  ? LOW : HIGH);
}

// blink blue 3 times (1.5 seconds) = "get ready"
void countdown() {
  for (int i = 0; i < 3; i++) {
    setLed(false, false, true);
    delay(250);
    setLed(false, false, false);
    delay(250);
  }
}

// show a guess for 1.5 seconds: red = W, cyan = O, white = no spell
void showGuess(int guess) {
  if (LABEL_CHARS[guess] == 'w') {
    setLed(true, false, false);
  } else if (LABEL_CHARS[guess] == 'o') {
    setLed(false, true, true);
  } else {
    setLed(true, true, true);
  }
  delay(1500);
  setLed(false, false, false);
}

// ============================================================
// Starting the hardware
// ============================================================
void setupLedAndSensor() {
  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setLed(false, false, false);

  imuReady = IMU.begin();
}

// ============================================================
// Recording
// ============================================================

// same conversion as when the training data was recorded
int16_t quantize(float valueInG) {
  float scaled = valueInG * QUANTIZE_SCALE;
  if (scaled > 32767.0f) {
    scaled = 32767.0f;
  }
  if (scaled < -32768.0f) {
    scaled = -32768.0f;
  }
  return (int16_t) roundf(scaled);
}

// record 2 seconds at 100 Hz straight into the network's input[],
// prepared exactly like the training data: g -> int16 -> / INPUT_SCALE.
// The LED is green while recording.
void recordWindow() {
  setLed(false, true, false);
  unsigned long startTime = micros();

  for (int s = 0; s < NUM_SAMPLES; s++) {
    while (micros() - startTime < s * SAMPLE_INTERVAL_US) {
    }
    float x, y, z;
    IMU.readAcceleration(x, y, z);
    input[s * 3 + 0] = quantize(x) / INPUT_SCALE;
    input[s * 3 + 1] = quantize(y) / INPUT_SCALE;
    input[s * 3 + 2] = quantize(z) / INPUT_SCALE;
  }

  setLed(false, false, false);
}