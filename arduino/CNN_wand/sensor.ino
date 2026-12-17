void setLed(bool red, bool green, bool blue) {
  digitalWrite(LEDR, red   ? LOW : HIGH);
  digitalWrite(LEDG, green ? LOW : HIGH);
  digitalWrite(LEDB, blue  ? LOW : HIGH);
}

void countdown() {
  for (int i = 0; i < 3; i++) {
    setLed(false, false, true);
    delay(250);
    setLed(false, false, false);
    delay(250);
  }
}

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

float toInput(float valueInG) {
  float scaled = constrain(valueInG * QUANTIZE_SCALE, -32768.0f, 32767.0f);
  return roundf(scaled) / INPUT_SCALE;
}

void readSensor(float values[], int step) {
  float x, y, z;
  IMU.readAcceleration(x, y, z);
  values[at(step, 0, N_AXES)] = toInput(x);
  values[at(step, 1, N_AXES)] = toInput(y);
  values[at(step, 2, N_AXES)] = toInput(z);
}

void recordWindow() {
  setLed(false, true, false);
  unsigned long startTime = micros();

  for (int step = 0; step < N_STEPS; step++) {
    while (micros() - startTime < step * SAMPLE_INTERVAL_US) {
    }
    readSensor(input, step);
  }

  setLed(false, false, false);
}