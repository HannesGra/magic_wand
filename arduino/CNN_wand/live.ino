const int   CHECK_EVERY    = 25;
const float LIVE_THRESHOLD = 0.90f;

float ring[N_INPUT];
int ringPos   = 0;
int ringCount = 0;

void copyRingToInput() {
  for (int step = 0; step < N_STEPS; step++) {
    int ringStep = (ringPos + step) % N_STEPS;
    for (int axis = 0; axis < N_AXES; axis++) {
      input[at(step, axis, N_AXES)] = ring[at(ringStep, axis, N_AXES)];
    }
  }
}

bool stopRequested() {
  while (Serial.available() > 0) {
    int c = Serial.read();
    if (c != '\n' && c != '\r') {
      return true;
    }
  }
  return false;
}

void runLive() {
  Serial.println("# Live mode: draw a spell! Send any character to stop.");
  setLed(false, true, false);

  ringPos = 0;
  ringCount = 0;
  int samplesSinceCheck = 0;
  unsigned long lastSample = micros();

  while (!stopRequested()) {
    while (micros() - lastSample < SAMPLE_INTERVAL_US) {
    }
    lastSample += SAMPLE_INTERVAL_US;

    readSensor(ring, ringPos);
    ringPos = (ringPos + 1) % N_STEPS;
    if (ringCount < N_STEPS) {
      ringCount++;
    }
    samplesSinceCheck++;

    if (ringCount == N_STEPS && samplesSinceCheck >= CHECK_EVERY) {
      samplesSinceCheck = 0;
      copyRingToInput();
      forward();
      int guess = argmax(output, N_OUTPUT);

      if (LABEL_CHARS[guess] != 'n' && output[guess] >= LIVE_THRESHOLD) {
        printGuess(guess);
        showGuess(guess);
        setLed(false, true, false);
        ringPos = 0;
        ringCount = 0;
        lastSample = micros();
      }
    }
  }

  setLed(false, false, false);
  Serial.println("r,stopped");
}