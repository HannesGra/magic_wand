#include <Arduino_LSM9DS1.h>

const float SCALE = 32767.0 / 4.0;


const int NUM_SAMPLES = 200;
const int NUM_AXES = 3;
const unsigned long SAMPLE_INTERVAL_US = 10000;   // 10 ms between samples = 100 Hz

int16_t recording[NUM_SAMPLES][NUM_AXES];


int16_t quantize(float valueInG) {
  float scaled = valueInG * SCALE;

  if (scaled > 32767.0) {
    scaled = 32767.0;
  }
  if (scaled < -32768.0) {
    scaled = -32768.0;
  }

  return (int16_t) roundf(scaled);
}

void setLed(bool red, bool green, bool blue) {
  digitalWrite(LEDR, red   ? LOW : HIGH);
  digitalWrite(LEDG, green ? LOW : HIGH);
  digitalWrite(LEDB, blue  ? LOW : HIGH);
}

void printRecording(char label) {
  Serial.print(label);

  for (int i = 0; i < NUM_SAMPLES; i++) {
    for (int axis = 0; axis < NUM_AXES; axis++) {
      Serial.print(',');
      Serial.print(recording[i][axis]);
    }
  }

  Serial.println();
}

void recordGesture(char label) {
  Serial.print("# Get ready for: ");
  Serial.println(label);

  for (int i = 0; i < 3; i++) {
    setLed(false, false, true);
    delay(250);
    setLed(false, false, false);
    delay(250);
  }

  setLed(false, true, false);
  unsigned long startTime = micros();

  for (int i = 0; i < NUM_SAMPLES; i++) {
    // wait until it's time for sample number i
    while (micros() - startTime < i * SAMPLE_INTERVAL_US) {
    }

    float x, y, z;
    IMU.readAcceleration(x, y, z);

    recording[i][0] = quantize(x);
    recording[i][1] = quantize(y);
    recording[i][2] = quantize(z);
  }

  unsigned long elapsed = micros() - startTime;
  setLed(false, false, false);

  Serial.print("# Done: ");
  Serial.println(label);

  // check that it worked: how long did it take, and what are the first samples?
  Serial.print("# Recording took ");
  Serial.print(elapsed);
  Serial.println(" microseconds");

  printRecording(label);
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {
  }

  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setLed(false, false, false);

  if (!IMU.begin()) {
    Serial.println("Could not start the motion sensor!");
    while (true) {
    }
  }

  // NEW: instructions instead of the LED test
  Serial.println("# Ready. Type w, o or n and press Enter.");
}

// NEW: loop now waits for a letter instead of printing all the time
void loop() {
  if (Serial.available() > 0) {
    char c = Serial.read();

    if (c == 'w' || c == 'o' || c == 'n') {
      recordGesture(c);
    }
  }
}