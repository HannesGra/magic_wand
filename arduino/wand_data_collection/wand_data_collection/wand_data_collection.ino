#include <Arduino_LSM9DS1.h>

const float SCALE = 32767.0 / 4.0;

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

// NEW: countdown + (for now) pretend to record for 2 seconds
void recordGesture(char label) {
  Serial.print("# Get ready for: ");
  Serial.println(label);

  // blink blue 3 times = get ready
  for (int i = 0; i < 3; i++) {
    setLed(false, false, true);
    delay(250);
    setLed(false, false, false);
    delay(250);
  }

  // green = "recording" (just waiting 2 seconds for now)
  setLed(false, true, false);
  delay(2000);
  setLed(false, false, false);

  Serial.print("# Done: ");
  Serial.println(label);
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