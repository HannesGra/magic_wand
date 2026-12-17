#include <FlashIAP.h>
#include <Arduino_LSM9DS1.h>

const int N_STEPS  = 200;
const int N_AXES   = 3;
const int N_INPUT  = N_STEPS * N_AXES;
const int N_HIDDEN = 32;
const int N_OUTPUT = 3;
const char LABEL_CHARS[N_OUTPUT] = {'w', 'o', 'n'};

const unsigned long SAMPLE_INTERVAL_US = 10000;
const float QUANTIZE_SCALE = 32767.0f / 4.0f;
const float INPUT_SCALE    = 8192.0f;

const float LEARNING_RATE = 0.001f;

struct Network {
  float w1[N_HIDDEN * N_INPUT];
  float b1[N_HIDDEN];
  float w2[N_OUTPUT * N_HIDDEN];
  float b2[N_OUTPUT];
};
Network net;

float input[N_INPUT];
float hidden[N_HIDDEN];
float output[N_OUTPUT];

bool imuReady = false;

void setup() {
  Serial.begin(115200);
  unsigned long start = millis();
  while (!Serial && millis() - start < 3000) {
  }

  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setLed(false, false, false);

  imuReady = IMU.begin();
  if (!imuReady) {
    Serial.println("# Could not start the motion sensor");
  }

  randomSeed(42);
  if (loadWeights()) {
    Serial.println("# Loaded saved weights from flash");
  } else {
    initWeights();
    Serial.println("# No saved weights, starting from random weights");
  }

  Serial.println("# Ready");
}

void loop() {
  if (Serial.available() > 0) {
    handleCommand(Serial.read());
  }
}