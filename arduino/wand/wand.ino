#include <FlashIAP.h>   // mbed's driver for writing the chip's own flash
#include <Arduino_LSM9DS1.h>   // motion sensor (Rev2 board: Arduino_BMI270_BMM150.h)

/*
  Magic wand - main tab
  Board: Arduino Nano 33 BLE

  Tabs:
    wand.ino      settings, global arrays, setup() and loop()  (this tab)
    network.ino   the neural network: forward, loss, backward
    storage.ino   saving and loading weights in flash
    sensor.ino    LED, motion sensor, recording a 2-second window
    commands.ino  talking to the computer (train, evaluate, save)
    live.ino      live mode: detecting spells by itself
*/

// ============================================================
// Settings: the network
// ============================================================
const int N_INPUT  = 600;   // 200 samples x 3 axes
const int N_HIDDEN = 32;
const int N_OUTPUT = 3;     // w, o, n

const char LABEL_CHARS[N_OUTPUT] = {'w', 'o', 'n'};

const float LEARNING_RATE = 0.001f;
const float INPUT_SCALE   = 8192.0f;   // int16 -> g

bool imuReady = false;   // true if the motion sensor started (set in setup)

// ============================================================
// Settings: recording
// ============================================================
const int NUM_SAMPLES = 200;                       // 2 seconds
const unsigned long SAMPLE_INTERVAL_US = 10000;    // 10 ms = 100 Hz
const float QUANTIZE_SCALE = 32767.0f / 4.0f;      // g -> int16

// ============================================================
// The network's memory (used by several tabs)
// ============================================================
float w1[N_HIDDEN * N_INPUT];    // layer 1: 16 x 600
float b1[N_HIDDEN];
float w2[N_OUTPUT * N_HIDDEN];   // layer 2: 3 x 16
float b2[N_OUTPUT];

float input[N_INPUT];
float hidden[N_HIDDEN];          // after ReLU
float output[N_OUTPUT];          // probabilities after softmax

float dOutput[N_OUTPUT];         // error at each output (training)
float dHidden[N_HIDDEN];         // error at each hidden neuron (training)

// ============================================================
// setup() and loop()
// ============================================================
void setup() {
  Serial.begin(115200);

  // wait up to 3 seconds for a computer, then carry on without one
  unsigned long start = millis();
  while (!Serial && millis() - start < 3000) {
  }
  setupLedAndSensor();
  if (!imuReady) {
    Serial.println("# Could not start the motion sensor");
  }

  // use the saved weights if there are any, otherwise start from random ones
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
