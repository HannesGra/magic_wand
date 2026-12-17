#include <FlashIAP.h>
#include <Arduino_LSM9DS1.h>

const int N_STEPS  = 200; // number of samples in a 2 second sample
const int N_AXES   = 3; // the x, y and z axis
const int N_INPUT  = N_STEPS * N_AXES; // total number of inputs in all directions
const int N_OUTPUT = 3; // the possible outputs w, o and n
const char LABEL_CHARS[N_OUTPUT] = {'w', 'o', 'n'};

const unsigned long SAMPLE_INTERVAL_US = 10000; // 100 Hz sampling
const float QUANTIZE_SCALE = 32767.0f / 4.0f; // scale floats to int16
const float INPUT_SCALE    = 8192.0f;

// Layer 1 constants
const int C1_FILTERS = 8;
const int C1_WIDTH   = 5;
const int C1_LEN     = N_STEPS - C1_WIDTH + 1;
const int POOL1      = 4;
const int P1_LEN     = C1_LEN / POOL1;

// Layer 2 constants
const int C2_FILTERS = 16;
const int C2_WIDTH   = 5;
const int C2_LEN     = P1_LEN - C2_WIDTH + 1;
const int POOL2      = 4;
const int P2_LEN     = C2_LEN / POOL2;

// dense layer inputs
const int N_FLAT = P2_LEN * C2_FILTERS;

const float LEARNING_RATE = 0.005f;

// network struct
struct Network {
  float wc1[C1_FILTERS * C1_WIDTH * N_AXES];
  float bc1[C1_FILTERS];
  float wc2[C2_FILTERS * C2_WIDTH * C1_FILTERS];
  float bc2[C2_FILTERS];
  float wd[N_OUTPUT * N_FLAT];
  float bd[N_OUTPUT];
};
Network net;

// arrays for the netwok, inputs, outputs and derivatives
float input[N_INPUT];
float conv1Out[C1_LEN * C1_FILTERS];
float pool1Out[P1_LEN * C1_FILTERS];
int   pool1Win[P1_LEN * C1_FILTERS];
float conv2Out[C2_LEN * C2_FILTERS];
float pool2Out[N_FLAT];
int   pool2Win[N_FLAT];
float output[N_OUTPUT];

float dPool2[N_FLAT];
float dConv2[C2_LEN * C2_FILTERS];
float dPool1[P1_LEN * C1_FILTERS];
float dConv1[C1_LEN * C1_FILTERS];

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