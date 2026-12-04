/*
  Magic wand - on-device training
  Board: Arduino Nano 33 BLE

  Network: 600 inputs -> 16 hidden (ReLU) -> 3 outputs (softmax)
  Classes: w = W spell, o = O spell, n = no spell

  Commands from the computer (one line each, ending with '\n'):
    t,<label>,<600 values>   train on this recording
    e,<label>,<600 values>   evaluate: only guess, don't learn
    x                        reset the network to random weights

  The board answers every command with one line starting with "r,":
    after t:  r,<loss>,<correct 0/1>
    after e:  r,<guess>,<p_w>,<p_o>,<p_n>
    after x:  r,reset
    broken message (wrong number of values, timeout):  r,error
  Lines starting with '#' are just messages.

  RGB LED: blue = receiving a recording, green = training/evaluating,
           off = waiting for the next command
*/

// ============================================================
// Settings
// ============================================================
const int N_INPUT  = 600;   // 200 samples x 3 axes
const int N_HIDDEN = 16;
const int N_OUTPUT = 3;

const char LABEL_CHARS[N_OUTPUT] = {'w', 'o', 'n'};

const float LEARNING_RATE = 0.001f;
const float INPUT_SCALE   = 8192.0f;   // int16 -> g

// ============================================================
// Memory: weights, biases and values used during forward/backward
// ============================================================
float w1[N_HIDDEN * N_INPUT];    // layer 1: 16 x 600 (flat, row = neuron)
float b1[N_HIDDEN];
float w2[N_OUTPUT * N_HIDDEN];   // layer 2: 3 x 16
float b2[N_OUTPUT];

float input[N_INPUT];
float hidden[N_HIDDEN];          // after ReLU
float output[N_OUTPUT];          // probabilities after softmax

float dOutput[N_OUTPUT];         // error at each output
float dHidden[N_HIDDEN];         // error at each hidden neuron

// ============================================================
// Building blocks
// ============================================================

// out = W * x + b
void dense(float x[], float w[], float b[], float out[], int nIn, int nOut) {
  for (int o = 0; o < nOut; o++) {
    float sum = b[o];
    for (int i = 0; i < nIn; i++) {
      sum += w[o * nIn + i] * x[i];
    }
    out[o] = sum;
  }
}

void reluInPlace(float v[], int n) {
  for (int i = 0; i < n; i++) {
    if (v[i] < 0) {
      v[i] = 0;
    }
  }
}

// safe softmax: subtract the largest value first to avoid overflow
void softmax(float v[], int n) {
  float maxVal = v[0];
  for (int i = 1; i < n; i++) {
    if (v[i] > maxVal) {
      maxVal = v[i];
    }
  }
  float sum = 0;
  for (int i = 0; i < n; i++) {
    v[i] = expf(v[i] - maxVal);
    sum += v[i];
  }
  for (int i = 0; i < n; i++) {
    v[i] = v[i] / sum;
  }
}

int argmax(float v[], int n) {
  int best = 0;
  for (int i = 1; i < n; i++) {
    if (v[i] > v[best]) {
      best = i;
    }
  }
  return best;
}

// w -> 0, o -> 1, n -> 2, anything else -> -1
int labelToIndex(char label) {
  for (int k = 0; k < N_OUTPUT; k++) {
    if (LABEL_CHARS[k] == label) {
      return k;
    }
  }
  return -1;
}

// ============================================================
// Initialization
// ============================================================

// random float between -limit and +limit
float randomUniform(float limit) {
  float r = random(0, 1000001) / 1000000.0f;
  return (r * 2.0f - 1.0f) * limit;
}

// He initialization: weights small enough that sums stay around 1
void initWeights() {
  float limit1 = sqrtf(6.0f / N_INPUT);
  for (int i = 0; i < N_HIDDEN * N_INPUT; i++) {
    w1[i] = randomUniform(limit1);
  }
  for (int i = 0; i < N_HIDDEN; i++) {
    b1[i] = 0;
  }

  float limit2 = sqrtf(6.0f / N_HIDDEN);
  for (int i = 0; i < N_OUTPUT * N_HIDDEN; i++) {
    w2[i] = randomUniform(limit2);
  }
  for (int i = 0; i < N_OUTPUT; i++) {
    b2[i] = 0;
  }
}

// ============================================================
// Forward pass, loss and backpropagation
// ============================================================

// input -> probabilities in output[]
void forward(float x[]) {
  dense(x, w1, b1, hidden, N_INPUT, N_HIDDEN);
  reluInPlace(hidden, N_HIDDEN);
  dense(hidden, w2, b2, output, N_HIDDEN, N_OUTPUT);
  softmax(output, N_OUTPUT);
}

// cross-entropy: -log(probability of the correct class)
float crossEntropy(float p[], int target) {
  return -logf(p[target] + 1e-7f);
}

// error at each output: p - (1 for the correct class, 0 otherwise)
void outputError(float p[], int target, float d[]) {
  for (int k = 0; k < N_OUTPUT; k++) {
    d[k] = p[k];
  }
  d[target] -= 1.0f;
}

// learn from one example. forward(x) must have been called just before!
void backward(float x[], int target) {
  // 1. error at the outputs
  outputError(output, target, dOutput);

  // 2. error at each hidden neuron (uses w2 BEFORE it is changed below)
  for (int j = 0; j < N_HIDDEN; j++) {
    float sum = 0;
    for (int k = 0; k < N_OUTPUT; k++) {
      sum += w2[k * N_HIDDEN + j] * dOutput[k];
    }
    if (hidden[j] > 0) {
      dHidden[j] = sum;
    } else {
      dHidden[j] = 0;   // neuron was off: no blame
    }
  }

  // 3. update layer 2: change = learning rate x error x input it saw
  for (int k = 0; k < N_OUTPUT; k++) {
    for (int j = 0; j < N_HIDDEN; j++) {
      w2[k * N_HIDDEN + j] -= LEARNING_RATE * dOutput[k] * hidden[j];
    }
    b2[k] -= LEARNING_RATE * dOutput[k];
  }

  // 4. update layer 1
  for (int j = 0; j < N_HIDDEN; j++) {
    for (int i = 0; i < N_INPUT; i++) {
      w1[j * N_INPUT + i] -= LEARNING_RATE * dHidden[j] * x[i];
    }
    b1[j] -= LEARNING_RATE * dHidden[j];
  }
}

// ============================================================
// Talking to the computer
// ============================================================

const unsigned long READ_TIMEOUT_MS = 2000;

// wait for a character, but give up after READ_TIMEOUT_MS.
// returns the character, or -1 if nothing arrived in time
int readCharTimeout() {
  unsigned long start = millis();
  while (Serial.available() == 0) {
    if (millis() - start > READ_TIMEOUT_MS) {
      return -1;
    }
  }
  return Serial.read();
}

// read ",label,v0,v1,...,v599\n" into input[], one character at a time.
// returns the label, or 0 if the message was broken
char readSample() {
  readCharTimeout();               // the comma after the command
  int label = readCharTimeout();
  readCharTimeout();               // the comma after the label

  int count = 0;                   // how many numbers we have read
  long value = 0;                  // the number being built, digit by digit
  bool negative = false;

  while (true) {
    int c = readCharTimeout();

    if (c == -1) {
      Serial.print("# timeout after ");
      Serial.print(count);
      Serial.println(" values");
      return 0;
    }

    if (c == '-') {
      negative = true;
    } else if (c >= '0' && c <= '9') {
      value = value * 10 + (c - '0');      // e.g. "38" then '6' -> 386
    } else if (c == ',' || c == '\n') {
      // a number just ended: store it
      if (count < N_INPUT) {
        if (negative) {
          value = -value;
        }
        input[count] = value / INPUT_SCALE;
      }
      count++;
      value = 0;
      negative = false;

      if (c == '\n') {
        break;                             // end of the message
      }
    }
    // anything else (like '\r') is ignored
  }

  if (count != N_INPUT) {
    Serial.print("# expected 600 values, got ");
    Serial.println(count);
    return 0;
  }
  return (char) label;
}

// command 't': learn from the recording in input[]
void trainOnSample(char label) {
  int target = labelToIndex(label);
  if (target < 0) {
    Serial.println("# unknown label");
    Serial.println("r,error");
    return;
  }

  forward(input);
  float loss = crossEntropy(output, target);
  int correct = (argmax(output, N_OUTPUT) == target) ? 1 : 0;
  backward(input, target);

  Serial.print("r,");
  Serial.print(loss, 4);
  Serial.print(",");
  Serial.println(correct);
}

// command 'e': only guess, don't learn
void evaluateSample() {
  forward(input);
  int guess = argmax(output, N_OUTPUT);

  Serial.print("r,");
  Serial.print(LABEL_CHARS[guess]);
  for (int k = 0; k < N_OUTPUT; k++) {
    Serial.print(",");
    Serial.print(output[k], 4);
  }
  Serial.println();
}

// ============================================================
// RGB LED (active LOW: LOW = on, HIGH = off)
// ============================================================
void setLed(bool red, bool green, bool blue) {
  digitalWrite(LEDR, red   ? LOW : HIGH);
  digitalWrite(LEDG, green ? LOW : HIGH);
  digitalWrite(LEDB, blue  ? LOW : HIGH);
}

// ============================================================
// setup() and loop()
// ============================================================
void setup() {
  Serial.begin(115200);
  while (!Serial) {
  }

  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setLed(false, false, false);

  randomSeed(42);   // same "random" start every time: easier to debug
  initWeights();
  Serial.println("# Ready to train");
}

void loop() {
  if (Serial.available() > 0) {
    char cmd = Serial.read();

    if (cmd == 't') {
      setLed(false, false, true);          // blue: receiving
      char label = readSample();
      setLed(false, true, false);          // green: training
      if (label == 0) {
        Serial.println("r,error");
      } else {
        trainOnSample(label);
      }
      setLed(false, false, false);         // off: waiting
    } else if (cmd == 'e') {
      setLed(false, false, true);
      char label = readSample();
      setLed(false, true, false);
      if (label == 0) {
        Serial.println("r,error");
      } else {
        evaluateSample();
      }
      setLed(false, false, false);
    } else if (cmd == 'x') {
      initWeights();
      Serial.println("r,reset");
    }
    // anything else (stray '\n' etc.) is ignored
  }
}