// ---------- network size ----------
const int N_INPUT  = 600;   // 200 samples x 3 axes
const int N_HIDDEN = 16;
const int N_OUTPUT = 3;     // w, o, n

const char LABEL_CHARS[N_OUTPUT] = {'w', 'o', 'n'};

const float LEARNING_RATE = 0.01f;

// ---------- weights and biases ----------
float w1[N_HIDDEN * N_INPUT];    // layer 1: 16 x 600
float b1[N_HIDDEN];
float w2[N_OUTPUT * N_HIDDEN];   // layer 2: 3 x 16
float b2[N_OUTPUT];

// ---------- values computed during the forward pass ----------
float input[N_INPUT];
float hidden[N_HIDDEN];
float output[N_OUTPUT];

float dOutput[N_OUTPUT];   // error at each output

float dHidden[N_HIDDEN];   // error at each hidden neuron

// ---------- building blocks (from steps 2 and 3) ----------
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

void printArray(float v[], int n) {
  for (int i = 0; i < n; i++) {
    Serial.print(v[i], 4);
    Serial.print("  ");
  }
  Serial.println();
}

// ---------- NEW: random starting weights ----------
// a random float between -limit and +limit
float randomUniform(float limit) {
  float r = random(0, 1000001) / 1000000.0f;   // between 0 and 1
  return (r * 2.0f - 1.0f) * limit;             // between -limit and +limit
}

void initWeights() {
  float limit1 = sqrtf(6.0f / N_INPUT);    // about 0.1
  for (int i = 0; i < N_HIDDEN * N_INPUT; i++) {
    w1[i] = randomUniform(limit1);
  }
  for (int i = 0; i < N_HIDDEN; i++) {
    b1[i] = 0;
  }

  float limit2 = sqrtf(6.0f / N_HIDDEN);   // about 0.6
  for (int i = 0; i < N_OUTPUT * N_HIDDEN; i++) {
    w2[i] = randomUniform(limit2);
  }
  for (int i = 0; i < N_OUTPUT; i++) {
    b2[i] = 0;
  }
}

// ---------- NEW: the whole network, input -> probabilities ----------
void forward(float x[]) {
  dense(x, w1, b1, hidden, N_INPUT, N_HIDDEN);
  reluInPlace(hidden, N_HIDDEN);
  dense(hidden, w2, b2, output, N_HIDDEN, N_OUTPUT);
  softmax(output, N_OUTPUT);
}

// learn from one example. forward(x) must have been called just before!
void backward(float x[], int target) {
  // 1. error at the outputs (step 5a)
  outputError(output, target, dOutput);

  // 2. error at each hidden neuron (rules 2 and 3)
  //    uses w2 BEFORE we change it in part 3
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

  // 3. update layer 2 (rule 1: error x input it saw)
  for (int k = 0; k < N_OUTPUT; k++) {
    for (int j = 0; j < N_HIDDEN; j++) {
      w2[k * N_HIDDEN + j] -= LEARNING_RATE * dOutput[k] * hidden[j];
    }
    b2[k] -= LEARNING_RATE * dOutput[k];
  }

  // 4. update layer 1 (rule 1 again)
  for (int j = 0; j < N_HIDDEN; j++) {
    for (int i = 0; i < N_INPUT; i++) {
      w1[j * N_INPUT + i] -= LEARNING_RATE * dHidden[j] * x[i];
    }
    b1[j] -= LEARNING_RATE * dHidden[j];
  }
}

// ---------- NEW: index of the largest value ----------
int argmax(float v[], int n) {
  int best = 0;
  for (int i = 1; i < n; i++) {
    if (v[i] > v[best]) {
      best = i;
    }
  }
  return best;
}

// turn a label letter into an output index: w -> 0, o -> 1, n -> 2
int labelToIndex(char label) {
  for (int k = 0; k < N_OUTPUT; k++) {
    if (LABEL_CHARS[k] == label) {
      return k;
    }
  }
  return -1;   // unknown label
}

// cross-entropy loss: -log(probability of the correct class)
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


void setup() {
  Serial.begin(115200);
  while (!Serial) {
  }

  randomSeed(42);
  initWeights();

  Serial.print("First 5 weights of layer 1: ");
  printArray(w1, 5);

  // fake input: board lying flat and still (x=0, y=0, z=1 g) for all 200 samples
  for (int s = 0; s < 200; s++) {
    input[s * 3 + 0] = 0.0;
    input[s * 3 + 1] = 0.0;
    input[s * 3 + 2] = 1.0;
  }

  unsigned long start = micros();
  forward(input);
  unsigned long elapsed = micros() - start;

  Serial.print("Probabilities (w, o, n): ");
  printArray(output, N_OUTPUT);

  Serial.print("Prediction: ");
  Serial.println(LABEL_CHARS[argmax(output, N_OUTPUT)]);

  Serial.print("Forward pass took ");
  Serial.print(elapsed);
  Serial.println(" microseconds");

    // learning test: train on the SAME example 20 times
  int target = labelToIndex('n');

  for (int step = 0; step < 20; step++) {
    forward(input);
    float loss = crossEntropy(output, target);

    Serial.print("Step ");
    Serial.print(step);
    Serial.print("   loss: ");
    Serial.print(loss, 4);
    Serial.print("   p(n): ");
    Serial.println(output[target], 4);

    backward(input, target);
  }
  Serial.print("Probabilities (w, o, n): ");
  printArray(output, N_OUTPUT);

  Serial.print("Prediction: ");
  Serial.println(LABEL_CHARS[argmax(output, N_OUTPUT)]);
  
}

void loop() {
}