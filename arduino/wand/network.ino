/*
  network.ino - the neural network
  600 inputs -> 16 hidden (ReLU) -> 3 outputs (softmax)
  Uses the arrays and settings from wand.ino.
*/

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
// Starting weights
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