void dense(float x[], float w[], float b[], float out[], int nIn, int nOut) {
  for (int o = 0; o < nOut; o++) {
    float sum = b[o];
    for (int i = 0; i < nIn; i++) {
      sum += w[o * nIn + i] * x[i];
    }
    out[o] = sum;
  }
}

void relu(float v[], int n) {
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
    v[i] /= sum;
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

int labelToIndex(char label) {
  for (int k = 0; k < N_OUTPUT; k++) {
    if (LABEL_CHARS[k] == label) {
      return k;
    }
  }
  return -1;
}

float randomUniform(float limit) {
  float r = random(0, 1000001) / 1000000.0f;
  return (r * 2.0f - 1.0f) * limit;
}

void initLayer(float w[], int nWeights, float b[], int nBiases, int nInputs) {
  float limit = sqrtf(6.0f / nInputs);
  for (int i = 0; i < nWeights; i++) {
    w[i] = randomUniform(limit);
  }
  for (int i = 0; i < nBiases; i++) {
    b[i] = 0;
  }
}

void initWeights() {
  initLayer(net.w1, N_HIDDEN * N_INPUT, net.b1, N_HIDDEN, N_INPUT);
  initLayer(net.w2, N_OUTPUT * N_HIDDEN, net.b2, N_OUTPUT, N_HIDDEN);
}

void forward() {
  dense(input, net.w1, net.b1, hidden, N_INPUT, N_HIDDEN);
  relu(hidden, N_HIDDEN);
  dense(hidden, net.w2, net.b2, output, N_HIDDEN, N_OUTPUT);
  softmax(output, N_OUTPUT);
}

void backward(int target) {
  float dOutput[N_OUTPUT];
  for (int k = 0; k < N_OUTPUT; k++) {
    dOutput[k] = output[k];
  }
  dOutput[target] -= 1.0f;

  float dHidden[N_HIDDEN];
  for (int j = 0; j < N_HIDDEN; j++) {
    dHidden[j] = 0;
    if (hidden[j] > 0) {
      for (int k = 0; k < N_OUTPUT; k++) {
        dHidden[j] += net.w2[k * N_HIDDEN + j] * dOutput[k];
      }
    }
  }

  for (int k = 0; k < N_OUTPUT; k++) {
    for (int j = 0; j < N_HIDDEN; j++) {
      net.w2[k * N_HIDDEN + j] -= LEARNING_RATE * dOutput[k] * hidden[j];
    }
    net.b2[k] -= LEARNING_RATE * dOutput[k];
  }

  for (int j = 0; j < N_HIDDEN; j++) {
    for (int i = 0; i < N_INPUT; i++) {
      net.w1[j * N_INPUT + i] -= LEARNING_RATE * dHidden[j] * input[i];
    }
    net.b1[j] -= LEARNING_RATE * dHidden[j];
  }
}