// Calculate index in the layer at a given step and channel 
int at(int step, int channel, int nChannels) {
  return step * nChannels + channel;
}

// finds where a specific filter weight is stored at a given step, channel and filter
int filterAt(int filter, int step, int channel, int width, int nChannels) {
  return (filter * width + step) * nChannels + channel;
}

// removes the average to try and remove gravity from the data
void centreInput() {
  for (int axis = 0; axis < N_AXES; axis++) {
    float sum = 0;
    for (int step = 0; step < N_STEPS; step++) {
      sum += input[at(step, axis, N_AXES)];
    }
    float average = sum / N_STEPS;

    for (int step = 0; step < N_STEPS; step++) {
      input[at(step, axis, N_AXES)] -= average;
    }
  }
}

// Convolutional layer. 
// Finds the matching weight and input and multiplies them. 
// Returns the sum for each position, filter.
void conv(float in[], int inLen, int inChannels,
          float w[], float b[], int nFilters, int width,
          float out[]) {
  int outLen = inLen - width + 1;

  for (int pos = 0; pos < outLen; pos++) {
    for (int f = 0; f < nFilters; f++) {
      float sum = b[f];
      for (int s = 0; s < width; s++) {
        for (int c = 0; c < inChannels; c++) {
          sum += w[filterAt(f, s, c, width, inChannels)] * in[at(pos + s, c, inChannels)];
        }
      }
      out[at(pos, f, nFilters)] = sum;
    }
  }
}

// Relu function. All negative values become 0
void relu(float v[], int n) {
  for (int i = 0; i < n; i++) {
    if (v[i] < 0) {
      v[i] = 0;
    }
  }
}

// 
void maxPool(float in[], int inLen, int nChannels, int size,
             float out[], int winner[]) {
  int outLen = inLen / size;

  for (int p = 0; p < outLen; p++) {
    for (int c = 0; c < nChannels; c++) {
      int best = at(p * size, c, nChannels);
      for (int s = 1; s < size; s++) {
        int index = at(p * size + s, c, nChannels);
        if (in[index] > in[best]) {
          best = index;
        }
      }
      out[at(p, c, nChannels)] = in[best];
      winner[at(p, c, nChannels)] = best;
    }
  }
}

// output connected layer
void dense(float x[], float w[], float b[], float out[], int nIn, int nOut) {
  for (int o = 0; o < nOut; o++) {
    float sum = b[o];
    for (int i = 0; i < nIn; i++) {
      sum += w[o * nIn + i] * x[i];
    }
    out[o] = sum;
  }
}

// smart softmax function, removes max value from all inputs.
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

// argmax function
int argmax(float v[], int n) {
  int best = 0;
  for (int i = 1; i < n; i++) {
    if (v[i] > v[best]) {
      best = i;
    }
  }
  return best;
}

// converts char (the label) to a number
int labelToIndex(char label) {
  for (int k = 0; k < N_OUTPUT; k++) {
    if (LABEL_CHARS[k] == label) {
      return k;
    }
  }
  return -1;
}

// how much should the weights and biases be updated
// remembers dIn 
void denseBackward(float x[], float w[], float b[], int nIn, int nOut,
                   float dOut[], float dIn[]) {
  for (int i = 0; i < nIn; i++) {
    dIn[i] = 0;
    for (int o = 0; o < nOut; o++) {
      dIn[i] += w[o * nIn + i] * dOut[o];
    }
  }

  for (int o = 0; o < nOut; o++) {
    for (int i = 0; i < nIn; i++) {
      w[o * nIn + i] -= LEARNING_RATE * dOut[o] * x[i];
    }
    b[o] -= LEARNING_RATE * dOut[o];
  }
}

// blame the winner only
void maxPoolBackward(float dOut[], int winner[], int outSize, float dIn[], int inSize) {
  for (int i = 0; i < inSize; i++) {
    dIn[i] = 0;
  }
  for (int i = 0; i < outSize; i++) {
    dIn[winner[i]] += dOut[i];
  }
}

// negative values get 0 error
void reluBackward(float values[], float d[], int n) {
  for (int i = 0; i < n; i++) {
    if (values[i] <= 0) {
      d[i] = 0;
    }
  }
}

// first calculates dIn, then updates the weights using dOut
void convBackward(float in[], int inLen, int inChannels,
                  float w[], float b[], int nFilters, int width,
                  float dOut[], float dIn[]) {
  int outLen = inLen - width + 1;

  if (dIn != NULL) {
    for (int i = 0; i < inLen * inChannels; i++) {
      dIn[i] = 0;
    }
    for (int pos = 0; pos < outLen; pos++) {
      for (int f = 0; f < nFilters; f++) {
        for (int s = 0; s < width; s++) {
          for (int c = 0; c < inChannels; c++) {
            dIn[at(pos + s, c, inChannels)] +=
                w[filterAt(f, s, c, width, inChannels)] * dOut[at(pos, f, nFilters)];
          }
        }
      }
    }
  }

  for (int pos = 0; pos < outLen; pos++) {
    for (int f = 0; f < nFilters; f++) {
      float error = dOut[at(pos, f, nFilters)];
      if (error == 0) {
        continue;
      }
      for (int s = 0; s < width; s++) {
        for (int c = 0; c < inChannels; c++) {
          w[filterAt(f, s, c, width, inChannels)] -=
              LEARNING_RATE * error * in[at(pos + s, c, inChannels)];
        }
      }
      b[f] -= LEARNING_RATE * error;
    }
  }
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
  initLayer(net.wc1, C1_FILTERS * C1_WIDTH * N_AXES, net.bc1, C1_FILTERS, C1_WIDTH * N_AXES);
  initLayer(net.wc2, C2_FILTERS * C2_WIDTH * C1_FILTERS, net.bc2, C2_FILTERS, C2_WIDTH * C1_FILTERS);
  initLayer(net.wd, N_OUTPUT * N_FLAT, net.bd, N_OUTPUT, N_FLAT);
}

void forward() {
  centreInput();

  conv(input, N_STEPS, N_AXES, net.wc1, net.bc1, C1_FILTERS, C1_WIDTH, conv1Out);
  relu(conv1Out, C1_LEN * C1_FILTERS);
  maxPool(conv1Out, C1_LEN, C1_FILTERS, POOL1, pool1Out, pool1Win);

  conv(pool1Out, P1_LEN, C1_FILTERS, net.wc2, net.bc2, C2_FILTERS, C2_WIDTH, conv2Out);
  relu(conv2Out, C2_LEN * C2_FILTERS);
  maxPool(conv2Out, C2_LEN, C2_FILTERS, POOL2, pool2Out, pool2Win);

  dense(pool2Out, net.wd, net.bd, output, N_FLAT, N_OUTPUT);
  softmax(output, N_OUTPUT);
}

void backward(int target) {
  float dOutput[N_OUTPUT];
  for (int k = 0; k < N_OUTPUT; k++) {
    dOutput[k] = output[k];
  }
  dOutput[target] -= 1.0f;  // remove 1 from the correct answere

  denseBackward(pool2Out, net.wd, net.bd, N_FLAT, N_OUTPUT, dOutput, dPool2);

  maxPoolBackward(dPool2, pool2Win, N_FLAT, dConv2, C2_LEN * C2_FILTERS);
  reluBackward(conv2Out, dConv2, C2_LEN * C2_FILTERS);
  convBackward(pool1Out, P1_LEN, C1_FILTERS, net.wc2, net.bc2, C2_FILTERS, C2_WIDTH,
               dConv2, dPool1);

  maxPoolBackward(dPool1, pool1Win, P1_LEN * C1_FILTERS, dConv1, C1_LEN * C1_FILTERS);
  reluBackward(conv1Out, dConv1, C1_LEN * C1_FILTERS);
  convBackward(input, N_STEPS, N_AXES, net.wc1, net.bc1, C1_FILTERS, C1_WIDTH,
               dConv1, NULL);
}