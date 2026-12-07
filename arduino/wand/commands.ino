/*
  commands.ino - talking to the computer

  Commands (one line each, ending with '\n'):
    t,<label>,<600 values>   train on this recording
    e,<label>,<600 values>   evaluate: only guess, don't learn
    x                        reset the network to random weights
    s                        save the weights to flash
    l                        load the weights from flash
    g                        record one gesture and guess it (test)

  The board answers every command with one line starting with "r,":
    after t:  r,<loss>,<correct 0/1>
    after e:  r,<guess>,<p_w>,<p_o>,<p_n>
    after x:  r,reset
    broken message:  r,error
  Lines starting with '#' are just messages.
*/

// only used in this tab
const unsigned long READ_TIMEOUT_MS = 2000;

// ============================================================
// Reading a recording from the computer
// ============================================================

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

// ============================================================
// Answers
// ============================================================

// print "r,<guess>,<p_w>,<p_o>,<p_n>" for the probabilities in output[]
void printGuess(int guess) {
  Serial.print("r,");
  Serial.print(LABEL_CHARS[guess]);
  for (int k = 0; k < N_OUTPUT; k++) {
    Serial.print(",");
    Serial.print(output[k], 4);
  }
  Serial.println();
}

// 't': learn from the recording in input[]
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

// 'e': only guess, don't learn
void evaluateSample() {
  forward(input);
  printGuess(argmax(output, N_OUTPUT));
}

// ============================================================
// Handling one command
// ============================================================
void handleCommand(char cmd) {
  if (cmd == 't') {
    char label = readSample();
    if (label == 0) {
      Serial.println("r,error");
    } else {
      trainOnSample(label);
    }
  } else if (cmd == 'e') {
    char label = readSample();
    if (label == 0) {
      Serial.println("r,error");
    } else {
      evaluateSample();
    }
  } else if (cmd == 'x') {
    initWeights();
    Serial.println("r,reset");
  } else if (cmd == 's') {
    Serial.println(saveWeights() ? "r,saved" : "r,error");
  } else if (cmd == 'l') {
    Serial.println(loadWeights() ? "r,loaded" : "r,error");
  } else if (cmd == 'g') {
    // test: countdown, record one window, guess, show the colour
    if (!imuReady) {
      Serial.println("r,error");
    } else {
      countdown();
      recordWindow();
      forward(input);
      int guess = argmax(output, N_OUTPUT);
      printGuess(guess);
      showGuess(guess);
    }
  }
  
  // anything else (stray '\n' etc.) is ignored
}