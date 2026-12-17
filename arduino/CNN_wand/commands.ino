/*
  What you can ask the wand to do
  -------------------------------

  t   Learn from this recording.
      The wand guesses, sees how wrong it was, and adjusts itself a little.
      It answers with how wrong it was (the loss) and whether it guessed right.

  e   Just guess this recording, without learning anything.
      It answers with its guess and how sure it is of w, o and n.

  x   Forget everything and start over with random weights.

  s   Save what it has learned, so it survives being unplugged.

  g   Try it yourself: the LED blinks blue three times, then you draw a
      spell while it's green. The wand guesses and shows the colour.

  m   Live mode: just draw spells whenever you like, the wand finds them
      by itself. Send any key to stop.

  What the wand answers
  ---------------------

  After t   r,<loss>,<1 if it guessed right, 0 if not>
  After e   r,<its guess>,<how sure of w>,<how sure of o>,<how sure of n>
  After x   r,reset
  After s   r,saved
  After g   r,<its guess>,<how sure of w>,<how sure of o>,<how sure of n>
  After m   the same as after g, once for every spell it finds,
            and r,stopped when you stop it

  If something went wrong, for example a recording arrived broken,
  the answer is r,error instead.
  Lines starting with "#" are just messages for you to read.
*/

const unsigned long READ_TIMEOUT_MS = 2000;

int readCharTimeout() {
  unsigned long start = millis();
  while (Serial.available() == 0) {
    if (millis() - start > READ_TIMEOUT_MS) {
      return -1;
    }
  }
  return Serial.read();
}

char readSample() {
  readCharTimeout();
  int label = readCharTimeout();
  readCharTimeout();

  int count = 0;
  long value = 0;
  bool negative = false;

  while (true) {
    int c = readCharTimeout();
    if (c == -1) {
      break;
    }

    if (c == '-') {
      negative = true;
    } else if (c >= '0' && c <= '9') {
      value = value * 10 + (c - '0');
    } else if (c == ',' || c == '\n') {
      if (count < N_INPUT) {
        input[count] = (negative ? -value : value) / INPUT_SCALE;
      }
      count++;
      value = 0;
      negative = false;

      if (c == '\n') {
        break;
      }
    }
  }

  if (count != N_INPUT) {
    Serial.print("# expected 600 values, got ");
    Serial.println(count);
    return 0;
  }
  return label;
}

void printGuess(int guess) {
  Serial.print("r,");
  Serial.print(LABEL_CHARS[guess]);
  for (int k = 0; k < N_OUTPUT; k++) {
    Serial.print(",");
    Serial.print(output[k], 4);
  }
  Serial.println();
}

void handleCommand(char cmd) {
  if (cmd == 't' || cmd == 'e') {
    int target = labelToIndex(readSample());
    if (target < 0) {
      Serial.println("r,error");
      return;
    }

    forward();
    int guess = argmax(output, N_OUTPUT);

    if (cmd == 'e') {
      printGuess(guess);
    } else {
      float loss = -logf(output[target] + 1e-7f);
      backward(target);
      Serial.print("r,");
      Serial.print(loss, 4);
      Serial.print(",");
      Serial.println(guess == target ? 1 : 0);
    }
  } else if (cmd == 'x') {
    initWeights();
    Serial.println("r,reset");
  } else if (cmd == 's') {
    Serial.println(saveWeights() ? "r,saved" : "r,error");
  } else if ((cmd == 'g' || cmd == 'm') && !imuReady) {
    Serial.println("r,error");
  } else if (cmd == 'g') {
    countdown();
    recordWindow();
    forward();
    int guess = argmax(output, N_OUTPUT);
    printGuess(guess);
    showGuess(guess);
  } else if (cmd == 'm') {
    runLive();
  }
}