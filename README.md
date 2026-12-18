# Magic wand
By Hannes Granfelt and Albin Hane

This repository contains code to make an Arduino Nano 33 BLE work as a wand that recognises spells drawn in the air. It records the wands movements with the IMU and sends it through a small convolutional neural network (CNN) that is trained on-device. It can regognice three spells:

| Spell | Gesture | LED |
|-------|---------|-----|
| `w` | draw a W | red |
| `o` | draw a circle | cyan |
| `n` | no spell (any other movement) | white |

All neural network functions for the forward and backpropagation have been implemented in C++ without a machine learning library. The arduino can also save its trained weights to flash. The computer only sends recordings and collects results.

## Overview

1. **Recording.** The accelerometer is read 100 times a second for 2 seconds:
   200 samples × 3 axes (x, y, z) = 600 numbers.
2. **Centring.** The average of each axis is subtracted, which removes most of the
   effect of gravity, so the angle you hold the wand at matters less.
3. **The CNN** looks for short motion patterns anywhere in the 2 seconds and turns
   them into three probabilities: how sure it is of `w`, `o` and `n`.

<p align="center">
  <img src="images/cnn_overview.png" alt="The CNN" width="300">
</p>

| Layer | Settings | Output |
|-------|----------|--------|
| Input, centred | | 200 × 3 |
| Convolution 1 + ReLU | 8 filters, width 5 | 196 × 8 |
| Max pooling 1 | size 4 | 49 × 8 |
| Convolution 2 + ReLU | 16 filters, width 5 | 45 × 16 |
| Max pooling 2 | size 4 | 11 × 16 = 176 |
| Dense + softmax | 176 → 3 | 3 probabilities |

In total, the network contains 1,315 weights making up about 5KB of memory. The on-devise training works by sending one recording at a time. The error in the prediction is used to calculate

```math
\frac{\partial L}{\partial z_k} = p_k - y_k
```

which tells the network how to adjust its weights for a specific learning rate. The next derivative is calculated and passed to the previous layer (stochastic gradient descent, learning rate 0.005).

## Hardware and software

- Arduino Nano 33 BLE
- Arduino IDE with the **Arduino Mbed OS Nano Boards** core and the
  **Arduino_LSM9DS1** library
- Python 3 with `pyserial`:
  ```
  pip install pyserial
  ```

## Files

```
arduino/
  CNN_wand/                the Arduino sketch for the wand
    CNN_wand.ino             settings, arrays, setup() and loop()
    cnn.ino                  the neural network: layers, forward pass, backpropagation
    commands.ino             talking to the computer
    sensor.ino               LED, motion sensor, recording 2 seconds
    storage.ino              saving and loading the weights in flash
    live.ino                 live mode: finds spells by itself
  wand_data_collection/    sketch for recording gestures (used with logger.py)
    wand_data_collection.ino
python/                  Python scripts for the computer
  logger.py                record new gestures into data/
  train.py                 train the network on the board
  evaluate.py              test the trained network
  save_weights.py          save the trained weights in the board's flash
  send_one.py              quick test: train on one recording 10 times
  wand_common.py           shared settings and helpers
data/                    recordings, one file per person: recordings_<name>.csv
docs/                    documentation
images/                  diagrams for this README
```

Each line in a data file is one recording: the label followed by 600 numbers
(x, y, z for each of the 200 samples, stored as 16-bit integers where 8192 = 1 g).

## Getting started

1. Open `CNN_wand/CNN_wand.ino` in the Arduino IDE and upload it.
2. Set `PORT` in `scripts/wand_common.py` to your board's serial port
   (for example `COM9` on Windows).
3. Train, test and save, **without unplugging the board in between**
   (the trained weights only live in the board's memory until they are saved):
   ```
   python scripts/train.py
   python scripts/evaluate.py
   python scripts/save_weights.py
   ```
4. Try it: open the Serial Monitor (115200 baud) and send `g` to draw one spell,
   or `m` for live mode.

Uploading the sketch again erases the saved weights, so train again after every upload.

### Recording your own gestures

`logger.py` records new gestures into `data/recordings_<name>.csv`. It needs the `wand_data_collection.ino` script uploaded to the Arduino. Enter the name of the one recording and for each recording enter w, o or n, depending on what gesture is going to be done.


## Talking to the wand

The computer sends one letter (plus a recording for `t` and `e`), and the wand
answers with one line starting with `r,`. Lines starting with `#` are just messages.

| Send | What it does | The wand answers |
|------|--------------|------------------|
| `t,<label>,<600 values>` | learn from this recording | `r,<loss>,<correct 0/1>` |
| `e,<label>,<600 values>` | only guess, learn nothing | `r,<guess>,<p_w>,<p_o>,<p_n>` |
| `x` | start over with random weights | `r,reset` |
| `s` | save the weights in flash | `r,saved` |
| `g` | LED blinks blue 3 times, draw while it's green | `r,<guess>,<p_w>,<p_o>,<p_n>` |
| `m` | live mode, send any key to stop | `r,<guess>,<p_w>,<p_o>,<p_n>` for every spell, then `r,stopped` |

If a message arrives broken, the wand answers `r,error` and does nothing

## Live mode

In live mode (`m`) the wand keeps the last 2 seconds of motion and lets the
network guess four times a second. 

### Limitations
The wand is not perfect, it can miss a gesture or wrongly classify them. To reduce the number of wrongly classified guesses in live mode, a minimum of 90% confidence in the prediction has to be achieved, otherwise a neutral response will be given. After a gesture has been guessed by the wand, there is a 1.5 second delay before the wand can start recognicing a new gesture. This can ofcourse be changed in `live.ino`.