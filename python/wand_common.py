import math
import random
import time
from collections import Counter
from pathlib import Path

import serial

PORT = "COM9"
DATA_DIR = Path(__file__).parent.parent / "data"
LABELS = ["w", "o", "n"]

SPLIT_SEED = 1
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RETRIES = 3


def load_recordings():
    recordings = []
    for file in sorted(DATA_DIR.glob("recordings_*.csv")):
        person = file.stem.replace("recordings_", "")
        for line in file.read_text().splitlines():
            line = line.strip()
            values = line.split(",")
            if len(values) == 601 and values[0] in LABELS:
                recordings.append((person, line))
            elif line:
                print(f"Skipping a bad line in {file.name}")
    return recordings


def split_recordings(recordings):
    shuffled = list(recordings)
    random.Random(SPLIT_SEED).shuffle(shuffled)

    n_test = int(len(shuffled) * TEST_FRACTION)
    n_val = int(len(shuffled) * VAL_FRACTION)
    test_set = shuffled[:n_test]
    val_set = shuffled[n_test:n_test + n_val]
    train_set = shuffled[n_test + n_val:]
    return train_set, val_set, test_set


def open_board():
    return serial.Serial(PORT, 115200, timeout=15)


def wait_for_reply(ser):
    while True:
        line = ser.readline().decode(errors="replace").strip()
        if line == "":
            raise RuntimeError("The board has not answered for 15 seconds.")
        if line.startswith("r,"):
            return line
        print("  board:", line)


def send_command(ser, letter):
    ser.write(letter.encode())
    return wait_for_reply(ser)


def send_recording(ser, command, line):
    message = (command + "," + line + "\n").encode()

    for attempt in range(RETRIES):
        time.sleep(0.02)
        for i in range(0, len(message), 64):
            ser.write(message[i:i + 64])
            time.sleep(0.002)

        reply = wait_for_reply(ser)
        if reply != "r,error":
            return reply.split(",")

    raise RuntimeError(f"The board could not read a recording, even after {RETRIES} tries.")


def evaluate(ser, recordings):
    results = []
    for person, line in recordings:
        reply = send_recording(ser, "e", line)
        true_label = line[0]
        guess = reply[1]
        p_true = float(reply[2 + LABELS.index(true_label)])
        results.append((person, true_label, guess, p_true))
    return results


def accuracy_and_loss(results):
    n_correct = 0
    total_loss = 0.0
    for person, true_label, guess, p_true in results:
        if guess == true_label:
            n_correct += 1
        total_loss += -math.log(max(p_true, 1e-7))
    return n_correct / len(results), total_loss / len(results)


def print_report(name, results):
    accuracy, loss = accuracy_and_loss(results)
    print()
    print(f"===== {name}: {len(results)} recordings =====")
    print(f"Accuracy {accuracy:.1%}   loss {loss:.4f}")

    confusion = Counter()
    total = Counter()
    correct = Counter()
    for person, true_label, guess, p_true in results:
        confusion[(true_label, guess)] += 1
        total[person] += 1
        if guess == true_label:
            correct[person] += 1

    print()
    print("Confusion matrix (rows = true spell, columns = guess):")
    print("      " + "".join(f"{guess:>6}" for guess in LABELS))
    for true_label in LABELS:
        counts = "".join(f"{confusion[(true_label, guess)]:>6}" for guess in LABELS)
        print(f"  {true_label:>2}  {counts}")

    print()
    print("Accuracy per person:")
    for person in sorted(total):
        print(f"  {person:<10} {correct[person]}/{total[person]}  "
              f"({correct[person] / total[person]:.0%})")