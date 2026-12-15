"""Shared settings and helpers for train.py and evaluate.py.

Both scripts import this file, so they always use the same port, the same
way of talking to the board, and exactly the same train/validation/test split.
"""
import math
import random
import time
from pathlib import Path

import serial

# ---------- settings ----------
PORT = "/dev/cu.usbmodem21201"   # check Device Manager if the port has changed
DATA_DIR = Path(__file__).parent.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed_data"
LABELS = ["w", "o", "n"]          # same order as LABEL_CHARS on the board

# How the data is split. The fixed seed gives the same split every time.
SPLIT_SEED = 1
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Sending settings (to work around lost characters on the USB connection)
PAUSE_BEFORE_SEND = 0.02   # seconds to wait before sending each recording
SEND_IN_PIECES = True     # True = send 64 bytes at a time with tiny pauses
RETRIES = 3                # how many times to resend a recording that arrived broken


# ---------- loading and splitting the data ----------
def load_recordings():
    """Return a list of (person, line) for every valid recording in data/."""
    recordings = []
    for file in sorted(DATA_DIR.glob("recordings_*.csv")):
        person = file.stem.replace("recordings_", "")
        with open(file) as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                values = line.split(",")
                if len(values) != 601 or values[0] not in LABELS:
                    print(f"Skipping bad line {line_number} in {file.name}: "
                          f"{len(values)} values, starts with {values[0]!r}")
                    continue
                recordings.append((person, line))
    return recordings


def split_recordings(recordings):
    """Split into (train, validation, test). Always the same split."""
    rng = random.Random(SPLIT_SEED)   # own random generator, only for the split
    shuffled = list(recordings)       # copy, so the original list is untouched
    rng.shuffle(shuffled)

    n_test = int(len(shuffled) * TEST_FRACTION)
    n_val = int(len(shuffled) * VAL_FRACTION)
    test_set = shuffled[:n_test]
    val_set = shuffled[n_test:n_test + n_val]
    train_set = shuffled[n_test + n_val:]
    return train_set, val_set, test_set


def load_processed_data():
    """Load the saved split. Only train.csv contains augmented recordings."""
    datasets = []
    for name in ("train", "validation", "test"):
        path = PROCESSED_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run python python/data_augmentation.py first."
            )
        recordings = []
        with path.open() as file:
            for line_number, row in enumerate(file, start=1):
                person, separator, line = row.strip().partition(",")
                values = line.split(",")
                if not separator or not person or len(values) != 601 or values[0] not in LABELS:
                    raise ValueError(f"Invalid recording in {path}, line {line_number}")
                recordings.append((person, line))
        if not recordings:
            raise ValueError(f"No recordings in {path}. Check the original data.")
        datasets.append(recordings)
    return tuple(datasets)


# ---------- talking to the board ----------
def open_board():
    """Open the connection. Reading and sending both give up after 5 s."""
    return serial.Serial(PORT, 115200, timeout=5, write_timeout=5)


def wait_for_reply(ser, show_messages=True):
    """Read lines until one starts with 'r,' and return it.

    Other lines from the board (starting with '#') are printed if
    show_messages is True. Gives up if the board has said nothing for
    15 seconds (3 x 5 s timeout).
    """
    empty_reads = 0
    while True:
        reply = ser.readline().decode(errors="replace").strip()
        if reply.startswith("r,"):
            return reply
        if reply:
            if show_messages:
                print()
                print("  board:", reply)
        else:
            empty_reads += 1
            if empty_reads >= 3:
                raise RuntimeError("The board has not answered for 15 seconds.")


def send_line(ser, text):
    """Send one line to the board, all at once or in 64-byte pieces."""
    # This can be changed to 32 instead of 64 in debugging
    data = text.encode()
    if SEND_IN_PIECES:
        for i in range(0, len(data), 64):
            ser.write(data[i:i + 64])
            time.sleep(0.002)
    else:
        ser.write(data)


def send_recording(ser, command, line):
    """Send one recording with command 't' (train) or 'e' (evaluate).

    If it arrives broken, the board answers 'r,error' and did nothing,
    so we simply send it again (up to RETRIES times). Each resend is shown
    as a small 'r' on screen.
    Returns the reply split into parts, or None if every try failed.
    """
    for attempt in range(RETRIES):
        time.sleep(PAUSE_BEFORE_SEND)
        send_line(ser, command + "," + line + "\n")
        reply = wait_for_reply(ser, show_messages=True)
        if reply != "r,error":
            return reply.split(",")
        print("r", end="", flush=True)
    return None


def reset_board(ser):
    """Give the network fresh random weights."""
    ser.write(b"x\n")
    wait_for_reply(ser)


def save_to_flash(ser):
    """Ask the board to save its current weights in flash. True if it worked."""
    ser.write(b"s\n")
    return wait_for_reply(ser) == "r,saved"


# ---------- evaluating ----------
def evaluate(ser, recordings):
    """Let the board guess every recording, without learning.

    Returns a list of (person, true_label, guess, [p_w, p_o, p_n]).
    """
    results = []
    for person, line in recordings:
        parts = send_recording(ser, "e", line)     # ["r", guess, p_w, p_o, p_n]
        if parts is None:
            print(f"  Could not evaluate a recording from {person}, skipping it")
            continue
        guess = parts[1]
        probabilities = [float(p) for p in parts[2:5]]
        results.append((person, line[0], guess, probabilities))
    return results


def accuracy_and_loss(results):
    """Fraction of correct guesses, and the average cross-entropy loss."""
    if not results:
        return 0.0, 0.0
    n_correct = 0
    total_loss = 0.0
    for person, true_label, guess, probabilities in results:
        if guess == true_label:
            n_correct += 1
        p_true = probabilities[LABELS.index(true_label)]
        total_loss += -math.log(max(p_true, 1e-7))
    return n_correct / len(results), total_loss / len(results)


def print_report(name, results):
    """Print accuracy, loss, a confusion matrix and accuracy per person."""
    print()
    print(f"===== {name}: {len(results)} recordings =====")
    if not results:
        return

    accuracy, loss = accuracy_and_loss(results)
    print(f"Accuracy {accuracy:.1%}   loss {loss:.4f}")

    # confusion matrix: one row per true label, one column per guess
    print()
    print("Confusion matrix (rows = true spell, columns = guess):")
    print("        " + "".join(f"{label:>6}" for label in LABELS))
    for true_label in LABELS:
        counts = []
        for guess in LABELS:
            count = sum(1 for r in results if r[1] == true_label and r[2] == guess)
            counts.append(count)
        print(f"  {true_label:>4}  " + "".join(f"{c:>6}" for c in counts))

    # accuracy per person
    print()
    print("Accuracy per person:")
    for person in sorted({r[0] for r in results}):
        theirs = [r for r in results if r[0] == person]
        n_correct = sum(1 for r in theirs if r[1] == r[2])
        print(f"  {person:<10} {n_correct}/{len(theirs)}  ({n_correct / len(theirs):.0%})")
