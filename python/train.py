"""Train the network on the board with all recordings in data/.

20% of the recordings are kept aside (never trained on) for testing later.
The board answers each recording with "r,<loss>,<correct>", or "r,error"
if the message arrived broken. Errors are counted and shown as 'E'.
"""
import random
import time
from collections import Counter
from pathlib import Path

import serial

PORT = "COM9"          # check Device Manager if the port has changed
EPOCHS = 10
TEST_FRACTION = 0.2    # 20% of the recordings are kept aside for testing
DATA_DIR = Path(__file__).parent.parent / "data"

# Sending settings (to work around freezes). Change one at a time!
PAUSE_BEFORE_SEND = 0.02   # seconds to wait before sending each recording
SEND_IN_PIECES = True     # True = send 64 bytes at a time with tiny pauses


def wait_for_reply(ser):
    """Read lines until one starts with 'r,' and return it.

    Gives up if the board has said nothing for 15 seconds (3 x 5 s timeout).
    """
    empty_reads = 0
    while True:
        reply = ser.readline().decode(errors="replace").strip()
        if reply.startswith("r,"):
            return reply
        if reply:
            print()
            print("  board:", reply)
        else:
            empty_reads += 1
            if empty_reads >= 3:
                raise RuntimeError("The board has not answered for 15 seconds.")


def send_line(ser, text):
    """Send one line to the board, all at once or in 64-byte pieces."""
    data = text.encode()
    if SEND_IN_PIECES:
        for i in range(0, len(data), 64):
            ser.write(data[i:i + 64])
            time.sleep(0.002)
    else:
        ser.write(data)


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
                if len(values) != 601 or values[0] not in ("w", "o", "n"):
                    print(f"Skipping bad line {line_number} in {file.name}: "
                          f"{len(values)} values, starts with {values[0]!r}")
                    continue
                recordings.append((person, line))
    return recordings


# ---------- load and split the data ----------
recordings = load_recordings()
print("Loaded", len(recordings), "recordings")

random.seed(1)
random.shuffle(recordings)
n_test = int(len(recordings) * TEST_FRACTION)
test_set = recordings[:n_test]
train_set = recordings[n_test:]

print("Training:", len(train_set), Counter(line[0] for person, line in train_set))
print("Testing: ", len(test_set), Counter(line[0] for person, line in test_set))

# ---------- train ----------
# timeout: give up reading after 5 s; write_timeout: give up sending after 5 s
ser = serial.Serial(PORT, 115200, timeout=5, write_timeout=5)

ser.write(b"x\n")          # start from fresh random weights
wait_for_reply(ser)

for epoch in range(EPOCHS):
    random.shuffle(train_set)
    total_loss = 0
    n_correct = 0
    n_trained = 0
    n_errors = 0
    start = time.time()

    for person, line in train_set:
        time.sleep(PAUSE_BEFORE_SEND)
        send_line(ser, "t," + line + "\n")
        reply = wait_for_reply(ser)

        if reply == "r,error":
            n_errors += 1
            print("E", end="", flush=True)
            continue

        parts = reply.split(",")          # ["r", loss, correct]
        total_loss += float(parts[1])
        n_correct += int(parts[2])
        n_trained += 1
        print(".", end="", flush=True)

    seconds = time.time() - start
    print()
    if n_trained > 0:
        print(f"Epoch {epoch + 1}/{EPOCHS}:  loss {total_loss / n_trained:.4f}   "
              f"accuracy {n_correct / n_trained:.1%}   errors {n_errors}   ({seconds:.1f} s)")
    else:
        print(f"Epoch {epoch + 1}/{EPOCHS}:  every recording failed ({n_errors} errors)")

ser.close()