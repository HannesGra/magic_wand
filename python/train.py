"""Train the network on the board, and check the validation set after every epoch.

The test set is NOT used here. Run evaluate.py afterwards (without
unplugging the board) for the final results.
"""
import random
import time
from collections import Counter

import wand_common as wc

EPOCHS = 5

# ---------- load and split the data ----------
recordings = wc.load_recordings()
train_set, val_set, test_set = wc.split_recordings(recordings)

print("Loaded", len(recordings), "recordings")
print("Training:  ", len(train_set), dict(Counter(line[0] for person, line in train_set)))
print("Validation:", len(val_set), dict(Counter(line[0] for person, line in val_set)))
print("Test:      ", len(test_set), dict(Counter(line[0] for person, line in test_set)))

# ---------- train ----------
ser = wc.open_board()
wc.reset_board(ser)        # start from fresh random weights

for epoch in range(EPOCHS):
    random.shuffle(train_set)
    total_loss = 0.0
    n_correct = 0
    n_trained = 0
    n_failed = 0
    start = time.time()

    for person, line in train_set:
        parts = wc.send_recording(ser, "t", line)     # ["r", loss, correct]
        if parts is None:
            n_failed += 1
            print("E", end="", flush=True)
            continue
        total_loss += float(parts[1])
        n_correct += int(parts[2])
        n_trained += 1
        print(".", end="", flush=True)

    # how well does it do on recordings it has never trained on?
    val_accuracy, val_loss = wc.accuracy_and_loss(wc.evaluate(ser, val_set))
    print()

    seconds = time.time() - start
    train_loss = total_loss / max(n_trained, 1)
    train_accuracy = n_correct / max(n_trained, 1)
    print(f"Epoch {epoch + 1}/{EPOCHS}:  "
          f"train loss {train_loss:.4f} acc {train_accuracy:.1%}   |   "
          f"val loss {val_loss:.4f} acc {val_accuracy:.1%}   "
          f"failed {n_failed}   ({seconds:.1f} s)")

ser.close()
print()
print("Done! Now run evaluate.py (without unplugging the board) for the full report.")