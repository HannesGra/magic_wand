import random

import wand_common as wc

EPOCHS = 15

train_set, val_set, test_set = wc.split_recordings(wc.load_recordings())
print(f"Training: {len(train_set)}   Validation: {len(val_set)}   Test: {len(test_set)}")

ser = wc.open_board()
wc.send_command(ser, "x")

for epoch in range(1, EPOCHS + 1):
    random.shuffle(train_set)
    total_loss = 0.0
    n_correct = 0

    for person, line in train_set:
        reply = wc.send_recording(ser, "t", line)
        total_loss += float(reply[1])
        n_correct += int(reply[2])
        print(".", end="", flush=True)
    print()

    train_loss = total_loss / len(train_set)
    train_accuracy = n_correct / len(train_set)
    val_accuracy, val_loss = wc.accuracy_and_loss(wc.evaluate(ser, val_set))
    print(f"Epoch {epoch}/{EPOCHS}:  "
          f"train loss {train_loss:.4f} acc {train_accuracy:.1%}   |   "
          f"val loss {val_loss:.4f} acc {val_accuracy:.1%}")

ser.close()
print("Done! Now run evaluate.py, without unplugging the board.")