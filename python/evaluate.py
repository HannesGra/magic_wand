"""Evaluate the trained network on the board.

Run this after train.py, without unplugging or re-uploading (the weights
only live in the board's memory). The board only guesses here, it does not
learn, so you can run this as many times as you like.
"""
import wand_common as wc

recordings = wc.load_recordings()
train_set, val_set, test_set = wc.split_recordings(recordings)

ser = wc.open_board()

for name, data in [("Training", train_set), ("Validation", val_set), ("Test", test_set)]:
    print(f"Evaluating {name.lower()} set...")
    results = wc.evaluate(ser, data)
    wc.print_report(name, results)

ser.close()