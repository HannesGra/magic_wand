"""Save the board's current (trained) weights in its flash memory.

Run this after train.py (and evaluate.py, if you're happy with the results),
without unplugging the board. Afterwards the wand keeps its training when
it's unplugged or reset. Uploading a sketch still wipes the saved weights.
"""
import wand_common as wc

ser = wc.open_board()
print("Saving weights to flash...")
if wc.save_to_flash(ser):
    print("Saved! You can unplug the board now.")
else:
    print("Saving failed. The weights are still in the board's RAM, so don't unplug it.")
ser.close()