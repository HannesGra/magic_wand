import wand_common as wc

ser = wc.open_board()
if wc.send_command(ser, "s") == "r,saved":
    print("Saved! You can unplug the board now.")
else:
    print("Saving failed. The weights are still only in RAM, so don't unplug the board.")
ser.close()