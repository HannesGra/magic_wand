import wand_common as wc

train_set, val_set, test_set = wc.split_recordings(wc.load_recordings())

ser = wc.open_board()
for name, recordings in [("Training", train_set), ("Validation", val_set), ("Test", test_set)]:
    print(f"Evaluating the {name.lower()} set...")
    wc.print_report(name, wc.evaluate(ser, recordings))
ser.close()