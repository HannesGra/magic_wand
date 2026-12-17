import wand_common as wc

name = input("Who is recording? ").strip().lower()
filename = wc.DATA_DIR / f"recordings_{name}.csv"
print("Saving to", filename)

ser = wc.open_board()
count = 0

while True:
    label = input("Type w, o or n (q to quit): ").strip()
    if label == "q":
        break
    if label not in wc.LABELS:
        print("Unknown label, try again.")
        continue

    ser.write(label.encode())
    while True:
        line = ser.readline().decode(errors="replace").strip()
        if line.startswith("#"):
            print(line)
        elif line:
            break

    if len(line.split(",")) == 601:
        with open(filename, "a") as f:
            f.write(line + "\n")
        count += 1
        print(f"Saved! ({count} recordings this session)")
    else:
        print("Bad recording, not saved.")

ser.close()
print("Bye!")