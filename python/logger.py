import serial
from pathlib import Path

PORT = "/dev/cu.usbmodem21201"
NUM_VALUES = 601   # 1 label + 200 samples * 3 axes

# find the data folder, relative to where this script is
DATA_DIR = Path(__file__).parent.parent / "data"

# ask who is drawing the gestures, and pick a file name from that
name = input("Who is recording? ").strip().lower()
filename = DATA_DIR / f"recordings_{name}.csv"
print("Saving to", filename)

ser = serial.Serial(PORT, 115200, timeout=1)
print("Connected to", PORT)

count = 0   # how many recordings saved this session

while True:
    label = input("Type w, o or n (q to quit): ").strip()

    if label == "q":
        break
    if label not in ("w", "o", "n"):
        print("Unknown label, try again.")
        continue

    ser.write(label.encode())

    while True:
        line = ser.readline().decode().strip()
        if not line:
            continue
        if line.startswith("#"):
            print(line)
        else:
            values = line.split(",")
            # only save complete recordings
            if len(values) == NUM_VALUES:
                with open(filename, "a") as f:
                    f.write(line + "\n")
                count += 1
                print(f"Saved! ({count} recordings this session)")
            else:
                print(f"Bad recording: got {len(values)} values, expected {NUM_VALUES}. Not saved.")
            break

ser.close()
print("Bye!")