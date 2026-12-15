"""Send the same recording to the board 10 times and watch it learn.

Quick test of the board's training command. The loss should go down,
and the last number of each reply should become 1 (correct guess).
"""
import serial
from pathlib import Path

PORT = "/dev/cu.usbmodem21201"   # check Device Manager if the port has changed
DATA_DIR = Path(__file__).parent.parent / "data"


def wait_for_reply(ser):
    """Read lines until one starts with 'r,' and return it."""
    while True:
        reply = ser.readline().decode().strip()
        if reply.startswith("r,"):
            return reply
        if reply:
            print(reply)   # other messages from the board, e.g. "# Ready"


# take the first recording from the first data file
files = sorted(DATA_DIR.glob("recordings_*.csv"))
with open(files[0]) as f:
    line = f.readline().strip()
print("Using a", line[11], "recording from", files[0].name)

ser = serial.Serial(PORT, 115200, timeout=5)

for step in range(10):
    ser.write(("t," + line + "\n").encode())
    print("Step", step, "->", wait_for_reply(ser))

ser.close()