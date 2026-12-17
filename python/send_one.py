import wand_common as wc

person, line = wc.load_recordings()[0]
print(f"Using a '{line[0]}' recording from {person}")

ser = wc.open_board()
for step in range(1, 11):
    reply = wc.send_recording(ser, "t", line)
    print(f"Step {step}: loss {reply[1]}, correct {reply[2]}")
ser.close()