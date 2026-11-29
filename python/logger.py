import serial

PORT = "COM9"   

ser = serial.Serial(PORT, 115200, timeout=1)
print("Connected to", PORT)

while True:
    line = ser.readline().decode().strip()
    if line:
        print(line)