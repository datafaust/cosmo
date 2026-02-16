import serial, time

ser = serial.Serial("/dev/serial0", 115200, timeout=1)
time.sleep(0.2)

ser.write(b"line1\n")
print("RX1:", ser.readline())

ser.write(b"line2\n")
print("RX2:", ser.readline())
