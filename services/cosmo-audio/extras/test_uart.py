import serial, time
ser = serial.Serial("/dev/serial0", 115200, timeout=0.5)
time.sleep(1)
ser.write(b"hello esp32\n")
print("RX:", ser.read(64))
