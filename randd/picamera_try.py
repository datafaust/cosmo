from picamera2 import Picamera2; import os, time
os.makedirs("captures", exist_ok=True)
c=Picamera2(); c.configure(c.create_still_configuration(main={"size":(640,480)})); c.start(); time.sleep(0.2)
c.capture_file("captures/capture.jpg"); c.close()
