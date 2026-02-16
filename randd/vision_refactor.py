import io, threading, time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
import time
from collections import namedtuple
import http.server
import socketserver
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer, HTTPServer

lock = threading.Lock()
latest_jpeg = None


HTTP_SERVER = False

# server code -----

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        global latest_jpeg

        # 1) Serve a tiny HTML page at /
        if self.path in ("/", "/index.html"):
            html = b'<img src="/snapshot.jpg" style="width:640px" onload="setTimeout(()=>this.src=\'/snapshot.jpg?\' + Date.now(),100)"/>'
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        # 2) Serve the latest JPEG bytes at /snapshot.jpg
        if self.path.startswith("/snapshot.jpg"):
            with lock:
                jpg = latest_jpeg

            if not jpg:
                self.send_error(503, "No frame yet")
                return

            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)
            return
        
        # 3) serve an mpeg stream 
        if self.path.startswith("/stream.mjpg"):
            boundary = "frame"
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.send_header("Connection", "close")
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
            self.end_headers()

            while True:
                with lock:
                    jpg = latest_jpeg

                header = (
                        f"--{boundary}\r\n"
                        "Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpg)}\r\n\r\n"
                    ).encode("utf-8")

                self.wfile.write(header)
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()

                # Throttle a bit so we don't spin at max CPU or resend the same frame too fast
                time.sleep(0.03)    



        self.send_error(404)


def start_server(port = 8000):
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print("serving on localhost 8000")
    return httpd

if HTTP_SERVER:
    start_server()

model_path = './randd/models/ssd_mobilenet_v2.tflite'

BaseOptions = mp.tasks.BaseOptions
ObjectDetector = mp.tasks.vision.ObjectDetector
ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = ObjectDetectorOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    max_results=3,
    running_mode=VisionRunningMode.VIDEO)

print(cv2.__version__)

frame_index = 0
t0 = time.monotonic()
times=[]
DRAW_LABELS = True
frame_skip = 3

def is_multiple(x):
    if x % frame_skip == 0:
        return True
    

detection_list = []
with ObjectDetector.create_from_options(options) as detector:
    cap = cv2.VideoCapture(0)

    while True:
        
        frame_index+=1
        #print("frame index:", frame_index)
        target = is_multiple(frame_index)    

        f = cap.read()
        ok = f[0]
        frame = f[1]
        if not ok: break 
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        
        if target:
            #print("processing detection on ", frame_index)
                
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            now = time.monotonic()
            frame_timestamp_ms = int((now - t0) * 1000)
            detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)
            
            st = time.monotonic()

            # list comprehension for detections
            detections = detection_result.detections
            detection_list.clear()
            for det in detections:
                new_dict = {
                    "frame": frame_index,
                    "cat" : det.categories[0].category_name if det.categories else None,
                    "score": det.categories[0].score if det.categories else None,
                    "xt": det.bounding_box.origin_x,
                    "yt": det.bounding_box.origin_y,
                    "xb": det.bounding_box.origin_x + det.bounding_box.width,
                    "yb": det.bounding_box.origin_y + det.bounding_box.height
                }
                detection_list.append(new_dict)
            

        # extract bounding boxes and categories from detection_list and draw on frame
        if DRAW_LABELS:
            #print("drawing labels..")
            #print(detection_list)
            for det in detection_list:
                cv2.rectangle(frame, 
                            (det['xt'], det['yt']),
                            (det['xb'], det['yb']),
                            (0, 255, 0),
                            2)
                cv2.putText(frame, str(det['cat']),
                            (det['xt'], det['yt']),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        jpg_bytes = buf.tobytes() if ok else None
        with lock:
            latest_jpeg = jpg_bytes
            
            #et = time.monotonic()
            #dt_seconds = et - st
            #dt_ms = (et - st) * 1000
            #print(dt_ms)
            #times.append(dt_ms)
            #print(round(sum(times)/len(times), 3))

        

        cv2.imshow("frame", frame)
        
            
        if cv2.waitKey(1) == 27: break
    
    cap.release()
    cv2.destroyAllWindows()










    # cap = cv2.VideoCapture(0)
    # while True:
    #     ok, f = cap.read()
    #     if not ok: break
    #     cv2.imshow("bw", cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    #     if cv2.waitKey(1) == 27: break  # ESC
    # cap.release()
    # cv2.destroyAllWindows()


################################

#     import cv2
# import mediapipe as mp
# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision
# from pathlib import Path
# import time
# from collections import namedtuple


# model_path = './randd/models/ssd_mobilenet_v2.tflite'

# BaseOptions = mp.tasks.BaseOptions
# ObjectDetector = mp.tasks.vision.ObjectDetector
# ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
# VisionRunningMode = mp.tasks.vision.RunningMode

# options = ObjectDetectorOptions(
#     base_options=BaseOptions(model_asset_path=model_path),
#     max_results=2,
#     running_mode=VisionRunningMode.VIDEO)

# print(cv2.__version__)



# frame_index = 0
# t0 = time.monotonic()





# WITH_TUPLE = False
# times=[]
# DetectionRec = namedtuple("DetectionRec", ["cat", "score", "xt", "yt", "xb", "yb"])

# with ObjectDetector.create_from_options(options) as detector:
#     cap = cv2.VideoCapture(0)

#     fps = cap.get(cv2.CAP_PROP_FPS)
#     print("fps:", fps)


#     while True:
#         frame_index+=1
#         #print("frame index:", frame_index)
#         f = cap.read()
#         ok = f[0]
#         frame = f[1]
#         if not ok: break 
#         #frame_e = cv2.rectangle(frame, (50,50), (70,70), (0, 255, 0), 2)
#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
#         now = time.monotonic()
#         frame_timestamp_ms = int((now - t0) * 1000)
#         detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)
#         # frame_e = cv2.rectangle(
#         #     frame, detection_result.Detection[0].Box()
#         # )
        
#         st = time.monotonic()

        
        

#         if WITH_TUPLE:

#             # detection_list = []
#             # #print(len(detection_result.detections))
#             # for i in range(len(detection_result.detections)):
#             #     #print(detection_result.detections[i].categories)
#             #     detection_dict={}
#             #     cat = detection_result.detections[i].categories[0].category_name
#             #     xt = detection_result.detections[i].bounding_box.origin_x
#             #     yt = detection_result.detections[i].bounding_box.origin_y
#             #     xb = detection_result.detections[i].bounding_box.origin_x + detection_result.detections[0].bounding_box.width
#             #     yb = detection_result.detections[i].bounding_box.origin_y + detection_result.detections[0].bounding_box.height 
#             #     detection_dict.update({
#             #         "cat" : cat,
#             #         "xt" : xt,
#             #         "yt" : yt,
#             #         "xb" : xb,
#             #         "yb" : yb
#             #     })
#             #     detection_list.append(detection_dict)

#                         # using tuples
#             detection_list = []
#             detections = detection_result.detections
#             for det in detections:
#                 new_tuple = DetectionRec(
#                     cat = (det.categories[0].category_name if det.categories else None),
#                     score = (det.categories[0].score if det.categories else None),
#                     xt =(det.bounding_box.origin_x),
#                     yt=(det.bounding_box.origin_y),
#                     xb=(det.bounding_box.origin_x + det.bounding_box.width),
#                     yb=(det.bounding_box.origin_y + det.bounding_box.height)
#                 )
#                 detection_list.append(new_tuple)
#         else:

#             # list comprehension version of above for loop
#             detection_list = []
#             detections = detection_result.detections
#             for det in detections:
#                 new_dict = {
#                     "cat" : det.categories[0].category_name if det.categories else None,
#                     "score": det.categories[0].score if det.categories else None,
#                     "xt": det.bounding_box.origin_x,
#                     "yt": det.bounding_box.origin_y,
#                     "xb": det.bounding_box.origin_x + det.bounding_box.width,
#                     "yb": det.bounding_box.origin_y + det.bounding_box.height
#                 }
#                 detection_list.append(new_dict)






#         et = time.monotonic()
#         dt_seconds = et - st
#         dt_ms = (et - st) * 1000
#         #print(dt_ms)
#         times.append(dt_ms)
#         print(round(sum(times)/len(times), 3))
        

#         #cv2.rectangle(frame, (xt,yt), (xb,yb), (0, 255, 0), 2)
#         # for i in range(len(detection_list)):
#         #     #print(i)
#         #     #print(detection_list)
#         #     detection_dict_i = detection_list[i]
#         #     #print(detection_dict_i)
#         #     cv2.rectangle(frame, 
#         #                   (detection_dict_i.get('xt'), detection_dict_i.get('yt')),
#         #                   (detection_dict_i.get('xb'), detection_dict_i.get('yb')),
#         #                   (0, 255, 0),
#         #                   2)
#         #     cv2.putText(frame, str(detection_dict_i.get('cat', '')),
#         #                  (detection_dict_i.get('xt'), detection_dict_i.get('yt')),
#         #     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

#         if WITH_TUPLE:
#             for det in detection_list:
#                 cv2.rectangle(frame, 
#                             (det.xt, det.yt),
#                             (det.xb, det.yb),
#                             (0, 255, 0),
#                             2)
#                 cv2.putText(frame, str(det.cat),
#                             (det.xt, det.yt),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
#         else:

#             for det in detection_list:
#                 cv2.rectangle(frame, 
#                             (det['xt'], det['yt']),
#                             (det['xb'], det['yb']),
#                             (0, 255, 0),
#                             2)
#                 cv2.putText(frame, str(det['cat']),
#                             (det['xt'], det['yt']),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                



#         cv2.imshow("frame", frame)
        
#         if cv2.waitKey(1) == 27: break
#     cap.release()
#     cv2.destroyAllWindows()










#     # cap = cv2.VideoCapture(0)
#     # while True:
#     #     ok, f = cap.read()
#     #     if not ok: break
#     #     cv2.imshow("bw", cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
#     #     if cv2.waitKey(1) == 27: break  # ESC
#     # cap.release()
#     # cv2.destroyAllWindows()