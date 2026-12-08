"""Process a continuous recorded video on Jetson, one decoded frame per input frame."""
import json
from pathlib import Path
from time import perf_counter
from detector import Detector, cv2

model = Detector("tiny.engine")
labels = [c["name"] for c in sorted(json.loads(Path("data/split.json").read_text())["categories"],key=lambda c:c["id"])]
cap = cv2.VideoCapture("continuous.avi")
if not cap.isOpened():
    raise RuntimeError("Input video could not be decoded")
fps = cap.get(cv2.CAP_PROP_FPS)
size = tuple(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter("real_demo.avi",cv2.VideoWriter_fourcc(*"MJPG"),fps,size)
if not writer.isOpened():
    raise RuntimeError("Video encoder failed to open")
count = detected = 0
start = perf_counter()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    tensor, geometry = model.preprocess(frame)
    detections = model.postprocess(model.infer(tensor),geometry)
    detected += len(detections)
    for cls,box in detections:
        x,y,xx,yy = map(int,box)
        cv2.rectangle(frame,(x,y),(xx,yy),(60,240,100),2)
        cv2.putText(frame,labels[cls],(x,max(18,y)),cv2.FONT_HERSHEY_SIMPLEX,.6,(30,230,80),2)
    count += 1
    cv2.putText(frame,"Jetson Nano | YOLOX-Tiny | frame %d"%count,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
    writer.write(frame)
writer.release()
wall=perf_counter()-start
expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
if count != expected or count < 2:
    raise RuntimeError((count,expected))
print(json.dumps(dict(frames=count, input_fps=fps,size=size,boxes=detected,wall_s=wall,encoded_fps=count/wall)))
