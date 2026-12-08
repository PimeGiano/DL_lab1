"""Evaluate the official raw-output YOLOX Tiny engine on a COCO split."""
import json
import time
import resource
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import pycuda.autoinit
import pycuda.driver as cuda


def overlap(box, boxes):
    wh = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) -
                    np.maximum(box[:2], boxes[:, :2]))
    intersection = wh.prod(axis=1)
    return intersection / np.maximum(1e-9, np.prod(box[2:] - box[:2]) +
                                     (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - intersection)


def detect(image):
    # YOLOX uses BGR pixels in [0,255] and top-left aligned padding.
    h, w = image.shape[:2]
    ratio = min(side / h, side / w)
    rw, rh = int(w * ratio), int(h * ratio)
    canvas = np.full((side, side, 3), 114, dtype=np.uint8)
    canvas[:rh, :rw] = cv2.resize(image, (rw, rh))
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
    cuda.memcpy_htod(dev_in, tensor)
    if not context.execute_v2(bindings):
        raise RuntimeError("TensorRT execution failed")
    cuda.memcpy_dtoh(output, dev_out)
    rows = output.reshape(-1, 85)
    classes = rows[:, 5:].argmax(axis=1)
    scores = rows[:, 4] * rows[np.arange(len(rows)), classes + 5]
    keep = scores >= 0.30
    xy = (rows[keep, :2] + grid[keep]) * strides[keep]
    wh = np.exp(rows[keep, 2:4]) * strides[keep]
    boxes = np.column_stack((xy-wh/2, xy+wh/2)) / ratio
    boxes = np.clip(boxes, 0, [w, h, w, h])
    classes, scores = classes[keep], scores[keep]
    detections = []
    for category in np.unique(classes):
        ids = np.where(classes == category)[0]
        ids = ids[np.argsort(-scores[ids])]
        while len(ids):
            first = ids[0]
            detections.append((categories[category], boxes[first]))
            ids = ids[1:][overlap(boxes[first], boxes[ids[1:]]) <= 0.45]
    return detections


data = json.loads(Path('data/split.json').read_text())
categories = sorted(c['id'] for c in data['categories'])
logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(Path('tiny.engine').read_bytes())
context = engine.create_execution_context()
inp = next(i for i in range(2) if engine.binding_is_input(i))
out = 1-inp
shape = tuple(engine.get_binding_shape(inp))
side = shape[-1]
output = np.empty(tuple(engine.get_binding_shape(out)), dtype=np.float32)
dev_in = cuda.mem_alloc(int(np.prod(shape))*4)
dev_out = cuda.mem_alloc(output.nbytes)
bindings = [0, 0]
bindings[inp], bindings[out] = int(dev_in), int(dev_out)
grids, scales = [], []
for step in (8, 16, 32):
    n = side // step
    y, x = np.mgrid[:n, :n]
    grids.append(np.column_stack((x.ravel(), y.ravel())))
    scales.append(np.full((n*n, 1), step))
grid, strides = np.concatenate(grids), np.concatenate(scales)
tp = fp = 0
ious = []
elapsed = 0
for index, item in enumerate(data['images']):
    # Only read JPEG bytes outside timed region. CPU decoding is timed.
    raw = np.frombuffer(Path('data', item['file_name']).read_bytes(), np.uint8)
    if index == 0:
        for _ in range(10):
            detect(cv2.imdecode(raw, cv2.IMREAD_COLOR))
    start = time.perf_counter()
    detections = detect(cv2.imdecode(raw, cv2.IMREAD_COLOR))
    elapsed += time.perf_counter() - start
    if index == 0:
        preview = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        labels = {c['id']: c['name'] for c in data['categories']}
        for category, box in detections:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(preview, (x1,y1), (x2,y2), (0,220,100), 2)
            cv2.putText(preview, labels[category], (x1,max(18,y1)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,220,100), 2)
        cv2.imwrite('preview.jpg', preview)
    gt = [a for a in data['annotations'] if a['image_id'] == item['id']]
    used = set()
    for category, box in detections:
        candidates = [a for a in gt if a['category_id'] == category and a['id'] not in used]
        best, best_iou = None, 0
        ignored = False
        for a in candidates:
            x, y, w, h = a['bbox']
            target = np.array([x,y,x+w,y+h])
            if a['iscrowd']:
                intersection = np.maximum(0, np.minimum(target[2:], box[2:])-np.maximum(target[:2],box[:2])).prod()
                ignored |= intersection/max(1e-9,np.prod(box[2:]-box[:2])) >= 0.5
                continue
            iou = overlap(box, target[None,:])[0]
            if iou > best_iou:
                best, best_iou = a['id'], iou
        if best_iou >= 0.5:
            used.add(best)
            tp += 1
            ious.append(best_iou)
        elif not ignored:
            fp += 1
print(json.dumps(dict(images=len(data['images']), tp=tp, fp=fp, precision=tp/max(1,tp+fp),
                      matched_box_mIoU=np.mean(ious) if ious else None,
                      seconds=elapsed, fps=len(data['images'])/elapsed,
                      peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                      engine_bytes=Path('tiny.engine').stat().st_size)))

