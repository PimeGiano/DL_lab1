"""Evaluate the official raw-output YOLOX Tiny engine on a COCO split."""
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


class Detector:
    def __init__(self, path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        self.context = self.engine.create_execution_context()
        inp = next(i for i in range(2) if self.engine.binding_is_input(i))
        out = 1-inp
        shape = tuple(self.engine.get_binding_shape(inp))
        self.side = shape[-1]
        self.output = np.empty(tuple(self.engine.get_binding_shape(out)), dtype=np.float32)
        self.dev_in = cuda.mem_alloc(int(np.prod(shape))*4)
        self.dev_out = cuda.mem_alloc(self.output.nbytes)
        self.bindings = [0, 0]
        self.bindings[inp], self.bindings[out] = int(self.dev_in), int(self.dev_out)
        grids, scales = [], []
        for step in (8, 16, 32):
            n = self.side // step
            y, x = np.mgrid[:n, :n]
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            scales.append(np.full((n*n, 1), step))
        self.grid, self.strides = np.concatenate(grids), np.concatenate(scales)

    def preprocess(self, image):
        # YOLOX uses BGR pixels in [0,255] and top-left aligned padding.
        h, w = image.shape[:2]
        ratio = min(self.side / h, self.side / w)
        rw, rh = int(w * ratio), int(h * ratio)
        canvas = np.full((self.side, self.side, 3), 114, dtype=np.uint8)
        canvas[:rh, :rw] = cv2.resize(image, (rw, rh))
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
        return tensor, (ratio, w, h)

    def infer(self, tensor):
        cuda.memcpy_htod(self.dev_in, tensor)
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError("TensorRT execution failed")
        cuda.memcpy_dtoh(self.output, self.dev_out)
        return self.output.copy()  # Postprocessing may overlap the next inference.

    def postprocess(self, output, geometry, with_scores=False):
        ratio, w, h = geometry
        rows = output.reshape(-1, 85)
        classes = rows[:, 5:].argmax(axis=1)
        scores = rows[:, 4] * rows[np.arange(len(rows)), classes + 5]
        keep = scores >= 0.30
        xy = (rows[keep, :2] + self.grid[keep]) * self.strides[keep]
        wh = np.exp(rows[keep, 2:4]) * self.strides[keep]
        boxes = np.column_stack((xy-wh/2, xy+wh/2)) / ratio
        boxes = np.clip(boxes, 0, [w, h, w, h])
        classes, scores = classes[keep], scores[keep]
        detections = []
        for category in np.unique(classes):
            ids = np.where(classes == category)[0]
            ids = ids[np.argsort(-scores[ids])]
            while len(ids):
                first = ids[0]
                item = (int(category), boxes[first])
                detections.append(item + (float(scores[first]),) if with_scores else item)
                ids = ids[1:][overlap(boxes[first], boxes[ids[1:]]) <= 0.45]
        return detections