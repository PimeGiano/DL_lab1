"""Write the benchmark image in the same layout as the accuracy pipeline."""
import json
from pathlib import Path
import cv2
import numpy as np
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(Path('tiny.engine').read_bytes())
index = next(i for i in range(engine.num_bindings) if engine.binding_is_input(i))
_, _, height, width = engine.get_binding_shape(index)
name = json.loads(Path('data/split.json').read_text())['images'][0]['file_name']
image = cv2.imread(str(Path('data', name)))
h, w = image.shape[:2]
r = min(width / w, height / h)
nw, nh = int(w*r), int(h*r)
canvas = np.full((height, width, 3), 114, dtype=np.uint8)
canvas[:nh, :nw] = cv2.resize(image, (nw, nh))
canvas.transpose(2,0,1).astype(np.float32).tofile('input.bin')
print(engine.get_binding_name(index))
