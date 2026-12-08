"""Blind test: process each official test2017 JPEG without inventing ground truth."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tarfile
import numpy as np
import profile_detector as runtime

parser=argparse.ArgumentParser()
parser.add_argument("archive")
parser.add_argument("output")
args=parser.parse_args()
runtime.model=runtime.Detector("nano.engine")
ids, elapsed, boxes = [], 0, 0
with tarfile.open(args.archive) as tar, ThreadPoolExecutor(1) as before, ThreadPoolExecutor(1) as after:
    entries=[m for m in tar if m.isfile() and m.name.endswith(".jpg")]
    for start in range(0,len(entries),25):
        chunk=entries[start:start+25]
        raw=[np.frombuffer(tar.extractfile(m).read(),np.uint8) for m in chunk]
        if not start:
            runtime.execute([raw[0]]*5,True,before,after)
        results, _, seconds=runtime.execute(raw,True,before,after)
        elapsed+=seconds
        boxes+=sum(map(len,results))
        ids.extend(int(Path(m.name).stem) for m in chunk)
Path(args.output).write_text(json.dumps(dict(images=ids,seconds=elapsed,boxes=boxes)))
