"""Fetch release weights and the measured continuous input video."""
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parent
base="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
files={"tiny.onnx":(base+"yolox_tiny.onnx",20219662),"nano.onnx":(base+"yolox_nano.onnx",3659407),
       "continuous.avi":("https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/video/768x576.avi",3097250)}
for name,(url,size) in files.items():
    dest=root/name
    if dest.exists() and dest.stat().st_size==size:
        continue
    tmp=dest.with_suffix(".part")
    subprocess.run(["curl.exe","-fsSL","--retry","4","-o",str(tmp),url],check=True)
    if tmp.stat().st_size!=size:
        raise ValueError("Incomplete download: "+name)
    tmp.replace(dest)
