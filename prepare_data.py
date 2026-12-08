"""Prepare deterministic COCO val2017 test images on the Windows host."""
import argparse
import concurrent.futures
import json
import random
import subprocess
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=100)
args = parser.parse_args()
root = Path(__file__).resolve().parent / "data"
root.mkdir(exist_ok=True)
with zipfile.ZipFile((root / "val.zip" if (root / "val.zip").exists() else root / "annotations.zip")) as z:
    data = json.loads(z.read("annotations/instances_val2017.json"))
images = random.Random(2026).sample(sorted(data["images"], key=lambda i: i["id"]), args.count)
ids = {i["id"] for i in images}
split = dict(images=images, categories=data["categories"],
             annotations=[a for a in data["annotations"] if a["image_id"] in ids])

def download(item):
    name = item["file_name"]
    dest = root / name
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        subprocess.run(["curl.exe", "-fsSL", "--retry", "4", "--retry-all-errors", "--max-time", "90", "-o", str(tmp), "https://s3.amazonaws.com/images.cocodataset.org/val2017/" + name], check=True)
        tmp.replace(dest)

with concurrent.futures.ThreadPoolExecutor(8) as pool:
    list(pool.map(download, images))
(root / "split.json").write_text(json.dumps(split), encoding="utf-8")
