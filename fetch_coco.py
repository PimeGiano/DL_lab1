"""Download the original COCO 2017 archives on a host with enough storage."""
from pathlib import Path
import subprocess
import zipfile

root = Path(__file__).resolve().parent / "coco2017"
root.mkdir(exist_ok=True)
for relative in ("zips/train2017.zip", "zips/test2017.zip", "zips/val2017.zip",
                 "annotations/annotations_trainval2017.zip", "annotations/image_info_test2017.zip"):
    target = root / Path(relative).name
    if not zipfile.is_zipfile(target):
        partial = target.with_suffix(".part")
        subprocess.run(["curl.exe", "-fL", "--retry", "4", "-C", "-", "-o", str(partial),
                        "https://s3.amazonaws.com/images.cocodataset.org/" + relative], check=True)
        if not zipfile.is_zipfile(partial):
            raise ValueError("Incomplete ZIP: " + str(partial))
        partial.replace(target)
