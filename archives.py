"""Archive lookup shared by local COCO preparation and official scoring."""
from pathlib import Path

def annotations(root):
    candidates = (root/"coco2017/annotations_trainval2017.zip",root/"data/val.zip",root/"data/annotations.zip")
    return next((path for path in candidates if path.is_file()), candidates[0])
