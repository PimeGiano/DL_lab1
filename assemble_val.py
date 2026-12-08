"""Assemble all COCO validation images with official annotations and verify archive CRCs."""
import argparse
import json
import zipfile
from pathlib import Path
from archives import annotations as annotation_archive

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("archive",type=Path)
args=parser.parse_args()
with zipfile.ZipFile(annotation_archive(root)) as annotations:
    data=json.loads(annotations.read("annotations/instances_val2017.json"))
images=sorted(data["images"],key=lambda i:i["id"])
with zipfile.ZipFile(args.archive) as archive:
    index={n.split("/")[-1]:n for n in archive.namelist() if n.endswith(".jpg")}
    assert len(index)==len(images)==5000
    for i,item in enumerate(images):
        name=item["file_name"]
        shard="%02d"%(i//100)
        folder=root/"val2017"/shard
        folder.mkdir(parents=True,exist_ok=True)
        raw=archive.read(index[name])
        initial=root/"data"/name
        if initial.exists() and initial.read_bytes()!=raw:
            raise ValueError("Mismatch with official JPEG "+name)
        (folder/name).write_bytes(raw)
        item["file_name"]=shard+"/"+name
data["images"]=images
(root/"val2017"/"split.json").write_text(json.dumps(data))
print("Verified",len(images),"images and",len(data["annotations"]),"annotations")
