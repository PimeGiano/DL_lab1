"""Download complete COCO archives on Windows. Verify SHA-256 and ZIP member CRCs."""
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

root=Path(__file__).resolve().parent/"coco2017"
root.mkdir(exist_ok=True)
repositories={"PAI/COCO2017":("train2017.zip","val2017.zip","annotations_trainval2017.zip"),
              "YepingZhao/COCO2017":("test2017.zip","image_info_test2017.zip")}
inventory={}
for repo,names in repositories.items():
    listing=subprocess.check_output(["curl.exe","-fsSL","--retry","3",
        "https://modelscope.cn/api/v1/datasets/"+repo+"/repo/tree?Revision=master&Recursive=false"])
    files={f["Name"]:f for f in json.loads(listing)["Data"]["Files"]}
    for name in names:
        meta=files[name]
        dst=root/name
        partial=dst.with_suffix(".mirrorpart")
        if not dst.exists():
            subprocess.run(["curl.exe","-fsSL","--retry","4","-C","-","-o",str(partial),
                "https://modelscope.cn/datasets/"+repo+"/resolve/master/"+name],check=True)
        candidate=dst if dst.exists() else partial
        with candidate.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        if digest!=meta["Sha256"] or candidate.stat().st_size!=meta["Size"]:
            raise RuntimeError("Archive checksum mismatch: "+name)
        with zipfile.ZipFile(candidate) as archive:
            bad=archive.testzip()
            if bad:
                raise ValueError("ZIP CRC failed for "+bad)
            pictures=sum(n.endswith(".jpg") for n in archive.namelist())
        if candidate!=dst:
            candidate.replace(dst)
        inventory[name]=dict(source=repo,bytes=meta["Size"],sha256=digest,jpeg_count=pictures)
        print(name,pictures,digest,flush=True)
(root.parent/"dataset_inventory.json").write_text(json.dumps(inventory,indent=2))
