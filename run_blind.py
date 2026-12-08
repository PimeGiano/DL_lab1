"""Send bounded batches of the full blind test set to the Nano, one at a time."""
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile

root=Path(__file__).resolve().parent
host="nvidia@192.168.10.10"
remote="dlhp_project1_2026"
results=root/"measurements"/"blind_nano"
results.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(root/"coco2017/image_info_test2017.zip") as index:
    images=json.loads(index.read("annotations/image_info_test2017.json"))["images"]
images.sort(key=lambda i:i["id"])
assert len({i["id"] for i in images})==40670
with zipfile.ZipFile(root/"coco2017/test2017.zip") as source, tempfile.TemporaryDirectory() as tmp:
    for start in range(0,len(images),1000):
        batch=images[start:start+1000]
        out=results/("%05d.json"%start)
        if out.exists() and json.loads(out.read_text())["images"]==[i["id"] for i in batch]:
            continue
        name="blind_%05d.tar"%start
        archive=Path(tmp)/name
        with tarfile.open(archive,"w") as tar:
            for i in batch:
                raw=source.read("test2017/"+i["file_name"])
                entry=tarfile.TarInfo(i["file_name"]);entry.size=len(raw)
                tar.addfile(entry,io.BytesIO(raw))
        subprocess.run(["scp",str(archive),host+":"+remote+"/"],check=True)
        # The only removed remote file is the per-batch archive just uploaded.
        cmd="cd "+remote+" && python3 blind_eval.py "+name+" "+name+".json && rm "+name
        subprocess.run(["ssh",host,cmd],check=True)
        dest=out.with_suffix(".part")
        subprocess.run(["scp",host+":"+remote+"/"+name+".json",str(dest)],check=True)
        assert json.loads(dest.read_text())["images"]==[i["id"] for i in batch]
        dest.replace(out)
        archive.unlink()
        print("Verified",start+len(batch),"/",len(images),flush=True)
