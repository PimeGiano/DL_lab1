"""Stage the complete dataset in small SCP transfers to fit the Nano filesystem."""
import subprocess
import tarfile
import tempfile
from pathlib import Path

root=Path(__file__).resolve().parent
host="nvidia@192.168.10.10"
remote="dlhp_project1_2026"
def ssh(s):
    subprocess.run(["ssh","-o","ConnectTimeout=20",host,"cd "+remote+" && "+s],check=True)
for start in range(0,50,5):
    with tempfile.TemporaryDirectory() as tmp:
        block=Path(tmp)/("val_block_%02d.tar"%start)
        with tarfile.open(block,"w") as tar:
            for shard in range(start,start+5):
                folder=root/"val2017"/("%02d"%shard)
                files=list(folder.glob("*.jpg"))
                assert len(files)==100
                for image in files:
                    tar.add(image,arcname=folder.name+"/"+image.name)
        subprocess.run(["scp",str(block),host+":"+remote+"/"],check=True)
        ssh("mkdir -p val && tar -xf "+block.name+" -C val && rm "+block.name)
        print("Staged",start+5,"/ 50",flush=True)
subprocess.run(["scp",str(root/"val2017/split.json"),host+":"+remote+"/val/split.json"],check=True)
