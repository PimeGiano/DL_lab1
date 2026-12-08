"""Run one full-val2017 pass on Jetson after stage_val.py has finished."""
import argparse
import json
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("model", choices=("tiny","nano"))
parser.add_argument("--pipeline", action="store_true")
args = parser.parse_args()
host = "nvidia@192.168.10.10"
remote = "dlhp_project1_2026"
mode = "pipeline" if args.pipeline else "serial"
out = args.model+"_"+mode+"_5000.json"
expected = (root/"val2017/split.json").stat().st_size
# Wait for the complete manifest, which the staging program sends last.
check = "test -f "+remote+"/val/split.json && test $(wc -c < "+remote+"/val/split.json) -eq "+str(expected)
for attempt in range(180):
    if subprocess.run(["ssh","-o","ConnectTimeout=10",host,check]).returncode == 0:
        break
    time.sleep(10)
else:
    raise RuntimeError("COCO staging has not completed")
cmd = "cd "+remote+" && python3 profile_detector.py "+args.model+".engine val "+out
subprocess.run(["ssh",host,cmd+(" --pipeline" if args.pipeline else "")],check=True)
folder = root/"measurements"/(args.model+"_"+mode+"_full")
folder.mkdir(parents=True,exist_ok=True)
tmp = folder/"complete.part"
subprocess.run(["scp",host+":"+remote+"/"+out,str(tmp)],check=True)
row = json.loads(tmp.read_text())
if len(set(row["images"])) != 5000 or len(row["stages_ms"])!=5000:
    raise RuntimeError("Incomplete validation run")
tmp.replace(folder/"complete.json")
