"""Run pycocotools on the detections emitted at the deployed score threshold."""
from pathlib import Path
from archives import annotations as annotation_archive
import json
import zipfile
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

root = Path(__file__).resolve().parent
with zipfile.ZipFile(annotation_archive(root)) as z:
    truth = COCO()
    truth.dataset = json.loads(z.read("annotations/instances_val2017.json"))
truth.createIndex()
names = ["AP","AP50","AP75","AP_small","AP_medium","AP_large",
         "AR1","AR10","AR100","AR_small","AR_medium","AR_large"]
report = {}
for model in ("tiny","nano"):
    file=root/"measurements"/(model+"_pipeline_full")/"complete.json"
    result=json.loads(file.read_text())
    assert set(result["images"]) == set(truth.getImgIds()) and len(result["images"]) == 5000
    evaluation=COCOeval(truth,truth.loadRes(result["predictions"]),"bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    report[model]=dict(zip(names,map(float,evaluation.stats)))
(root/"coco_metrics.json").write_text(json.dumps(report,indent=2))
