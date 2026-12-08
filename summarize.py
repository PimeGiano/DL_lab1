"""Summarize unique images across all completed shards, weighting by counts."""
import json
import statistics
from pathlib import Path

def summary(folder):
    stages = [[],[],[],[]]
    seen = set()
    seconds = tp = fp = iou = gt = rss = 0
    for file in sorted(folder.glob("*.json")):
        row = json.loads(file.read_text())
        assert not seen.intersection(row["images"])
        seen.update(row["images"])
        assert len(row["images"]) == len(row["stages_ms"])
        seconds += row["seconds"]
        tp += row["tp"]
        fp += row["fp"]
        gt += row["gt"]
        iou += row["iou_sum"]
        rss = max(rss,row["rss_mib"])
        for sample in row["stages_ms"]:
            for col,value in zip(stages,sample):
                col.append(value)
    if not seen:
        return None
    return dict(n=len(seen),seconds=seconds,fps=len(seen)/seconds,tp=tp,fp=fp,fn=gt-tp,
                precision=tp/(tp+fp),recall=tp/gt,matched_mIoU=iou/tp,peak_RSS_MiB=rss,
                stages={name:dict(mean=statistics.mean(x),median=statistics.median(x),
                                  p95=sorted(x)[int(.95*(len(x)-1))])
                        for name,x in zip(("decode","preprocess","infer_and_copies","postprocess"),stages)})
if __name__=="__main__":
    root=Path(__file__).resolve().parent
    data={f.name:summary(f) for f in (root/"measurements").iterdir() if f.is_dir() and not f.name.startswith("blind_")}
    print(json.dumps(data,indent=2))

