"""Compare both detectors on the first image with two additional Tiny matches."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import zipfile
from PIL import Image,ImageDraw,ImageFont
from archives import annotations

root=Path(__file__).resolve().parent
with zipfile.ZipFile(annotations(root)) as z:
    data=json.loads(z.read("annotations/instances_val2017.json"))
cats={c["id"]:c["name"] for c in data["categories"]}
groups={"Ground truth":defaultdict(list),"Tiny":defaultdict(list),"Nano":defaultdict(list)}
for gt in data["annotations"]:
    if not gt["iscrowd"]:
        groups["Ground truth"][gt["image_id"]].append(gt)
for m in ("Tiny","Nano"):
    raw=json.loads((root/"measurements"/(m.lower()+"_pipeline_full")/"complete.json").read_text())
    for box in raw["predictions"]:
        groups[m][box["image_id"]].append(box)

def iou(a,b):
    x,y,w,h=a
    u,v,s,t=b
    area=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return area/max(1e-9,w*h+s*t-area)

def matches(pred,gt):
    free=set(range(len(gt)))
    hits=[]
    for p in sorted(pred,key=lambda v:-v["score"]):
        pairs=[(iou(p["bbox"],gt[n]["bbox"]),n) for n in free if gt[n]["category_id"]==p["category_id"]]
        if pairs:
            value,idx=max(pairs)
            if value>=.5:
                free.remove(idx)
                hits.append(gt[idx]["category_id"])
    return hits

totals=Counter(a["category_id"] for a in data["annotations"] if not a["iscrowd"])
hits={m:Counter() for m in ("Tiny","Nano")}
chosen=None
for item in sorted(data["images"],key=lambda v:v["id"]):
    idx=item["id"]
    gt=groups["Ground truth"][idx]
    found={}
    for m in hits:
        found[m]=matches(groups[m][idx],gt)
        hits[m].update(found[m])
    if chosen is None and 3<=len(gt)<=8 and len(found["Tiny"])>=len(found["Nano"])+2:
        chosen=(item,{"gt":len(gt),"tiny":len(found["Tiny"]),"nano":len(found["Nano"])})
item,counts=chosen
img=next((root/"val2017").glob("*/"+item["file_name"]))
base=Image.open(img)
column=int(min(486/base.width,365/base.height)*base.width)+16
canvas=Image.new("RGB",(3*column,415),"white")
for col,(name,group) in enumerate(groups.items()):
    im=Image.open(img).convert("RGB")
    scale=min(486/im.width,365/im.height)
    im=im.resize((int(im.width*scale),int(im.height*scale)))
    draw=ImageDraw.Draw(im)
    for a in group[item["id"]]:
        x,y,w,h=a["bbox"]
        x,y,xx,yy=[int(t*scale) for t in (x,y,x+w,y+h)]
        draw.rectangle((x,y,xx,yy),outline="#00E7AA",width=2)
        draw.text((x,max(0,y-13)),cats[a["category_id"]],fill="white",stroke_width=1,stroke_fill="black")
    canvas.paste(im,(col*column+7,39))
    ImageDraw.Draw(canvas).text((col*column+10,6),name,fill="#224C42",font=ImageFont.truetype("arial.ttf",22))
canvas.save(root/"case_study.jpg",quality=88)
result=dict(id=item["id"],file=item["file_name"],counts=counts,frequent=[
    dict(category=cats[c],gt=n,tiny_recall=hits["Tiny"][c]/n,nano_recall=hits["Nano"][c]/n)
    for c,n in totals.most_common(6)])
(root/"case_study.json").write_text(json.dumps(result,indent=2))
