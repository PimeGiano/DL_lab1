"""Plot stage distributions and repeated throughput on identical inputs."""
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
colors={"tiny":"#22695A","nano":"#A25429"}
fig,(left,right)=plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
for idx,model in enumerate(("tiny","nano")):
    result=json.loads((root/"measurements"/(model+"_pipeline_full")/"complete.json").read_text())
    values=np.array(result["stages_ms"])
    y=np.arange(4)+(idx-.5)*.24
    med=np.median(values,axis=0)
    p05,p95=np.percentile(values,[5,95],axis=0)
    left.errorbar(med,y,xerr=[med-p05,p95-med],fmt="o",color=colors[model],label=model.title(),capsize=3)
    for pos,mode in enumerate(("serial","pipe")):
        runs=[json.loads((root/("control_%s_%s_%d.json"%(model,mode,r))).read_text()) for r in (1,2,3)]
        fps=[len(r["images"])/r["seconds"] for r in runs]
        mean=statistics.mean(fps)
        x=pos+(idx-.5)*.35
        right.bar(x,mean,width=.33,color=colors[model],label=model.title() if pos==0 else None)
        right.scatter(np.full(3,x),fps,color="white",s=8,zorder=3)
        right.text(x,mean+1.1,"%.1f"%mean,ha="center",fontsize=9)
left.set_yticks(range(4),["Decode JPEG","Prepare input","Infer + transfer","Postprocess"])
left.invert_yaxis()
left.set(xlabel="Service time (ms/image)",title="5,000 images: median and 5th–95th percentiles")
left.legend(frameon=False)
right.set(xticks=[0,1],xticklabels=["Serial","Pipeline"],ylabel="Images / second",title="100 paired images: three runs per mode",ylim=(0,44))
right.legend(frameon=False)
for ax in (left,right):
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(root/"performance.png",dpi=145)
