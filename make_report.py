"""Build the course report and slide data directly from the board's logs."""
import json
import re
import statistics as stats
import zipfile
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml.ns import qn
from summarize import summary

root=Path(__file__).resolve().parent
doc=Document()
normal=doc.styles["Normal"]
normal.font.name="Microsoft YaHei"
normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),"微软雅黑")
normal.font.size=Pt(10.5)
md=[]
def title(s):
    doc.add_heading(s,0);md.extend(["# "+s,""])
def section(s):
    doc.add_heading(s,1);md.extend(["## "+s,""])
def para(s):
    doc.add_paragraph(s);md.extend([s,""])
def table(head,rows):
    tab=doc.add_table(rows=0,cols=len(head));tab.style="Light Shading Accent 1"
    for row in [head]+list(rows):
        for cell,t in zip(tab.add_row().cells,row):cell.text=str(t)
        md.append("| "+" | ".join(map(str,row))+" |")
        if row is head:md.append("|"+"---|"*len(head))
    md.append("")
def read(name):return json.loads((root/name).read_text())
models=("tiny","nano")
full={m:summary(root/"measurements"/(m+"_pipeline_full")) for m in models}
assert all(x and x["n"]==5000 for x in full.values())
coco=read("coco_metrics.json")
control={}
for m in models:
    for mode in ("serial","pipe"):
        runs=[read("control_%s_%s_%d.json"%(m,mode,i)) for i in (1,2,3)]
        assert all(x["images"]==runs[0]["images"] and x["tp"]==runs[0]["tp"] and x["fp"]==runs[0]["fp"] for x in runs)
        control[m,mode]=[len(x["images"])/x["seconds"] for x in runs]
    a,b=read("control_%s_serial_1.json"%m),read("control_%s_pipe_1.json"%m)
    assert (a["images"],a["tp"],a["fp"],a["iou_sum"])==(b["images"],b["tp"],b["fp"],b["iou_sum"])
bench={}
for m in models:
    log=(root/(m+".bench.log")).read_text()
    for name in ("Throughput","Latency","Enqueue Time","H2D Latency","D2H Latency","GPU Compute Time","Total Host Walltime","Total GPU Compute Time"):
        line=re.search(r"\[I\] "+name+r": (.+)",log).group(1)
        mean=re.search(r"mean = ([\d.]+)",line)
        bench[m,name]=float(mean.group(1) if mean else line.split()[0])
title("Jetson Nano 上的目标检测：从引擎吞吐到完整视频处理")
para("课程实验 Project 1 · YOLOX-Tiny 与 YOLOX-Nano · COCO 2017 · TensorRT 8.2")
section("1　实验结论")
for m in models:
    x=full[m]; speed=stats.mean(control[m,"pipe"])/stats.mean(control[m,"serial"])
    para("YOLOX-%s 在全部 5,000 张有标注图像上达到 %.2f FPS，Precision %.2f%%，Recall %.2f%%。在固定 100 张图、每种模式三轮的配对实验中，流水线平均吞吐为串行的 %.2f 倍。"%(m.title(),x["fps"],100*x["precision"],100*x["recall"],speed))
para("选择模型取决于应用。漏检代价高时，应同时看召回率、AP 和小目标表现。需要追上视频帧率时，应看包含解码和必要输出步骤的墙钟吞吐。单看引擎 qps 会高估应用处理能力。")
section("2　环境、模型选择与训练来源")
table(["项目","实验配置"],[["硬件","NVIDIA Jetson Nano Developer Kit，约 3.9 GiB 共享内存"],["运行环境","Ubuntu 18.04.6 ARM64，L4T R32.7.1，CUDA 10.2.300，TensorRT 8.2.1.8"],["软件","Python 3.6.9、OpenCV 4.1.1、PyCUDA；Windows 主机以 SSH 执行、SCP 传输"],["权重","YOLOX 官方 0.1.1rc0 发布的两个 COCO 预训练 ONNX。此次实验复用训练成果，没有重新训练或调整参数。"],["部署","两个模型均以 FP16 构建，batch=1，静态输入，workspace 上限 256 MiB。TensorRT 可逐层选择实现。"]])
para("Tiny 是基线，因为官方提供原始检测头输出的 ONNX，可由板上已有 TensorRT 直接构建。选 Nano 做对照，使输入预处理、检测类别、输出解码、匹配规则和硬件保持一致。Nano 的轻量卷积设计减少了权重；真实收益仍须用硬件实测，因为算子实现、内存传输和入队开销也影响速度。两种模型的比较仅支持这个模型家族内的结论。")
para("两款引擎均接收 1×3×416×416 的 NCHW 张量；实际像素按 OpenCV BGR 顺序编码。特征图边长 52、26、13，共输出 3,549 个候选位置，每个位置给出 4 个框参数、1 个目标概率和 80 个类别概率。相同输入和输出规模让两模型的 H2D 与 D2H 成本接近。")
section("3　数据集、样本与评价口径")
para("COCO train2017 用作官方预训练的数据背景。完整 val2017 的 5,000 个唯一 image_id 与官方实例标注一一核对，共 36,781 条标注（含 crowd）。最终两模型在同一完整 val2017 上逐图运行。test2017 的公开索引仅含图片信息，不能直接据此计算 Precision、IoU 或 AP。报告中“全量精度”的分母均指有框标注的 5,000 张。")
para("吞吐对照另用固定种子 2026 抽取的 100 张图片。对照集与全量集有重叠，专用于重复测速。模型评测采用冻结的部署阈值，未用这 100 张图优化权重。所有分支均采用逐图 batch=1。")
para("每个输出位置取最高分的类别，置信度等于 objectness × 类别概率。过滤分数低于 0.30 的框，按类别执行 IoU 阈值 0.45 的 NMS。回映到原图并裁边。自定义 Precision 和 Recall 在 IoU≥0.50 时按同类、降分、一对一匹配；与 crowd 大幅重叠的剩余检测忽略。同一真实框最多贡献一个 TP。")
para("Precision=TP/(TP+FP)，Recall=TP/(TP+FN)。框 mIoU 对成功匹配的预测框求 IoU 算术平均，衡量定位质量。漏检不会进入这个均值，因此需与 Recall 同读。另用官方 pycocotools 在保留的实际部署输出上计算 AP、AR。0.30 的前置分数阈值会截断 PR 曲线，其 AP 不宜直接与低阈值公开榜单相比。")
inv=read("dataset_inventory.json")
table(["完整图片归档","图片数","压缩体积 / GB"],[[name,val["jpeg_count"],"%.3f"%(val["bytes"]/1e9)] for name,val in inv.items() if val["jpeg_count"]])
para("Windows 对五个归档逐一验证 SHA-256 和 ZIP 成员 CRC。dataset_inventory.json 保留字节数、散列和镜像仓库名。完整官方 test2017 图片无框标签，盲测只汇报处理量与速度。")
section("4　推理实现与时间边界")
table(["阶段","执行位置","计入的工作"],[["JPEG 解码","CPU","从内存中的压缩字节生成 BGR 图像"],["预处理","CPU","等比例缩放、右下补 114、HWC→CHW、连续 FP32 张量"],["推理及拷贝","CPU + GPU","H2D、execute_v2、D2H、拷贝输出给后处理线程"],["后处理","CPU","网格和步长解码、筛分、恢复坐标、分类别 NMS"],["计时外","主机","文件读取、预热、计算评价指标和保存结果"]])
para("模型使用三种步长 8、16、32。给定网格坐标 g 和步长 s，中心坐标为 (输出偏移+g)×s，宽高为 exp(输出宽高)×s，再除以缩放系数得到原图坐标。若改动通道顺序、归一化或 padding 位置，速度可能相似，框的位置或类别却会出错。")
para("流水线保留一条 CUDA 上下文。CPU 工作者准备下一帧，主线程发起当前帧推理，另一个工作者处理上一帧结果。每个 CPU 阶段至多保留一个在途任务，主线程保留输出副本，避免下一帧覆盖正在筛框的数据。每 25 张预读一次；计时覆盖首帧填充、末帧排空和线程等待。每次实验先预热 5 张。")
para("串行时间近似等于各阶段之和。稳定流水线的帧间隔接近最慢阶段，实际还受线程调度、内存带宽与批次边界影响。吞吐是完成张数除以墙钟时间。各阶段的服务时间可重叠，不能把它们相加后再解释为流水线帧间隔，也不能从 FPS 倒数直接断言单帧响应延迟。")
section("5　完整验证集精度与资源")
rows=[]
for m in models:
    x=full[m];rows.append([m.title(),x["tp"],x["fp"],x["fn"],"%.2f%%"%(100*x["precision"]),"%.2f%%"%(100*x["recall"]),"%.2f%%"%(100*x["matched_mIoU"])])
table(["模型","TP","FP","FN","Precision","Recall","匹配框 mIoU"],rows)
table(["模型","AP","AP50","AP75","AP 小","AP 中","AP 大","AR100"],[[m.title()]+["%.3f"%coco[m][k] for k in ("AP","AP50","AP75","AP_small","AP_medium","AP_large","AR100")] for m in models])
table(["模型","ONNX / MiB","引擎 / MiB","进程峰值 RSS / MiB","5,000 张总耗时 / s","系统 FPS"],[[m.title(),"%.2f"%((root/(m+".onnx")).stat().st_size/2**20),"%.2f"%({"tiny":20023663,"nano":4686468}[m]/2**20),"%.1f"%full[m]["peak_RSS_MiB"],"%.2f"%full[m]["seconds"],"%.2f"%full[m]["fps"]] for m in models])
para("RSS 是 Linux 报告的进程峰值，包括解释器、运行库、缓冲区和留存的评测记录。Nano 使用 CPU/GPU 共享物理内存，RSS 并非 GPU 独占显存。模型磁盘字节数、工作区上限和进程占用是三个不同量。")
para("以完整验证集比较，Nano 每秒多处理 %.2f 张（相对 Tiny 增长 %.1f%%），但少检出 %d 个真实目标。Tiny 的 Recall 高 %.2f 个百分点，Precision 高 %.2f 个百分点。小目标 AP 分别为 %.3f 和 %.3f；两者均比大目标 AP 低。对远处行人或小物体敏感的场景，速度差应与这项损失一起评估。"%(full["nano"]["fps"]-full["tiny"]["fps"],100*(full["nano"]["fps"]/full["tiny"]["fps"]-1),full["tiny"]["tp"]-full["nano"]["tp"],100*(full["tiny"]["recall"]-full["nano"]["recall"]),100*(full["tiny"]["precision"]-full["nano"]["precision"]),coco["tiny"]["AP_small"],coco["nano"]["AP_small"]))
case=read("case_study.json")
table(["高频类别","非 crowd 真值数","Tiny Recall","Nano Recall"],[[v["category"],v["gt"],"%.2f%%"%(v["tiny_recall"]*100),"%.2f%%"%(v["nano_recall"]*100)] for v in case["frequent"]])
para("按非 crowd 实例数选前六类，逐类在 IoU≥0.50 下统计召回。以人数较多的图像为例，重叠的人体框容易合并；真实定位差异也会改变一对一匹配。")
doc.add_picture(str(root/"case_study.jpg"),width=Inches(5.9))
md.extend(["![同图比较真实框和两款模型的检测](case_study.jpg)",""])
para("COCO 图片 1353 包含 7 个非 crowd 目标。Tiny 成功匹配 4 个，Nano 匹配 1 个。Tiny 找到了更多人物，同时把车厢附近区域预测为 suitcase。案例按图像 ID 取第一个满足“3 至 8 个真值且 Tiny 多匹配至少两个”条件的图，仅用于解释错误形态；总体差异以上表全量统计为依据。")
section("6　流水线是否有效：同图、同模型、三轮复测")
table(["模型","模式","第 1 轮 FPS","第 2 轮 FPS","第 3 轮 FPS","均值","样本标准差"],[[m.title(),mode]+["%.2f"%v for v in control[m,mode]]+["%.2f"%stats.mean(control[m,mode]),"%.2f"%stats.stdev(control[m,mode])] for m in models for mode in ("serial","pipe")])
para("第 1、3 轮先串行，第 2 轮先流水线。对照复核了图像 ID、TP、FP 和匹配 IoU 之和。三轮均值报告绝对吞吐；轮次数较少，标准差仅描述本次重复性。首次板上基线 19.27 FPS 使用旧脚本，速度改进以本表的同协议对照为准。")
section("7　每阶段耗时：完整 5,000 张，单位 ms/图")
table(["模型","阶段","均值","中位数","P95"],[[m.title(),label]+["%.3f"%full[m]["stages"][key][k] for k in ("mean","median","p95")] for m in models for key,label in (("decode","JPEG 解码"),("preprocess","缩放、补边与布局转换"),("infer_and_copies","同步推理及拷贝"),("postprocess","解码、阈值与 NMS"))])
para("表中 P95 使用排序后下侧经验分位数。JPEG 内容与尺寸改变 CPU 解码量，候选目标数改变筛框与 NMS 用时。推理阶段较为固定，与单独 trtexec 的 GPU Compute Time 的差额还包含输入、输出搬运、同步和主机输出复制。")
for m in models:
    gap=1000/full[m]["fps"]
    stage=full[m]["stages"]["infer_and_copies"]["mean"]
    para("%s 的平均完成间隔 %.2f ms，推理及拷贝平均 %.2f ms，两者相差 %.2f ms。若 CPU 长期跟不上模型，完成间隔会进一步拉长；当前数据支持优先优化 GPU 网络计算，或在更快的模型上继续降低 CPU 解码成本。"%(m.title(),gap,stage,gap-stage))
doc.add_picture(str(root/"performance.png"),width=Inches(6.1))
md.extend(["![阶段耗时分布和三轮吞吐对照](performance.png)",""])
para("图左圆点为逐图中位数，横线覆盖第 5 至第 95 百分位。右图柱高为三轮均值，白点为每轮读数。")
section("8　trtexec 引擎基准")
table(["指标","Tiny","Nano","单位"],[[k,"%.4f"%bench["tiny",k],"%.4f"%bench["nano",k],u] for k,u in (("Throughput","张/s"),("Latency","ms"),("GPU Compute Time","ms"),("Enqueue Time","ms"),("H2D Latency","ms"),("D2H Latency","ms"),("Total Host Walltime","s"),("Total GPU Compute Time","s"))])
para("每个引擎使用同一张真实图预处理生成的 input.bin，单 stream、batch=1；测试命令配置 warmUp=1000 ms、duration=10 s，表中累计时间直接摘自各次日志。延迟行报告算术平均。Enqueue 描述 CPU 提交工作时间，可能和 GPU 执行重叠；不应将其再加到 Latency。引擎测试不涉及 JPEG 解码或 NMS。")
para("Nano 的该次日志记录 113 次有效查询、有效墙钟 2.56126 秒。即使命令的 duration 参数相同，两次日志的有效窗口也可能不同；直接比较两次总秒数不能推断模型快慢。三轮配对端到端实验与全量评测提供了额外的速度证据。")
section("9　真实录像的板上推理")
v=read("video_result.json")
para("输入为 OpenCV 测试库中的室外连续录像 768x576.avi。源文件含 %d 帧，%.0f FPS，时长 %.1f 秒。程序在开发板上逐帧解码、推理、绘框并写入 MJPEG；全部 %d 帧均成功写出，共产生 %d 个逐帧检测框。同一人物可在多帧重复出现，框数不能解释为独立行人数。"%(v["frames"],v["input_fps"],v["frames"]/v["input_fps"],v["frames"],v["boxes"]))
para("该次完整视频处理耗时 %.2f 秒，含读盘、绘图与编码的处理速度 %.2f FPS。源视频播放帧率维持 25 FPS；实时处理能力取决于实际处理耗时。这次录像任务与另外的构建任务时间有交叠，速度仅描述这次运行。公开演示文件 real_demo.mp4 由板上生成的 AVI 转码，保留完整时间顺序。"% (v["wall_s"],v["encoded_fps"]))
doc.add_picture(str(root/"video_frame.jpg"),width=Inches(5.7))
md.extend(["![板上输出第 51 帧](video_frame.jpg)",""])
para("第 51 帧中，近处行人与右上方车辆有检测框。画面左侧草坪附近也出现 person 标签，值得逐帧复核。这段视频没有逐帧人工标注，因此只用于观察遮挡、重复检测和连续处理，不用其计算 Precision。")
section("10　问题、解决过程与可复现性")
para("板上默认 Python 缺少 PyTorch，但已具备 TensorRT、CUDA 和 OpenCV，直接部署官方 ONNX 避免了改动现有驱动。约 1.6 GiB 的初始空闲空间不足以保存完整训练归档。Windows 保存归档，开发板仅接收完整有标注验证图片，按 500 张传输和解包，确认 5,000 个 ID 后运行。")
para("第二个引擎构建期间出现过 SSH 握手超时。恢复后让模型构建与正式测试按顺序执行。实测日志使用设备自身时钟；耗时使用单调计时器，未用两台机器的日历时钟相减。板端未升级系统、内核、glibc 或驱动。")
para("可复现顺序：准备 COCO 归档，运行 assemble_val.py 将官方标注与图片核对，再用 stage_val.py 传输。下载 YOLOX 官方的 yolox_tiny.onnx 与 yolox_nano.onnx，保存为 tiny.onnx 和 nano.onnx。分别用 trtexec --onnx=<模型>.onnx --saveEngine=<模型>.engine --workspace=256 --fp16 --buildOnly 在目标板构建。")
para("运行原实验的 prepare_data.py 生成固定 100 图控制集和 benchmark_input.py 生成真实输入张量，按 controlled.sh 复测两种执行方式。Windows 端依次运行 python run_full.py tiny --pipeline 和 python run_full.py nano --pipeline。coco_metrics.py 使用官方标注与逐框预测评分，summarize.py 聚合计时。")
para("源码使用 YOLOX 0.1.1rc0 权重。数据来源为 COCO 2017 官方归档，真实录像取自 OpenCV opencv_extra 的 testdata/cv/video/768x576.avi。演示时打开 real_demo.mp4；如要复现原始输出，运行 real_video.py。")
para("成员姓名、实际分工和工时由三名组员按真实记录填写。尚无可核对的个人工时数据。")
section("11　官方 test2017 盲测与板级遥测")
sample=(root/"tegrastats.log").read_text()
gpu=[int(x) for x in re.findall(r"GR3D_FREQ (\d+)%",sample)]
temps=[float(x) for x in re.findall(r"GPU@([\d.]+)C",sample)]
ram=[int(x) for x in re.findall(r"RAM (\d+)/",sample)]
para("以约 1 秒间隔在盲测期间读取 %d 个 tegrastats 样本。板级 RAM 范围 %d–%d MB，GR3D 利用率范围 %d–%d%%，GPU 温度 %.1f–%.1f ℃。窗口包含准备或传输阶段，只用于说明运行期间的系统状态。"%(len(ram),min(ram),max(ram),min(gpu),max(gpu),min(temps),max(temps)))
if (root/"blind_summary.json").exists():
    blind=read("blind_summary.json")
    para("选用验证集吞吐较高的 Nano 完成全部 %s 张 test2017 推理，逐一核对官方 ID。累积流水线墙钟时间 %.2f 秒，端到端 %.2f FPS，共输出 %s 个检测框。Windows 分批经 SCP 上传 JPEG 归档，板端预读每组压缩字节，测速包含解码、预处理、GPU 执行及拷贝、后处理。文件传输、归档读取和预热不计入 FPS。"%(format(blind["images"],","),blind["seconds"],blind["fps"],format(blind["boxes"],",")))
else:
    para("盲测运行中。正式结果以所有 40,670 个图像 ID 与官方测试索引逐一匹配为完成条件。")
section("附录　材料与结果定位")
table(["课程要求","复核材料"],[["材料与组员","Word 实验报告、课堂 PPT；姓名与实际工时待组员填写"],["训练及模型来源","COCO 预训练 ONNX，0.1.1rc0 发布；未进行本地重训"],["引擎优化与性能","controlled.sh、tiny.bench.log、nano.bench.log、build.log、nano_build.log"],["完整验证集精度与系统 FPS","measurements/*_pipeline_full/complete.json、coco_metrics.json、report_data.json"],["逐图分阶段性能与流水线","profile_detector.py、summarize.py、control_*.json"],["视频实机演示","real_video.py、video_result.json、real_demo.mp4；原始输入为连续录像"]])
para("公开来源：https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0 ；https://cocodataset.org/#download ；https://github.com/opencv/opencv_extra/blob/4.x/testdata/cv/video/768x576.avi 。")
doc.save(root/"Project1-实验报告.docx")
(root/"README.md").write_text("\n".join(md),encoding="utf-8")
(root/"report_data.json").write_text(json.dumps(dict(full=full,coco=coco,control={m:{s:control[m,s] for s in ("serial","pipe")} for m in models},bench={m:{k:v for (key,k),v in bench.items() if key==m} for m in models}),indent=2))
