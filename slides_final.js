const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const d = JSON.parse(fs.readFileSync(path.join(__dirname,"report_data.json"),"utf8"));
const deck = new pptxgen();
deck.layout = "LAYOUT_WIDE";
deck.theme = {headFontFace:"Microsoft YaHei",bodyFontFace:"Microsoft YaHei"};
deck.title = "Jetson Nano 目标检测实测";
deck.addSection({title:"硬件部署与实验"});
deck.defineSlideMaster({title:"FRAME",background:{color:"F4F7F5"},objects:[
  {placeholder:{options:{name:"heading",type:"title",x:.55,y:.38,w:12.3,h:.75,fontSize:29,bold:true,color:"154A40"}}},
  {text:{text:"Jetson Nano  /  COCO 2017  /  TensorRT",options:{x:.6,y:7.12,w:6,h:.22,fontSize:10,color:"536D64"}}}
]});
function slide(name){
  const s=deck.addSlide({masterName:"FRAME",sectionTitle:"硬件部署与实验"});
  s.addText(name,{placeholder:"heading"});return s;
}
function note(s,t){s.addText(t,{isTextBox:true,x:.7,y:5.9,w:11.9,h:.96,fontSize:17,color:"245448",margin:.09});}
function table(s,head,rows){
  s.addTable([head.map(text=>({text,options:{bold:true,color:"FFFFFF",fill:"246957"}})),...rows],{
    x:.7,y:1.5,w:11.9,h:3.9,border:{type:"solid",pt:.6,color:"D4E1DA"},fontSize:17,color:"17372F",margin:.11,
    valign:"middle",fill:"FFFFFF",autoPage:false});
}
const names=["tiny","nano"];
const model=m=>"YOLOX-"+m[0].toUpperCase()+m.slice(1);
const f=(n,p=2)=>n.toFixed(p);
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
let s=slide("从单图推理到连续视频：Jetson Nano 目标检测");
table(s,["实验问题","证据"],[["模型选择","Tiny 与 Nano 共享预处理和检测头解码规则，逐一测量速度与精度。"],["优化效果","100 张相同输入、串行与三阶段流水线、各重复三轮。"],["泛化与部署","全部 5,000 张有标注的 val2017 图片，另测一段连续室外实拍录像。"]]);
note(s,"小组成员、实际分工和工时待三位组员按记录填写。");
s=slide("同一开发板、同一部署条件");
table(s,["项目","配置"],[["硬件与软件","Jetson Nano 4 GB，CUDA 10.2.300，TensorRT 8.2.1.8，OpenCV 4.1.1"],["模型","YOLOX 官方 COCO 预训练权重，ONNX → 板上 TensorRT FP16，batch=1"],["数据","Windows 保存归档；SCP 分块传输，按官方标注核对 5,000 个 image_id。"],["决策阈值","置信度 0.30，分类别 NMS 0.45，正确匹配要求 IoU ≥ 0.50。"]]);
note(s,"训练参数沿用官方发布版本。test2017 公开索引没有框标注，精度在完整 val2017 上测量。");
s=slide("流水线重叠相邻帧的 CPU 与 GPU 工作");
table(s,["执行者","处理第 i 帧时","计时边界"],[["准备线程","解码第 i+1 帧，缩放、补边、转换布局","预读 JPEG 本身在计时外"],["主线程 + GPU","H2D → TensorRT → D2H","保留独立的输出副本"],["后处理线程","解码第 i−1 帧的检测框并执行 NMS","含筛框与坐标还原"]]);
note(s,"单个 CUDA 上下文由主线程使用。限制在途任务数，同时计入流水线填充、排空与等待。");
s=slide("三轮配对实验：流水线带来多少吞吐提升？");
const rows=names.map(m=>{const a=d.control[m];const x=mean(a.serial),y=mean(a.pipe);return [model(m),f(x),f(y),"+"+f((y/x-1)*100,1)+"%"];});
table(s,["模型","串行均值 / FPS","流水线均值 / FPS","提升"],rows);
note(s,"同模型、同图、同阈值，聚合 TP、FP 与匹配 IoU 复核一致。逐轮波动和阶段 P95 见实验报告。");
s=slide("完整 val2017：速度与漏检之间的取舍");
table(s,["模型","系统 FPS","Precision","Recall","匹配框 mIoU","部署阈值 AP"],names.map(m=>{const a=d.full[m];return [model(m),f(a.fps),f(100*a.precision)+"%",f(100*a.recall)+"%",f(100*a.matched_mIoU)+"%",f(d.coco[m].AP,3)];}));
note(s,"mIoU 仅对匹配成功的框求均值。Recall 计入漏检，AP 按官方 COCO 规则对多组 IoU 阈值求平均。");
s=slide("完整数据集的阶段计时与内存");
table(s,["模型","JPEG 解码","预处理","推理及拷贝","后处理","峰值 RSS"],names.map(m=>{const a=d.full[m];return [model(m),...["decode","preprocess","infer_and_copies","postprocess"].map(k=>f(a.stages[k].mean)),f(a.peak_RSS_MiB,1)+" MiB"]; }));
note(s,"单位为 ms/图。并发阶段可以重叠；逐列求和不能得到流水线帧间隔。峰值 RSS 包含运行库和评测记录。");
s=slide("trtexec：设备计算与主机传输");
const keys=["Throughput","Latency","GPU Compute Time","Enqueue Time","H2D Latency","D2H Latency","Total Host Walltime","Total GPU Compute Time"];
s.addTable([["指标","Tiny","Nano","单位"],...keys.map((k,i)=>[k,f(d.bench.tiny[k],3),f(d.bench.nano[k],3),i===0?"张/s":i<6?"ms":"s"])],{x:.8,y:1.28,w:11.6,h:4.55,fontSize:15,border:{pt:.5,color:"B8CDC0"},margin:.05,fill:"FFFFFF"});
note(s,"输入来自一张真实图片的 FP32 张量；Latency 与 GPU Compute Time 报均值，最后两行是实测累计时间。");
s=slide("真实录像：100 帧端到端处理");
s.addImage({path:path.join(__dirname,"video_frame.jpg"),x:.7,y:1.4,w:6.8,h:5.1});
s.addText("室外实拍 · 第 51 帧\n\n768 × 576，25 FPS\n源片 4 秒，处理 100/100 帧\n\n绿色框由板上推理生成。近处行人可辨，左侧草地附近出现疑似误检。\n\n播放文件：real_demo.mp4",{isTextBox:true,x:7.9,y:1.6,w:4.7,h:4.9,fontSize:18,color:"224C42"});
s=slide("部署选择");
table(s,["目标","判断依据"],[["需要更高吞吐","比较完整系统 FPS 和三轮同图复测，并单独计入录像输出成本。"],["需要更少漏检","比较完整验证集 Recall、AP 和分尺度 AP，结合场景中小目标的数量。"],["需要控制资源","比较引擎大小和峰值 RSS；CPU / GPU 共用内存，板上串行构建引擎。"]]);
note(s,"原始日志、逐图预测、阶段时长和视频源均在实验工程中留有记录。");
deck.writeFile({fileName:path.join(__dirname,"Project1-全量实测.pptx")});
