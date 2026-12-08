"""Evaluate one TRT model. Keep JPEG I/O and scoring out of timed sections."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import resource
from time import perf_counter as clock

from detector import Detector, overlap, cv2, np


def prepare(raw):
    start = clock()
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    decoded = clock()
    tensor, geometry = model.preprocess(image)
    return tensor, geometry, decoded-start, clock()-decoded


def finish(output, geometry):
    start = clock()
    detections = model.postprocess(output, geometry, with_scores=True)
    return detections, clock()-start


def execute(batch, pipeline, before, after):
    # CUDA context stays on the main thread. At most one pending job per CPU stage.
    results, timings = [], []
    pending_post = None
    start = clock()
    if pipeline:
        pending_pre = before.submit(prepare, batch[0])
    for i, raw in enumerate(batch):
        tensor, geometry, decode, pre = pending_pre.result() if pipeline else prepare(raw)
        if pipeline and i+1 < len(batch):
            pending_pre = before.submit(prepare, batch[i+1])
        t = clock()
        output = model.infer(tensor)
        infer = clock()-t
        if pending_post is not None:
            result, post = pending_post.result()
            results.append(result)
            timings[-1].append(post)
        timings.append([decode,pre,infer])
        if pipeline:
            pending_post = after.submit(finish, output, geometry)
        else:
            result, post = finish(output, geometry)
            results.append(result)
            timings[-1].append(post)
    if pending_post is not None:
        result, post = pending_post.result()
        results.append(result)
        timings[-1].append(post)
    return results, timings, clock()-start


def score(detections, truths, categories):
    used, ious, fp = set(), [], 0
    for cls, box, confidence in detections:
        best, best_iou, crowd = None, 0, False
        for annotation in truths:
            if annotation['category_id'] != categories[cls] or annotation['id'] in used:
                continue
            x,y,w,h = annotation['bbox']
            gt = np.array([x,y,x+w,y+h])
            if annotation['iscrowd']:
                wh = np.maximum(0,np.minimum(box[2:],gt[2:])-np.maximum(box[:2],gt[:2]))
                crowd |= wh.prod()/max(1e-9,(box[2:]-box[:2]).prod()) >= .5
            else:
                value = overlap(box,gt[None,:])[0]
                if value > best_iou:
                    best, best_iou = annotation['id'], value
        if best_iou >= .5:
            used.add(best)
            ious.append(best_iou)
        elif not crowd:
            fp += 1
    return ious, fp


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('engine')
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pipeline', action='store_true')
    args = parser.parse_args()
    model = Detector(args.engine)
    data = json.loads((args.folder/'split.json').read_text())
    categories = sorted(c['id'] for c in data['categories'])
    gt = defaultdict(list)
    for a in data['annotations']:
        gt[a['image_id']].append(a)
    predictions = []
    timings, ious, elapsed, fp = [], [], 0, 0
    with ThreadPoolExecutor(1) as before, ThreadPoolExecutor(1) as after:
        for offset in range(0,len(data['images']),25):
            group = data['images'][offset:offset+25]
            raw = [np.frombuffer((args.folder/i['file_name']).read_bytes(),np.uint8) for i in group]
            if offset == 0:
                execute([raw[0]]*5,args.pipeline,before,after)
            results, stages, duration = execute(raw,args.pipeline,before,after)
            elapsed += duration
            timings.extend(stages)
            for item,detections in zip(group,results):
                for cls, box, confidence in detections:
                    x, y, xx, yy = map(float, box)
                    predictions.append(dict(image_id=item["id"], category_id=categories[cls],
                                            bbox=[x,y,xx-x,yy-y], score=confidence))
                matches, errors = score(detections,gt[item['id']],categories)
                ious.extend(matches)
                fp += errors
    args.output.write_text(json.dumps(dict(predictions=predictions,images=[i['id'] for i in data['images']],tp=len(ious),fp=fp,
        gt=sum(not a['iscrowd'] for a in data['annotations']),iou_sum=sum(ious),seconds=elapsed,
        stages_ms=(1000*np.array(timings)).tolist(),rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
