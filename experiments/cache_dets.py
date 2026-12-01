"""Caches YOLOv8m (COCO) person+bag detections on the ABODA videos.
Same settings as the application's abandoned object module: 1280x720 processing, imgsz 640,
IoU 0.45, classes person/backpack/handbag/suitcase; detections are stored down to conf 0.10.
Fast per-frame quality measures (sharpness, frame difference, brightness) are also written.
Usage: python cache_dets.py <video> <out.npz> [--stride 5] [--model yolov8m.pt] [--degrade none]
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import argparse, time, sys, os

def objarr(lst):
    import numpy as _np
    o = _np.empty(len(lst), dtype=object)
    for i, v in enumerate(lst):
        o[i] = v
    return o

import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from degrade import apply as degrade_apply

ap = argparse.ArgumentParser()
ap.add_argument('video'); ap.add_argument('out')
ap.add_argument('--stride', type=int, default=2)
ap.add_argument('--model', default='yolov8m.pt')
ap.add_argument('--imgsz', type=int, default=640)
ap.add_argument('--conf', type=float, default=0.30)
ap.add_argument('--degrade', default='none')
ap.add_argument('--device', default='cpu')
a = ap.parse_args()

from ultralytics import YOLO
model = YOLO(a.model)
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
idx, prev = -1, None
det_idx, det_boxes, ms = [], [], []
part = a.out + '.partial.npz'
import os as _os
if _os.path.exists(part):
    _z = np.load(part, allow_pickle=True)
    det_idx, det_boxes, ms = list(_z['det_idx']), list(_z['det_boxes']), list(_z['ms'])
done_upto = det_idx[-1] if det_idx else -1
sharp, diff, bright = [], [], []
hist = np.zeros(256, np.float64)
rng = np.random.default_rng(42)
while True:
    ok, f = cap.read()
    if not ok:
        break
    idx += 1
    f = cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA if f.shape[1] > 1280 else cv2.INTER_LINEAR)
    if a.degrade != 'none':
        f = degrade_apply(f, a.degrade, idx, rng)
    g = cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY)
    sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
    diff.append(float(np.mean(cv2.absdiff(g, prev))) if prev is not None else 0.0)
    bright.append(float(g.mean()))
    if idx % 10 == 0:
        hist += np.bincount(g.ravel(), minlength=256)
    prev = g
    if idx % a.stride or idx <= done_upto:
        continue
    t0 = time.perf_counter()
    r = model.predict(f, imgsz=a.imgsz, conf=a.conf, iou=0.45, classes=[0, 24, 26, 28],
                      device=a.device, verbose=False)[0]
    ms.append((time.perf_counter() - t0) * 1000)
    b = r.boxes
    arr = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                          b.cls.cpu().numpy()[:, None]], 1) if len(b) else np.zeros((0, 6))
    det_idx.append(idx); det_boxes.append(arr.astype(np.float32))
    if len(det_idx) % 150 == 0:
        np.savez_compressed(part, det_idx=np.array(det_idx), det_boxes=objarr(det_boxes), ms=np.array(ms))
np.savez_compressed(a.out, fps=fps, n=idx + 1, det_idx=np.array(det_idx),
                    det_boxes=objarr(det_boxes), ms=np.array(ms),
                    sharp=np.array(sharp), diff=np.array(diff), bright=np.array(bright), hist=hist,
                    stride=a.stride, degrade=a.degrade, model=a.model)
if _os.path.exists(part):
    _os.remove(part)
print('done', a.video, a.degrade, idx + 1, 'frames', np.median(ms) if ms else 0, 'ms')
