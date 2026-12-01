"""Additional measures (continuous values over all 11 videos):
 (1) Bag coverage per frame selection method: share of 1 s slots that contain a bag detection with
     conf>=0.20 in the reference (every 5th frame) and also contain one in the selected frames.
 (2) Detection retention under degradation: share of conf>=0.20 person/bag detections on the clean frame
     (pseudo-labels) found again with IoU>=0.5 on the same degraded frame.
 (3) Condition-specific k* from the retention rate: n = ceil(ln(1-q)/ln(1-p)) analyses within a D s window;
     k* = min(K_max, floor(f*D/n) - 1). Then the condition-specific λ plan and sustainable FPS in scenario S3."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import replay_aboda as R
import cv2
ROT = cv2.getRotationMatrix2D((640, 360), 10, 1.12)
from app.core.scheduler import plan_schedule
V = [f'video{i}' for i in range(1, 12)]
BAG = [24, 26, 28]; TH = 0.20; F = 30.0
FLT = ['snow', 'fog', 'lowlight', 'rotate']


def dets(c, j, cls):
    b = c['det_boxes'][j]
    if not len(b): return np.zeros((0, 6))
    return b[(b[:, 4] >= TH) & np.isin(b[:, 5], cls)]


def iou_m(a, b):
    if not len(a) or not len(b): return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def matched(ref, deg):
    m = iou_m(ref[:, :4], deg[:, :4]); n = 0; used = set()
    for i in np.argsort(-ref[:, 4]):
        if m.shape[1] == 0: break
        js = [j for j in np.argsort(-m[i]) if j not in used and m[i, j] >= 0.5]
        if js: used.add(js[0]); n += 1
    return n, len(deg) - len(used)


out = {'cover': {}, 'retain': {}, 'kstar': {}, 'plans': {}}
base = {v: R.load(f'cache/base_{v}.npz') for v in V if os.path.exists(f'cache/base_{v}.npz')}
# (1) kapsama
for s in ('stride', 'random', 'sharp', 'motion'):
    for k in ((4, 9, 14, 19, 29) if s == 'stride' else (9, 19, 29)):
        hit = tot = 0; vals = []
        for sd in (range(5) if s == 'random' else [0]):
            h = t = 0
            for v, c in base.items():
                idx = c['det_idx']
                has = np.array([len(dets(c, j, BAG)) > 0 for j in range(len(idx))])
                bins = idx // 30
                ref = set(bins[has])
                sel = R.select_frames(c, k, s, sd)
                got = {bins[j] for j in sel if has[j]}
                h += len(ref & got); t += len(ref)
            vals.append(100 * h / max(t, 1))
        out['cover'].setdefault(s, {})[k] = {'mean': float(np.mean(vals)), 'min': float(np.min(vals)), 'max': float(np.max(vals)), 'nbins': t}
# k=4 reference (full cache) = 100% by definition
# (2) korunum
for flt in FLT:
    acc = {'p': [0, 0, 0], 'b': [0, 0, 0]}; nv = 0
    for v, c in base.items():
        p = f'cache/{flt}_{v}.npz'
        if not os.path.exists(p): continue
        d = R.load(p); nv += 1
        pos = {int(i): j for j, i in enumerate(c['det_idx'])}
        for jd, i in enumerate(d['det_idx']):
            if int(i) not in pos: continue
            jc = pos[int(i)]
            for key, cls in (('p', [0]), ('b', BAG)):
                r = dets(c, jc, cls); g = dets(d, jd, cls)
                if flt == 'rotate' and len(r):     # move the pseudo-labels with the same geometric transform
                    r = r.copy()
                    for q in range(len(r)):
                        x1, y1, x2, y2 = r[q, :4]
                        P = ROT @ np.array([[x1, x2, x1, x2], [y1, y1, y2, y2], [1, 1, 1, 1]], float)
                        r[q, :4] = [P[0].min(), P[1].min(), P[0].max(), P[1].max()]
                    inside = (r[:, 0] >= 0) & (r[:, 1] >= 0) & (r[:, 2] <= 1280) & (r[:, 3] <= 720)
                    r = r[inside]
                m, fp = matched(r, g)
                acc[key][0] += m; acc[key][1] += len(r); acc[key][2] += fp
    out['retain'][flt] = {'n_videos': nv, 'person': 100 * acc['p'][0] / max(acc['p'][1], 1), 'bag': 100 * acc['b'][0] / max(acc['b'][1], 1),
                          'person_new': acc['p'][2], 'person_ref': acc['p'][1], 'bag_ref': acc['b'][1]}
# (3) k* and plan
KMAX = {'anomaly': 3, 'weapon': 6, 'abandoned': 19, 'face': 5}
D = {'anomaly': 1.0, 'weapon': 1.0, 'abandoned': 5.0, 'face': 1.0}   # window (s) in which the module must see the object at least once
Q = 0.99
DT = {"anomaly": 49, "weapon": 55, "abandoned": 31, "face_detect": 83, "face_match": 46, 'face_match_active': 46}


def kstar(p, task):
    if p >= 0.999: return KMAX[task]
    n = math.ceil(math.log(1 - Q) / math.log(1 - max(p, 1e-3)))
    return int(max(0, min(KMAX[task], math.floor(F * D[task] / n) - 1)))


conds = {'none': (1.0, 1.0)}
# the clean condition is the pseudo-label (p = 1); under degradation p = retention rate. The abandoned module uses bag retention, the others person retention
for flt, r in out['retain'].items():
    if r['n_videos'] == 0: continue
    conds[flt] = (r['person'] / 100, r['bag'] / 100)
for cnd, (pp, pb) in conds.items():
    ks = {t: kstar(pb if t == 'abandoned' else pp, t) for t in KMAX}
    p = {'person': pp, 'bag': pb}
    pl = plan_schedule(['anomaly', 'weapon', 'abandoned', 'face'], DT, ks, F, 'lambda', 0)
    f_eff = min(F, 1000.0 / pl.mean_load_ms)
    out['kstar'][cnd] = {'p': p, 'kmax': ks}
    out['plans'][cnd] = {'U': pl.mean_load_ms, 'fps': f_eff, 'k': {t: e.skip for t, e in pl.entries.items()}}
json.dump(out, open('results/ext.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
