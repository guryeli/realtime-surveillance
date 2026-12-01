"""Runs and summarizes all ABODA replay experiments -> results/aboda.json"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_aboda as R
import replay_m1 as M
from app.core.settings import AbandonedSettings

VIDS = [f'video{i}' for i in range(1, 12)]
out = {'base': {}, 'strat': {}, 'conf': {}, 'degr': {}, 'info': {}}
for v in VIDS:
    p = f'cache/base_{v}.npz'
    if not os.path.exists(p):
        continue
    c = R.load(p)
    out['info'][v] = {'n': int(c['n']), 'fps': float(c['fps']), 'bright_mean': float(np.mean(c['bright'])),
                      'bright_std': float(np.std(c['bright'])), 'sharp_med': float(np.median(c['sharp'])),
                      'ms_med': float(np.median(c['ms']))}
    R.CONF = 0.30; R.MEM = 0.0     # v1.0: previous application version
    for k in (4, 9, 14, 19, 29):
        out['base'].setdefault('v10', {}).setdefault(v, {})[k] = R.replay(c, R.select_frames(c, k, 'stride'))
        out['base'].setdefault('v11', {}).setdefault(v, {})[k] = M.replay(c, R.select_frames(c, k, 'stride'))
    for s in ('random', 'sharp', 'motion'):
        for k in (9, 19, 29):
            seeds = range(5) if s == 'random' else [0]
            res = [M.replay(c, R.select_frames(c, k, s, sd)) for sd in seeds]
            out['strat'].setdefault(s, {}).setdefault(v, {})[k] = res
    for cf in (0.15, 0.30):
        for k in (4, 9, 29):
            out['conf'].setdefault(str(cf), {}).setdefault(v, {})[k] = M.replay(c, R.select_frames(c, k, 'stride'), settings=AbandonedSettings(conf_threshold=cf))
    print(v, 'base ok', flush=True)
for flt in ('snow', 'fog', 'lowlight', 'rotate'):
    for v in VIDS:
        p = f'cache/{flt}_{v}.npz'
        if not os.path.exists(p):
            continue
        c = R.load(p)
        for k in (9, 19, 29):
            out['degr'].setdefault(flt, {}).setdefault(v, {})[k] = M.replay(c, R.select_frames(c, k, 'stride'))
        out['info'].setdefault(v, {})[f'bright_{flt}'] = float(np.mean(c['bright']))
# --- Alarm verification: manually verified location of the abandoned object (1280×720). An alarm whose box centre is
#     within ≤ 150 px of this point is correct (tp=True), otherwise false. Locations were set by inspecting each alarm frame
#     (fig/alarms_v11.jpg); the real object in video11 is the orange bag standing on the floor.
GT = {'video1': (318, 526), 'video7': (278, 179), 'video9': (796, 259), 'video10': (366, 325), 'video11': (1040, 390)}


import cv2
ROT = cv2.getRotationMatrix2D((640, 360), 10, 1.12)   # same transform as 'rotate' in degrade.py


def mark(al, v, flt=None):
    for a in al:
        b = a['bbox']; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if v in GT:
            gx, gy = GT[v]
            if flt == 'rotate':
                gx, gy = ROT @ np.array([gx, gy, 1.0])
            a['tp'] = bool(np.hypot(cx - gx, cy - gy) <= 150)
        else:
            a['tp'] = False


for sec in ('base', 'conf', 'degr'):
    for key, dd in out[sec].items():
        for v, d in dd.items():
            for k, al in d.items():
                mark(al, v, key if sec == 'degr' else None)
for _, dd in out['strat'].items():
    for v, d in dd.items():
        for k, L in d.items():
            for al in L:
                mark(al, v)
json.dump(out, open('results/aboda.json', 'w'), indent=1)
print('ok')
