"""Replay of the application's abandoned object module v1.1 (app/modules/abandoned.py) on the cache.
The state machine and tracker are the application's OWN classes (PersistentTracker, OwnershipLogic); only the YOLO
inference is read from the cache. Hence the evaluated system = the deployed system."""
import sys, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from app.modules.abandoned import PersistentTracker, OwnershipLogic, distance_thresholds
from app.core.settings import AbandonedSettings

BAGS = [24, 26, 28]


def replay(c, sel, W=1280, H=720, settings=None):
    s = settings or AbandonedSettings()
    own, det = distance_thresholds(s, W, H)
    tp, tb = PersistentTracker(s.conf_threshold, s.persist_seconds), PersistentTracker(s.conf_threshold, s.persist_seconds)
    logic = OwnershipLogic(own, det, s.abandonment_seconds, s.init_seconds)
    fps = float(c['fps']); idx = c['det_idx']; boxes = c['det_boxes']
    alarms = []; last = -1e9
    for j in sel:
        t = idx[j] / fps
        b = boxes[j]
        b = b[b[:, 4] >= 0.10] if len(b) else np.zeros((0, 6), np.float32)
        persons = tp.update(b[b[:, 5] == 0], (H, W), t)
        bags = tb.update(b[np.isin(b[:, 5], BAGS)], (H, W), t)
        for bid in logic.step({k: v[0] for k, v in persons.items()}, {k: v[0] for k, v in bags.items()}, t):
            if t - last > 2.0:
                last = t
                alarms.append({'t': round(t, 2), 'frame': int(idx[j]), 'bag': bid, 'bbox': [float(x) for x in bags[bid][0]]})
    return alarms
