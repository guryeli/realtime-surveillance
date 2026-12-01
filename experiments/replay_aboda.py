"""One-to-one replay of the previous application version's abandoned object module (v1.0:
ByteTrack + ownership state machine, 80/150 px, 5 s) on cached YOLOv8m detections.
Frame selection strategies: stride (fixed step), random (random within the window),
sharp (sharpest frame in the window; Laplacian variance), motion (largest frame difference in the window)."""
import numpy as np, sys, os, json
from types import SimpleNamespace
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.engine.results import Boxes

TRK = SimpleNamespace(tracker_type='bytetrack', track_high_thresh=0.25, track_low_thresh=0.1,
                      new_track_thresh=0.25, track_buffer=30, match_thresh=0.8, fuse_score=True)
OWN, DET, ABAN = 80.0, 150.0, 5.0
CONF = float(os.environ.get("ABODA_CONF", "0.30"))
MEM = 0.0      # memory / state inheritance time for a lost bag track (s); 0 = off (application v1.0)
INH_IOU = 0.3  # a new track inherits the state of an old track if they overlap by more than this IoU
STAT_PX = 15.0 # a bag is stationary if its centre moved less than this over the last 1 s
BAGS = {24, 26, 28}


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def select_frames(c, k, strategy, seed=0):
    idx = c['det_idx']; n = int(c['n'])
    if strategy == 'stride':
        return [i for i in range(len(idx)) if idx[i] % (k + 1) == 0]
    rng = np.random.default_rng(seed)
    win = k + 1
    out = []
    for start in range(0, n, win):
        cand = [j for j in range(len(idx)) if start <= idx[j] < start + win] if False else None
        lo = np.searchsorted(idx, start); hi = np.searchsorted(idx, start + win)
        cand = list(range(lo, hi))
        if not cand:
            continue
        if strategy == 'random':
            out.append(int(rng.choice(cand)))
        elif strategy == 'sharp':
            out.append(max(cand, key=lambda j: c['sharp'][idx[j]]))
        elif strategy == 'motion':
            out.append(max(cand, key=lambda j: c['diff'][idx[j]]))
    return out


def replay(c, sel, keep_frames=False):
    fps = float(c['fps']); idx = c['det_idx']; boxes = c['det_boxes']
    tr = BYTETracker(TRK)
    bags = {}; alarms = []; last_alarm = -1e9
    for j in sel:
        t = idx[j] / fps
        b = boxes[j]
        if len(b):
            b = b[b[:, 4] >= CONF]
        if len(b):
            res = Boxes(np.asarray(b, np.float32), (720, 1280)).cpu().numpy()
            tracks = tr.update(res)
        else:
            tracks = tr.update(Boxes(np.zeros((0, 6), np.float32), (720, 1280)).cpu().numpy())
        persons = {}; bagrec = []
        for row in tracks:
            x1, y1, x2, y2, tid, sc, cl = row[:7]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if int(cl) == 0:
                persons[int(tid)] = (cx, cy)
            elif int(cl) in BAGS:
                bagrec.append((int(tid), (x1, y1, x2, y2)))
        seen_ids = {tid for tid, _ in bagrec}
        if MEM > 0:
            for tid, st in bags.items():
                if tid not in seen_ids and st.get('stat') and t - st['seen'] <= MEM and st['state'] != 'A':
                    bagrec.append((tid, st['bb']))
        for tid, bb in bagrec:
            if tid not in bags and MEM > 0:
                best, bi = None, INH_IOU
                for otid, ost in bags.items():
                    if otid in seen_ids or t - ost['seen'] > MEM or 'bb' not in ost:
                        continue
                    io = _iou(bb, ost['bb'])
                    if io >= bi:
                        best, bi = otid, io
                if best is not None:
                    o = bags.pop(best)
                    bags[tid] = {**o, 'hist': list(o.get('hist', []))}
            st = bags.setdefault(tid, {'state': 'U', 'det_t': None, 'fired': False, 'seen': t, 'hist': []})
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            if tid in seen_ids:
                st['seen'] = t; st['bb'] = bb
                st['hist'] = [(tt, x, y) for tt, x, y in st['hist'] if t - tt <= 1.0] + [(t, cx, cy)]
                xs = [h[1] for h in st['hist']]; ys = [h[2] for h in st['hist']]
                st['stat'] = (st['hist'][-1][0] - st['hist'][0][0] >= 0.5 and
                              max(xs) - min(xs) < STAT_PX and max(ys) - min(ys) < STAT_PX)
            if persons:
                d = min(np.hypot(cx - px, cy - py) for px, py in persons.values())
            else:
                d = np.inf
            if st['state'] == 'U':
                if d <= OWN: st['state'] = 'O'
            elif st['state'] == 'O':
                if d > DET: st['state'] = 'D'; st['det_t'] = t
            elif st['state'] == 'D':
                if d <= OWN: st['state'] = 'O'; st['det_t'] = None
            if st['state'] == 'D' and st['det_t'] is not None and t - st['det_t'] >= ABAN:
                st['state'] = 'A'
            if st['state'] == 'A' and not st['fired']:
                st['fired'] = True
                if t - last_alarm > 2.0:
                    last_alarm = t
                    alarms.append({'t': round(t, 2), 'frame': int(idx[j]), 'bag': tid,
                                   'bbox': [float(v) for v in bb]})
        for tid in [k for k, v in bags.items() if t - v['seen'] > 60]:
            del bags[tid]
    return alarms


def load(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


if __name__ == '__main__':
    import glob
    cache_glob, out = sys.argv[1], sys.argv[2]
    ks = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '1,3,5,9,19,29').split(',')]
    strategies = (sys.argv[4] if len(sys.argv) > 4 else 'stride').split(',')
    rows = []
    for p in sorted(glob.glob(cache_glob)):
        c = load(p); vid = os.path.basename(p).split('_', 1)[1].replace('.npz', '')
        for k in ks:
            for s in strategies:
                seeds = range(5) if s == 'random' else [0]
                for sd in seeds:
                    sel = select_frames(c, k, s, sd)
                    al = replay(c, sel)
                    rows.append({'video': vid, 'k': k, 'strategy': s, 'seed': sd, 'n_analysed': len(sel),
                                 'alarm': bool(al), 'first_t': al[0]['t'] if al else None,
                                 'n_alarms': len(al), 'alarms': al})
        print(vid, 'done', flush=True)
    json.dump(rows, open(out, 'w'), indent=1)
