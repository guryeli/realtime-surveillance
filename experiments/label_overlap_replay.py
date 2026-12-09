"""Multiple bag tracks and overlapping labels in Figures 6 and 12 (ABODA video1.avi).

Replays the application's abandoned object module on cached YOLOv8m detections of EVERY frame of video1.avi and
reproduces the on-frame labels, to measure how often the bag receives a new track id and whether the label of the
DETACHED / ABANDONED track is readable or covered by the labels of other bag tracks.

What is the application's own code (unchanged, imported):
  app/modules/abandoned.py   PersistentTracker (ByteTrack + lost tracks kept 6 s), OwnershipLogic (state machine)
  app/core/settings.py       AbandonedSettings / AlertSettings defaults (conf 0.20, 6 s, 5 s, banner 4 s, ...)
  app/utils/text.py          text_size() (label width/height in the font the application draws with)
What is reproduced here: the drawing order and label rectangle of FrameProcessor._draw_overlay and put_text
(bag labels are drawn in the order of the tracker dictionary, i.e. older ids first; a label is placed above the
top-left corner of its box; the label background is (x-3, y-3) .. (x+w+8, y+h+11)).

Runs. The cached detections are fixed and the tracker is deterministic, so a run differs from another only in WHICH
frames the module analyses. In the live application (λ mode, abandoned k = 3 at ≈24 processed frames/s, video
played in real time) the module analyses about every 5th video frame, and the exact frames depend on the frame
dropping of real-time playback. Run r imitates this with start frame r mod 5 and a step of 4, 5 or 6 video frames
drawn with numpy.random.default_rng(r). The same run index always gives the same result.

Input : results/video1_dets_s1.npz  (python cache_dets.py data/aboda/video1.avi cache/video1_s1.npz --stride 1 --conf 0.10,
                                     reduced to det_idx / det_boxes / fps / n; YOLOv8m@640, 1280x720, CPU)
Output: results/label_overlap_replay.json
Usage : python label_overlap_replay.py [--runs 100] [--font path/to/font.ttf]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from app.core.settings import AbandonedSettings, AlertSettings  # noqa: E402
from app.modules.abandoned import OwnershipLogic, PersistentTracker, distance_thresholds  # noqa: E402
from app.utils import text as apptext  # noqa: E402
from ultralytics.trackers.basetrack import BaseTrack  # noqa: E402

W, H = 1280, 720
PX, PAD = 14, 3                      # label font size and padding used by FrameProcessor._draw_overlay / put_text
WINDOW = (30.0, 65.0)                # seconds of video1.avi in which track ids are counted (bag put down .. alarm + 10 s)
CLEAN = 0.90                         # a label counts as readable if at least 90 % of it is not covered


def make_text_size(font_path):
    if not font_path:
        return lambda s: apptext.text_size(s, PX)
    from PIL import ImageFont
    f = ImageFont.truetype(font_path, PX)

    def ts(s):
        x0, y0, x1, y1 = f.getbbox(s)
        return x1 - x0, y1 - y0
    return ts


def label_rect(bb, txt, ts):
    tw, th = ts(txt)
    x, y = int(bb[0]) + 3, max(0, int(bb[1]) - th - 8)
    return (x - PAD, y - PAD, x + tw + 2 * PAD + 2, y + th + 3 * PAD + 2)


def covered(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, ix) * max(0, iy)


def run(c, r, ts, steps=(4, 5, 6)):
    s, al = AbandonedSettings(), AlertSettings()
    own, det = distance_thresholds(s, W, H)
    BaseTrack.reset_id()
    tp, tb = PersistentTracker(s.conf_threshold, s.persist_seconds), PersistentTracker(s.conf_threshold, s.persist_seconds)
    logic = OwnershipLogic(own, det, s.abandonment_seconds, s.init_seconds)
    fps, n = float(c["fps"]), int(c["n"])
    by_idx = dict(zip(c["det_idx"].tolist(), c["det_boxes"]))
    rng = np.random.default_rng(r)
    i, alarm, frames = r % 5, None, []
    while i < n:
        t = i / fps
        d = by_idx.get(i, np.zeros((0, 6), np.float32)).reshape(-1, 6)
        persons = tp.update(d[d[:, 5] == s.person_class_id], (H, W), t)
        bags = tb.update(d[np.isin(d[:, 5], s.bag_class_ids)], (H, W), t)
        fired = logic.step({k: v[0] for k, v in persons.items()}, {k: v[0] for k, v in bags.items()}, t)
        if fired and alarm is None:
            alarm = (int(fired[0]), t)
        labels = []
        for bid, (bb, live, _) in bags.items():          # same order as the application draws them
            rec = logic.bags.get(bid)
            st = rec.state if rec else "UNASSIGNED"
            el = f" ({int(t - rec.detached_since_t)}s)" if rec and st == "DETACHED" and rec.detached_since_t is not None else ""
            labels.append((int(bid), st, bool(live), label_rect(bb, f"bag#{bid} {st}{el}" + ("" if live else " ·"), ts)))
        vis = {}
        for j, (bid, st, live, rc) in enumerate(labels):
            area = (rc[2] - rc[0]) * (rc[3] - rc[1])
            cov = max([covered(rc, labels[m][3]) for m in range(j + 1, len(labels))] + [0])
            vis[bid] = (st, live, 1.0 - cov / area)
        frames.append((t, vis))
        i += int(rng.choice(steps))

    ids = sorted({b for t, v in frames if WINDOW[0] <= t <= WINDOW[1] for b in v})
    out = {"run": r, "bag_ids_30_65s": len(ids), "alarm_id": None, "alarm_s": None}
    if alarm is None:
        return out
    aid, at = alarm
    banner = [(t, v[aid]) for t, v in frames if at <= t <= at + al.banner_duration_seconds and aid in v]
    clean_ab = [round(t, 2) for t, x in banner if x[0] == "ABANDONED" and x[2] >= CLEAN]
    clean_det = sorted({round(t, 2) for t, v in frames if t <= at
                        for b, x in v.items() if x[0] == "DETACHED" and x[1] and x[2] >= CLEAN})
    out.update({"alarm_id": aid, "alarm_s": round(at, 2),
                "alarm_track_live_during_banner": any(x[1] for _, x in banner),
                "abandoned_label_readable_s": clean_ab,
                "detached_label_readable_live_s": clean_det})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default="results/video1_dets_s1.npz")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--font", default="", help="TTF for label widths (default: the font the application uses)")
    ap.add_argument("--out", default="results/label_overlap_replay.json")
    a = ap.parse_args()
    c = np.load(a.dets, allow_pickle=True)
    ts = make_text_size(a.font)
    font = os.path.basename(a.font) if a.font else os.path.basename(str(getattr(apptext._font(PX, False), "path", "cv2")))
    runs = [run(c, r, ts) for r in range(a.runs)]
    al = [x for x in runs if x["alarm_id"] is not None]
    nid = [x["bag_ids_30_65s"] for x in runs]
    summary = {
        "runs": len(runs), "label_font": font,
        "runs_with_alarm": len(al),
        "alarm_s_median": float(np.median([x["alarm_s"] for x in al])) if al else None,
        "bag_ids_30_65s_median": float(np.median(nid)), "bag_ids_30_65s_min": int(min(nid)), "bag_ids_30_65s_max": int(max(nid)),
        "alarm_track_not_live_during_banner": sum(not x["alarm_track_live_during_banner"] for x in al),
        "abandoned_label_readable_runs": sum(bool(x["abandoned_label_readable_s"]) for x in al),
        "detached_label_readable_live_runs": sum(bool(x["detached_label_readable_live_s"]) for x in al),
    }
    json.dump({"summary": summary, "runs": runs}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
