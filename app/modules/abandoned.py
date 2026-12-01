"""
Abandoned object detection — one-to-one port of Method 1 evaluated in Section 3.4
(TerkEdilmisNesne/core/ownership.py) into the application (v1.1).

Logic:
  1. Person + bag (backpack/handbag/suitcase) detection with YOLOv8m (COCO)
  2. SEPARATE ByteTrack trackers for persons and bags (like the separate DeepSORT
     trackers in the evaluation). Unmatched tracks are kept at their last positions
     for `persist_seconds` (DeepSORT max_age = 30 analyses ≈ 6 s in the evaluation).
  3. Ownership is tied to the OWNER IDENTITY:
       UNASSIGNED → OWNED : bag seen for ≥ init_seconds and nearest person
                            ≤ ownership distance, or nearest person ≤ 0.7 × ownership distance
       OWNED → DETACHED   : owner track lost or owner > detach distance
       DETACHED → OWNED   : owner returned within the ownership distance
       DETACHED → ABANDONED : separation ≥ abandonment_seconds → ALARM
  4. Distance thresholds are resolution independent: fraction of the frame diagonal
     (120/180 px @ 720×480 in the evaluation → 0.139 / 0.208).

v1.0 (previous version): single ByteTrack, ownership tied to the nearest person, 80/150 px, conf 0.30.

All time rules work with t_sec (stream seconds); the 5 s rule stays the same even if
the λ scheduler calls the module on sparse frames.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base import (
    Alarm,
    BaseModule,
    Detection,
    MODULE_ABANDONED,
    ModuleResult,
)
from ..utils.paths import model_path

BBox = Tuple[float, float, float, float]


def _center(b):
    x1, y1, x2, y2 = b
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


class PersistentTracker:
    """ByteTrack + keeping lost tracks at their last position for `persist_s` seconds."""

    def __init__(self, thresh: float, persist_s: float, track_buffer: int = 30):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=thresh, track_low_thresh=0.1,
                               new_track_thresh=thresh, track_buffer=track_buffer, match_thresh=0.8,
                               fuse_score=True)
        self._trk = BYTETracker(args)
        self.persist_s = persist_s
        self.tracks: Dict[int, Tuple[BBox, float, float]] = {}   # id -> (bbox, last seen t, confidence)

    def update(self, dets: np.ndarray, shape_hw: Tuple[int, int], t: float) -> Dict[int, Tuple[BBox, bool, float]]:
        """dets: N×6 (x1, y1, x2, y2, conf, cls). Returns: id -> (bbox, is live, confidence)."""
        from ultralytics.engine.results import Boxes

        res = self._trk.update(Boxes(np.asarray(dets, np.float32).reshape(-1, 6), shape_hw).cpu().numpy())
        live = set()
        for r in res:
            tid = int(r[4])
            self.tracks[tid] = (tuple(float(x) for x in r[:4]), t, float(r[5]))
            live.add(tid)
        for tid in [k for k, v in self.tracks.items() if t - v[1] > self.persist_s]:
            del self.tracks[tid]
        return {k: (v[0], k in live, v[2]) for k, v in self.tracks.items()}


@dataclass
class BagRecord:
    bag_id: int
    first_seen_t: float
    state: str = "UNASSIGNED"          # UNASSIGNED | OWNED | DETACHED | ABANDONED
    owner_id: Optional[int] = None
    detached_since_t: Optional[float] = None
    alarm_fired: bool = False


class OwnershipLogic:
    """State machine tied to the owner identity (evaluated Method 1). Pure logic; also used for tests/replay."""

    def __init__(self, own_px: float, det_px: float, abandon_s: float, init_s: float):
        self.own_px, self.det_px = own_px, det_px
        self.abandon_s, self.init_s = abandon_s, init_s
        self.bags: Dict[int, BagRecord] = {}

    def step(self, persons: Dict[int, BBox], bags: Dict[int, BBox], t: float) -> List[int]:
        """persons / bags: id -> bbox. Returns: ids of bags that became ABANDONED in this step and must raise an alarm."""
        pc = {pid: _center(b) for pid, b in persons.items()}
        fired = []
        for bid, bb in bags.items():
            r = self.bags.get(bid)
            if r is None:
                r = self.bags[bid] = BagRecord(bag_id=bid, first_seen_t=t)
            cx, cy = _center(bb)
            near, nd = None, None
            for pid, (px, py) in pc.items():
                d = float(np.hypot(cx - px, cy - py))
                if nd is None or d < nd:
                    near, nd = pid, d
            od = None
            if r.owner_id in pc:
                px, py = pc[r.owner_id]
                od = float(np.hypot(cx - px, cy - py))

            if r.state == "UNASSIGNED":
                if near is not None and ((t - r.first_seen_t >= self.init_s and nd <= self.own_px) or nd <= 0.7 * self.own_px):
                    r.state, r.owner_id = "OWNED", near
            elif r.state == "OWNED":
                if od is None or od > self.det_px:
                    r.state, r.detached_since_t = "DETACHED", t
            elif r.state == "DETACHED":
                if od is not None and od <= self.own_px:
                    r.state, r.detached_since_t = "OWNED", None
                elif t - r.detached_since_t >= self.abandon_s:
                    r.state = "ABANDONED"
            elif r.state == "ABANDONED":
                if od is not None and od <= self.own_px:
                    r.state, r.detached_since_t = "OWNED", None

            if r.state == "ABANDONED" and not r.alarm_fired:
                r.alarm_fired = True
                fired.append(bid)
        # drop bags forgotten by the tracker (bags that already alarmed are kept → no repeated alarm for the same bag)
        for bid in [k for k in self.bags if k not in bags and not self.bags[k].alarm_fired]:
            del self.bags[bid]
        return fired


def distance_thresholds(settings, w: int, h: int) -> Tuple[float, float]:
    diag = float(np.hypot(w, h))
    return settings.ownership_distance_frac * diag, settings.detach_distance_frac * diag


class AbandonedModule(BaseModule):
    name = MODULE_ABANDONED

    def __init__(self, settings, device: str):
        super().__init__(settings, device)
        self._yolo = None
        self._last_alarm_t: float = -1e9
        self._new_state()

    def _new_state(self):
        self._tp: Optional[PersistentTracker] = None
        self._tb: Optional[PersistentTracker] = None
        self._logic: Optional[OwnershipLogic] = None
        self._shape = None

    def load(self) -> None:
        if self._loaded:
            return
        from ultralytics import YOLO

        path = model_path("abandoned", self.settings.yolo_model)
        self._yolo = YOLO(str(path))
        self._loaded = True

    def reset(self) -> None:
        self._last_alarm_t = -1e9
        self._new_state()

    def _ensure_state(self, h: int, w: int):
        if self._shape != (h, w) or self._logic is None:
            s = self.settings
            own, det = distance_thresholds(s, w, h)
            self._tp = PersistentTracker(s.conf_threshold, s.persist_seconds)
            self._tb = PersistentTracker(s.conf_threshold, s.persist_seconds)
            self._logic = OwnershipLogic(own, det, s.abandonment_seconds, s.init_seconds)
            self._shape = (h, w)

    def process(self, frame: np.ndarray, frame_idx: int, t_sec: float) -> ModuleResult:
        if not self._loaded:
            self.load()
        s = self.settings
        h, w = frame.shape[:2]
        self._ensure_state(h, w)
        # thresholds that can change live from the UI
        self._logic.abandon_s = s.abandonment_seconds
        self._logic.own_px, self._logic.det_px = distance_thresholds(s, w, h)

        classes = [s.person_class_id] + list(s.bag_class_ids)
        t0 = time.perf_counter()
        r = self._yolo.predict(frame, classes=classes, conf=min(0.10, s.conf_threshold), iou=s.iou_threshold,
                               device=self.device, verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000

        if r.boxes is not None and len(r.boxes):
            dets = np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None],
                                   r.boxes.cls.cpu().numpy()[:, None]], 1)
        else:
            dets = np.zeros((0, 6), np.float32)
        is_bag = np.isin(dets[:, 5], list(s.bag_class_ids))
        persons = self._tp.update(dets[dets[:, 5] == s.person_class_id], (h, w), t_sec)
        bags = self._tb.update(dets[is_bag], (h, w), t_sec)

        fired = self._logic.step({k: v[0] for k, v in persons.items()}, {k: v[0] for k, v in bags.items()}, t_sec)

        detections: List[Detection] = []
        for pid, (bb, live, conf) in persons.items():
            if live:
                detections.append(Detection(module=self.name, bbox=tuple(int(x) for x in bb), label=f"P#{pid}",
                                            confidence=conf, color=(0, 200, 0),
                                            extra={"track_id": pid, "kind": "person"}))
        color_map = {"UNASSIGNED": (200, 200, 200), "OWNED": (0, 255, 0),
                     "DETACHED": (0, 165, 255), "ABANDONED": (0, 0, 255)}
        for bid, (bb, live, conf) in bags.items():
            rec = self._logic.bags.get(bid)
            st = rec.state if rec else "UNASSIGNED"
            el = (f" ({int(t_sec - rec.detached_since_t)}s)"
                  if rec and st == "DETACHED" and rec.detached_since_t is not None else "")
            detections.append(Detection(module=self.name, bbox=tuple(int(x) for x in bb),
                                        label=f"çanta#{bid} {st}{el}" + ("" if live else " ·"),
                                        confidence=conf, color=color_map.get(st, (255, 255, 0)),
                                        extra={"track_id": bid, "kind": "bag", "state": st,
                                               "owner_id": rec.owner_id if rec else None, "live": live}))

        alarms: List[Alarm] = []
        for bid in fired:
            if (t_sec - self._last_alarm_t) > 2.0:
                self._last_alarm_t = t_sec
                rec = self._logic.bags[bid]
                alarms.append(Alarm(
                    module=self.name, severity="ALARM",
                    message=f"Terk edilmiş çanta (#{bid}) — {int(s.abandonment_seconds)}s",
                    detections=[d for d in detections
                                if d.extra.get("track_id") == bid and d.extra.get("kind") == "bag"],
                    extra={"bag_id": bid, "owner_id": rec.owner_id}))

        return ModuleResult(module=self.name, detections=detections, alarms=alarms, inference_ms=infer_ms,
                            extra={"bags": len(bags), "persons": len(persons)})
