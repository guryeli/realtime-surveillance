"""
FrameProcessor — runs the enabled modules according to the λ scheduler + visualizes.

Design decisions:
  - Modules run sequentially (same thread for each frame). A simple, deterministic
    flow instead of carrying IPC overhead between 5 modules and the GUI thread.
  - Scheduling (settings.performance.schedule_mode):
      "global"  : previous behaviour — all modules on the same frame, every N+1 frames.
      "uniform" : the λ plan is built with a single (largest) Δt for all modules.
      "lambda"  : module-wise λ_i = (Δt_i, k_i, φ_i); each module runs on different
                  frames with its own period and phase shift.
    The last detections of a module that does not run are kept on screen (a box lags by at most k frames).
  - FaceMatch runs only while FaceDetect is active and consumes its bboxes
    (so the same face is not searched twice); both are planned as one task.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np

from .alert_manager import AlertManager
from .scheduler import LambdaScheduler, Plan
from .settings import Settings
from ..modules.base import Detection, ModuleResult, Alarm
from ..modules.anomaly import AnomalyModule
from ..modules.weapon import WeaponModule
from ..modules.abandoned import AbandonedModule
from ..modules.face_detect import FaceDetectModule
from ..modules.face_match import FaceMatchModule
from ..utils.text import put_text, text_size


@dataclass
class FrameOutput:
    frame: np.ndarray                    # final, with overlay (BGR)
    raw: np.ndarray                       # processed but without overlay
    fps: float = 0.0
    inference_ms_per_module: Dict[str, float] = field(default_factory=dict)
    detections: List[Detection] = field(default_factory=list)
    alarms: List[Alarm] = field(default_factory=list)
    banner_active: bool = False
    banner_text: str = ""
    banner_module: str = ""
    counters: Dict[str, int] = field(default_factory=dict)
    ran_tasks: List[str] = field(default_factory=list)   # λ tasks that ran on this frame
    schedule_text: str = ""


class FrameProcessor:
    def __init__(self, settings: Settings, device: str):
        self.settings = settings
        self.device = device
        self.alerts = AlertManager(settings.alerts, settings.to_dict)

        self.anomaly = AnomalyModule(settings.anomaly, device)
        self.weapon = WeaponModule(settings.weapon, device)
        self.abandoned = AbandonedModule(settings.abandoned, device)
        self.face_detect = FaceDetectModule(settings.face_detect, device)
        self.face_match = FaceMatchModule(settings.face_match, device)

        self.scheduler = LambdaScheduler(settings.performance)
        self._frame_idx = 0
        self._fps_buf = []
        self._last_full_output: FrameOutput | None = None
        self._last_dets: Dict[str, List[Detection]] = {}
        self._last_ms: Dict[str, float] = {}
        self._counters: Dict[str, int] = {}

    # --------------- module loading --------------- #
    def preload(self) -> None:
        """Load the heavy model files of the active modules (must be called in the
        Worker thread so that the GUI thread is not blocked)."""
        if self.settings.anomaly.enabled:
            self.anomaly.load()
        if self.settings.weapon.enabled:
            self.weapon.load()
        if self.settings.abandoned.enabled:
            self.abandoned.load()
        if self.settings.face_detect.enabled:
            self.face_detect.load()
        if self.settings.face_match.enabled and self.settings.face_detect.enabled:
            self.face_match.load()
        self.replan()

    def _face_match_active(self) -> bool:
        return (self.settings.face_match.enabled and self.settings.face_detect.enabled
                and self.face_match.is_loaded() and self.face_match.gallery_size() > 0)

    def replan(self) -> Plan:
        return self.scheduler.configure(self.settings.active_tasks(), self._face_match_active())

    def reload_face_gallery(self) -> int:
        if self.face_match.is_loaded():
            n = self.face_match.reload_gallery()
            self.replan()
            return n
        return 0

    # --------------- main entry --------------- #
    def process(self, frame_bgr: np.ndarray, t_sec: float) -> FrameOutput:
        self._frame_idx += 1
        # downscale (optional)
        ow, oh = self.settings.output_size()
        if (frame_bgr.shape[1], frame_bgr.shape[0]) != (ow, oh):
            frame_bgr = cv2.resize(frame_bgr, (ow, oh), interpolation=cv2.INTER_AREA)

        if self.settings.performance.schedule_mode == "global":
            return self._process_global(frame_bgr, t_sec)
        return self._process_lambda(frame_bgr, t_sec)

    # ---- λ mode ---- #
    def _process_lambda(self, frame_bgr: np.ndarray, t_sec: float) -> FrameOutput:
        plan = self.replan()                      # returns from cache if the settings did not change
        run = self.scheduler.tasks_for_frame(self._frame_idx)
        new_alarms: List[Alarm] = []

        if "anomaly" in run and self.settings.anomaly.enabled:
            r = self.anomaly.process(frame_bgr, self._frame_idx, t_sec)
            self._collect("anomaly", r, new_alarms)
            self._counters["people"] = r.extra.get("people", 0)
        if "weapon" in run and self.settings.weapon.enabled:
            r = self.weapon.process(frame_bgr, self._frame_idx, t_sec)
            self._collect("weapon", r, new_alarms)
        if "abandoned" in run and self.settings.abandoned.enabled:
            r = self.abandoned.process(frame_bgr, self._frame_idx, t_sec)
            self._collect("abandoned", r, new_alarms)
        if "face" in run and self.settings.face_detect.enabled:
            r = self.face_detect.process(frame_bgr, self._frame_idx, t_sec)
            self._collect("face_detect", r, new_alarms)
            self._counters["faces"] = r.extra.get("faces", 0)
            if self.settings.face_match.enabled:
                r2 = self.face_match.process(frame_bgr, self._frame_idx, t_sec,
                                             face_dets=list(r.detections))
                self._collect("face_match", r2, new_alarms)
        # clear old boxes of disabled modules
        for key, on in (("anomaly", self.settings.anomaly.enabled),
                        ("weapon", self.settings.weapon.enabled),
                        ("abandoned", self.settings.abandoned.enabled),
                        ("face_detect", self.settings.face_detect.enabled),
                        ("face_match", self.settings.face_match.enabled)):
            if not on:
                self._last_dets.pop(key, None)
                self._last_ms.pop(key, None)

        self.alerts.handle(frame_bgr.copy(), new_alarms, self._frame_idx, t_sec)
        if self.scheduler.maybe_replan():
            plan = self.scheduler.plan

        all_dets: List[Detection] = [d for ds in self._last_dets.values() for d in ds]
        out = FrameOutput(frame=frame_bgr.copy(), raw=frame_bgr, fps=self._tick_fps(),
                          inference_ms_per_module=dict(self._last_ms), detections=all_dets,
                          alarms=new_alarms, counters=dict(self._counters), ran_tasks=run,
                          schedule_text=plan.summary())
        out = self._draw_overlay(out.frame, all_dets, new_alarms, out)
        self._last_full_output = out
        return out

    def _collect(self, key: str, r: ModuleResult, alarms: List[Alarm]) -> None:
        self._last_dets[key] = list(r.detections)
        alarms.extend(r.alarms)
        if r.inference_ms > 0:
            self._last_ms[r.module] = r.inference_ms
            self.scheduler.observe(key, r.inference_ms)

    def _tick_fps(self) -> float:
        now = time.perf_counter()
        self._fps_buf.append(now)
        self._fps_buf = [t for t in self._fps_buf if now - t <= 1.0]
        return float(len(self._fps_buf))

    # ---- global mode (same behaviour as the previous version) ---- #
    def _process_global(self, frame_bgr: np.ndarray, t_sec: float) -> FrameOutput:
        skip = max(0, int(self.settings.performance.frame_skip))
        do_inference = (self._frame_idx % (skip + 1) == 0)

        if not do_inference and self._last_full_output is not None:
            # Skipped frame: draw the new raw overlay on the previous overlaid frame
            out = self._draw_overlay(frame_bgr, self._last_full_output.detections,
                                     self._last_full_output.alarms, self._last_full_output)
            return out

        all_dets: List[Detection] = []
        all_alarms: List[Alarm] = []
        infer_ms: Dict[str, float] = {}
        counters: Dict[str, int] = {}

        # Order matters: heavy modules first, then face_match (depends on face_detect bboxes)
        if self.settings.anomaly.enabled:
            r = self.anomaly.process(frame_bgr, self._frame_idx, t_sec)
            all_dets += r.detections
            all_alarms += r.alarms
            infer_ms[r.module] = r.inference_ms
            counters["people"] = r.extra.get("people", 0)
        if self.settings.weapon.enabled:
            r = self.weapon.process(frame_bgr, self._frame_idx, t_sec)
            all_dets += r.detections
            all_alarms += r.alarms
            infer_ms[r.module] = r.inference_ms
        if self.settings.abandoned.enabled:
            r = self.abandoned.process(frame_bgr, self._frame_idx, t_sec)
            all_dets += r.detections
            all_alarms += r.alarms
            infer_ms[r.module] = r.inference_ms

        face_dets: List[Detection] = []
        if self.settings.face_detect.enabled:
            r = self.face_detect.process(frame_bgr, self._frame_idx, t_sec)
            face_dets = list(r.detections)
            all_dets += r.detections
            all_alarms += r.alarms
            infer_ms[r.module] = r.inference_ms
            counters["faces"] = r.extra.get("faces", 0)

            if self.settings.face_match.enabled:
                r2 = self.face_match.process(
                    frame_bgr, self._frame_idx, t_sec, face_dets=face_dets
                )
                all_dets += r2.detections
                all_alarms += r2.alarms
                infer_ms[r2.module] = r2.inference_ms

        # Alert record + sound + banner
        self.alerts.handle(frame_bgr.copy(), all_alarms, self._frame_idx, t_sec)

        out = self._make_output(frame_bgr, all_dets, all_alarms, infer_ms, self._tick_fps(), counters)
        out.schedule_text = f"global k={skip}"
        out.ran_tasks = self.settings.active_tasks()
        self._last_full_output = out
        return out

    # --------------- visualize --------------- #
    def _make_output(self, frame, dets, alarms, infer_ms, fps, counters) -> FrameOutput:
        out_obj = FrameOutput(
            frame=frame.copy(),
            raw=frame,
            fps=fps,
            inference_ms_per_module=infer_ms,
            detections=dets,
            alarms=alarms,
            counters=counters,
        )
        return self._draw_overlay(out_obj.frame, dets, alarms, out_obj)

    def _draw_overlay(self, frame, dets, alarms, out: FrameOutput) -> FrameOutput:
        vis = frame.copy()
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), d.color, 2)
            if not d.label:
                continue
            tw, th = text_size(d.label, 14)
            put_text(vis, d.label, (x1 + 3, max(0, y1 - th - 8)), px=14,
                     color=(0, 0, 0), bg=d.color)

        # bottom-left stats overlay
        h, w = vis.shape[:2]
        line = f"FPS {out.fps:>4.1f}"
        for m, ms in out.inference_ms_per_module.items():
            line += f"  {m}:{ms:.0f}ms"
        if out.counters:
            extra = " ".join(f"{k}:{v}" for k, v in out.counters.items())
            line += "  " + extra
        if out.schedule_text:
            line += "  " + out.schedule_text
        tw, th = text_size(line, 14)
        cv2.rectangle(vis, (0, h - th - 12), (min(tw + 14, w), h), (0, 0, 0), -1)
        put_text(vis, line, (6, h - th - 7), px=14, color=(0, 255, 0))

        # banner state (red strip on top while an alarm is active)
        b = self.alerts.banner
        if b.active:
            cv2.rectangle(vis, (0, 0), (w, 44), (0, 0, 200), -1)
            put_text(vis, f"ALARM [{b.module}] {b.text}", (10, 10), px=22,
                     color=(255, 255, 255), bold=True)
            out.banner_active = True
            out.banner_text = b.text
            out.banner_module = b.module

        out.frame = vis
        return out

    def reset(self) -> None:
        for m in (self.anomaly, self.weapon, self.abandoned,
                  self.face_detect, self.face_match):
            try:
                m.reset()
            except Exception:
                pass
        self._frame_idx = 0
        self._fps_buf.clear()
        self._last_full_output = None
        self._last_dets.clear()
        self._last_ms.clear()
