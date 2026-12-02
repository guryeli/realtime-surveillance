"""
λ scheduler — frame allocation with module-wise (Δt, k) pairs.

For each enabled module i, λ_i = (Δt_i, k_i, φ_i):
  Δt_i : time the module spends on one analysis (ms). Defaults are values measured
         in the integrated application on Apple M4 (MPS); when `adaptive_delta_t`
         is on, they are updated at run time with an exponential average of measured times.
  k_i  : the module's own frame-skip count (the module runs every k_i+1 frames).
  φ_i  : phase shift; modules are spread over different frames so that they do not
         pile up on a single frame (peak latency).

Frame budget T = 1000 / target_FPS (ms). Average load
      U = Σ_i Δt_i / (k_i + 1)
The k_i are increased greedily until U ≤ T: at each step the k of the module that
reduces the load most is increased by one; no module may exceed its upper bound
K_i^max derived from its detection requirement.

Modes:
  "global"  : previous behaviour — all modules on the same frame, common frame_skip.
  "uniform" : planned with all Δt set to the largest Δt (single-valued Δt).
  "lambda"  : planning with the real module-wise Δt values (recommended).

Since face verification uses the boxes of face detection, it is planned as a single
combined task named "face": Δt_face = Δt_face_detect + Δt_verification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from typing import Dict, Iterable, List, Optional, Tuple

# Planner task keys and short names shown on screen
TASKS = ("anomaly", "weapon", "abandoned", "face")
SHORT = {"anomaly": "AN", "weapon": "SI", "abandoned": "TE", "face": "YU"}

DEFAULT_DELTA_T_MS = {           # Apple M4 / MPS, 1280×720, integrated measurement
    "anomaly": 49.0,
    "weapon": 55.0,
    "abandoned": 31.0,
    "face_detect": 83.0,
    "face_match": 46.0,          # per face per frame
}
DEFAULT_MAX_SKIP = {             # upper bounds derived from the detection requirement
    "anomaly": 3,                # ≥ 7.5 analyses/s (for speed estimation)
    "weapon": 6,                 # 2 consecutive analyses within ≤ 0.5 s
    "abandoned": 19,             # ≥ 1.5 analyses/s: correct alarms and bag coverage drop at k = 29 on ABODA (paper Section 4.3)
    "face": 5,                   # ≥ 5 analyses/s (so that a passing person is not missed)
}


@dataclass
class LambdaEntry:
    task: str
    delta_t_ms: float
    skip: int = 0
    phase: int = 0
    max_skip: int = 0

    def runs_on(self, frame_idx: int) -> bool:
        return (frame_idx + self.phase) % (self.skip + 1) == 0

    def rate_hz(self, fps: float) -> float:
        return fps / (self.skip + 1)


@dataclass
class Plan:
    mode: str
    entries: Dict[str, LambdaEntry] = field(default_factory=dict)
    budget_ms: float = 33.3
    mean_load_ms: float = 0.0     # average per-frame load with real Δt values
    peak_load_ms: float = 0.0     # total time on the most loaded frame
    feasible: bool = True
    est_fps: float = 0.0          # estimated sustainable processing rate
    over_budget: float = 0.0      # share of frames whose load exceeds the frame budget

    def summary(self) -> str:
        if not self.entries:
            return "λ: modül yok"
        parts = [f"{SHORT[t]} k{e.skip}" for t, e in self.entries.items()]
        return (f"λ[{self.mode}] " + " ".join(parts) +
                f" | U={self.mean_load_ms:.0f}/{self.budget_ms:.0f}ms ~{self.est_fps:.0f}FPS")


def _lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


def _task_delta(delta: Dict[str, float], task: str) -> float:
    d = {**DEFAULT_DELTA_T_MS, **(delta or {})}
    if task == "face":
        return float(d["face_detect"]) + float(d.get("face_match_active", 0.0))
    return float(d[task])


def plan_schedule(tasks: Iterable[str], delta_t: Dict[str, float], max_skip: Dict[str, int],
                  target_fps: float, mode: str = "lambda", global_skip: int = 0) -> Plan:
    """Builds the λ plan for the selected tasks (pure function; also used for tests and paper tables)."""
    tasks = [t for t in TASKS if t in set(tasks)]
    fps = max(1.0, float(target_fps))
    budget = 1000.0 / fps
    kmax = {**DEFAULT_MAX_SKIP, **(max_skip or {})}
    true_dt = {t: _task_delta(delta_t, t) for t in tasks}
    plan = Plan(mode=mode, budget_ms=budget)
    if not tasks:
        return plan

    if mode == "global":
        k = {t: max(0, int(global_skip)) for t in tasks}
        phase = {t: 0 for t in tasks}
    else:
        plan_dt = dict(true_dt)
        if mode == "uniform":
            # Single-valued Δt: all elements of the tuple are set to the largest Δt; in this case
            # a single common k that meets the budget is found (no distinction between modules).
            m = max(true_dt.values())
            plan_dt = {t: m for t in tasks}
            kc = 0
            while len(tasks) * m / (kc + 1) > budget:
                kc += 1
            k = {t: kc for t in tasks}
        else:
            k = {t: 0 for t in tasks}

            def load(kk):
                return sum(plan_dt[t] / (kk[t] + 1) for t in tasks)

            while load(k) > budget:
                cands = [t for t in tasks if k[t] < int(kmax.get(t, 0))]
                if not cands:
                    break
                best = max(cands, key=lambda t: plan_dt[t] / (k[t] + 1) - plan_dt[t] / (k[t] + 2))
                k[best] += 1

        # Phase assignment: shift that minimizes the peak load within the hyperperiod (greedy)
        L = 1
        for t in tasks:
            L = _lcm(L, k[t] + 1)
            if L > 720:
                L = 720
                break
        vec = [0.0] * L
        phase = {}
        for t in sorted(tasks, key=lambda x: -true_dt[x]):
            p = k[t] + 1
            best_phi, best_key = 0, None
            for phi in range(p):
                idx = [i for i in range(L) if (i + phi) % p == 0]
                peak = max(vec[i] + true_dt[t] for i in idx)
                key = (round(peak, 3), sum(vec[i] for i in idx))
                if best_key is None or key < best_key:
                    best_phi, best_key = phi, key
            phase[t] = best_phi
            for i in range(L):
                if (i + best_phi) % p == 0:
                    vec[i] += true_dt[t]

    for t in tasks:
        plan.entries[t] = LambdaEntry(task=t, delta_t_ms=true_dt[t], skip=k[t],
                                      phase=phase[t], max_skip=int(kmax.get(t, 0)))
    # load with real Δt values
    L = 1
    for e in plan.entries.values():
        L = _lcm(L, e.skip + 1)
        if L > 720:
            L = 720
            break
    per_frame = [sum(e.delta_t_ms for e in plan.entries.values() if e.runs_on(i)) for i in range(L)]
    plan.mean_load_ms = sum(per_frame) / len(per_frame)
    plan.peak_load_ms = max(per_frame)
    plan.over_budget = sum(1 for v in per_frame if v > budget + 1e-6) / len(per_frame)
    plan.feasible = plan.mean_load_ms <= budget + 1e-6
    plan.est_fps = min(fps, 1000.0 / max(plan.mean_load_ms, 1e-6))
    return plan


def response_time_s(task: str, entry: LambdaEntry, fps: float, confirm: Optional[float] = None) -> float:
    """Estimated alarm response time of a module (s): R = c + P + Δt (paper, Equation 8).

    fps is the processed frame rate, i.e. min(target FPS, 1000 / U); P = (k + 1) / fps.
    confirm (c): the module's own confirmation window (s). Defaults: weapon P (the confirming
    second analysis follows one period later), anomaly max(1 s, 2P), abandoned object 5 s, face 0.
    Identical to experiments/sched_eval.py, which produced Table 19 of the paper."""
    period = (entry.skip + 1) / max(fps, 1e-6)
    if confirm is None:
        confirm = {"weapon": period,
                   "anomaly": max(1.0, 2 * period),
                   "abandoned": 5.0}.get(task, 0.0)
    return confirm + period + entry.delta_t_ms / 1000.0


class LambdaScheduler:
    """Stateful wrapper used inside FrameProcessor (with adaptive Δt measurement)."""

    def __init__(self, perf_settings):
        self.ps = perf_settings
        self.plan: Plan = Plan(mode=getattr(perf_settings, "schedule_mode", "lambda"))
        self._measured: Dict[str, float] = {}
        self._planned_dt: Dict[str, float] = {}
        self._tasks: Tuple[str, ...] = ()
        self._since_replan = 0
        self._signature = None

    # ---- configuration ---- #
    def _delta_table(self, face_match_on: bool) -> Dict[str, float]:
        d = {**DEFAULT_DELTA_T_MS, **(getattr(self.ps, "delta_t_ms", {}) or {})}
        if getattr(self.ps, "adaptive_delta_t", True):
            d.update({k: v for k, v in self._measured.items()})
        d["face_match_active"] = float(d["face_match"]) if face_match_on else 0.0
        return d

    def configure(self, tasks: Iterable[str], face_match_on: bool) -> Plan:
        tasks = tuple(t for t in TASKS if t in set(tasks))
        sig = (tasks, face_match_on, self.ps.schedule_mode, float(self.ps.target_fps),
               int(self.ps.frame_skip), tuple(sorted((self.ps.max_skip or {}).items())),
               tuple(sorted((self.ps.delta_t_ms or {}).items())), bool(self.ps.adaptive_delta_t))
        if sig == self._signature and self.plan.entries:
            return self.plan
        self._signature = sig
        self._tasks = tasks
        self._face_match_on = face_match_on
        dt = self._delta_table(face_match_on)
        self.plan = plan_schedule(tasks, dt, self.ps.max_skip, self.ps.target_fps,
                                  mode=self.ps.schedule_mode, global_skip=self.ps.frame_skip)
        self._planned_dt = {t: e.delta_t_ms for t, e in self.plan.entries.items()}
        self._since_replan = 0
        return self.plan

    # ---- run time ---- #
    def tasks_for_frame(self, frame_idx: int) -> List[str]:
        return [t for t, e in self.plan.entries.items() if e.runs_on(frame_idx)]

    def observe(self, key: str, ms: float, alpha: float = 0.2) -> None:
        """key: anomaly | weapon | abandoned | face_detect | face_match"""
        if ms <= 0:
            return
        old = self._measured.get(key)
        self._measured[key] = ms if old is None else (1 - alpha) * old + alpha * ms
        self._since_replan += 1

    def maybe_replan(self) -> bool:
        """Replan if a measured Δt deviates more than 25% from the planned one (checked every ≥30 observations)."""
        if not getattr(self.ps, "adaptive_delta_t", True) or self._since_replan < 30:
            return False
        dt = self._delta_table(getattr(self, "_face_match_on", False))
        drift = False
        for t, pdt in self._planned_dt.items():
            cur = _task_delta(dt, t)
            if pdt > 0 and abs(cur - pdt) / pdt > 0.25:
                drift = True
                break
        self._since_replan = 0
        if drift:
            self._signature = None
            self.configure(self._tasks, getattr(self, "_face_match_on", False))
            return True
        return False
