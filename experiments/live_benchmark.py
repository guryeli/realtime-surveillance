"""Live measurement of the scheduling modes (article Section 4, Table 19; reviewer item B1/B3).

Runs the application's own FrameProcessor (same modules, same scheduler, same settings) without the GUI on a
video file that is played in real time exactly as the application's "debug video, real-time sync" source:
frames are delivered at the video frame rate, and when processing falls behind the intermediate frames are
skipped (dropped). For each condition it records, over the measurement window:
  display FPS (processed frames per second of wall time), processed-frame ratio, dropped frames,
  per-module mean / p95 call time (ms), per-frame processing time, process / system CPU %, peak RSS,
  and (macOS, run with sudo and --gpu) GPU active residency from powermetrics.

Usage (from experiments/, repository root must contain app/ and models/):
  python live_benchmark.py --video data/aboda/video1.avi --gallery path/to/person.jpg --all
  python live_benchmark.py --video data/aboda/video1.avi --scenario S3 --mode lambda --seconds 60 --gallery me.jpg
Output: results/live_benchmark.csv (one row per condition) and results/live_benchmark_<cond>.json (per-frame log).
"""
import argparse, csv, json, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.chdir(HERE)

import cv2
import numpy as np

SCEN = {'S1': (['abandoned', 'face'], False),
        'S2': (['anomaly', 'weapon', 'face'], False),
        'S3': (['anomaly', 'weapon', 'abandoned', 'face'], True)}   # (tasks, face verification with gallery)
MODES = ('global', 'uniform', 'lambda')
MODULE_KEYS = ('anomaly', 'weapon', 'abandoned', 'face_detect', 'face_match')


def build_processor(scenario, mode, device, gallery, k_global):
    from app.core.settings import Settings
    from app.core.frame_processor import FrameProcessor
    s = Settings()
    tasks, fm = SCEN[scenario]
    s.anomaly.enabled = 'anomaly' in tasks
    s.weapon.enabled = 'weapon' in tasks
    s.abandoned.enabled = 'abandoned' in tasks
    s.face_detect.enabled = 'face' in tasks
    s.face_match.enabled = fm
    if fm:
        s.face_match.gallery_paths = [str(Path(g).resolve()) for g in gallery]
    s.performance.schedule_mode = mode
    s.performance.frame_skip = k_global if mode == 'global' else 0
    s.performance.target_fps = 30.0
    s.alerts.play_sound = False                       # no audio device needed
    s.alerts.detections_dir = str(HERE / 'results' / 'live_detections')
    p = FrameProcessor(s, device)
    p.preload()
    if fm and p.face_match.gallery_size() == 0:
        raise SystemExit('Face verification needs at least one gallery image with a detectable face (--gallery).')
    # record every module call (the processor only keeps the last value)
    calls = {k: [] for k in MODULE_KEYS}
    for key, mod in (('anomaly', p.anomaly), ('weapon', p.weapon), ('abandoned', p.abandoned),
                     ('face_detect', p.face_detect), ('face_match', p.face_match)):
        orig = mod.process

        def wrapped(*a, _o=orig, _k=key, **kw):
            r = _o(*a, **kw)
            if r.inference_ms > 0:
                calls[_k].append(r.inference_ms)
            return r
        mod.process = wrapped
    return p, calls


class Sampler(threading.Thread):
    """CPU / memory sampling once per second (psutil)."""
    def __init__(self):
        super().__init__(daemon=True)
        import psutil
        self.ps = psutil; self.proc = psutil.Process(); self.stop = threading.Event()
        self.cpu_proc, self.cpu_sys, self.rss = [], [], []
        self.proc.cpu_percent(None); psutil.cpu_percent(None)

    def run(self):
        while not self.stop.wait(1.0):
            self.cpu_proc.append(self.proc.cpu_percent(None))      # % of one core (can exceed 100)
            self.cpu_sys.append(self.ps.cpu_percent(None))         # % of all cores
            self.rss.append(self.proc.memory_info().rss / 2 ** 20)


def gpu_monitor(seconds):
    """macOS only, needs root: GPU active residency from powermetrics (one sample per second)."""
    if sys.platform != 'darwin' or not shutil.which('powermetrics') or os.geteuid() != 0:
        return None
    return subprocess.Popen(['powermetrics', '--samplers', 'gpu_power', '-i', '1000', '-n', str(int(seconds))],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


def run_condition(a, scenario, mode):
    p, calls = build_processor(scenario, mode, a.device, a.gallery, a.k_global)
    cap = cv2.VideoCapture(a.video)
    vf = cap.get(cv2.CAP_PROP_FPS)
    vf = vf if 1 <= vf <= 240 else 25.0
    period = 1.0 / min(vf, 30.0)
    n_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if (a.warmup + a.seconds) * vf > n_frames_video:
        print(f'  note: video is {n_frames_video / vf:.0f} s long; it is rewound when it ends (as in the application).')
    log, read_n, drop_n, t_start = [], 0, 0, time.perf_counter()
    t_meas, sampler, gpu = None, None, None
    next_due = t_start
    while True:
        now = time.perf_counter()
        if t_meas is None and now - t_start >= a.warmup:          # start of the measurement window
            t_meas = now; read_n = drop_n = 0; log = []; next_due = now      # warm-up backlog is not counted
            plan_start = p.scheduler.plan.summary()
            for v in calls.values(): v.clear()
            sampler = Sampler(); sampler.start(); gpu = gpu_monitor(a.seconds) if a.gpu else None
        if t_meas is not None and now - t_meas >= a.seconds:
            break
        while next_due + period < now:                           # behind schedule: drop frames (grab only)
            if not cap.grab():
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            read_n += 1; drop_n += 1; next_due += period
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
        read_n += 1
        t0 = time.perf_counter()
        out = p.process(frame, t0 - t_start)
        dt = (time.perf_counter() - t0) * 1000
        log.append({'t': t0 - (t_meas or t0), 'ms': dt, 'ran': out.ran_tasks, 'alarms': len(out.alarms)})
        next_due += period
        stall = next_due - time.perf_counter()
        if stall > 0:
            time.sleep(stall)
    dur = time.perf_counter() - t_meas
    sampler.stop.set(); sampler.join()
    gpu_vals = []
    if gpu is not None:
        try:
            txt, _ = gpu.communicate(timeout=5)
            gpu_vals = [float(x) for x in re.findall(r'GPU HW active residency:\s*([\d.]+)%', txt)]
        except Exception:
            gpu.kill()
    cap.release()
    plan = p.scheduler.plan
    ms = np.array([r['ms'] for r in log])
    row = {'scenario': scenario, 'mode': mode, 'device': a.device, 'plan_start': plan_start, 'plan_end': plan.summary(),
           'planned_U_ms': round(plan.mean_load_ms, 1), 'planned_fps': round(min(30.0, 1000 / max(plan.mean_load_ms, 1e-6)), 1),
           'duration_s': round(dur, 1), 'camera_frames': read_n, 'processed_frames': len(log), 'dropped_frames': drop_n,
           'processed_ratio': round(len(log) / max(read_n, 1), 3),
           'display_fps': round(len(log) / dur, 2),
           'frame_ms_mean': round(float(ms.mean()), 1), 'frame_ms_p95': round(float(np.percentile(ms, 95)), 1)}
    for k in MODULE_KEYS:
        v = np.array(calls[k])
        row[f'{k}_calls'] = len(v)
        row[f'{k}_ms_mean'] = round(float(v.mean()), 1) if len(v) else ''
        row[f'{k}_ms_p95'] = round(float(np.percentile(v, 95)), 1) if len(v) else ''
    row['cpu_process_pct_mean'] = round(float(np.mean(sampler.cpu_proc)), 1) if sampler.cpu_proc else ''
    row['cpu_system_pct_mean'] = round(float(np.mean(sampler.cpu_sys)), 1) if sampler.cpu_sys else ''
    row['rss_mb_max'] = round(float(np.max(sampler.rss)), 0) if sampler.rss else ''
    row['gpu_active_pct_mean'] = round(float(np.mean(gpu_vals)), 1) if gpu_vals else ''
    row['alarms'] = int(sum(r['alarms'] for r in log))
    (HERE / 'results').mkdir(exist_ok=True)
    json.dump({'row': row, 'frames': log}, open(HERE / 'results' / f'live_benchmark_{scenario}_{mode}.json', 'w'))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='data/aboda/video1.avi')
    ap.add_argument('--scenario', default='S3', choices=list(SCEN))
    ap.add_argument('--mode', default='lambda', choices=MODES)
    ap.add_argument('--all', action='store_true', help='S2 and S3 x global/uniform/lambda (6 conditions)')
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--warmup', type=float, default=10.0, help='not measured (model warm-up, tracker start)')
    ap.add_argument('--k-global', type=int, default=0, help='common frame skip of the global mode (Table 19: 0)')
    ap.add_argument('--gallery', nargs='*', default=[], help='face image(s) for the gallery (needed for S3)')
    ap.add_argument('--device', default='auto', help='auto | mps | cuda:0 | cpu')
    ap.add_argument('--gpu', action='store_true', help='macOS: record GPU residency with powermetrics (run with sudo)')
    ap.add_argument('--out', default='results/live_benchmark.csv')
    a = ap.parse_args()
    if a.device == 'auto':
        from app.utils.device import auto_select
        a.device = auto_select()
    conds = [(s, m) for s in ('S2', 'S3') for m in MODES] if a.all else [(a.scenario, a.mode)]
    rows = []
    for s, m in conds:
        print(f'== {s} / {m}  ({a.seconds:.0f} s + {a.warmup:.0f} s warm-up, device {a.device})', flush=True)
        r = run_condition(a, s, m); rows.append(r)
        print(f"   display {r['display_fps']} FPS (planned {r['planned_fps']}), processed {r['processed_ratio']:.0%}, "
              f"dropped {r['dropped_frames']}, frame {r['frame_ms_mean']} ms (p95 {r['frame_ms_p95']})", flush=True)
    out = HERE / a.out
    new = not out.exists()
    with open(out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new: w.writeheader()
        w.writerows(rows)
    print('written:', out)


if __name__ == '__main__':
    main()
