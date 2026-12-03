"""Run time of the planner (Algorithm 1, steps 1-6: k values + phase shifts) — reviewer item B2.
Usage: python plan_timing.py [repeats]   -> mean / median / p95 in ms for S1-S3 and the three modes."""
import os, sys, time, platform, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from app.core.scheduler import plan_schedule
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
DT = {"anomaly": 49, "weapon": 55, "abandoned": 31, "face_detect": 83, "face_match": 46}
SCEN = [('S1', ['abandoned', 'face'], False), ('S2', ['anomaly', 'weapon', 'face'], False),
        ('S3', ['anomaly', 'weapon', 'abandoned', 'face'], True)]
res = {'machine': f'{platform.machine()} {platform.processor()} {platform.system()} {platform.release()}',
       'python': platform.python_version(), 'repeats': N, 'results': {}}
for name, tasks, fm in SCEN:
    dt = dict(DT, face_match_active=DT['face_match'] if fm else 0.0)
    for mode in ('lambda', 'uniform'):
        plan_schedule(tasks, dt, {}, 30.0, mode)                      # warm-up
        t = []
        for _ in range(N):
            t0 = time.perf_counter(); p = plan_schedule(tasks, dt, {}, 30.0, mode); t.append((time.perf_counter() - t0) * 1000)
        t = np.array(t)
        res['results'][f'{name}_{mode}'] = {'mean_ms': round(float(t.mean()), 3), 'median_ms': round(float(np.median(t)), 3),
                                            'p95_ms': round(float(np.percentile(t, 95)), 3), 'plan': p.summary()}
        print(f'{name} {mode:8s} mean {t.mean():.3f} ms  median {np.median(t):.3f} ms  p95 {np.percentile(t, 95):.3f} ms   {p.summary()}')
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'), exist_ok=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'plan_timing.json'), 'w'), indent=1)
