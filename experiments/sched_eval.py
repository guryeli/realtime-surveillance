"""Trace-driven evaluation of the λ scheduler: U, sustainable FPS, module analysis rates and response
times from the module times measured on the M4 (MPS)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from app.core.scheduler import plan_schedule
DT = {"anomaly": 49, "weapon": 55, "abandoned": 31, "face_detect": 83, "face_match": 46}
F = 30.0
SCEN = [('S1', ['abandoned', 'face'], False), ('S2', ['anomaly', 'weapon', 'face'], False),
        ('S3', ['anomaly', 'weapon', 'abandoned', 'face'], True)]
MODES = [('global', 0), ('global', 3), ('uniform', 0), ('lambda', 0)]


def resp(task, P, dt):
    if task == 'weapon':
        return 2 * P + dt / 1000
    if task == 'anomaly':
        return max(1.0, 2 * P) + P + dt / 1000
    if task == 'abandoned':
        return 5.0 + P + dt / 1000
    return P + dt / 1000


rows = []
for sid, tasks, fm in SCEN:
    d = dict(DT); d['face_match_active'] = DT['face_match'] if fm else 0
    for mode, gk in MODES:
        p = plan_schedule(tasks, d, {}, F, mode, gk)
        f_eff = min(F, 1000.0 / p.mean_load_ms)          # processed frame rate
        r = {'scen': sid, 'mode': mode, 'k_global': gk, 'U': round(p.mean_load_ms, 1),
             'peak': round(p.peak_load_ms), 'over': round(100 * p.over_budget), 'fps': round(f_eff, 1), 'tasks': {}}
        for t, e in p.entries.items():
            P = (e.skip + 1) / f_eff
            r['tasks'][t] = {'k': e.skip, 'phase': e.phase, 'rate': round(1 / P, 2), 'resp': round(resp(t, P, e.delta_t_ms), 2)}
        rows.append(r)
        print(sid, mode, gk, r['U'], r['fps'], r['over'], {t: (v['k'], v['rate'], v['resp']) for t, v in r['tasks'].items()})
json.dump(rows, open('results/sched_eval.json', 'w'), indent=1)
