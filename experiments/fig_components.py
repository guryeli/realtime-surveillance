"""Figures 8, 10, 11 and 13 of the article (results of the component comparisons, Section 3).

The input files in paper_data/ are copies of the result files of the component repositories:
  face_pr_records.npz           face-detection/benchmark_results/pr_records_cache.npz (per-detection score, TP flag)
  yolov8_benchmark_v2.json,
  faster_rcnn_benchmark_v2.json,
  final_benchmark_comparison.json  weapon-detection/benchmark/
  aboda_baseline.csv            abandoned-object-detection/benchmark_results_baseline.csv
  aboda_improved.csv            abandoned-object-detection/benchmark_missed_subset.csv
  anomaly_per_video.csv         crowd-anomaly-detection/benchmark_results/per_video.csv
Usage: python fig_components.py            -> fig/Fig8, Fig10, Fig11, Fig13 (.pdf + 600 dpi .png)
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
import os, sys, csv, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import *

D = 'paper_data'
GREY = '#808080'


def pr_curve(rec, total_gt):
    """Same computation as face-detection/eval_pr.py: compute_pr_curve (VOC, monotone interpolation)."""
    rec = rec[np.argsort(-rec[:, 0], kind='stable')]
    tp = rec[:, 1]; ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    r = ctp / total_gt; p = ctp / (ctp + cfp + 1e-12)
    ap = float(np.trapezoid(np.maximum.accumulate(p[::-1])[::-1], r))
    f1 = 2 * p * r / (p + r + 1e-12); b = int(np.argmax(f1))
    return r, p, ap, float(f1[b]), float(rec[b, 0]), float(p[b]), float(r[b])


# ---------------- Figure 8: face detection PR curves (WIDER Face val subsample) ----------------
z = np.load(f'{D}/face_pr_records.npz', allow_pickle=True)
tot = int(z['total_gt']); R = z['records'].item()
fig, ax = plt.subplots(figsize=(3.4, 2.9))
lab = {'RetinaFace': 'RetinaFace', 'YOLOv8-Face': 'YOLOv8L-Face'}
txt = {'RetinaFace': (0.80, 0.84), 'YOLOv8-Face': (0.28, 0.61)}
for m, col in (('RetinaFace', C1), ('YOLOv8-Face', C2)):
    r, p, ap, f1, thr, bp, br = pr_curve(np.asarray(R[m], float), tot)
    print(f'{m}: AP@0.5={ap:.4f} F1={f1:.4f} thr={thr:.3f} (P={bp:.3f}, R={br:.3f})')
    ax.plot(r, p, color=col, lw=1.4, label=f'{lab[m]} (AP@0.5 = {ap:.3f})')
    ax.scatter([br], [bp], s=36, color=col, edgecolors='k', linewidths=0.9, zorder=5)
    ax.annotate(f'F1={f1:.3f}\nthr.={thr:.3f}', xy=(br, bp), xytext=txt[m], fontsize=6.5,
                arrowprops=dict(arrowstyle='-', color='#777777', lw=0.6))
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
ax.legend(loc='lower left', fontsize=7)
fig.tight_layout(pad=0.3); save(fig, 'Fig8'); plt.close(fig)

# ---------------- Figure 10: weapon detection metrics (validation set) ----------------
y8 = json.load(open(f'{D}/yolov8_benchmark_v2.json'))['performance_summary']
fr = json.load(open(f'{D}/faster_rcnn_benchmark_v2.json'))['performance_summary']
yn = json.load(open(f'{D}/final_benchmark_comparison.json'))['models']['yolov8']['metrics']
vals = {'YOLOv8L': [100 * y8[k] for k in ('mAP50', 'mAP50_95', 'precision', 'recall', 'f1_score')],
        'Faster R-CNN R50-FPN': [100 * fr[k] for k in ('mAP50', 'mAP50_95', 'precision', 'recall', 'f1_score')],
        'YOLOv8N (reference)': [yn[k] for k in ('mAP50', 'mAP50-95', 'precision', 'recall', 'f1_score')]}
print({k: [round(v, 2) for v in vs] for k, vs in vals.items()})
cats = ['mAP\n@0.5', 'mAP\n@[0.5:0.95]', 'Precision', 'Recall', 'F1']
fig, ax = plt.subplots(figsize=(3.4, 2.6))
x = np.arange(len(cats)); w = 0.27
for i, ((name, vs), col) in enumerate(zip(vals.items(), (C1, C2, GREY))):
    b = ax.bar(x + (i - 1) * w, vs, w, color=col, edgecolor='k', linewidth=0.3, label=name)
    for xi, v in zip(x + (i - 1) * w, vs):
        ax.text(xi, v + 1.2, f'{v:.1f}', ha='center', va='bottom', fontsize=5.5, rotation=90)
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=6.8); ax.set_ylabel('%'); ax.set_ylim(0, 112)
ax.set_yticks(range(0, 101, 20)); ax.grid(axis='x', visible=False)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6, frameon=False, handlelength=1.2, columnspacing=0.9)
fig.tight_layout(pad=0.3); save(fig, 'Fig10'); plt.close(fig)

# ---------------- Figure 11: ABODA first alarm times ----------------
def read_first(fn):
    out = {}
    for row in csv.DictReader(open(fn)):
        i = int(row['video'].replace('video', '').replace('.avi', ''))
        out[i] = float(row['first_alarm_sec']) if row['any_alarm'] == 'True' and row['first_alarm_sec'] else None
    return out
base, imp = read_first(f'{D}/aboda_baseline.csv'), read_first(f'{D}/aboda_improved.csv')
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for i in range(1, 12):
    off = -0.19 if i in imp else 0.0
    if base[i] is not None:
        ax.bar(i + off, base[i], 0.38, color=C1, edgecolor='k', linewidth=0.3)
    else:
        ax.scatter(i + off, 4, marker='x', color=C1, s=22, lw=1.3, zorder=5)
    if i in imp:
        if imp[i] is not None:
            ax.bar(i + 0.19, imp[i], 0.38, color=C2, edgecolor='k', linewidth=0.3)
        else:
            ax.scatter(i + 0.19, 4, marker='x', color=C2, s=22, lw=1.3, zorder=5)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
nb = sum(1 for v in base.values() if v is not None)
ax.legend(handles=[Patch(color=C1, label='Baseline (YOLOv8s, 480 px, 11 videos)'),
                   Patch(color=C2, label='Improved (YOLOv8m, 960 px; 5, 6, 11)'),
                   Line2D([], [], marker='x', ls='', color='k', label='No alarm (FN)')],
          loc='upper left', fontsize=6.2)
ax.set_xticks(range(1, 12)); ax.set_xlabel('ABODA video (videoN.avi)'); ax.set_ylabel('First alarm time (s)')
ax.set_ylim(0, 175); ax.grid(axis='x', visible=False)
print('ABODA baseline alarms:', nb, '/ 11; improved:', {k: v for k, v in imp.items()})
fig.tight_layout(pad=0.3); save(fig, 'Fig11'); plt.close(fig)

# ---------------- Figure 13: crowd anomaly speed (M1 vs M2) ----------------
rows = list(csv.DictReader(open(f'{D}/anomaly_per_video.csv')))
vids = []
for r in rows:
    if r['video'] not in vids: vids.append(r['video'])
get = lambda m, k: [float(next(r for r in rows if r['video'] == v and r['method'] == m)[k]) for v in vids]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 2.9))
x = np.arange(len(vids)); w = 0.38
for ax, key, ttl in ((a1, 'realtime_fps', 'End-to-end FPS'), (a2, 'median_inference_ms', 'Median inference (ms/frame)')):
    ax.bar(x - w / 2, get('M1-Tracking', key), w, color=C1, edgecolor='k', linewidth=0.3, label='M1: YOLOv8s + ByteTrack')
    ax.bar(x + w / 2, get('M2-OpticalFlow', key), w, color=C2, edgecolor='k', linewidth=0.3, label='M2: Farnebäck optical flow')
    ax.set_title(ttl, fontsize=7.5); ax.set_xticks(x); ax.set_xticklabels(vids, rotation=70, ha='right', fontsize=5.6)
    ax.tick_params(axis='y', labelsize=7); ax.grid(axis='x', visible=False)
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, fontsize=6.2, frameon=False, handlelength=1.2)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.92)); save(fig, 'Fig13'); plt.close(fig)
print('ok')
