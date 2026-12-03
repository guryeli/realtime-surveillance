"""Figure 15: per-frame module schedule and frame load in scenario S3 (4 tasks + populated gallery)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from chartstyle import *
import numpy as np
from app.core.scheduler import plan_schedule
lang = sys.argv[1] if len(sys.argv) > 1 else 'en'
out = sys.argv[2] if len(sys.argv) > 2 else ('Fig15' if lang == 'en' else 'timeline_tr')
DT = {"anomaly": 49, "weapon": 55, "abandoned": 31, "face_detect": 83, "face_match": 46, "face_match_active": 46}
tasks = ['anomaly', 'weapon', 'abandoned', 'face']
names = {'tr': {'anomaly': 'Anomali', 'weapon': 'Silah', 'abandoned': 'Terk', 'face': 'Yüz (+eşl.)'},
         'en': {'anomaly': 'Anomaly', 'weapon': 'Weapon', 'abandoned': 'Abandoned', 'face': 'Face (+ver.)'}}[lang]
colors = {'anomaly': C1, 'weapon': C2, 'abandoned': C3, 'face': C5}
modes = [('global', 3), ('uniform', 0), ('lambda', 0)]
titles = {'tr': ['(a) Global, k = 3 (tüm modüller aynı karede)', '(b) Tek değerli Δt (ortak k)', '(c) λ zamanlayıcısı (modül bazlı k, φ)'],
          'en': ['(a) Global, k = 3 (all modules on the same frame)', '(b) Single-valued Δt (common k)', '(c) λ scheduler (per-module k, φ)']}[lang]
N = 48
fig, axes = plt.subplots(3, 1, figsize=(6.9, 4.6), sharex=True)
for ax, (mode, gk), ttl in zip(axes, modes, titles):
    p = plan_schedule(tasks, DT, {}, 30, mode, gk)
    bottoms = np.zeros(N)
    for t in tasks:
        e = p.entries[t]
        h = np.array([e.delta_t_ms if (f + e.phase) % (e.skip + 1) == 0 else 0 for f in range(N)])
        ax.bar(range(N), h, bottom=bottoms, color=colors[t], width=0.8, label=f"{names[t]} (k={e.skip})", edgecolor='none')
        bottoms += h
    ax.axhline(1000 / 30, color='k', ls='--', lw=0.8)
    U = p.mean_load_ms
    if lang == 'tr':
        txt = f"U = {num(U,'tr',1)} ms, ≈{num(min(30,1000/U),'tr',1)} FPS"
    else:
        txt = f"U = {U:.1f} ms, ≈{min(30,1000/U):.1f} FPS"
    ax.text(0.99, 0.92, txt, transform=ax.transAxes, ha='right', va='top', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#999999', lw=0.5))
    ax.set_title(ttl, fontsize=8.5, loc='left', pad=2)
    ax.set_ylim(0, 345); ax.set_yticks([0, 100, 200])
    ax.legend(loc='upper left', ncol=4, fontsize=6.3, frameon=True, borderpad=0.3, handlelength=1.2, columnspacing=0.8)
    ax.set_ylabel('ms' if lang == 'en' else 'ms', fontsize=8)
axes[-1].set_xlabel('Kare indeksi (30 FPS kamera)' if lang == 'tr' else 'Frame index (30 FPS camera)')
axes[0].text(N + 0.4, 1000 / 30 + 6, 'T = 33,3 ms' if lang == 'tr' else 'T = 33.3 ms', ha='right', fontsize=7)
fig.tight_layout(h_pad=0.4)
save(fig, os.path.splitext(os.path.basename(out))[0])
