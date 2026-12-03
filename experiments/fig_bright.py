"""Figure 16: mean frame brightness of the ABODA videos (box plot) + scene type. Also writes bright.json."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, json, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import *
SC = {'tr': {1: 'İç', 2: 'Dış', 3: 'Dış', 4: 'Dış', 5: 'Gece', 6: 'Gece', 7: 'Işık', 8: 'Işık', 9: 'İç', 10: 'İç', 11: 'Kalabalık'},
      'en': {1: 'Indoor', 2: 'Outdoor', 3: 'Outdoor', 4: 'Outdoor', 5: 'Night', 6: 'Night', 7: 'Light', 8: 'Light', 9: 'Indoor', 10: 'Indoor', 11: 'Crowded'}}
GC = {'İç': C1, 'Dış': C3, 'Gece': '#404040', 'Işık': C2, 'Kalabalık': C5}
data = {}
for i in range(1, 12):
    c = cv2.VideoCapture(f'data/aboda/video{i}.avi'); b = []; j = 0
    while True:
        ok, f = c.read()
        if not ok: break
        if j % 5 == 0:
            f = cv2.resize(f, (1280, 720)); g = cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2GRAY); b.append(float(g.mean()))
        j += 1
    data[i] = b
json.dump({f'video{i}': {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'min': float(np.min(v)), 'max': float(np.max(v))} for i, v in data.items()},
          open('results/bright.json', 'w'), indent=1)
for lang in ('tr', 'en'):
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    bp = ax.boxplot([data[i] for i in range(1, 12)], widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color='k', lw=1))
    for i, p in enumerate(bp['boxes'], 1):
        p.set_facecolor(GC[SC['tr'][i]]); p.set_alpha(0.75); p.set_edgecolor('k'); p.set_linewidth(0.6)
    ax.set_xticklabels([f'{i}\n{SC[lang][i]}' for i in range(1, 12)], fontsize=5.6)
    ax.set_ylabel('Ortalama parlaklık (0–255)' if lang == 'tr' else 'Mean brightness (0–255)', fontsize=7)
    ax.set_xlabel('ABODA video' if lang == 'en' else 'ABODA videosu', fontsize=7)
    ax.tick_params(axis='y', labelsize=6.5); ax.set_ylim(0, 255)
    fig.tight_layout(pad=0.3); save(fig, 'Fig16' if lang == 'en' else 'bright_tr'); plt.close(fig)
print({i: round(np.mean(v)) for i, v in data.items()})
