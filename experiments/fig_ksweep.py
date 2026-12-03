"""Figure 17: (a) bag coverage per frame selection method, (b) number of videos with an alarm versus k (v1.0 / v1.1)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import *
A = json.load(open('results/aboda.json')); E = json.load(open('results/ext.json'))
V = [f'video{i}' for i in range(1, 12)]
KS = [4, 9, 14, 19, 29]; KS2 = [9, 19, 29]
NM = {'tr': {'stride': 'Sabit adım', 'random': 'Rastgele (5 tohum)', 'sharp': 'Keskinlik', 'motion': 'Hareket'},
      'en': {'stride': 'Fixed stride', 'random': 'Random (5 seeds)', 'sharp': 'Sharpness', 'motion': 'Motion'}}


def cnt(ver, k):
    d = A['base'][ver]; return sum(1 for v in V if v in d and d[v][str(k)])


for lang in ('tr', 'en'):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 2.15))
    cv = E['cover']
    a1.plot(KS, [cv['stride'][str(k)]['mean'] for k in KS], 'o-', color=C1, lw=1.2, ms=3, label=NM[lang]['stride'])
    for s, col, mk in (('random', C2, 's'), ('sharp', C3, '^'), ('motion', C5, 'D')):
        a1.plot(KS2, [cv[s][str(k)]['mean'] for k in KS2], mk + '--', color=col, lw=1, ms=3, label=NM[lang][s])
        if s == 'random':
            a1.fill_between(KS2, [cv[s][str(k)]['min'] for k in KS2], [cv[s][str(k)]['max'] for k in KS2], color=col, alpha=0.15, lw=0)
    a1.set_ylabel('Çanta kapsaması (%)' if lang == 'tr' else 'Bag coverage (%)', fontsize=6.5)
    a1.legend(fontsize=5, loc='lower left')
    nv = len([v for v in V if v in A['base']['v11']])
    a2.bar([k - 0.9 for k in KS], [cnt('v10', k) for k in KS], width=1.8, color='#9fb7d0', label='v1.0')
    a2.bar([k + 0.9 for k in KS], [cnt('v11', k) for k in KS], width=1.8, color=C1, label='v1.1')
    from matplotlib.ticker import MaxNLocator; a2.yaxis.set_major_locator(MaxNLocator(integer=True)); a2.set_ylim(0, nv); a2.set_ylabel(('Alarm üretilen video (/%d)' if lang == 'tr' else 'Videos with an alarm (/%d)') % nv, fontsize=6.5)
    a2.legend(fontsize=5.5, loc='upper right')
    for ax, t in ((a1, '(a)'), (a2, '(b)')):
        ax.set_xlabel('k (kare atlama)' if lang == 'tr' else 'k (frame skip)', fontsize=6.5); ax.set_xticks(KS); ax.tick_params(labelsize=6)
        ax.set_title(t, fontsize=7)
        if lang == 'tr': comma_axes(ax, 'y')
    fig.tight_layout(pad=0.3, w_pad=0.6); save(fig, 'Fig17' if lang == 'en' else 'ksweep_tr'); plt.close(fig)
print('ok')
