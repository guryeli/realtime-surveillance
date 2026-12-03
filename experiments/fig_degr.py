"""Figure 18: montage of the degradation filters + grey-level histograms (TR/EN)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import *
import degrade as D
cap = cv2.VideoCapture('data/aboda/video1.avi'); cap.set(1, 1500); ok, f = cap.read()
f = cv2.resize(f, (1280, 720))
F = ['none', 'snow', 'fog', 'lowlight', 'rotate']
imgs = {k: D.apply(f, k, 1500, None) if k != 'none' else f for k in F}
NM = {'tr': ['(a) Orijinal', '(b) Kar', '(c) Sis / buzlu cam', '(d) Düşük ışık + gürültü', '(e) 10° açı + %12 yakınlaştırma', '(f) Gri düzey histogramı'],
      'en': ['(a) Original', '(b) Snow', '(c) Fog / frosted lens', '(d) Low light + noise', '(e) 10° angle + 12% zoom', '(f) Grey-level histogram']}
COL = [C1, '#7f7f7f', C3, C5, C2]
for lang in ('tr', 'en'):
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.3))
    for i, k in enumerate(F):
        ax = axs.flat[i]; ax.imshow(cv2.cvtColor(imgs[k], cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(NM[lang][i], fontsize=8)
    ax = axs.flat[5]
    for i, k in enumerate(F):
        g = cv2.cvtColor(imgs[k], cv2.COLOR_BGR2GRAY)
        h = np.bincount(g.ravel(), minlength=256) / g.size * 100
        ax.plot(np.convolve(h, np.ones(5) / 5, 'same'), color=COL[i], lw=1.1, label=NM[lang][i][4:].split(' +')[0].split(' /')[0])
    ax.set_title(NM[lang][5], fontsize=8); ax.set_xlim(0, 255)
    ax.set_xlabel('Gri düzey (0–255)' if lang == 'tr' else 'Grey level (0–255)', fontsize=7)
    ax.set_ylabel('Piksel (%)' if lang == 'tr' else 'Pixels (%)', fontsize=7)
    ax.tick_params(labelsize=6.5); ax.legend(fontsize=5.8, loc='upper right')
    if lang == 'tr': comma_axes(ax, 'y')
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    save(fig, 'Fig18' if lang == 'en' else 'degr_tr'); plt.close(fig)
print('ok')
