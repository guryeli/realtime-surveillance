import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import *
lang = sys.argv[1] if len(sys.argv) > 1 else 'en'
out = sys.argv[2] if len(sys.argv) > 2 else ('Fig9' if lang == 'en' else 'roc_tr')
names = {'arcface': 'ArcFace', 'facenet': 'FaceNet', 'deepface': 'VGG-Face'}
cols = {'arcface': C1, 'facenet': C2, 'deepface': C3}
fig, ax = plt.subplots(1, 2, figsize=(5.94, 2.46))
import json
PTS = 'results/roc_points.json'          # curve points, so that the figure can be redrawn without the LFW embeddings
have_emb = all(os.path.exists(f'lfw/{m}.npz') for m in names)
curves = {}
if have_emb:
    for m in ['arcface', 'facenet', 'deepface']:
        z = np.load(f'lfw/{m}.npz', allow_pickle=True)
        X = z['vecs'].astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
        ids = np.array([os.path.basename(os.path.dirname(k)) for k in z['keys']])
        _, inv = np.unique(ids, return_inverse=True)
        S = X @ X.T; iu = np.triu_indices(len(X), 1); same = inv[iu[0]] == inv[iu[1]]; s = S[iu]
        g, im = s[same], s[~same]
        th = np.linspace(-1, 1, 4001)
        tar = 1 - np.searchsorted(np.sort(g), th) / len(g)
        far = 1 - np.searchsorted(np.sort(im), th) / len(im)
        curves[m] = {'far': far.tolist(), 'tar': tar.tolist(), 'auc': float(-np.trapezoid(tar, far))}
    json.dump(curves, open(PTS, 'w'))
else:
    curves = json.load(open(PTS))
for m in ['arcface', 'facenet', 'deepface']:
    far, tar, auc = np.array(curves[m]['far']), np.array(curves[m]['tar']), curves[m]['auc']
    lab = f"{names[m]} (AUC={num(auc, lang, 4)})"
    ax[0].plot(far, tar, color=cols[m], lw=1.2, label=lab)
    ax[1].plot(np.maximum(far, 1e-8), tar, color=cols[m], lw=1.2, label=names[m])
ax[0].plot([0, 1], [0, 1], ls='--', color='#999999', lw=0.8)
ax[1].set_xscale('log'); ax[1].set_xlim(1e-7, 1)
for a in ax:
    a.set_ylim(0, 1.01)
ax[0].set_xlim(0, 1)
if lang == 'tr':
    ax[0].set_title('Doğrusal eksen', fontsize=9); ax[1].set_title('Logaritmik FAR ekseni', fontsize=9)
    for a in ax: a.set_xlabel('Yanlış kabul oranı (FAR)')
    ax[0].set_ylabel('Doğru kabul oranı (TAR)')
else:
    ax[0].set_title('Linear axis', fontsize=9); ax[1].set_title('Logarithmic FAR axis', fontsize=9)
    for a in ax: a.set_xlabel('False accept rate (FAR)')
    ax[0].set_ylabel('True accept rate (TAR)')
if lang == 'tr':
    comma_axes(ax[0]); comma_axes(ax[1], 'y')
ax[0].legend(loc='lower right'); ax[1].legend(loc='lower right')
fig.tight_layout()
save(fig, os.path.splitext(os.path.basename(out))[0])
