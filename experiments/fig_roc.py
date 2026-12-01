import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import *
lang = sys.argv[1]
names = {'arcface': 'ArcFace', 'facenet': 'FaceNet', 'deepface': 'VGG-Face'}
cols = {'arcface': C1, 'facenet': C2, 'deepface': C3}
fig, ax = plt.subplots(1, 2, figsize=(5.94, 2.46))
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
    auc = -np.trapezoid(tar, far)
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
fig.savefig(sys.argv[2])
