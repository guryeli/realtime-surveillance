"""Additional analyses on the LFW embeddings (no re-inference):
(1) 1:1 verification over ALL pairs of the 7,701 images in View 2: TAR/FAR at threshold 0.50, low-FAR points.
(2) 1:N open-set identification: DIR (detection and identification rate) and FPIR (false alarm rate) versus gallery size."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import numpy as np, json, sys, os
rng = np.random.default_rng(42)
out = {}
for m in ['arcface', 'facenet', 'deepface']:
    z = np.load(f'lfw/{m}.npz', allow_pickle=True)
    keys = z['keys']; X = z['vecs'].astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    ids = np.array([os.path.basename(os.path.dirname(k)) for k in keys])
    uid, inv = np.unique(ids, return_inverse=True)
    S = X @ X.T
    iu = np.triu_indices(len(X), 1)
    same = inv[iu[0]] == inv[iu[1]]
    s = S[iu]
    gen, imp = s[same], s[~same]
    r = {'n_img': int(len(X)), 'n_id': int(len(uid)), 'n_gen': int(len(gen)), 'n_imp': int(len(imp))}
    imp_sorted = np.sort(imp)[::-1]
    for far in [1e-3, 1e-4, 1e-5]:
        thr = imp_sorted[int(far * len(imp))]
        r[f'tar@{far:g}'] = float((gen > thr).mean()); r[f'thr@{far:g}'] = float(thr)
    if m == 'arcface':
        for t in [0.30, 0.40, 0.50, 0.60]:
            r[f'tar@t{t}'] = float((gen >= t).mean()); r[f'far@t{t}'] = float((imp >= t).mean())
            r[f'nfa@t{t}'] = int((imp >= t).sum())
    # 1:N open set: split identities in two; 1 image of each enrolled identity goes to the gallery, the rest are genuine probes; all images of non-enrolled identities are impostor probes
    multi = np.array([np.sum(inv == k) >= 2 for k in range(len(uid))])
    res = []
    for N in [10, 50, 100, 500]:
        dirs, fpirs = [], []
        for rep in range(20):
            cand = np.where(multi)[0]
            enr = rng.choice(cand, size=min(N, len(cand)), replace=False)
            enr_set = set(enr.tolist())
            gal_idx = np.array([rng.choice(np.where(inv == k)[0]) for k in enr])
            gal_id = inv[gal_idx]
            probe_g = np.array([i for i in range(len(X)) if inv[i] in enr_set and i not in set(gal_idx.tolist())])
            probe_i = np.array([i for i in range(len(X)) if inv[i] not in enr_set])
            Sg = X[probe_g] @ X[gal_idx].T; Si = X[probe_i] @ X[gal_idx].T
            thr = 0.50 if m == 'arcface' else None
            if thr is None:
                # FPIR=1% threshold for the other models
                thr = np.quantile(Si.max(1), 0.99)
            top = Sg.argmax(1)
            ok = (gal_id[top] == inv[probe_g]) & (Sg.max(1) >= thr)
            dirs.append(ok.mean()); fpirs.append((Si.max(1) >= thr).mean())
        res.append({'N': N, 'DIR': float(np.mean(dirs)), 'FPIR': float(np.mean(fpirs)),
                    'FPIR_std': float(np.std(fpirs))})
    r['open_set'] = res
    out[m] = r
    print(m, json.dumps(r, indent=1))
json.dump(out, open('results/lfw_extra.json', 'w'), indent=1)
