"""Collects the v1.1 alarm frames (k=4) with the bag box marked into a montage: for visual verification."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('fig', exist_ok=True); _os.makedirs('results', exist_ok=True)
import os
import json, cv2, numpy as np
A = json.load(open('results/aboda.json'))
tiles = []
for v, d in sorted(A['base']['v11'].items(), key=lambda x: int(x[0][5:])):
    for k in ('4', '9'):
        for a in d[k][:1]:
            c = cv2.VideoCapture(f'data/aboda/{v}.avi'); c.set(1, a['frame']); ok, f = c.read()
            f = cv2.resize(f, (1280, 720)); x1, y1, x2, y2 = map(int, a['bbox'])
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), 4)
            f = cv2.resize(f, (480, 270)); cv2.putText(f, f'{v} k={k} t={a["t"]}', (5, 22), 0, 0.6, (0, 255, 255), 2)
            tiles.append(f)
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
cv2.imwrite('fig/alarms_v11.jpg', np.vstack(rows)); print(len(tiles))
