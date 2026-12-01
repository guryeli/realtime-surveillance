"""Fast, deterministic image degradation filters (snow, fog, rain, low light, angle/rotation, blur).
Each filter is applied to the frame itself; randomness is reproducible with a seed tied to the frame index."""
import numpy as np, cv2

FILTERS = ['none', 'snow', 'fog', 'rain', 'lowlight', 'rotate', 'blur']


def _snow(f, idx):
    h, w = f.shape[:2]
    r = np.random.default_rng(1000 + idx // 2)
    layer = np.zeros((h, w), np.float32)
    k = int(h * w * 0.0025)
    ys, xs = r.integers(0, h, k), r.integers(0, w, k)
    sizes = r.integers(1, 4, k)
    for y, x, s in zip(ys, xs, sizes):
        cv2.circle(layer, (int(x), int(y)), int(s), 1.0, -1)
    layer = cv2.GaussianBlur(layer, (5, 5), 0)
    out = f.astype(np.float32) * 0.85 + 40  # kar: soluk, parlak sahne
    out = out * (1 - layer[..., None]) + 255 * layer[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _fog(f, idx):
    h, w = f.shape[:2]
    y = np.linspace(0.75, 0.45, h, dtype=np.float32)[:, None, None]  # denser at the top
    out = f.astype(np.float32) * (1 - y) + 220 * y
    return np.clip(out, 0, 255).astype(np.uint8)


def _rain(f, idx):
    h, w = f.shape[:2]
    r = np.random.default_rng(2000 + idx)
    layer = np.zeros((h, w), np.float32)
    k = int(h * w * 0.0015)
    xs, ys = r.integers(0, w, k), r.integers(0, h, k)
    for x, y in zip(xs, ys):
        cv2.line(layer, (int(x), int(y)), (int(x) + 4, int(y) + 18), 1.0, 1)
    layer = cv2.blur(layer, (3, 3))
    out = f.astype(np.float32) * 0.8
    out = out * (1 - 0.6 * layer[..., None]) + 200 * 0.6 * layer[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _lowlight(f, idx):
    r = np.random.default_rng(3000 + idx)
    out = 255.0 * (f.astype(np.float32) / 255.0) ** 2.2 * 0.6
    out += r.normal(0, 6, f.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _rotate(f, idx):
    h, w = f.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 10, 1.12)  # 10° tilt + edge crop
    return cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def _blur(f, idx):
    k = np.zeros((9, 9), np.float32); k[4, :] = 1 / 9.0  # horizontal motion blur
    return cv2.filter2D(f, -1, k)


def apply(f, name, idx=0, rng=None):
    return {'none': lambda a, b: a, 'snow': _snow, 'fog': _fog, 'rain': _rain,
            'lowlight': _lowlight, 'rotate': _rotate, 'blur': _blur}[name](f, idx)
