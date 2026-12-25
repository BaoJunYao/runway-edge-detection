"""Public landing images and their reviewed edge traces, all in (x, y) order."""
import json
import cv2
import numpy as np
from runway.config import ANNOTATIONS, SOURCE, SIZE


def examples():
    rows = []
    sources = [
        ('crop_index.json', 'edge_traces.txt', [200, 120]),
        ('extra_index.json', 'extra_traces.txt', [220, 126]),
    ]
    for index_file, trace_file, tile_size in sources:
        index = json.loads((ANNOTATIONS / index_file).read_text(encoding='utf-8'))
        traces = np.loadtxt(ANNOTATIONS / trace_file, encoding='utf-8-sig', dtype=int)
        for values in traces:
            row = index[values[0]].copy()
            x, y, xx, yy = row['box']
            coords = values[1:].reshape(2, 2, 2)
            if coords.any():
                row['lines'] = coords / tile_size * [xx-x, yy-y] + [x, y]
            else:
                row['lines'] = np.empty((0, 2, 2), dtype=float)
            row['split'] = 'val' if row['group'] in {'landing9', 'landing11', 'landing12'} else 'train'
            rows.append(row)

    if len({r['image'] for r in rows}) != len(rows):
        raise ValueError('Repeated photo ID in the edge traces')
    return rows


def read(item):
    im = cv2.imread(str(SOURCE / 'images' / item['image']))
    if im is None:
        raise FileNotFoundError(item['image'])
    return im


def masks(lines, size=SIZE, thickness=2):
    w, h = size
    out = np.zeros((2, h, w), np.uint8)
    for mask, (a, b) in zip(out, lines):
        cv2.line(mask, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), 1, thickness)
    return out


def resized(im, lines):
    h, w = im.shape[:2]
    return cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA), lines * np.array(SIZE) / [w, h]


def transform(im, lines, box, rng):
    """Vary approach angle and distance. Negative frames use the runway box only for framing."""
    w, h = SIZE
    x, y, xx, yy = box
    center = lines.mean(axis=(0, 1)) if len(lines) else np.array([(x+xx)/2, (y+yy)/2])
    width = np.ptp(lines[:, :, 0]) if len(lines) else xx-x
    target_width = np.exp(rng.uniform(np.log(18), np.log(490)))
    scale = np.clip(target_width / max(width, 6), .25, 7)
    matrix = cv2.getRotationMatrix2D(tuple(center), rng.uniform(-6, 6), scale)
    matrix[0, :2] *= rng.uniform(.85, 1.25)
    matrix[1, :2] *= rng.uniform(.66, 1.25)
    target = [rng.uniform(.33, .67)*w, rng.uniform(.31, .75)*h]
    matrix[:, 2] = target - matrix[:, :2] @ center
    frame = cv2.warpAffine(im, matrix, SIZE, borderMode=cv2.BORDER_REPLICATE)
    seg = lines @ matrix[:, :2].T + matrix[:, 2]
    if rng.random() < .5:
        frame = cv2.flip(frame, 1)
        seg = seg[::-1].copy()
        seg[:, :, 0] = w-1-seg[:, :, 0]
    gains = rng.uniform(.9, 1.1, 3) * rng.uniform(.7, 1.18)
    frame = np.clip(frame * gains + rng.uniform(-18, 18), 0, 255).astype(np.uint8)
    if rng.random() < .2:
        frame = cv2.GaussianBlur(frame, (3, 3), .75)
    return frame, seg
