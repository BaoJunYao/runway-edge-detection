"""四种评估场景的读取逻辑，输入均为公开图片。"""
import json

import cv2
import numpy as np

from runway.config import ANNOTATIONS
from runway.training.dataset import examples, read


def validation_rows():
    rows = examples()
    train_groups = {row['group'] for row in rows if row['split'] == 'train'}
    for row in rows:
        if row['split'] == 'val':
            if row['group'] in train_groups:
                raise ValueError(f"Duplicate training group: {row['group']}")
            yield row


def holdout_rows():
    index = json.loads((ANNOTATIONS/'holdout_index.json').read_text(encoding='utf-8-sig'))
    traces = np.loadtxt(ANNOTATIONS/'holdout_traces.txt', encoding='utf-8-sig', dtype=int)
    used = {row['group'] for row in examples()}
    for values in traces:
        row = index[values[0]]
        if row['group'] in used:
            raise ValueError(f"Duplicate holdout group: {row['group']}")
        yield row, values[1:].reshape(2, 2, 2)


def unseen_rows():
    used = {row['group'] for row in examples()}
    used.update(row['group'] for row, _ in holdout_rows())
    rows = json.loads((ANNOTATIONS/'unseen.json').read_text(encoding='utf-8-sig'))
    if len({r['image'] for r in rows}) != len(rows):
        raise ValueError('Repeated image in additional sample')
    for row in rows:
        name = row['image']
        group = name.split('.mp4')[0]
        if group in used:
            raise ValueError(f'Overlapping flight in review: {name}')
        yield group, name, read(row), np.asarray(row['lines'], dtype=float)


def near_views():
    # Explicitly synthetic changes of framing and slope, not independent flights.
    w, h = 960, 540
    for row in validation_rows():
        im = read(row)
        lines = row['lines']
        far = lines[:, 0].mean(axis=0)
        width = np.ptp(lines[:, 1, 0])
        height = lines[:, 1, 1].mean() - far[1]
        for tag, span, rise, x, gain in [('wide', .87, .34, .5, 1.),
                                           ('clipped', 1.28, .27, .46, .82),
                                           ('faint', 1.52, .22, .54, .56)]:
            sx, sy = w * span / width, h * rise / height
            transform = np.array([[sx, 0., x*w - sx*far[0]], [0., sy, .34*h - sy*far[1]]])
            frame = cv2.warpAffine(im, transform, (w, h), borderMode=cv2.BORDER_REPLICATE)
            if gain < 1.:
                frame = np.clip(gain * frame + 150*(1-gain), 0, 255).astype(np.uint8)
            target = lines @ transform[:, :2].T + transform[:, 2]
            yield tag, row['image'], frame, target
