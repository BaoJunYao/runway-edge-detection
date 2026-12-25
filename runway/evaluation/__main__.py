"""评估当前两种方法。默认运行全部四组，或用 --set 指定一组。"""
import argparse
import json
from time import perf_counter

import cv2
import numpy as np
import torch

from runway.config import EVALUATION, SIZE
from runway.detection.classical import TraditionalDetector
from runway.detection.network import LearnedDetector
from runway.evaluation.metrics import prediction_masks, score, metrics
from runway.evaluation.sets import validation_rows, near_views, holdout_rows, unseen_rows
from runway.training.dataset import masks, read
from runway.video.presentation import overlay


def save_gallery(path, panels):
    if not panels:
        raise ValueError('No evaluation images')
    while len(panels) % 3:
        panels.append(np.zeros_like(panels[0]))
    sheet = np.vstack([np.hstack(panels[i:i+3]) for i in range(0, len(panels), 3)])
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f'Could not write {path}')


def samples(group):
    """生成原图坐标下的参考线，并保留缺失或无法判断的侧边。"""
    if group == 'validation':
        for row in validation_rows():
            yield row['group'], row['image'], read(row), row['lines'], row['box'], None
    elif group == 'holdout':
        for row, coords in holdout_rows():
            x, y, xx, yy = row['box']
            lines = coords / [310, 162] * [xx-x, yy-y] + [x, y]
            yield row['group'], row['image'], read(row), lines, None, coords
    else:
        for item in (near_views() if group == 'near' else unseen_rows()):
            yield (*item, None, None)


def evaluate(detector, name, group, items):
    total = np.zeros(4)
    positive = np.zeros(4)
    false_sides = negative_sides = 0
    details, panels, by_case = [], [], {}
    elapsed = 0.
    for tag, image_name, frame, lines, box, coords in items:
        scale = np.array(SIZE) / frame.shape[1::-1]
        start = perf_counter()
        detected = detector(frame)
        elapsed += perf_counter() - start
        predicted = prediction_masks([None if line is None else line*scale for line in detected])
        reference = masks(lines*scale, thickness=1)
        counts = np.zeros(4)
        for side in (0, 1):
            # 全 -1 表示不可判断，全 0 表示确认没有可见白线。
            if coords is not None and np.all(coords[side] == -1):
                continue
            if coords is not None and np.all(coords[side] == 0):
                reference[side] = 0
                negative_sides += 1
                false_sides += int(predicted[side].any())
            part = score(predicted[side:side+1], reference[side:side+1])
            if reference[side].any():
                positive += part
            counts += part
        total += counts
        by_case.setdefault(tag, np.zeros(4))[:] += counts
        details.append(dict(image=image_name, case=tag, counts=counts.tolist(), **metrics(counts)))
        if group == 'validation':
            x, y, xx, yy = box
            tile = cv2.resize(overlay(frame, detected)[y:yy, x:xx], (280, 150))
            cv2.putText(tile, tag, (4,16), cv2.FONT_HERSHEY_SIMPLEX, .45, (0,255,255), 1)
            panels.append(tile)
        elif group == 'near':
            tile = cv2.resize(overlay(frame, detected), (320,180), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{tag}  {metrics(counts)['f1']:.2f}", (3,16),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (0,255,255), 1, cv2.LINE_AA)
            panels.append(tile)
    if panels:
        save_gallery(EVALUATION/f'{group}_{name}.jpg', panels)
    result = dict(**metrics(total), images=len(details), seconds=elapsed,
                  cases={k:metrics(v) for k,v in by_case.items()}, details=details)
    if group == 'holdout':
        result.update(positive_side_f1=metrics(positive)['f1'],
                      false_positive_sides=false_sides, negative_sides=negative_sides)
    return result


def main():
    groups = ('validation', 'near', 'holdout', 'unseen')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', choices=groups, help='Evaluate only this group')
    selected = parser.parse_args().set
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    EVALUATION.mkdir(parents=True, exist_ok=True)
    methods = {'traditional': TraditionalDetector(), 'deep': LearnedDetector()}
    for group in ([selected] if selected else groups):
        items = list(samples(group))
        if not items:
            raise ValueError(f'Empty evaluation group: {group}')
        results = {}
        for name, detector in methods.items():
            result = evaluate(detector, name, group, items)
            results[name] = result
            print(f"{group:12} {name:12} {len(items):2} images  F1 {result['f1']:.4f}")
        (EVALUATION/f'{group}.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
