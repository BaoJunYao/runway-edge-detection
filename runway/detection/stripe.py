"""Photometric evidence and perspective checks shared by both detectors."""
import cv2
import numpy as np

from runway.detection.paint import refine_paint


def stripe_score(gray, line, image):
    """Compare the peak along the line with both shoulders, keeping weak paint."""
    a, b = np.asarray(line, dtype=np.float32)
    vector = b - a
    length = np.linalg.norm(vector)
    unit = max(.8, min(gray.shape) / 540)
    if length < 12 * unit or abs(vector[0]) < .17 * length:
        return 0.
    normal = np.array([-vector[1], vector[0]], np.float32) / length
    distance = np.arange(-12, 13, dtype=np.float32) * unit
    t = np.linspace(.04, .96, 48, dtype=np.float32)
    samples = a + t[:, None, None] * vector + distance[None, :, None] * normal
    profile = cv2.remap(gray, samples[:, :, 0].copy(), samples[:, :, 1].copy(),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    peak = profile[:, 10:15].max(axis=1)
    left = np.median(profile[:, 2:9], axis=1)
    right = np.median(profile[:, 16:23], axis=1)
    contrast = peak - np.maximum(left, right)
    coverage = np.mean(contrast > 4)
    if coverage < .44 or np.median(contrast) < 4:
        return 0.
    # Continuous yellow edge lighting can resemble white paint in grayscale.
    brightest = np.argmax(profile[:, 10:15], axis=1) + 10
    centers = np.rint(samples[np.arange(len(t)), brightest]).astype(int)
    x = centers[:, 0].clip(0, gray.shape[1]-1)
    y = centers[:, 1].clip(0, gray.shape[0]-1)
    bgr = image[y, x].astype(np.float32)
    amber = (bgr[:, 2] - bgr[:, 0] > 35) & (bgr[:, 1] - bgr[:, 0] > 20)
    if np.mean(amber) > .55:
        return 0.
    # Paint should stay thin relative to its visible length. This penalizes wide threshold bars.
    level = peak - .5 * np.maximum(contrast, 4)
    thickness = np.median(np.sum(profile[:, 5:20] > level[:, None], axis=1))
    slenderness = length / (unit * max(1, thickness))
    if slenderness < 3.1:
        return 0.
    luminance = np.clip((np.median(peak) - 95) / 100, .2, 1)
    return float(coverage * luminance * min(1., slenderness / 9))


def perspective(left, right):
    """Support lines should meet near their far ends and span similar depths."""
    a, b = left
    c, d = right
    if b[0] >= d[0] or b[0] >= a[0] or d[0] <= c[0]:
        return 0.
    m1 = (b[0]-a[0]) / max(1., b[1]-a[1])
    m2 = (d[0]-c[0]) / max(1., d[1]-c[1])
    y = (c[0] - m2*c[1] - a[0] + m1*a[1]) / (m1-m2)
    depth = max(b[1], d[1]) - y
    if depth <= 0 or y > min(a[1], c[1]) + .22 * depth:
        return 0.
    overlap = min(b[1], d[1]) - max(a[1], c[1])
    # Separate nearby parallel roads can point in the same direction but meet
    # well beyond the measured portions of the two stripes.
    if overlap <= 0 or min(a[1], c[1]) - y > .64 * depth:
        return 0.
    asymmetry = abs(np.log(-m1/m2))
    extent = abs(b[1]-d[1]) / depth
    distance = max(0., min(a[1], c[1])-y) / depth
    return float(np.exp(-.48*asymmetry - 2.8*extent - 1.3*distance))


def ranked_lines(image, gray, proposals, side):
    """Refine a small set of distinct hypotheses before choosing the runway pair."""
    result = []
    seen = []
    for weight, raw in proposals:
        if any(np.max(np.abs(raw - prev)) < 2 for prev in seen):
            continue
        seen.append(raw)
        line = refine_paint(gray, raw, side)
        if line is None:
            continue
        quality = stripe_score(gray, line, image)
        if quality >= .36:
            result.append((weight * quality ** .5, line, quality))
    return sorted(result, key=lambda item: item[0], reverse=True)


def choose_pair(left, right):
    best = 0.
    selected = [None, None]
    for lw, a, _ in left:
        for rw, b, _ in right:
            match = perspective(a, b)
            score = np.sqrt(lw * rw) * match
            if match >= .08 and score > best:
                best = score
                selected = [a, b]
    if best > 0:
        return selected
    # Weak, unmatched detections are a frequent source of spurious road markings.
    if left or right:
        side = 1 if right and (not left or right[0][0] > left[0][0]) else 0
        weight, line, quality = (left, right)[side][0]
        if weight > 1.65 and quality > .55 and not (left and right):
            selected[side] = line
    return selected
