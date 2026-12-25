"""Trace wide runway markings along image columns when their ends leave the frame."""
import cv2
import numpy as np


def ridge_map(gray):
    # Long shallow edges are much easier to trace across columns than across rows.
    plane = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
    p = cv2.GaussianBlur(plane, (3, 3), .65).astype(np.float32)
    ridge = np.zeros_like(p)
    for step in (3, 6, 10):
        strength = p[step:-step] - np.maximum(p[:-2*step], p[2*step:])
        np.maximum(ridge[step:-step], strength, out=ridge[step:-step])
    ridge *= np.clip((p - 68) / 66, 0., 1.)
    return ridge


def linear_fit(x, y, weight):
    total = weight.sum()
    x0 = (weight * x).sum() / total
    y0 = (weight * y).sum() / total
    slope = (weight * (x-x0) * (y-y0)).sum() / max(1., (weight*(x-x0)**2).sum())
    return slope, y0 - slope * x0


def follow(ridge, segment, side):
    # Fit to the centre of a thin bright band. Require actual support beyond the seed.
    sign = 2*side-1
    a, b = segment
    slope = (b[1]-a[1]) / (b[0]-a[0])
    offset = a[1] - slope*a[0]
    lo, hi = sorted([a[0], b[0]])
    x = np.arange(1, 639, 2)
    for radius in (8, 5, 3):
        expected = x*slope + offset
        shift = np.arange(-radius, radius+1)[:,None]
        rows = np.rint(expected).astype(int) + shift
        values = np.minimum(ridge[rows.clip(0,359), x], 45.)
        idx = np.argmax(values - .65*np.abs(shift), axis=0)
        y = rows[idx, np.arange(x.size)]
        strength = values[idx, np.arange(x.size)]
        supported = (strength >= 4.5) & (y >= 24) & (y < 355)
        dense = np.convolve(supported.astype(float), np.ones(11), 'same') >= 6
        hits = np.flatnonzero(dense & supported)
        if len(hits) < 22:
            return None
        # Ignore other collinear features separated from this stripe by a long gap.
        runs = np.split(hits, np.flatnonzero(np.diff(hits) > 11) + 1)
        run = max(runs, key=lambda r: np.count_nonzero((x[r]>=lo) & (x[r]<=hi)))
        if len(run) < 20 or min(hi, x[run[-1]]) - max(lo, x[run[0]]) < 12:
            return None
        lo, hi = x[run[0]], x[run[-1]]
        weights = np.sqrt(strength[run]) / (1 + .12*abs(y[run] - expected[run]))
        slope, offset = linear_fit(x[run], y[run], weights)
    if not .135 < sign*slope < 1.12 or hi-lo < 56:
        return None
    coverage = 2*len(run) / (hi-lo+2)
    if coverage < .62:
        return None
    ends = np.array([lo,hi] if side else [hi,lo], dtype=float)
    line = np.stack([ends, ends*slope+offset], axis=1)
    quality = coverage * (hi-lo) * min(1., np.median(strength[run])/23)**.42
    return quality, line, slope, offset


def needs_wide_check(lines, width):
    """Keep small distant pairs and already-complete close pairs unchanged."""
    if any(line is None for line in lines):
        return True
    extent = lines[1][1, 0] - lines[0][1, 0]
    shorter = min(abs(line[1, 0] - line[0, 0]) for line in lines)
    return extent >= .54 * width and shorter < .32 * width


def wide_pair(gray, proposals, default):
    # Inputs are distinct for each method. Only the geometry/paint checks are shared.
    if not all(proposals):
        return default
    ridge = ridge_map(gray)
    checked = [[], []]
    for side, seeds in enumerate(proposals):
        for _, line in sorted(seeds, key=lambda item:item[0], reverse=True)[:10]:
            candidate = follow(ridge, line, side)
            if candidate is not None:
                checked[side].append(candidate)
    best = 0.
    result = default
    scale = np.array(gray.shape[::-1]) / [640., 360.]
    for lq, left, lm, lb in checked[0]:
        for rq, right, rm, rb in checked[1]:
            vx = (rb-lb)/(lm-rm)
            vy = lm*vx+lb
            if not 108 < vx < 532 or not 25 < vy < 250:
                continue
            if left[1,0] > 112 or right[1,0] < 528:
                continue
            if min(vx-left[1,0],right[1,0]-vx) < 105:
                continue
            if left[0,0] > vx+24 or right[0,0] < vx-24:
                continue
            if abs(np.log(-lm/rm)) > .78 or right[0,0] - left[0,0] > 325:
                continue
            if min(left[1,1],right[1,1]) < max(left[0,1],right[0,1])+6:
                continue
            score = np.sqrt(lq*rq) * np.exp(-.32*abs(np.log(-lm/rm)))
            if score > max(best, 83.):
                best = score
                # Do not trace into the vanishing point where two ridges become indistinct.
                result = []
                for line, sign in ((left, -1), (right, 1)):
                    start, end = line
                    reach = abs(end[0]-vx)
                    limit = vx + sign*.18*reach
                    ratio = np.clip((limit-start[0]) / (end[0]-start[0]), 0., .45)
                    result.append(np.stack([start + ratio*(end-start), end]) * scale)
    return result


def line_seeds(raw, w, h):
    seeds = [[], []]
    if raw is None:
        return seeds
    lines = raw.reshape(-1,2,2) * [640/w, 360/h]
    dx, dy = (lines[:,1]-lines[:,0]).T
    good = (abs(dx)>34) & (abs(dy)>.075*abs(dx)) & (abs(dy)<1.15*abs(dx))
    for i in np.flatnonzero(good):
        side = int(dx[i]*dy[i]>0)
        center = lines[i].mean(axis=0)
        if 34 < center[1] < 337 and (center[0]-320)*(2*side-1)>12:
            seeds[side].append((abs(dx[i]), lines[i]))
    return seeds
