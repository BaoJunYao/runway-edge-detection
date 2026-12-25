"""Reject a pair when the space between its lines is inconsistent with a runway."""
import cv2
import numpy as np


def surface_check(image, lines):
    if any(line is None for line in lines):
        return lines
    # Rectify a narrow sample of pavement using the two candidate segments.
    left, right = lines
    depth = np.linspace(.10, .90, 15)[:, None]
    a = left[0] + depth*(left[1] - left[0])
    b = right[0] + depth*(right[1] - right[0])
    if np.median(b[:,0]-a[:,0]) < 14:
        return lines
    across = np.linspace(.045, .955, 96)[None, :, None]
    grid = a[:,None,:] + across*(b-a)[:,None,:]
    patch = cv2.remap(image, grid[:,:,0].astype(np.float32), grid[:,:,1].astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    blue, green, red = patch.transpose(2,0,1)
    vegetation = (green > red + 4) & (green > blue + 18) & (green - .5*(red+blue) > 16)
    if np.mean(vegetation) > .48:
        return [None, None]
    gray = .114*blue + .587*green + .299*red
    # Reject a pale, nearly featureless foreground panel. It lacks the darker
    # pavement that should separate two short, very widely spaced fragments.
    span = np.median(b[:, 0] - a[:, 0])
    rise = np.mean([left[1, 1] - left[0, 1], right[1, 1] - right[0, 1]])
    if span > 6 * rise and np.median(gray) > 195 and np.std(gray) < 18:
        return [None, None]
    # A centerline flanked by the two touchdown zones can form three bright
    # peaks. Only treat a repeated pattern as decisive on a short, broad span.
    if span > 2 * rise and repeated_bars(gray):
        return [None, None]
    return lines


def repeated_bars(gray):
    """Look for several regularly spaced white bars across the whole rectified strip."""
    profile = np.convolve(gray.mean(axis=0), [.25, .5, .25], mode='valid')
    low, high = np.percentile(profile, [20, 90])
    if high - low < 18:
        return False
    bright = profile > .5 * (high + low)
    transitions = np.diff(np.r_[0, bright.astype(int), 0])
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    widths = ends - starts
    valid = (widths >= 4) & (widths <= 18)
    if valid.sum() < 4:
        return False
    centers = .5 * (starts[valid] + ends[valid])
    gaps = np.diff(centers)
    return (centers[-1] - centers[0] > .45 * len(profile)
            and np.std(gaps) < .26 * np.mean(gaps)
            and widths[valid].sum() > .26 * len(profile))
