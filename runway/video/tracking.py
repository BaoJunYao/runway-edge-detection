"""视频跟踪。左右两侧独立更新，缺少当前帧的图像证据时不补画。"""
import cv2
import numpy as np

from runway.detection.stripe import stripe_score
from runway.detection.surface import surface_check

MAX_RECOVERY = 8
MAX_GAP = 2


def compatible(first, second):
    """Allow the visible endpoints to slide along the line while rejecting sideways jumps."""
    v = first[1] - first[0]
    w = second[1] - second[0]
    unit = v / max(1., np.linalg.norm(v))
    normal = np.array([-unit[1], unit[0]])
    angle_ok = abs(w @ normal) < .19 * np.linalg.norm(w)
    displacement = np.median(np.abs((second - first[0]) @ normal))
    projected = (second - first[0]) @ unit
    overlap = min(np.max(projected), np.linalg.norm(v)) - max(np.min(projected), 0.)
    return angle_ok and displacement < 5 and overlap > 0


def recover_paint(frame, gray, line, side):
    """在历史位置附近搜索连续亮带。允许两端移动不同距离，适应近景的角度变化。"""
    a, b = np.asarray(line, np.float32)
    v = b-a
    length = np.linalg.norm(v)
    h, w = gray.shape
    if length < .038*w:
        return None
    normal = np.array([-v[1], v[0]], np.float32) / length
    unit = max(.75, min(h,w)/540)
    # 沿线取 64 个点。近景白漆较宽，横截面搜索范围随线段长度变化。
    radius = int(np.clip(.085*length/unit, 4, 36))
    gaps = (3, 6, 11, 19, 32) if length > .16*w else (2, 4, 7)
    pad = gaps[-1]
    depth = np.linspace(0, 1, 64, dtype=np.float32)
    offsets = np.arange(-radius-pad, radius+pad+1, dtype=np.float32)
    samples = a + depth[:,None,None]*v + offsets[None,:,None]*unit*normal
    values = cv2.remap(gray, samples[:,:,0].copy(), samples[:,:,1].copy(),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    center = values[:,pad:-pad]
    contrast = np.zeros_like(center)
    for gap in gaps:
        left = values[:,pad-gap:pad-gap+center.shape[1]]
        right = values[:,pad+gap:pad+gap+center.shape[1]]
        contrast = np.maximum(contrast, center-np.maximum(left,right))
    # 轮胎印之间的浅色路面也可能形成局部峰值，要求它比周围大部分路面亮。
    reference = np.percentile(values, 65, axis=1, keepdims=True)
    signal = np.minimum(contrast, center-reference+2.)
    signal = np.clip(signal, 0., 44.) * np.clip((center-75)/80, 0., 1.)
    shifts = np.arange(-radius, radius+1, max(1, radius//10), dtype=np.float32)
    shifts = np.unique(np.r_[shifts, np.float32(0)])
    start, end = np.meshgrid(shifts, shifts)
    valid = np.abs(end-start)*unit < .17*length
    moves = start[valid,None]*(1-depth) + end[valid,None]*depth
    indices = radius + np.rint(moves).astype(int)
    scores = signal[np.arange(len(depth)), indices]
    # 同等证据下，优先保留与上帧位置和方向一致的线段。
    best = np.argmax(scores.mean(1) - .22*np.abs(moves).mean(1))
    good = scores[best] >= 5.
    if good.mean() < .54 or scores[best].mean() < 7.:
        return None
    supported = np.convolve(good.astype(float), np.ones(7), mode='same') >= 4
    hits = np.flatnonzero(supported)
    if len(hits) < 30 or np.max(np.diff(hits)) > 14:
        return None
    points = a + depth[:,None]*v + moves[best,:,None]*unit*normal
    x, y = np.rint(points[hits]).astype(int).T
    inside = (x>=0) & (x<w) & (y>=0) & (y<h)
    if inside.sum() < .65*len(x):
        return None
    bgr = frame[y[inside],x[inside]].astype(np.float32)
    if np.median(bgr[:,2]-bgr[:,0]) > 37 or np.median(bgr[:,1]-bgr[:,0]) > 34:
        return None
    result = points[hits[inside][[0,-1]]].astype(float)
    direction = result[1] - result[0]
    if direction[1] <= 0 or direction[0]*(2*side-1) <= 0:
        return None
    return result


def suspect_skid(gray, line):
    """只检查横向展开的近景。较暗的假线外侧若有明显更亮的带，需重新查找。"""
    a, b = np.asarray(line, np.float32)
    v = b-a
    if abs(v[0]) < .14*gray.shape[1] or abs(v[1]) > .67*abs(v[0]):
        return False
    t = np.linspace(.15, .94, 40, dtype=np.float32)
    points = a + t[:,None]*v
    offsets = np.linspace(-.115,.012,80,dtype=np.float32)*gray.shape[0]
    values = cv2.remap(gray, np.repeat(points[:,:1], len(offsets), axis=1),
                       points[:,1:] + offsets, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    at_line = values[:,70:75].max(1)
    outer = np.percentile(values[:,:65], 90, axis=1)
    return np.mean((outer > at_line+19) & (outer>145)) > .60


class EdgeTracker:
    def __init__(self):
        self.previous = None
        self.lines = [None, None]
        self.age = [0, 0]
        self.missing = [0, 0]
        self.actions = ['missing', 'missing']

    def update(self, frame, detections):
        small = cv2.resize(frame, (384,216))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = np.array([384/frame.shape[1],216/frame.shape[0]])
        if self.previous is not None and cv2.absdiff(self.previous, gray).mean() > 38:
            self.__init__()  # 镜头明显切换时，不带入上个画面的坐标。
        output, actions = [], []
        for i, detection in enumerate(detections):
            current = detection
            action = 'detected' if current is not None else 'missing'
            if current is not None and suspect_skid(full, current):
                current = None
                action = 'rejected'
            old = self.lines[i]
            if old is not None and self.age[i] < MAX_RECOVERY:
                moved = self._follow(self.previous, gray, old*scale)
                prior = old if moved is None else moved/scale
                matched = current is not None and compatible(prior*scale, current*scale)
                shorter = matched and np.linalg.norm(current[1]-current[0]) < .65*np.linalg.norm(prior[1]-prior[0])
                if matched and not shorter:
                    if moved is not None and np.max(np.linalg.norm(current*scale-moved, axis=1)) < 18:
                        current = .65*current + .35*prior
                        action = 'smoothed'
                else:
                    recovered = recover_paint(frame, full, prior, i)
                    if recovered is None and moved is not None and stripe_score(full, prior, frame) >= .40:
                        recovered = prior
                    if recovered is not None and not suspect_skid(full, recovered):
                        # 若当前只截到一小段，延长部分也必须得到当前帧支持。
                        if not shorter or (compatible(recovered*scale, current*scale)
                                           and np.linalg.norm(recovered[1]-recovered[0]) >
                                           np.linalg.norm(current[1]-current[0])):
                            current, action = recovered, 'recovered'
            output.append(current)
            actions.append(action)
        # 两侧都被补出时仍然检查路面，避免把地平线、草地或入口条纹留下。
        if 'recovered' in actions:
            checked = surface_check(frame, output)
            for i in range(2):
                if output[i] is not None and checked[i] is None and actions[i]=='recovered':
                    output[i], actions[i] = None, 'rejected'
        for i, line in enumerate(output):
            if line is None:
                self.missing[i] += 1
                self.age[i] += 1
                if self.missing[i] > MAX_GAP or self.age[i] >= MAX_RECOVERY:
                    self.lines[i] = None
            else:
                self.lines[i] = line
                self.missing[i] = 0
                self.age[i] = self.age[i]+1 if actions[i]=='recovered' else 0
        self.previous, self.actions = gray, actions
        return output

    @staticmethod
    def _follow(previous,gray,line):
        t=np.linspace(0,1,9,dtype=np.float32)
        points=(line[0]+t[:,None]*(line[1]-line[0])).astype(np.float32).reshape(-1,1,2)
        after,ok,_=cv2.calcOpticalFlowPyrLK(previous,gray,points,None)
        if after is None:
            return None
        back,ok_back,_=cv2.calcOpticalFlowPyrLK(gray,previous,after,None)
        if back is None:
            return None
        good=(ok.ravel()>0)&(ok_back.ravel()>0)&(np.linalg.norm((back-points)[:,0],axis=1)<1.2)
        if good.sum()<5 or np.ptp(t[good])<.5:
            return None
        delta=(after-points)[good,0,:]
        shift=np.median(delta,axis=0)
        if np.linalg.norm(shift)>15 or np.median(np.linalg.norm(delta-shift,axis=1))>2.5:
            return None
        return line+shift
