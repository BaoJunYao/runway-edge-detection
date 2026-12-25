"""传统方法：检测直线段，检查白色标线对比度，再根据透视关系匹配左右两侧。"""
import cv2
import numpy as np
from runway.detection.surface import surface_check
from runway.detection.wide_view import line_seeds, needs_wide_check, wide_pair
from runway.detection.stripe import ranked_lines, choose_pair

class TraditionalDetector:
    def __init__(self):
        self.detector=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)

    def __call__(self,image):
        h,w=image.shape[:2]
        scale=768/w
        small=cv2.resize(image,(768,max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        height,width=gray.shape
        raw=self.detector.detect(gray)[0]
        # 放大中央区域并增强局部对比度，帮助发现远处较小的标线。
        x,y=width//5,height//7
        center=gray[y:height-y,x:width-x]
        zoom=cv2.resize(center,None,fx=1.5,fy=1.5)
        enhanced=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(zoom)
        extra=self.detector.detect(enhanced)[0]
        if extra is not None:
            extra=extra/1.5+np.array([x,y,x,y])
            raw=extra if raw is None else np.concatenate([raw,extra])
        if raw is None:
            return [None,None]
        original = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        default = self.standard(raw, gray, image, original, scale)
        if needs_wide_check(default, w):
            default = wide_pair(original, line_seeds(raw, width, height), default)
        return surface_check(image, default)

    @staticmethod
    def standard(raw, gray, image, original, scale):
        height, width = gray.shape
        lines=raw.reshape(-1,2,2).copy()
        reverse=lines[:,0,1]>lines[:,1,1]
        lines[reverse]=lines[reverse,::-1]
        delta=lines[:,1]-lines[:,0]
        slopes=delta[:,0]/np.maximum(delta[:,1],.01)
        valid=((delta[:,1]>=5)&(lines[:,1,1]>=.20*height)&(abs(slopes)>.13)&(abs(slopes)<5.5))
        lines,slopes,delta=lines[valid],slopes[valid],delta[valid]
        if not len(lines):
            return [None,None]
        # 沿候选线分段采样。窄白线的中央通常比两旁的路面亮。
        points=lines[:,:1]+np.linspace(.08,.92,13)[None,:,None]*delta[:,None,:]
        offsets=np.array([-6,-3,-1,0,1,3,6])
        cols=np.rint(points[:,:,0,None]+offsets).astype(int).clip(0,width-1)
        rows=np.rint(points[:,:,1,None]).astype(int).clip(0,height-1)
        values=gray[rows,cols].astype(float)
        center=values[:,:,2:5].max(2)
        ridge=(center-np.minimum(values[:,:,0],values[:,:,-1])).mean(1)
        contrast=np.ptp(values,axis=2).mean(1)
        paint=np.clip(center-np.maximum(values[:,:,0],values[:,:,-1]),0,80).mean(1)
        strength=paint+.42*np.clip(ridge,0,80)+.15*np.minimum(80,contrast)
        quality=np.sqrt(np.hypot(delta[:,0],delta[:,1]))*(.4+strength/40)
        left=np.flatnonzero(slopes<0)
        right=np.flatnonzero(slopes>0)
        if not len(left) or not len(right):
            return [None,None]
        left=left[np.argsort(-quality[left],kind='stable')]
        right=right[np.argsort(-quality[right],kind='stable')]
        li,ri=left[:55],right[:55]
        ls,rs=lines[li],lines[ri]
        lm,rm=slopes[li,None],slopes[ri]
        ly,ry=ls[:,0,1,None],rs[:,0,1]
        vy=(rs[:,0,0]-rm*ry-ls[:,0,0,None]+lm*ly)/(lm-rm)
        vx=ls[:,0,0,None]+lm*(vy-ly)
        span=np.maximum(ls[:,1,1,None],rs[:,1,1])-vy
        overlap=np.minimum(ls[:,1,1,None],rs[:,1,1])-np.maximum(ly,ry)
        valid=((vx>.14*width)&(vx<.86*width)&(vy>.06*height)&(vy<.78*height)
               &(span>=8)&(overlap>0)&(np.minimum(ly,ry)>=vy-2))
        if not np.any(valid):
            return [None,None]
        distance=np.maximum(0,(np.maximum(ly,ry)-vy)/np.maximum(span,1))
        penalty=3*distance+.65*np.maximum(0.,np.minimum(-lm,rm)-2.4)+.52*np.abs(np.log(-lm/rm))+4*(vx/width-.5)**2
        scores=np.sqrt(np.outer(quality[li],quality[ri]))*np.exp(-penalty)
        # 保留几种搭配，在原图复查后再选择最终的一对线。
        pairs = np.argwhere(valid)
        order = np.argsort(-scores[valid], kind='stable')[:12]
        proposals = [[], []]
        used = [set(), set()]
        for i, j in pairs[order]:
            for side, idx, pool in ((0, li[i], left), (1, ri[j], right)):
                if idx in used[side] or len(used[side]) >= 5:
                    continue
                used[side].add(idx)
                segment = join_segments(lines[idx], lines[pool]) / scale
                proposals[side].append((np.sqrt(scores[i, j]), segment))
        sides = [ranked_lines(image, original, items, side) for side, items in enumerate(proposals)]
        return choose_pair(*sides)


def join_segments(chosen,candidates):
    """Join nearby, collinear pieces on one side where the line detector split the paint."""
    if chosen is None:
        return None
    a,b=chosen
    unit=(b-a)/np.linalg.norm(b-a)
    normal=np.array([-unit[1],unit[0]])
    low,high=0.,float(np.linalg.norm(b-a))
    delta=candidates-a
    collinear=np.max(np.abs(delta@normal),axis=1)<=2.2
    spans=np.sort(delta[collinear]@unit,axis=1)
    for _ in range(3):
        gap=max(6,min(16,(high-low)*.16))
        for first,last in spans:
            if first<=high+gap and last>=low-gap:
                low,high=min(low,first),max(high,last)
    return a+np.outer([low,high],unit)
