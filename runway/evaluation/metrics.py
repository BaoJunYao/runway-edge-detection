"""训练选择权重和四组公开图评估共用的评分方法。"""
import cv2
import numpy as np
from runway.config import SIZE

def score(pred,truth):
    # Match centreline pixels with a tolerance of three pixels at 256x160.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    hits_p=hits_t=total_p=total_t=0
    for a,b in zip(pred,truth):
        hits_p+=int((a*cv2.dilate(b,kernel)).sum())
        hits_t+=int((b*cv2.dilate(a,kernel)).sum())
        total_p+=int(a.sum())
        total_t+=int(b.sum())
    return np.array([hits_p,total_p,hits_t,total_t])

def metrics(count):
    p=count[0]/max(1,count[1])
    r=count[2]/max(1,count[3])
    return dict(precision=float(p),recall=float(r),f1=float(2*p*r/max(1e-9,p+r)))

def prediction_masks(lines):
    out=np.zeros((2,SIZE[1],SIZE[0]),np.uint8)
    for channel,line in zip(out,lines):
        if line is not None:
            a,b=np.rint(line).astype(int)
            cv2.line(channel,tuple(a),tuple(b),1,1)
    return out
