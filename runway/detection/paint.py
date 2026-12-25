"""Check whether the candidate coincides with a visible bright stripe."""
import cv2
import numpy as np

def refine_paint(gray, line, side):
    if line is None:
        return None
    a,b=sorted(np.array(line,np.float32),key=lambda p:p[1])
    vector=b-a
    length=np.linalg.norm(vector)
    if length<3 or (vector[0] if side==0 else -vector[0])>.12*length:
        return None
    normal=np.array([-vector[1],vector[0]],np.float32)/length
    pixel=max(.75,min(gray.shape)/480)
    radius=int(np.clip(length*.065/pixel,3,14))
    offsets=np.arange(-radius-9,radius+10,dtype=np.float32)
    depth=np.linspace(-.14,1.14,65,dtype=np.float32)
    points=a+depth[:,None,None]*vector+offsets[None,:,None]*pixel*normal
    values=cv2.remap(gray,points[:,:,0].copy(),points[:,:,1].copy(),
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    stripe=values[:,9:-9]
    ridge=np.zeros_like(stripe)
    for gap in (2,4,7):
        flank=np.maximum(values[:,9-gap:-9-gap],values[:,9+gap:-9+gap])
        ridge=np.maximum(ridge,stripe-flank)
    shifts=np.arange(-radius,radius+1,max(1,radius//4))
    first,last=np.meshgrid(shifts,shifts)
    delta=first.ravel()[:,None]*(1-depth)+last.ravel()[:,None]*depth
    col=np.clip(np.rint(delta).astype(int)+radius,0,2*radius)
    evidence=ridge[np.arange(len(depth)),col]
    core=(depth>=0)&(depth<=1)
    rank=np.minimum(evidence[:,core],32).mean(1)-.22*np.abs(delta[:,core]).mean(1)
    best=np.argmax(rank)
    profile=evidence[best]
    if rank[best]<2.6 or np.mean(profile[core]>=4)<.25:
        return None
    support=np.convolve((profile>=3.5).astype(float),np.ones(5),mode='same')>=3
    support &= core | (profile>=10)
    hits=np.flatnonzero(support)
    if len(hits)<4:
        return None
    ids=hits[[0,-1]]
    return a+depth[ids,None]*vector+delta[best,ids,None]*pixel*normal
