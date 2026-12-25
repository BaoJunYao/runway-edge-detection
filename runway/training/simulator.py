"""Simulated approaches for training only. Return a BGR image and two paint masks."""
import cv2
import numpy as np
from runway.config import SIZE

def simulated_approach(rng):
    w,h=SIZE
    yy,xx=np.mgrid[:h,:w]
    vx,vy=rng.uniform(.32,.68)*w,rng.uniform(.17,.49)*h
    sky=yy<vy
    field=rng.uniform([42,59,48],[133,150,135])
    frame=np.empty((h,w,3),np.float32)
    frame[:]=field
    frame[sky]=rng.uniform([155,145,125],[240,225,214])
    near=vy+rng.uniform(8,1.35*h)
    far=vy+rng.uniform(.4,2.4)
    span=(near-vy)*rng.uniform(.35,3.65)
    left,right=-span*rng.uniform(.72,1.3),span*rng.uniform(.72,1.3)
    def point(x,depth):
        return (round(vx+x*depth),round(vy+(near-vy)*depth))
    road=float(rng.uniform(66,185))
    pigment=float(min(250,road+rng.uniform(14,96)))
    def patch(x1,x2,d1,d2,color):
        pts=np.int32([point(x1,d1),point(x2,d1),point(x2,d2),point(x1,d2)])
        cv2.fillConvexPoly(frame,pts,color,cv2.LINE_AA)
    # Side roads have their own vanishing point. Their markings must stay background.
    for side in (-1, 1):
        if rng.random() < .55:
            offset = side * rng.uniform(12, 55)
            slope = side * rng.uniform(.55, 3.0)
            start = (round(vx+offset), round(vy))
            end = (round(vx+offset+slope*(h-vy)), h)
            cv2.line(frame, start, end, (road,)*3, int(rng.integers(5, 20)))
            cv2.line(frame, start, end, (pigment,)*3, int(rng.integers(1, 3)))
    patch(left*1.07,right*1.07,.01,1.04,(road,road*.99,road*.98))
    # Centre dashes, touchdown blocks and tire marks provide hard distractors.
    ink=(pigment,)*3
    for dist in np.geomspace(.065,.94,10):
        patch(-span*.013,span*.013,dist*.92,dist,ink)
    for sign in (-1,1):
        patch(sign*.45*span,sign*.57*span,.54,.61,ink)
        for _ in range(10):
            x=sign*rng.uniform(.015,.30)*span
            shade=road*rng.uniform(.5,.87)
            patch(x,x+span*.009,.15,rng.uniform(.35,1.28),(shade,)*3)
    for x in np.linspace(left*.8,right*.8,10):
        patch(x,x+span*.065,.88,.96,ink)
    no_paint = rng.random() < .15
    targets=np.zeros((2,h,w),np.uint8)
    for channel,edge in enumerate((left,right)):
        if no_paint or rng.random()<.08:
            continue
        a=point(edge,(far-vy)/(near-vy))
        b=point(edge,1)
        patch(edge-span*.007,edge+span*.007,(far-vy)/(near-vy),1,ink)
        cv2.line(frame, a, b, ink, 1)
        cv2.line(targets[channel],a,b,1,2)
    noise=rng.normal(0,7,(12,18)).astype(np.float32)
    grain=cv2.resize(noise,SIZE,interpolation=cv2.INTER_CUBIC)+rng.normal(0,2,(h,w))
    frame=np.clip(frame+grain[:,:,None],0,255).astype(np.uint8)
    if rng.random()<.5:
        frame=cv2.GaussianBlur(frame,(3,3),rng.uniform(.4,1.1))
    return frame,targets
