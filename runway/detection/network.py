"""轻量 U-Net。输出通道 0 表示左侧白线，通道 1 表示右侧白线。"""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from runway.config import MODELS, SIZE
from runway.detection.surface import surface_check
from runway.detection.wide_view import needs_wide_check, wide_pair
from runway.detection.stripe import ranked_lines, choose_pair

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())

class EdgeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(3,8)
        self.b=block(8,12)
        self.c=block(12,20)
        self.d=block(20,32)
        self.e=block(52,20)
        self.f=block(32,12)
        self.g=block(20,8)
        self.head=nn.Conv2d(8,2,1)

    def forward(self,x):
        # 编码器逐层缩小图像，在较大范围内寻找跑道结构。
        a=self.a(x)
        b=self.b(F.max_pool2d(a,2))
        c=self.c(F.max_pool2d(b,2))
        d=self.d(F.max_pool2d(c,2))
        # 解码器逐层放大，并接入高分辨率特征恢复标线细节。
        for skip,layer in ((c,self.e),(b,self.f),(a,self.g)):
            d=layer(torch.cat([F.interpolate(d,size=skip.shape[-2:],mode='nearest'),skip],1))
        return self.head(d)

def tensor(frames):
    return torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float().div_(255)

def components(prob,threshold):
    """Find the strongest supported straight segment from the network probability map."""
    mask=np.uint8(prob>threshold)
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    choices=[]
    for tag in range(1,count):
        if stats[tag,cv2.CC_STAT_AREA]<5:
            continue
        y,x=np.where(labels==tag)
        points=np.stack([x,y],1).astype(np.float32)
        vx,vy,cx,cy=cv2.fitLine(points,cv2.DIST_HUBER,0,.01,.01).flatten()
        direction=np.array([vx,vy])
        offsets=(points-[cx,cy])@direction
        low,high=np.percentile(offsets,[2,98])
        if abs(vy)<.13 or high-low<3:
            continue
        score=(high-low)*prob[y,x].mean()
        ends=np.array([cx,cy])+np.outer([low,high],direction)
        choices.append((score,ends[np.argsort(ends[:,1])]))
    return sorted(choices, key=lambda item: item[0], reverse=True)


def fit_pixels(prob, threshold):
    choices = components(prob, threshold)
    return choices[0][1] if choices else None


def hypotheses(probability, threshold, scale):
    # A weak but paired edge may be preferable to a long, isolated road.
    for level in (threshold, threshold * .55):
        choices = components(probability, level)
        for confidence, segment in choices[:4]:
            weight = np.sqrt(confidence) * (.76 if level < threshold else 1.)
            yield weight, segment * scale

class LearnedDetector:
    def __init__(self,weights=None):
        checkpoint=torch.load(weights or MODELS/'edge_net.pt',map_location='cpu',weights_only=True)
        self.net=EdgeNet().eval()
        self.net.load_state_dict(checkpoint['state'])
        self.threshold=checkpoint['threshold']

    @torch.inference_mode()
    def __call__(self,image):
        small=cv2.resize(image,SIZE,interpolation=cv2.INTER_AREA)
        h,w=image.shape[:2]
        x0,x1=int(.18*w),max(int(.82*w),int(.18*w)+1)
        y0,y1=int(.12*h),max(int(.85*h),int(.12*h)+1)
        detail=cv2.resize(image[y0:y1,x0:x1],SIZE,interpolation=cv2.INTER_AREA)
        full, zoom = self.net(tensor([small, detail])).sigmoid().cpu().numpy()
        # A second, closer view preserves narrow markings in distant approaches.
        prob=full.copy()
        sw,sh=SIZE
        x0,x1=round(x0*sw/w),round(x1*sw/w)
        y0,y1=round(y0*sh/h),round(y1*sh/h)
        if x1>x0 and y1>y0:
            for i in range(2):
                inset=cv2.resize(zoom[i],(x1-x0,y1-y0))
                region=prob[i,y0:y1,x0:x1]
                np.maximum(region,.85*inset,out=region)
        scale=np.array([image.shape[1],image.shape[0]])/SIZE
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sides = [ranked_lines(image, gray, hypotheses(p, self.threshold, scale), i)
                 for i, p in enumerate(prob)]
        default = choose_pair(*sides)
        if all(line is None for line in default) and x1 > x0 and y1 > y0:
            # 初次两侧都没有检出时再用镜像复查。翻转回来时要交换左右通道。
            restored = self.net(tensor([small[:,::-1], detail[:,::-1]])).sigmoid().cpu().numpy()
            recovery = (full + restored[0, ::-1, :, ::-1])*.5
            local = (zoom + restored[1, ::-1, :, ::-1])*.5
            for i in range(2):
                region = recovery[i, y0:y1, x0:x1]
                np.maximum(region, cv2.resize(local[i], (x1-x0,y1-y0)), out=region)
            retries = [ranked_lines(image, gray, hypotheses(p, self.threshold*.8, scale), i)
                       for i, p in enumerate(recovery)]
            recovered = choose_pair(*retries)
            if all(line is not None for line in recovered):
                default = recovered
        if not needs_wide_check(default, w):
            return surface_check(image, default)
        # 压缩水平方向，使近景中接近水平的边线变陡，便于模型识别。
        compact = cv2.resize(image, (112, SIZE[1]), interpolation=cv2.INTER_AREA)
        boosted = np.clip((compact.astype(np.float32)-135)*1.55+135, 0, 255).astype(np.uint8)
        batch = tensor([compact_frame(compact), compact_frame(boosted)])
        near, enhanced = self.net(batch).sigmoid().cpu().numpy()
        seeds = [[], []]
        for heat, span in ((full,256), (near[:, :, 72:184],112), (enhanced[:, :, 72:184],112)):
            for side, p in enumerate(heat):
                for weight, segment in hypotheses(p, self.threshold*.65, np.array([640/span, 360/160])):
                    dx, dy = segment[1] - segment[0]
                    if (2*side-1)*dx > 24 and .065*abs(dx)<dy<1.2*abs(dx):
                        seeds[side].append((weight,segment))
        return surface_check(image, wide_pair(gray, seeds, default))


def compact_frame(image):
    return np.pad(image, ((0,0), (72,72), (0,0)), mode='edge')
