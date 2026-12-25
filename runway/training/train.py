"""Train on collected images only and select the checkpoint on held-out flights."""
import json
from runway.training.simulator import simulated_approach
import cv2
import numpy as np
import torch
from runway.config import MODELS
from runway.training.dataset import examples, read, masks, transform, resized
from runway.evaluation.metrics import metrics, prediction_masks, score
from runway.detection.network import EdgeNet, tensor, fit_pixels


def main():
    seed=73
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rng=np.random.default_rng(seed)
    # 训练与验证仅读取已分组的公开照片，不读取视频输入目录。
    rows=examples()
    groups = {r['group'] for r in rows if r['split'] == 'train'}
    if any(r['group'] in groups for r in rows if r['split'] == 'val'):
        raise ValueError('Training and validation clips must be disjoint')
    train=[]
    valid=[]
    for row in rows:
        image=read(row)
        h,w=image.shape[:2]
        if row['split']=='train':
            # Retain detail before applying random crops.
            factor=min(1,1080/w,800/h)
            train.append((cv2.resize(image,None,fx=factor,fy=factor),row['lines']*factor,np.array(row['box'])*factor))
        else:
            small,lines=resized(image,row['lines'])
            valid.append((small,masks(lines,thickness=1)))
    net=EdgeNet()
    # 从已完成 64 轮训练的初始权重开始微调，不覆盖初始文件。
    initial = torch.load(MODELS/'initial.pt', map_location='cpu', weights_only=True)
    net.load_state_dict(initial['state'])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00065)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=48, eta_min=.000045)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.]).reshape(1,1,1))
    folder=MODELS
    folder.mkdir(exist_ok=True)
    best=-1.
    history=[]
    for epoch in range(1,49):
        net.train()
        for _ in range(16):
            images=[]
            labels=[]
            for i in rng.integers(0,len(train),size=6):
                if rng.random()<.32:
                    frame,target=simulated_approach(rng)
                else:
                    frame,seg=transform(*train[i],rng)
                    target=masks(seg)
                images.append(frame)
                labels.append(target)
            gt=torch.from_numpy(np.stack(labels)).float()
            logits=net(tensor(images))
            prob=logits.sigmoid()
            dice=(2*(prob*gt).sum((2,3))+1)/(prob.sum((2,3))+gt.sum((2,3))+1)
            loss=loss_fn(logits,gt)+1-dice.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            maps=net(tensor([v[0] for v in valid])).sigmoid().numpy()
        results=[]
        for t in (.35,.5,.65):
            counts=np.zeros(4)
            for probs,(_,truth) in zip(maps,valid):
                pred=prediction_masks([fit_pixels(p,t) for p in probs])
                counts+=score(pred,truth)
            results.append((metrics(counts)['f1'],t))
        f1,t=max(results)
        history.append(dict(epoch=epoch,validation_f1=f1,threshold=t))
        if f1>best:
            best=f1
            temp = folder/'edge_net.tmp'
            torch.save(dict(state=net.state_dict(), threshold=t, epoch=epoch, seed=seed), temp)
            temp.replace(folder/'edge_net.pt')
        (folder/'training_history.json').write_text(json.dumps(history,indent=2))
        print(f'epoch {epoch:2}: val F1 {f1:.3f}, best {best:.3f}',flush=True)

if __name__=='__main__':
    main()
