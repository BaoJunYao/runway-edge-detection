"""Build the review sheets from external photos. Never reads a video."""
import json
import cv2
import numpy as np

from runway.config import SOURCE, ANNOTATIONS, REVIEW

# Each group stays entirely in one split. Exclude clips dominated by lights.
GROUPS = {
    'Barcelona': 'train', 'Congonhas': 'train', 'Male_Maldives': 'train',
    'landing': 'train', 'landing7': 'train', 'landing9': 'val',
    'landing10': 'train', 'landing_oradea_romania_part2': 'train',
    'landing11': 'val', 'landing12': 'val', 'POV Landing a Boeing 777': 'val',
}

def reviewed_crops():
    records = []
    for group, split in GROUPS.items():
        paths = [p for p in (SOURCE/'images').glob('*.jpg') if p.stem.split('.mp4')[0] == group]
        paths.sort(key=lambda p: int(p.stem.split('.mp4')[1]))
        # Later frames generally have more pixels on the paint.
        indices = sorted(set(np.linspace(len(paths)//2, len(paths)-1, min(6,len(paths)),dtype=int)))
        for i in indices:
            path = paths[i]
            image = cv2.imread(str(path))
            h,w = image.shape[:2]
            values = np.loadtxt(SOURCE/'labels'/(path.stem+'.txt')).ravel()
            points = values[5:].reshape(4,2)*[w,h]
            lo,hi = points.min(0),points.max(0)
            pad = np.maximum((hi-lo)*0.15, 8)
            x,y = np.maximum(np.floor(lo-pad),0).astype(int)
            xx,yy = np.minimum(np.ceil(hi+pad),[w,h]).astype(int)
            crop = cv2.resize(image[y:yy,x:xx],(200,120))
            idx = len(records)
            cv2.putText(crop,str(idx),(1,13),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,220,255),1)
            yield crop
            records.append(dict(image=path.name,group=group,split=split,box=[int(v) for v in (x,y,xx,yy)]))
    (ANNOTATIONS/'crop_index.json').write_text(json.dumps(records,indent=1),encoding='utf8')

if __name__=='__main__':
    ANNOTATIONS.mkdir(parents=True, exist_ok=True)
    REVIEW.mkdir(parents=True, exist_ok=True)
    crops=list(reviewed_crops())
    for start in range(0,len(crops),16):
        sheet=np.zeros((4*120,4*200,3),np.uint8)
        for n,crop in enumerate(crops[start:start+16]):
            x,y=(n%4)*200,(n//4)*120
            sheet[y:y+120,x:x+200]=crop
        cv2.imwrite(str(REVIEW/f'review_{start:02d}.jpg'),sheet)
    print(len(crops),'candidate crops')
