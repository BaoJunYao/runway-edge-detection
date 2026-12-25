"""Export native-size reference masks and one file index for the coursework."""
import csv
import cv2
import numpy as np
from runway.config import ROOT, DATA
from runway.training.dataset import examples, read

def main():
    folder=DATA/'masks'
    folder.mkdir(parents=True,exist_ok=True)
    with (DATA/'split.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['image','source_clip','split','mask'])
        for row in examples():
            image=read(row)
            h,w=image.shape[:2]
            mask=np.zeros((h,w),np.uint8)
            for a,b in np.rint(row['lines']).astype(int):
                cv2.line(mask,tuple(a),tuple(b),255,max(1,round(w/700)))
            path=folder/(row['image'][:-4]+'.png')
            if not cv2.imwrite(str(path),mask):
                raise OSError(path)
            writer.writerow([row['image'],row['group'],row['split'],path.relative_to(ROOT).as_posix()])
    print('Created masks and data/split.csv')

if __name__=='__main__':
    main()
