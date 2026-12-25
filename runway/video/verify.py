"""逐帧核验视频、统计表和对照画面。"""
import csv
import cv2
import numpy as np
from runway.config import ROOT, OUTPUTS
from runway.video.presentation import COMPARE_SIZE

TILE = (362,204)
METHODS = ('traditional','deep')
TIMES = (0,4,8,11,14,14.48,14.88)


def tile(frame, label):
    result = cv2.resize(frame, TILE, interpolation=cv2.INTER_AREA)
    cv2.rectangle(result, (0,0), (184,22), (31,24,16), -1)
    cv2.putText(result, label, (6,16), cv2.FONT_HERSHEY_SIMPLEX,
                .46, (255,255,255), 1, cv2.LINE_AA)
    return result


def save_preview(path, rows):
    if not cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(f'Could not write {path}')


def check_tables(folder, methods, count, fps):
    prefix = '' if len(methods) == 2 else methods[0]+'_'
    with (folder/(prefix+'frames.csv')).open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    with (folder/(prefix+'summary.csv')).open(encoding='utf-8-sig', newline='') as stream:
        summary = {r['method']:r for r in csv.DictReader(stream)}
    if len(records) != count*len(methods) or set(summary) != set(methods):
        raise ValueError('Table length or detector mismatch')
    for name in methods:
        rows = [r for r in records if r['method']==name]
        if len(rows) != count:
            raise ValueError(f'{name}: missing statistics')
        sides = []
        for i, row in enumerate(rows):
            if int(row['frame']) != i or abs(float(row['time_s'])-i/fps) > .0001:
                raise ValueError(f'{name}: misaligned table at frame {i}')
            present = 0
            for key in ('left','right'):
                shown = row[key+'_status'] in ('detected','smoothed','recovered')
                coords = [row[key+'_'+c] for c in ('x1','y1','x2','y2')]
                if (shown and not all(np.isfinite(float(c)) for c in coords)) or (not shown and any(coords)):
                    raise ValueError(f'{name}: invalid coordinates at frame {i}')
                present += int(shown)
            if present != int(row['sides']):
                raise ValueError(f'{name}: inconsistent side count at {i}')
            sides.append(present)
        if any(int(summary[name][col])!=sides.count(j) for j,col in enumerate(('none','one','both'))):
            raise ValueError(f'{name}: inconsistent summary')


def verify(source, folder, methods=METHODS):
    full = len(methods)==2
    paths = [source] + [folder/(name+'.mp4') for name in methods]
    if full:
        paths.append(folder/'comparison.mp4')
    streams = [cv2.VideoCapture(str(path)) for path in paths]
    samples = []
    n = 0
    try:
        for path, stream in zip(paths, streams):
            if not stream.isOpened():
                raise OSError(f'Cannot open {path}')
        rates = [s.get(cv2.CAP_PROP_FPS) for s in streams]
        fps = rates[0]
        if not np.all(np.isfinite(rates)) or min(rates)<=0 or max(rates)-min(rates)>.001:
            raise ValueError(f'Frame rate mismatch: {rates}')
        expected = round(streams[0].get(cv2.CAP_PROP_FRAME_COUNT))
        sample_at = {round(fps*t) for t in TIMES}
        while True:
            frames = [s.read()[1] for s in streams]
            if frames[0] is None:
                if any(frame is not None for frame in frames):
                    raise ValueError('Extra output frames')
                break
            for j, im in enumerate(frames):
                size = COMPARE_SIZE if full and j==3 else frames[0].shape[1::-1]
                if im is None or im.shape[1::-1] != size:
                    raise ValueError(f'Frame mismatch: {paths[j]} at {n}')
            if full and n in sample_at:
                if n == 0 or n == round(8*fps):
                    save_preview(folder/'preview.jpg', [cv2.resize(frames[3], (1440,378), interpolation=cv2.INTER_AREA)])
                stamp = f'{n/fps:.2f}s'
                samples.append(np.hstack([tile(im, f'{name}  {stamp}')
                                         for name,im in zip(('Original','Traditional','U-Net'),frames)]))
            n += 1
        if n < 1 or (expected > 0 and expected!=n):
            raise ValueError(f'Decoded {n}, expected {expected}')
        check_tables(folder, methods, n, fps)
        if full:
            save_preview(folder/'comparison.jpg',samples)
    finally:
        for stream in streams:
            stream.release()
    print(f'Checked {n} frames at {fps:g} fps, {len(streams)} videos and 2 CSV files.')


if __name__=='__main__':
    verify(ROOT/'test_video'/'runway.mp4', OUTPUTS)
