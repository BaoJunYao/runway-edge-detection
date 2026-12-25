"""跑道白线检测入口，支持传统视觉、U-Net 或同时运行两种方法。"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch

from runway.detection.classical import TraditionalDetector
from runway.config import ROOT, OUTPUTS
from runway.detection.network import LearnedDetector
from runway.video.tracking import EdgeTracker
from runway.video.presentation import comparison_frame, COMPARE_SIZE, overlay
from runway.video.verify import verify

DEFAULT_INPUT = ROOT / 'test_video' / 'runway.mp4'
DEFAULT_OUTPUT = OUTPUTS


def finish_video(path,destination):
    encoder=shutil.which('ffmpeg')
    if encoder:
        converted=destination.with_suffix('.h264.part.mp4')
        run=subprocess.run([encoder,'-y','-v','error','-i',str(path),'-an','-c:v','libx264',
                            '-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags',
                            '+faststart',str(converted)],capture_output=True)
        if run.returncode==0:
            os.replace(converted,destination)
            path.unlink()
            return
        converted.unlink(missing_ok=True)
        print('H.264 encoder unavailable; saving the MPEG-4 video.')
    os.replace(path,destination)


def describe(index, fps, name, lines, actions, elapsed):
    """保留原图坐标和来源，缺少标线时坐标留空，不用零坐标冒充检测结果。"""
    row = dict(frame=index, time_s=round(index/fps, 4), method=name,
               sides=sum(line is not None for line in lines), processing_ms=round(1000*elapsed, 3))
    for side, line, action in zip(('left', 'right'), lines, actions):
        row[side+'_status'] = action
        values = ['']*4 if line is None else np.round(line.ravel(), 2).tolist()
        for col, value in zip(('x1', 'y1', 'x2', 'y2'), values):
            row[side+'_'+col] = value
    return row


def summarize(rows):
    """统计出线情况和计算耗时。没有逐帧人工参考线时不能计算准确率。"""
    counts = [r['sides'] for r in rows]
    latency = np.array([r['processing_ms'] for r in rows])
    gap = longest = 0
    for count in counts:
        gap = 0 if count == 2 else gap + 1
        longest = max(longest, gap)
    return dict(method=rows[0]['method'], frames=len(rows), both=counts.count(2),
                one=counts.count(1), none=counts.count(0),
                both_pct=round(100*counts.count(2)/len(rows), 2),
                longest_incomplete_frames=longest,
                recovered_sides=sum(r[k]=='recovered' for r in rows
                                    for k in ('left_status', 'right_status')),
                mean_ms=round(float(latency.mean()), 2), median_ms=round(float(np.median(latency)), 2),
                p95_ms=round(float(np.percentile(latency, 95)), 2))


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def process(source, folder, method):
    # 每种方法独立计算，禁止互相复用另一种方法的候选线或跟踪历史。
    detectors = {}
    if method in ('traditional', 'both'):
        detectors['traditional'] = TraditionalDetector()
    if method in ('deep', 'both'):
        detectors['deep'] = LearnedDetector()
    trackers = {name: EdgeTracker() for name in detectors}
    measurements = {name: [] for name in detectors}
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise OSError(f'Cannot open {source}')
    writers = {}
    count = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = tuple(round(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0 or min(size) <= 0 or any(s % 2 for s in size):
            raise ValueError('Expected a valid frame rate and even frame dimensions')
        sizes = {name: size for name in detectors}
        if method == 'both':
            sizes['comparison'] = COMPARE_SIZE
        for name, dims in sizes.items():
            path = folder / (name+'.part.mp4')
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, dims)
            if not writer.isOpened():
                raise OSError(f'Cannot create {path}')
            writers[name] = writer
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            panels = [frame]
            states = []
            for name, detector in detectors.items():
                start = perf_counter()
                tracker = trackers[name]
                lines = tracker.update(frame, detector(frame))
                result = overlay(frame, lines)
                elapsed = perf_counter() - start
                measurements[name].append(describe(count, fps, name, lines, tracker.actions, elapsed))
                writers[name].write(result)
                panels.append(result)
                states.append(tracker.actions)
            if method == 'both':
                writers['comparison'].write(comparison_frame(panels, states, count, fps, total))
            count += 1
            if count % 75 == 0:
                print(f'Processed {count}/{total or "?"} frames', flush=True)
        if count == 0 or (total > 0 and total != count):
            raise OSError(f'Decoded {count} of {total} frames')
    finally:
        cap.release()
        for writer in writers.values():
            writer.release()
    # 编码、对比排版和读写耗时均不计入单方法的处理耗时。
    for name in writers:
        finish_video(folder/(name+'.part.mp4'), folder/(name+'.mp4'))
    prefix = '' if method == 'both' else method + '_'
    rows = [row for pair in zip(*measurements.values()) for row in pair]
    summary = [summarize(records) for records in measurements.values()]
    write_rows(folder / (prefix+'frames.csv'), rows)
    write_rows(folder / (prefix+'summary.csv'), summary)
    for line in summary:
        print(line, flush=True)
    return tuple(detectors)


def run(source=DEFAULT_INPUT, output=DEFAULT_OUTPUT, method='both'):
    source, output = Path(source).resolve(), Path(output).resolve()
    if method not in ('traditional', 'deep', 'both'):
        raise ValueError('Unknown method')
    if source in {output/(name+'.mp4') for name in ('traditional','deep','comparison')}:
        raise ValueError('Input and output video paths must be different')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    # 验证完整视频后才替换旧结果，运行中途失败时保留原有输出。
    with TemporaryDirectory(prefix='run_', dir=output) as temp:
        folder = Path(temp)
        methods = process(source, folder, method)
        verify(source, folder, methods)
        for artifact in folder.iterdir():
            if artifact.is_file() and '.part.' not in artifact.name:
                os.replace(artifact, output / artifact.name)
    print(f'Saved to {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--method', choices=['both', 'traditional', 'deep'], default='both')
    parser.add_argument('--output', type=Path, help='Default: outputs, with a separate folder for custom inputs and single methods')
    args = parser.parse_args()
    folder = DEFAULT_OUTPUT
    if args.input.resolve() != DEFAULT_INPUT.resolve():
        folder = folder / args.input.stem
    if args.method != 'both':
        folder = folder / args.method
    run(args.input, args.output or folder, args.method)


if __name__ == '__main__':
    main()
