"""三栏对照图只排版和显示状态，不参与检测。所有方法使用同一帧。"""
import cv2
import numpy as np

COMPARE_SIZE = (1920, 504)
WHITE = (248, 245, 238)
MUTED = (174, 157, 141)
TEAL = (185, 222, 92)
GOLD = (102, 195, 251)
CORAL = (126, 128, 251)


def label(image, text, x, y, size, color=WHITE, weight=1):
    cv2.putText(image, text, (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, weight, cv2.LINE_AA)


def comparison_frame(images, states, index, fps, total):
    canvas = np.full((COMPARE_SIZE[1], COMPARE_SIZE[0], 3), (33,24,16), np.uint8)
    titles = ('Original', 'Traditional CV', 'U-Net')
    for column, (title, frame) in enumerate(zip(titles, images)):
        x = 12 + column*636
        cv2.rectangle(canvas, (x, 20), (x+5, 51), (MUTED, TEAL, GOLD)[column], -1)
        label(canvas, title, x+20, 46, .94, WHITE, 2)
        label(canvas, f'0{column+1}', x+572, 44, .65, MUTED)
        # 保持原宽高比。其他比例的视频会留出黑边。
        h, w = frame.shape[:2]
        ratio = min(624/w, 351/h)
        tw, th = max(1,round(ratio*w)), max(1,round(ratio*h))
        dx, dy = x + (624-tw)//2, 70 + (351-th)//2
        canvas[dy:dy+th, dx:dx+tw] = cv2.resize(frame, (tw,th), interpolation=cv2.INTER_AREA)
        if column == 0:
            label(canvas, f'{index/fps:06.2f} s', x+6, 467, .73, WHITE, 2)
            count = f'{index+1} / {total}' if total else str(index+1)
            label(canvas, 'FRAME  '+count, x+224, 466, .61, MUTED)
            continue
        for j, action in enumerate(states[column-1]):
            xx = x + 14 + 302*j
            if action in ('detected','smoothed'):
                status, color = 'Detected', TEAL
            elif action == 'recovered':
                status, color = 'Recovered', GOLD
            else:
                status, color = 'Missing', CORAL
            cv2.circle(canvas, (xx,459), 6, color, -1, cv2.LINE_AA)
            label(canvas, ('LEFT','RIGHT')[j], xx+17, 466, .57, MUTED)
            label(canvas, status, xx+102, 466, .63, color, 2)
    if total > 0:
        canvas[-5:, :round(COMPARE_SIZE[0]*(index+1)/total)] = TEAL
    return canvas


def overlay(frame,lines):
    out=frame.copy()
    for line in lines:
        if line is not None:
            a,b=np.rint(line).astype(int)
            cv2.line(out,tuple(a),tuple(b),(0,0,255),max(2,round(frame.shape[1]/460)),cv2.LINE_AA)
    return out
