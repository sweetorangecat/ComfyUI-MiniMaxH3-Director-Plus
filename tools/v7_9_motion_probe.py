import cv2
from PIL import Image, ImageDraw

S = '/Users/daweibamao/AI-Project/ComfyUI-MiniMaxH3-Director-Plus/output/风云决-群侠-V7.8-120s全片-预览640.mp4'
cap = cv2.VideoCapture(S)
CAP_W = 240
CAP_H = 135
LAB = 20

# (标题, 起始, 结束, 步长)
WINDOWS = [
    ('open 0-4s', 0.0, 4.0, 0.25),
    ('13 bow 15-18s', 15.0, 18.0, 0.25),
    ('mid 44-48s', 44.0, 48.0, 0.25),
    ('patch 70-74s', 70.0, 74.0, 0.25),
    ('end 116-120s', 116.0, 120.0, 0.25),
]

for name, t0, t1, step in WINDOWS:
    ts = []
    t = t0
    while t < t1 - 1e-6:
        ts.append(round(t, 3))
        t += step
    cols = 8
    rows = (len(ts) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * CAP_W, rows * (CAP_H + LAB)), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(ts):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        x, y = (i % cols) * CAP_W, (i // cols) * (CAP_H + LAB)
        if ok:
            im = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((CAP_W, CAP_H), Image.LANCZOS)
            sheet.paste(im, (x, y + LAB))
        d.text((x + 4, y + 4), f'{t:.2f}s', fill=(255, 214, 110))
    out = f'/tmp/wf_report/diag/v79_{name.split()[0]}_motion.jpg'
    sheet.save(out, quality=92)
    print('saved', out, len(ts), 'frames')
cap.release()
