import json, cv2, glob, os
from PIL import Image, ImageDraw

ROOT = '/Users/daweibamao/AI-Project/ComfyUI-MiniMaxH3-Director-Plus'
CUTS = json.load(open(f'{ROOT}/templates/fengyunjue_v7_2_39s_shots.json'))['shots']
CMAP = {s['id']: s for s in CUTS}
V78 = f'{ROOT}/output/风云决-群侠-V7.8-120s全片-预览640.mp4'
V8DIR = '/tmp/wf_report/v8frames'
FINE = '/tmp/wuxia_ref/fine'
IDS = ['01', '02', '07', '08', '09', '12', '21', '29']

# 原片密集帧：文件名 fNNN_T.TTs.png
frames = []
for p in glob.glob(FINE + '/*.png'):
    try:
        t = float(os.path.basename(p).split('_')[1].replace('s.png', ''))
        frames.append((t, p))
    except Exception:
        pass
frames.sort()


def ref_frame(t):
    return min(frames, key=lambda x: abs(x[0] - t))[1]


def v78_frame(t):
    cap = cv2.VideoCapture(V78)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        return None
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


CW, CH, LAB, GAP = 260, 146, 24, 6
rows = [('原片', 'ref'), ('V7.8', 'v78'), ('V8 REF2VA', 'v8')]
sheet = Image.new('RGB', (len(IDS) * (CW + GAP), len(rows) * (CH + LAB)), (20, 20, 20))
d = ImageDraw.Draw(sheet)

for col, sid in enumerate(IDS):
    s = CMAP[sid]
    mid = s['t_in'] + min(s['dur'], 1.0) / 2
    for row, (label, kind) in enumerate(rows):
        x, y = col * (CW + GAP), row * (CH + LAB)
        if kind == 'ref':
            im = Image.open(ref_frame(mid)).convert('RGB')
            tag = f'{sid} 原片 {mid:.1f}s'
        elif kind == 'v78':
            im = v78_frame(s['t_in'] + 0.5)
            tag = f'{sid} V7.8 {s["t_in"] + 0.5:.1f}s'
        else:
            im = Image.open(f'{V8DIR}/{sid}_2.0.jpg').convert('RGB')
            tag = f'{sid} V8 t=2.0s'
        if im:
            sheet.paste(im.resize((CW, CH), Image.LANCZOS), (x, y + LAB))
        d.text((x + 4, y + 4), tag, fill=(255, 214, 110))
        d.text((x + 4, y + LAB + 4), label, fill=(120, 220, 255))

out = '/tmp/wf_report/diag/v8_three_row.jpg'
sheet.save(out, quality=92)
print('saved', out, sheet.size)

# V8 8 镜 × 3 帧接触表（看运动与转圈）
TS = ['0.5', '2.0', '3.5']
c2 = Image.new('RGB', (len(TS) * (CW + GAP), len(IDS) * (CH // 2 + LAB)), (20, 20, 20))
d2 = ImageDraw.Draw(c2)
h2 = CH // 2
for r, sid in enumerate(IDS):
    for c, t in enumerate(TS):
        x, y = c * (CW + GAP), r * (h2 + LAB)
        im = Image.open(f'{V8DIR}/{sid}_{t}.jpg').convert('RGB')
        c2.paste(im.resize((CW, h2), Image.LANCZOS), (x, y + LAB))
        d2.text((x + 4, y + 4), f'{sid}  t={t}s', fill=(255, 214, 110))
out2 = '/tmp/wf_report/diag/v8_probe_contact.jpg'
c2.save(out2, quality=92)
print('saved', out2, c2.size)
