#!/usr/bin/env python3
"""原片 30 镜 vs V3 30 镜逐镜并排对比图。"""
import glob, re, os
from PIL import Image, ImageDraw, ImageFont

FINE = '/tmp/wuxia_ref/fine'
V3 = '/tmp/wuxia_ref/v3frames'
CROP = (143, 60, 1403, 660)
SHOTS = [(0.0,3.7),(3.7,4.9),(4.9,5.9),(5.9,6.7),(6.7,8.1),(8.1,10.1),
         (10.1,10.9),(10.9,11.9),(11.9,12.9),(12.9,13.9),(13.9,15.3),
         (15.3,16.1),(16.1,17.5),(17.5,18.7),(18.7,19.5),(19.5,20.3),
         (20.3,22.3),(22.3,24.5),(24.5,25.9),(25.9,27.1),(27.1,28.6),
         (28.6,29.4),(29.4,30.1),(30.1,31.6),(31.6,32.2),(32.2,33.2),
         (33.2,35.0),(35.0,36.8),(36.8,38.8),(38.8,39.0)]
TIME_RE = re.compile(r'_(\d+\.\d+)s')
def stamp(fp): return float(TIME_RE.search(fp).group(1))
files = sorted([f for f in glob.glob(FINE+'/f*.png') if stamp(f) <= 39], key=stamp)

try:
    F = ImageFont.truetype('/System/Library/Fonts/PingFang.ttc', 17)
    FS = ImageFont.truetype('/System/Library/Fonts/PingFang.ttc', 14)
except Exception:
    F = FS = ImageFont.load_default()

CW, CH = 440, 196          # 单帧格（按原片 2.1:1 比例）
GAP, LBL = 8, 22
CELL_H = CH*2 + LBL*2 + GAP + 6
COLS, ROWS = 5, 6
W, H = COLS*(CW+GAP)+GAP, ROWS*(CELL_H+GAP)+GAP
sheet = Image.new('RGB', (W, H), (10,10,10))
d = ImageDraw.Draw(sheet)

def fit(im, box_w, box_h):
    """等比缩放居中放入框，露出画幅差异。"""
    r = min(box_w/im.width, box_h/im.height)
    n = im.resize((int(im.width*r), int(im.height*r)), Image.LANCZOS)
    c = Image.new('RGB', (box_w, box_h), (24,24,26))
    c.paste(n, ((box_w-n.width)//2, (box_h-n.height)//2))
    return c

for i, (a, b) in enumerate(SHOTS):
    mid = (a+b)/2
    rf = min(files, key=lambda f: abs(stamp(f)-mid))
    ref = Image.open(rf).convert('RGB').crop(CROP)
    v3 = Image.open(f'{V3}/v{i:02d}.png').convert('RGB')
    x = GAP + (i%COLS)*(CW+GAP)
    y = GAP + (i//COLS)*(CELL_H+GAP)
    d.text((x+4, y), f'#{i+1:02d}  {a:.1f}-{b:.1f}s ({b-a:.1f}s)  REF', fill=(255,212,121), font=F)
    sheet.paste(fit(ref, CW, CH), (x, y+LBL))
    d.text((x+4, y+LBL+CH+2), 'V3  我的成片', fill=(140,190,255), font=FS)
    sheet.paste(fit(v3, CW, CH), (x, y+LBL+CH+2+18))

out = '/tmp/wuxia_ref/compare_30.png'
sheet.save(out)
print('saved', out, sheet.size)

# 另外输出 6 组关键镜的大图对比（选特写密集段与动作段）
KEYS = [0, 4, 10, 17, 22, 27]
BW, BH = 700, 320
big = Image.new('RGB', (BW*2+GAP*3, (BH*2+60+GAP)*3), (10,10,10))
bd = ImageDraw.Draw(big)
for j, i in enumerate(KEYS):
    a,b = SHOTS[i]; mid=(a+b)/2
    rf = min(files, key=lambda f: abs(stamp(f)-mid))
    ref = Image.open(rf).convert('RGB').crop(CROP)
    v3 = Image.open(f'{V3}/v{i:02d}.png').convert('RGB')
    bx = GAP + (j%2)*(BW+GAP)
    by = GAP + (j//2)*(BH*2+60+GAP)
    bd.text((bx+6, by), f'#{i+1:02d}  {a:.1f}-{b:.1f}s   REF 原片', fill=(255,212,121), font=F)
    big.paste(fit(ref, BW, BH), (bx, by+24))
    bd.text((bx+6, by+24+BH+4), 'V3 我的成片', fill=(140,190,255), font=F)
    big.paste(fit(v3, BW, BH), (bx, by+24+BH+24))
out2 = '/tmp/wuxia_ref/compare_key6.png'
big.save(out2)
print('saved', out2, big.size)
