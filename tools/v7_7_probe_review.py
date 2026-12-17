#!/usr/bin/env python3
"""V7.7 收口复核：原片 / V7.4 / V7.6 / V7.7 四行 × 每镜 4 帧。"""
import glob, os, json
from PIL import Image, ImageDraw, ImageFont

BASE='/tmp/wf_report/v77f'
V76='/tmp/wf_report/v76f/frames'
REF='/tmp/wuxia_ref/fine'
OUT='/tmp/wf_report'
CUTS={'06':(8.1,2.0),'13':(16.1,1.4),'21':(27.1,1.5)}
RATIO=(0.15,0.38,0.62,0.85)
try: F=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',16)
except Exception: F=ImageFont.load_default()
CW,CH,LBL=480,270,24
REF_FRAMES=[]
for f in glob.glob(REF+'/*.png'):
    try: REF_FRAMES.append((float(os.path.basename(f).split('_')[1].rstrip('s.png')),f))
    except Exception: pass
REF_FRAMES.sort()
def ref_at(t): return min(REF_FRAMES,key=lambda x:abs(x[0]-t))[1]
TITLES={'06':'06 剑气击水 / 水中央人影','13':'13 侧脸拉弓 / 长枪弯弓','21':'21 长剑直劈 / 转圈与白背景'}
ROWS=[('原片 REF',None),('V7.4 成片',f'{V76}/v74_{{cid}}_{{j}}.jpg'),
      ('V7.6 补丁',f'{V76}/v76_{{cid}}_{{j}}.jpg'),
      ('V7.7 收口',f'{BASE}/frames/v77_{{cid}}_{{j}}.jpg')]
M=json.load(open(BASE+'/v77_metrics.json'))
for cid,(tin,dur) in CUTS.items():
    s=Image.new('RGB',(4*(CW+6)+6,4*(CH+LBL+6)+40),(18,18,20));d=ImageDraw.Draw(s)
    d.text((10,6),f'SHOT {cid}  {TITLES[cid]}  ({tin:.1f}-{tin+dur:.1f}s)',fill=(255,215,130),font=F)
    for j,r in enumerate(RATIO):
        d.text((10+j*(CW+6)+4,32),f'+{dur*r:.2f}s / {tin+dur*r:.2f}s',fill=(200,200,205),font=F)
    for ri,(name,pat) in enumerate(ROWS):
        y=32+ri*(CH+LBL+6); d.text((6,y+3),name,fill=(255,215,130),font=F)
        for j,r in enumerate(RATIO):
            src=ref_at(tin+dur*r) if pat is None else pat.format(cid=cid,j=j)
            im=(Image.open(src).convert('RGB').crop((145,0,1400,720)).resize((CW,CH),Image.LANCZOS)
                if pat is None else Image.open(src).convert('RGB').resize((CW,CH)))
            x=6+j*(CW+6);dy=y+LBL
            d.rectangle([x-1,dy-1,x+CW,dy+CH],outline=(70,70,75)); s.paste(im,(x,dy))
    p=f'{OUT}/v77_shot{cid}_parallel.jpg'; s.save(p,quality=92); print('SHEET',p,s.size)
print('--- V7.7 12 帧均值',{k:round(sum(x[k] for x in M.values())/len(M),2) for k in ('mean','dark','hi','sat','edge')})
for cid in CUTS:
    xs=[v for k,v in M.items() if k.startswith(cid+'_')]
    print(cid,{k:round(sum(x[k] for x in xs)/len(xs),2) for k in ('mean','sat','edge')})
