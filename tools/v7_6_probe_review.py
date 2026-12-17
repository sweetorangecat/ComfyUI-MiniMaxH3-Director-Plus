#!/usr/bin/env python3
"""V7.6 动作层修复前后逐帧并排：原片 / V7.4 成片 / V7.6 单镜，每镜 4 帧。"""
import glob, os, json
from PIL import Image, ImageDraw, ImageFont

BASE='/tmp/wf_report/v76f'
FD=BASE+'/frames'
REF='/tmp/wuxia_ref/fine'
OUT='/tmp/wf_report'
CUTS={'06':(8.1,2.0),'13':(16.1,1.4),'17':(20.3,2.0),'21':(27.1,1.5)}
RATIO=(0.15,0.38,0.62,0.85)
try: F=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
except Exception: F=ImageFont.load_default()
CW,CH,LBL=480,270,26

REF_FRAMES=[]
for f in glob.glob(REF+'/*.png'):
    try: REF_FRAMES.append((float(os.path.basename(f).split('_')[1].rstrip('s.png')),f))
    except Exception: pass
REF_FRAMES.sort()

def ref_at(t):
    return min(REF_FRAMES,key=lambda x:abs(x[0]-t))[1]

def fit(im):
    im=im.crop((145,0,1400,720)).resize((CW,CH),Image.LANCZOS)
    return im

TITLES={'06':'06 剑气击水 / 跳河病','13':'13 持弓瞄准 / 长枪弯弓病',
        '17':'17 夜市少女 / 3D群像病','21':'21 长剑直劈 / 转圈病'}
ROWS=[('原片 REF',None),('V7.4 成片',f'{FD}/v74_{{cid}}_{{j}}.jpg'),
      ('V7.6 修复',f'{FD}/v76_{{cid}}_{{j}}.jpg')]
M=json.load(open(BASE+'/v76_metrics.json'))
for cid,(tin,dur) in CUTS.items():
    s=Image.new('RGB',(4*(CW+6)+6,3*(CH+LBL+6)+40),(18,18,20))
    d=ImageDraw.Draw(s)
    d.text((10,6),f'SHOT {cid}  {TITLES[cid]}   ({tin:.1f}-{tin+dur:.1f}s)',fill=(255,215,130),font=F)
    for j,r in enumerate(RATIO):
        t=tin+dur*r
        d.text((10+j*(CW+6)+4,32),f'+{dur*r:.2f}s / {t:.2f}s',fill=(200,200,205),font=F)
    for ri,(name,pat) in enumerate(ROWS):
        y=32+ri*(CH+LBL+6)
        d.text((6,y+4),name,fill=(255,215,130),font=F)
        for j,r in enumerate(RATIO):
            t=tin+dur*r
            src = ref_at(t) if pat is None else pat.format(cid=cid,j=j)
            im=fit(Image.open(src).convert('RGB')) if pat is None else Image.open(src).convert('RGB').resize((CW,CH))
            x=6+j*(CW+6); dy=y+LBL
            d.rectangle([x-1,dy-1,x+CW,dy+CH],outline=(70,70,75))
            s.paste(im,(x,dy))
    p=f'{OUT}/v76_shot{cid}_parallel.jpg'
    s.save(p,quality=92); print('SHEET',p,s.size)

print('--- 量化（16 帧均值）')
for tag in ('v74','v76'):
    a={k:round(sum(x[k] for x in M[tag].values())/len(M[tag]),2) for k in ('mean','dark','hi','sat','edge')}
    print(tag,a)
print('--- 逐镜均值')
for cid in CUTS:
    for tag in ('v74','v76'):
        xs=[v for k,v in M[tag].items() if k.startswith(cid+'_')]
        a={k:round(sum(x[k] for x in xs)/len(xs),2) for k in ('mean','sat','edge')}
        print(cid,tag,a)
