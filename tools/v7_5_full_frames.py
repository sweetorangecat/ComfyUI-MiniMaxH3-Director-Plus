#!/usr/bin/env python3
"""V7.5 全量后 60 镜：抽代表帧 + 同口径量化，供 LUT60 实测拟合。"""
import glob, subprocess, os, json, tarfile
from PIL import Image, ImageFilter, ImageStat
OUT='/root/ComfyUI/output'; W='/root/fyj_v7_5/review60'
os.makedirs(W+'/frames',exist_ok=True)
PROBE={'31','34','45','51','61'}
IDS=[f'{i:02d}' for i in range(31,91)]
def metrics(im):
    im=im.convert('RGB').resize((320,180),Image.LANCZOS)
    g=im.convert('L'); st=ImageStat.Stat(g); lum=list(g.getdata()); n=len(lum)
    return dict(mean=round(st.mean[0],2),sd=round(st.stddev[0],2),
                dark=round(sum(1 for v in lum if v<60)/n,3),
                hi=round(sum(1 for v in lum if v>200)/n,3),
                sat=round(ImageStat.Stat(im.convert('HSV')).mean[1],2),
                edge=round(ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0],2))
m={}
for c in IDS:
    pref='FYJ7W' if c in PROBE else 'FYJ7X'
    fs=sorted(glob.glob(f'{OUT}/{pref}_{c}_*.mp4'))
    if not fs: print('MISSING',pref,c); continue
    p=f'{W}/frames/{c}.jpg'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-ss','1.0','-i',fs[0],
                    '-frames:v','1','-vf','scale=640:360','-q:v','3',p],check=True)
    m[c]=metrics(Image.open(p))
json.dump(m,open(f'{W}/v75f60_metrics.json','w'),indent=1)
with tarfile.open(f'{W}/v75f60_frames.tgz','w:gz') as t:
    for c in sorted(m): t.add(f'{W}/frames/{c}.jpg',arcname=f'frames/{c}.jpg')
    t.add(f'{W}/v75f60_metrics.json',arcname='v75f60_metrics.json')
print('FRAMES',len(m),'TGZ',os.path.getsize(f'{W}/v75f60_frames.tgz'))
print('AVG',{k:round(sum(x[k] for x in m.values())/len(m),2) for k in ('mean','dark','hi','sat','edge')})
