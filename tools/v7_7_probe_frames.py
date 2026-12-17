#!/usr/bin/env python3
"""V7.7 三镜：抽 4 帧/镜 + 同口径量化；用于原片/V7.4/V7.6/V7.7 四行并排。"""
import glob, subprocess, os, json, tarfile
from PIL import Image, ImageFilter, ImageStat
OUT='/root/ComfyUI/output'; W='/root/fyj_v7_7/review'
os.makedirs(W+'/frames',exist_ok=True)
CUTS={'06':(8.1,2.0),'13':(16.1,1.4),'21':(27.1,1.5)}
RATIO=(0.15,0.38,0.62,0.85)
def metrics(im):
    im=im.convert('RGB').resize((320,180),Image.LANCZOS)
    g=im.convert('L'); st=ImageStat.Stat(g); lum=list(g.getdata()); n=len(lum)
    return dict(mean=round(st.mean[0],2),sd=round(st.stddev[0],2),
                dark=round(sum(1 for v in lum if v<60)/n,3),
                hi=round(sum(1 for v in lum if v>200)/n,3),
                sat=round(ImageStat.Stat(im.convert('HSV')).mean[1],2),
                edge=round(ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0],2))
m={}
for cid,(tin,dur) in CUTS.items():
    fs=sorted(glob.glob(f'{OUT}/FYJ7Z_{cid}_*.mp4'))
    assert fs, f'MISSING FYJ7Z_{cid}'
    for j,r in enumerate(RATIO):
        p=f'{W}/frames/v77_{cid}_{j}.jpg'
        subprocess.run(['ffmpeg','-y','-loglevel','error','-ss',f'{dur*r:.3f}','-i',fs[0],
                        '-frames:v','1','-vf','scale=640:360','-q:v','3',p],check=True)
        m[f'{cid}_{j}']=metrics(Image.open(p))
json.dump(m,open(f'{W}/v77_metrics.json','w'),indent=1)
with tarfile.open(f'{W}/v77_frames.tgz','w:gz') as tf:
    for f in sorted(glob.glob(f'{W}/frames/*.jpg')): tf.add(f,arcname='frames/'+os.path.basename(f))
    tf.add(f'{W}/v77_metrics.json',arcname='v77_metrics.json')
print('V77 AVG',{k:round(sum(x[k] for x in m.values())/len(m),2) for k in ('mean','dark','hi','sat','edge')})
for cid in CUTS:
    xs=[v for k,v in m.items() if k.startswith(cid+'_')]
    print(cid,{k:round(sum(x[k] for x in xs)/len(xs),2) for k in ('mean','sat','edge')})
print('TGZ',os.path.getsize(f'{W}/v77_frames.tgz'))
