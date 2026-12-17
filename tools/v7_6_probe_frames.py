#!/usr/bin/env python3
"""V7.6 四镜动作层修复：V7.6 单镜 / V7.4 成片对应区间，各抽 4 帧做修复前后并排。"""
import glob, subprocess, os, json, tarfile
from PIL import Image, ImageFilter, ImageStat
OUT='/root/ComfyUI/output'; W='/root/fyj_v7_6/review'
os.makedirs(W+'/frames', exist_ok=True)
CUTS={'06':(8.1,2.0),'13':(16.1,1.4),'17':(20.3,2.0),'21':(27.1,1.5)}
RATIO=(0.15,0.38,0.62,0.85)
def metrics(im):
    im=im.convert('RGB').resize((320,180),Image.LANCZOS)
    g=im.convert('L'); st=ImageStat.Stat(g); lum=list(g.getdata()); n=len(lum)
    return dict(mean=round(st.mean[0],2),sd=round(st.stddev[0],2),
                dark=round(sum(1 for v in lum if v<60)/n,3),
                hi=round(sum(1 for v in lum if v>200)/n,3),
                sat=round(ImageStat.Stat(im.convert('HSV')).mean[1],2),
                edge=round(ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0],2))
m={'v76':{},'v74':{}}
for cid,(tin,dur) in CUTS.items():
    fs=sorted(glob.glob(f'{OUT}/FYJ7Y_{cid}_*.mp4'))
    assert fs, f'MISSING FYJ7Y_{cid}'
    for j,r in enumerate(RATIO):
        t=dur*r
        p=f'{W}/frames/v76_{cid}_{j}.jpg'
        subprocess.run(['ffmpeg','-y','-loglevel','error','-ss',f'{t:.3f}','-i',fs[0],
                        '-frames:v','1','-vf','scale=640:360','-q:v','3',p],check=True)
        m['v76'][f'{cid}_{j}']=metrics(Image.open(p))
        t2=tin+dur*r
        p2=f'{W}/frames/v74_{cid}_{j}.jpg'
        subprocess.run(['ffmpeg','-y','-loglevel','error','-ss',f'{t2:.3f}',
                        '-i','/root/fyj_v7_4/post/preview_640.mp4',
                        '-frames:v','1','-vf','scale=640:360','-q:v','3',p2],check=True)
        m['v74'][f'{cid}_{j}']=metrics(Image.open(p2))
json.dump(m,open(f'{W}/v76_metrics.json','w'),indent=1)
with tarfile.open(f'{W}/v76_frames.tgz','w:gz') as tf:
    for f in sorted(glob.glob(f'{W}/frames/*.jpg')): tf.add(f,arcname='frames/'+os.path.basename(f))
    tf.add(f'{W}/v76_metrics.json',arcname='v76_metrics.json')
for tag in ('v74','v76'):
    a={k:round(sum(x[k] for x in m[tag].values())/len(m[tag]),2) for k in ('mean','dark','hi','sat','edge')}
    print(tag,'AVG',a)
print('TGZ',os.path.getsize(f'{W}/v76_frames.tgz'))
