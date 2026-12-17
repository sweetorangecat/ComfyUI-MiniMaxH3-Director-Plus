#!/usr/bin/env python3
"""V7 30 镜：抽代表帧 + 同口径量化，打包供本地与原片并排。"""
import glob, subprocess, os, json, tarfile
from PIL import Image, ImageFilter, ImageStat
OUT = '/root/ComfyUI/output'
W = '/root/fyj_v7/review'
os.makedirs(W + '/frames', exist_ok=True)

def metrics(im):
    im = im.convert('RGB').resize((320, 180), Image.LANCZOS)
    g = im.convert('L'); st = ImageStat.Stat(g); lum = list(g.getdata()); n = len(lum)
    return dict(mean=round(st.mean[0], 2), sd=round(st.stddev[0], 2),
                dark=round(sum(1 for v in lum if v < 60) / n, 3),
                hi=round(sum(1 for v in lum if v > 200) / n, 3),
                sat=round(ImageStat.Stat(im.convert('HSV')).mean[1], 2),
                edge=round(ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0], 2))

m = {}
for cid in range(1, 31):
    c = f'{cid:02d}'
    fs = sorted(glob.glob(f'{OUT}/FYJ7_{c}_*.mp4'))
    if not fs:
        print('MISSING', c); continue
    p = f'{W}/frames/{c}.jpg'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', '1.0', '-i', fs[0],
                    '-frames:v', '1', '-vf', 'scale=640:360', '-q:v', '3', p], check=True)
    m[c] = metrics(Image.open(p))
json.dump(m, open(f'{W}/v7_metrics.json', 'w'), indent=1)
with tarfile.open(f'{W}/v7_frames.tgz', 'w:gz') as t:
    for c in sorted(m): t.add(f'{W}/frames/{c}.jpg', arcname=f'frames/{c}.jpg')
    t.add(f'{W}/v7_metrics.json', arcname='v7_metrics.json')
print('FRAMES', len(m), 'TGZ', os.path.getsize(f'{W}/v7_frames.tgz'))
ks = ['mean', 'dark', 'hi', 'sat', 'edge']
print('AVG', {k: round(sum(x[k] for x in m.values()) / len(m), 2) for k in ks})
