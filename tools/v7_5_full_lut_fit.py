#!/usr/bin/env python3
"""60 帧实测拟合 LUT60：把后 60 镜推到原片口径（亮度/暗部/高光/饱和/边缘）。"""
import numpy as np, itertools
from PIL import Image, ImageStat, ImageFilter
F='/tmp/wf_report/v75f60/frames'
IDS=[f'{i:02d}' for i in range(31,91)]
def metrics(a):
    im=Image.fromarray(a.astype('uint8')); g=im.convert('L'); st=ImageStat.Stat(g)
    lum=list(g.getdata()); n=len(lum)
    return dict(mean=st.mean[0],dark=sum(1 for v in lum if v<60)/n,
                hi=sum(1 for v in lum if v>200)/n,
                sat=ImageStat.Stat(im.convert('HSV')).mean[1],
                edge=ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0])
def apply(a,g,bri,con,sat,blur):
    x=a.astype(np.float32)/255.0
    x=np.clip(x,0,1)**(1.0/g)
    x=(x-0.5)*con+0.5+bri
    x=np.clip(x,0,1)
    im=Image.fromarray((x*255).astype('uint8'))
    if sat!=1.0:
        hsv=np.array(im.convert('HSV'),dtype=np.float32);hsv[:,:,1]=np.clip(hsv[:,:,1]*sat,0,255)
        im=Image.fromarray(hsv.astype('uint8'),'HSV').convert('RGB')
    if blur: im=im.filter(ImageFilter.GaussianBlur(blur))
    return np.array(im)
TGT=dict(mean=105.57,dark=0.26,hi=0.09,sat=74.96,edge=13.25)
W=dict(mean=1/105.57,dark=1/0.26,hi=1/0.09,sat=1/74.96,edge=1/13.25)
def score(ms):
    av={k:sum(m[k] for m in ms)/len(ms) for k in TGT}
    return sum(W[k]*abs(av[k]-TGT[k]) for k in TGT),av
raws=[np.array(Image.open(f'{F}/{c}.jpg').convert('RGB').resize((320,180),Image.LANCZOS)) for c in IDS]
base=[metrics(a) for a in raws]; print('BASE',{k:round(sum(m[k] for m in base)/60,2) for k in TGT},'score',round(score(base)[0],3))
best=None
for g,bri,con,sat,blur in itertools.product([0.95,1.0,1.05,1.1,1.2],[0.0,0.01,0.02,0.03],[0.9,0.95,1.0],[0.9,0.95,1.0,1.05],[0.0,0.3,0.5,0.7]):
    ms=[metrics(apply(a,g,bri,con,sat,blur)) for a in raws]
    sc,av=score(ms)
    if best is None or sc<best[0]: best=(sc,(g,bri,con,sat,blur),av)
print('BEST score',round(best[0],3),'params gamma/bri/con/sat/blur',best[1])
print('BEST metrics',{k:round(v,2) for k,v in best[2].items()})
