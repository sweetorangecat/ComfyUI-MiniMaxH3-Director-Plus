#!/usr/bin/env python3
"""V7.5 探针 5 帧 LUT 拟合：把后 60 镜的浓色实拍调性推到原片口径。"""
import numpy as np, itertools
from PIL import Image
from PIL import Image, ImageStat, ImageFilter
F='/tmp/wf_report/v75pf/frames'
IDS=['31','34','45','51','61']
def metrics(a):
    im=Image.fromarray(a.astype('uint8')); g=im.convert('L'); st=ImageStat.Stat(g)
    lum=list(g.getdata()); n=len(lum)
    return dict(mean=st.mean[0],dark=sum(1 for v in lum if v<60)/n,
                hi=sum(1 for v in lum if v>200)/n,
                sat=ImageStat.Stat(im.convert('HSV')).mean[1],
                edge=ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0])
def apply(a,g,bri,con,sat,blur=0):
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
best=None
for g,bri,con,sat,blur in itertools.product([1.0,1.1,1.2,1.35],[0.0,0.02,0.04,0.06],[0.9,0.95,1.0],[0.75,0.85,0.95,1.0],[0.0,0.4,0.7]):
    ms=[metrics(apply(a,g,bri,con,sat,blur)) for a in raws]
    sc,av=score(ms)
    if best is None or sc<best[0]: best=(sc,(g,bri,con,sat,blur),av)
print('BASE', {k:round(sum(m[k] for m in [metrics(a) for a in raws])/5,2) for k in TGT},
      'score',round(score([metrics(a) for a in raws])[0],3))
print('BEST score',round(best[0],3),'params gamma/bri/con/sat/blur',best[1])
print('BEST metrics',{k:round(v,2) for k,v in best[2].items()})
