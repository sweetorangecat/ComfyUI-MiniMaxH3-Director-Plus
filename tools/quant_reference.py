#!/usr/bin/env python3
"""原片 vs V3 逐镜画面对比量化：亮度对比度 / 饱和度 / 边缘密度 / 暗部高光占比。"""
import glob, re, statistics
from PIL import Image, ImageFilter, ImageStat

FINE='/tmp/wuxia_ref/fine'; V3='/tmp/wuxia_ref/v3frames'
CROP=(143,60,1403,660)
SHOTS=[(0.0,3.7),(3.7,4.9),(4.9,5.9),(5.9,6.7),(6.7,8.1),(8.1,10.1),
(10.1,10.9),(10.9,11.9),(11.9,12.9),(12.9,13.9),(13.9,15.3),(15.3,16.1),
(16.1,17.5),(17.5,18.7),(18.7,19.5),(19.5,20.3),(20.3,22.3),(22.3,24.5),
(24.5,25.9),(25.9,27.1),(27.1,28.6),(28.6,29.4),(29.4,30.1),(30.1,31.6),
(31.6,32.2),(32.2,33.2),(33.2,35.0),(35.0,36.8),(36.8,38.8),(38.8,39.0)]
TIME_RE=re.compile(r'_(\d+\.\d+)s')
def stamp(f): return float(TIME_RE.search(f).group(1))
files=sorted([f for f in glob.glob(FINE+'/f*.png') if stamp(f)<=39], key=stamp)

def metrics(im):
    im=im.convert('RGB').resize((320,180), Image.LANCZOS)
    g=im.convert('L')
    st=ImageStat.Stat(g)
    lum=list(g.getdata()); n=len(lum)
    mean=st.mean[0]; sd=st.stddev[0]
    dark=sum(1 for v in lum if v<60)/n
    hi=sum(1 for v in lum if v>200)/n
    # 饱和度：HSV 的 S 通道
    sat=ImageStat.Stat(im.convert('HSV')).mean[1]
    # 边缘密度：FIND_EDGES 后灰度均值（信息量代理）
    edge=ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0]
    return dict(mean=mean, sd=sd, dark=dark, hi=hi, sat=sat, edge=edge)

R=[]; M=[]
for i,(a,b) in enumerate(SHOTS):
    mid=(a+b)/2
    rf=min(files,key=lambda f:abs(stamp(f)-mid))
    R.append(metrics(Image.open(rf).crop(CROP)))
    M.append(metrics(Image.open(f'{V3}/v{i:02d}.png')))

keys=['mean','sd','dark','hi','sat','edge']
label={'mean':'平均亮度','sd':'亮度标准差(对比度)','dark':'暗部占比<60','hi':'高光占比>200','sat':'饱和度均值','edge':'边缘密度(信息量)'}
print(f"{'指标':<24}{'原片 REF':>12}{'我的 V3':>12}{'差异':>12}")
print('-'*60)
for k in keys:
    r=statistics.mean(x[k] for x in R); m=statistics.mean(x[k] for x in M)
    pct=(m-r)/r*100 if r else 0
    print(f'{label[k]:<22}{r:>12.2f}{m:>12.2f}{pct:>+11.1f}%')

# 逐镜边缘密度对比，找出最"空"的镜
print('\n=== 边缘密度最低的 8 个我的镜头（画面最空） ===')
pairs=sorted([(i+1, R[i]['edge'], M[i]['edge']) for i in range(30)], key=lambda x:x[2])
for i,r,m in pairs[:8]:
    print(f'  #{i:02d}  REF {r:6.2f}  V3 {m:6.2f}   {"V3更空" if m<r else ""}')
