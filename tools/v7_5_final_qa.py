#!/usr/bin/env python3
"""120s 成片量化：按 90 镜切点中点抽帧，320x180 同口径，分前30/后60/全片对比原片。"""
import cv2, json
from PIL import Image, ImageFilter, ImageStat
SRC='output/风云决-群侠-V7.5-120s全片-预览640.mp4'
cuts=json.load(open('templates/fengyunjue_v7_5_120s_cuts.json'))['cuts']
cap=cv2.VideoCapture(SRC); fps=cap.get(cv2.CAP_PROP_FPS)
def metrics(im):
    im=im.convert('RGB').resize((320,180),Image.LANCZOS)
    g=im.convert('L'); st=ImageStat.Stat(g); lum=list(g.getdata()); n=len(lum)
    return dict(mean=round(st.mean[0],2),sd=round(st.stddev[0],2),
                dark=round(sum(1 for v in lum if v<60)/n,3),
                hi=round(sum(1 for v in lum if v>200)/n,3),
                sat=round(ImageStat.Stat(im.convert('HSV')).mean[1],2),
                edge=round(ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0],2))
M={}
for c in cuts:
    t=(c['t_in']+c['t_out'])/2
    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,fr=cap.read()
    if ok: M[c['id']]=metrics(Image.fromarray(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB)))
cap.release()
def avg(ids):
    xs=[M[i] for i in ids if i in M]
    return {k:round(sum(x[k] for x in xs)/len(xs),2) for k in ('mean','sd','dark','hi','sat','edge')}
allids=[c['id'] for c in cuts]
print('FRAMES',len(M),'FPS',fps)
print('ORIG REF', dict(mean=105.57,dark=0.26,hi=0.09,sat=74.96,edge=13.25))
print('ALL 90  ',avg(allids))
print('FIRST30 ',avg(allids[:30]))
print('LAST 60 ',avg(allids[30:]))
json.dump({'per_shot':M,'avg_all':avg(allids),'avg_first30':avg(allids[:30]),
           'avg_last60':avg(allids[30:])},
          open('docs/assets/风云决-V7.5-120s成片逐镜量化指标.json','w'),indent=1)
