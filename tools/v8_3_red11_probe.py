import cv2
from PIL import Image, ImageDraw
S='/Users/daweibamao/AI-Project/ComfyUI-MiniMaxH3-Director-Plus/output/风云决-群侠-V8.3-39s验证片-预览640.mp4'
cap=cv2.VideoCapture(S)
ts=[13.8+i*0.15 for i in range(12)]
CW,CH,LAB=310,174,20
sheet=Image.new('RGB',(6*CW,2*(CH+LAB)),(16,16,16)); d=ImageDraw.Draw(sheet)
for i,t in enumerate(ts):
    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,f=cap.read()
    r,c=divmod(i,6); x,y=c*CW,r*(CH+LAB)
    if ok: sheet.paste(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).resize((CW,CH),Image.LANCZOS),(x,y+LAB))
    d.text((x+4,y+4),f'{t:.2f}s',fill=(255,214,110))
sheet.save('/tmp/wf_report/diag/v83s_red11.jpg',quality=90)
# 平均像素检查：纯红幕应 R 远高于 G/B
import numpy as np
for t in [14.0,14.5,15.0]:
    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,f=cap.read()
    if ok:
        a=cv2.cvtColor(f,cv2.COLOR_BGR2RGB).reshape(-1,3).mean(0)
        print(f'{t:.1f}s RGB=',[round(v,1) for v in a])
cap.release()
print('saved')
