import cv2
from PIL import Image, ImageDraw
S='/Users/daweibamao/AI-Project/ComfyUI-MiniMaxH3-Director-Plus/output/风云决-群侠-V8.3-39s验证片-预览640.mp4'
cap=cv2.VideoCapture(S)
CW,CH,LAB,N=310,174,20,6
def strip(t0,name):
    sheet=Image.new('RGB',(N*CW,2*(CH+LAB)),(16,16,16)); d=ImageDraw.Draw(sheet)
    for i in range(12):
        t=t0+i*0.25
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,f=cap.read()
        r,c=divmod(i,N); x,y=c*CW,r*(CH+LAB)
        if ok:
            sheet.paste(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).resize((CW,CH),Image.LANCZOS),(x,y+LAB))
        d.text((x+4,y+4),f'{t:.2f}s',fill=(255,214,110))
    sheet.save(f'/tmp/wf_report/diag/v83s_{name}.jpg',quality=90); print(name)
for t0,n in [(3.5,'3_6'),(11.0,'11_14'),(17.0,'17_20'),(21.5,'21_24'),(25.0,'25_28')]:
    strip(t0,n)
cap.release()
