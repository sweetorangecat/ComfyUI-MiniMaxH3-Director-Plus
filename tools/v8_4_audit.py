import cv2, json
from PIL import Image, ImageDraw
ROOT='/Users/daweibamao/AI-Project/ComfyUI-MiniMaxH3-Director-Plus'
S=json.load(open(f'{ROOT}/templates/fengyunjue_v8_3_39s_shots.json'))['shots']
cap=cv2.VideoCapture(f'{ROOT}/output/风云决-群侠-V8.3-39s验证片-预览640.mp4')
cuts=json.load(open(f'{ROOT}/templates/fengyunjue_v7_5_120s_cuts.json'))['cuts']
T={c['id']:(c['t_in'],c['t_out']) for c in cuts}
# 关键镜：13 弯弓、01 张真人台词、21 侠之大者字卡、17 双辫、28 抚琴、15/16 红金
ids=['01','13','14','15','16','17','19','21','23','25','26','28','30']
CW,CH,LAB=360,203,24
cols=3
rows=(len(ids)*2+cols-1)//cols
sheet=Image.new('RGB',(cols*(CW+4), rows*(CH+LAB)),(16,16,16)); d=ImageDraw.Draw(sheet)
n=0
for sid in ids:
    t0,t1=T[sid]
    for j,t in enumerate([t0+(t1-t0)*0.3, t0+(t1-t0)*0.7]):
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,f=cap.read()
        r,c=divmod(n,cols); x,y=c*(CW+4),r*(CH+LAB)
        if ok: sheet.paste(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).resize((CW,CH),Image.LANCZOS),(x,y+LAB))
        s=next(z for z in S if z['id']==sid)
        d.text((x+4,y+4), f"{sid} {t:.2f}s | {s.get('role')} {s.get('cast_pictures')} | {str(s.get('action',''))[:22]}", fill=(255,214,110))
        n+=1
sheet.save('/tmp/wf_report/diag/v84_audit_key.jpg',quality=92)
cap.release()
print('saved',sheet.size)
# 全片 0.5s 接触表（找其他不正常）
cap=cv2.VideoCapture(f'{ROOT}/output/风云决-群侠-V8.3-39s验证片-预览640.mp4')
ts=[i*0.5 for i in range(78)]
CW2,CH2,LAB2=240,135,18; C=8
R=(len(ts)+C-1)//C
sh=Image.new('RGB',(C*CW2,R*(CH2+LAB2)),(16,16,16)); dd=ImageDraw.Draw(sh)
for i,t in enumerate(ts):
    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,f=cap.read()
    r,c=divmod(i,C); x,y=c*CW2,r*(CH2+LAB2)
    if ok: sh.paste(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)).resize((CW2,CH2),Image.LANCZOS),(x,y+LAB2))
    dd.text((x+3,y+3),f'{t:.1f}s',fill=(255,214,110))
sh.save('/tmp/wf_report/diag/v84_audit_05s.jpg',quality=90)
cap.release()
print('saved full',sh.size)
