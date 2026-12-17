#!/usr/bin/env python3
"""原片 30 镜高清逐镜图：3 张 sheet，每张 10 镜。"""
import glob, re, os
from PIL import Image, ImageDraw, ImageFont
FINE='/tmp/wuxia_ref/fine'
CROP=(143,60,1403,660)
SHOTS=[(0.0,3.7),(3.7,4.9),(4.9,5.9),(5.9,6.7),(6.7,8.1),(8.1,10.1),
(10.1,10.9),(10.9,11.9),(11.9,12.9),(12.9,13.9),(13.9,15.3),(15.3,16.1),
(16.1,17.5),(17.5,18.7),(18.7,19.5),(19.5,20.3),(20.3,22.3),(22.3,24.5),
(24.5,25.9),(25.9,27.1),(27.1,28.6),(28.6,29.4),(29.4,30.1),(30.1,31.6),
(31.6,32.2),(32.2,33.2),(33.2,35.0),(35.0,36.8),(36.8,38.8),(38.8,39.0)]
TR=re.compile(r'_(\d+\.\d+)s')
def stamp(f): return float(TR.search(f).group(1))
files=sorted(glob.glob(FINE+'/f*.png'),key=stamp)
try: F=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',22)
except Exception: F=ImageFont.load_default()
CW,CH,GAP,LBL=580,326,8,30
for page in range(3):
    sub=SHOTS[page*10:(page+1)*10]
    sheet=Image.new('RGB',(2*(CW+GAP)+GAP,5*(CH+LBL+GAP)+GAP),(14,14,16))
    d=ImageDraw.Draw(sheet)
    for i,(a,b) in enumerate(sub):
        n=page*10+i+1
        f=min(files,key=lambda x:abs(stamp(x)-(a+b)/2))
        im=Image.open(f).convert('RGB').crop(CROP)
        r=min(CW/im.width,CH/im.height)
        im=im.resize((int(im.width*r),int(im.height*r)),Image.LANCZOS)
        cell=Image.new('RGB',(CW,CH),(26,26,28)); cell.paste(im,((CW-im.width)//2,(CH-im.height)//2))
        row,col=divmod(i,2); x=GAP+col*(CW+GAP); y=GAP+row*(CH+LBL+GAP)
        d.text((x+4,y),f'SHOT {n:02d}   {a:.1f}-{b:.1f}s   frame {stamp(f):.1f}s',fill=(255,212,121),font=F)
        sheet.paste(cell,(x,y+LBL))
    out=f'/tmp/wf_report/ref30_p{page+1}.jpg'; sheet.save(out,quality=92)
    print(out,sheet.size,os.path.getsize(out))
