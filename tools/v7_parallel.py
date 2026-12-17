#!/usr/bin/env python3
"""原片 30 镜 vs V7 30 镜：逐镜并排 3 页 + 同口径量化。"""
import glob, re, statistics, os, json
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageStat
FINE = '/tmp/wuxia_ref/fine'
V7 = '/tmp/wf_report/v7f/frames'
CROP = (143, 60, 1403, 660)
SHOTS = [(0.0,3.7),(3.7,4.9),(4.9,5.9),(5.9,6.7),(6.7,8.1),(8.1,10.1),
(10.1,10.9),(10.9,11.9),(11.9,12.9),(12.9,13.9),(13.9,15.3),(15.3,16.1),
(16.1,17.5),(17.5,18.7),(18.7,19.5),(19.5,20.3),(20.3,22.3),(22.3,24.5),
(24.5,25.9),(25.9,27.1),(27.1,28.6),(28.6,29.4),(29.4,30.1),(30.1,31.6),
(31.6,32.2),(32.2,33.2),(33.2,35.0),(35.0,36.8),(36.8,38.8),(38.8,39.0)]
TR = re.compile(r'_(\d+\.\d+)s')
def stamp(f): return float(TR.search(f).group(1))
files = sorted([f for f in glob.glob(FINE+'/f*.png') if stamp(f) <= 39], key=stamp)
def mid(a, b): return min(files, key=lambda f: abs(stamp(f)-(a+b)/2))
def metrics(im):
    im = im.convert('RGB').resize((320,180), Image.LANCZOS)
    g = im.convert('L'); st = ImageStat.Stat(g); lum = list(g.getdata()); n = len(lum)
    return dict(mean=st.mean[0], sd=st.stddev[0], dark=sum(1 for v in lum if v<60)/n,
                hi=sum(1 for v in lum if v>200)/n,
                sat=ImageStat.Stat(im.convert('HSV')).mean[1],
                edge=ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).mean[0])
R = [metrics(Image.open(mid(a,b)).crop(CROP)) for a,b in SHOTS]
D = json.load(open('/tmp/wf_report/v7f/v7_metrics.json'))
V = [D[f'{i:02d}'] for i in range(1,31)]
V62 = dict(mean=84.25, dark=0.46, hi=0.08, sat=92.91, edge=17.21)
keys = ['mean','sd','dark','hi','sat','edge']
lab = {'mean':'平均亮度','sd':'亮度标准差','dark':'暗部占比','hi':'高光占比','sat':'饱和度','edge':'边缘密度'}
def av(M,k): return statistics.mean(x[k] for x in M)
print(f"{'指标':<12}{'原片REF':>10}{'V6.2全片':>11}{'V7 30镜':>10}{'V7/REF':>10}{'V7/V6.2':>10}")
print('-'*66)
for k in keys:
    r, v, b = av(R,k), V62.get(k,0), av(V,k)
    line = f'{lab[k]:<10}{r:>10.2f}{(V62.get(k,0) or 0):>11.2f}{b:>10.2f}{(b-r)/r*100:>+9.1f}%'
    if V62.get(k): line += f'{(b-V62[k])/V62[k]*100:>+9.1f}%'
    print(line)
print('\n=== 逐镜 原片REF -> V7 (亮度/高光/饱和/边缘) ===')
for i,(a,b) in enumerate(SHOTS, 1):
    c=f'{i:02d}'; r=R[i-1]; v=V[i-1]
    print(f'{c} {a:5.1f}-{b:5.1f}s  REF L{r["mean"]:5.1f} H{r["hi"]:.2f} S{r["sat"]:5.1f} E{r["edge"]:5.1f}  ->  V7 L{v["mean"]:5.1f} H{v["hi"]:.2f} S{v["sat"]:5.1f} E{v["edge"]:5.1f}')
try: F=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
except Exception: F=ImageFont.load_default()
CW,CH,GAP,LBL=540,304,8,28
for page in range(3):
    sheet=Image.new('RGB',(2*(CW+GAP)+GAP,5*(CH+LBL+GAP)+GAP),(14,14,16)); d=ImageDraw.Draw(sheet)
    for i in range(10):
        n=page*10+i+1; c=f'{n:02d}'; a,b=SHOTS[n-1]
        ref=Image.open(mid(a,b)).convert('RGB').crop(CROP)
        v7=Image.open(f'{V7}/{c}.jpg').convert('RGB')
        def fit(im):
            r=min(CW/im.width,CH/im.height); z=im.resize((int(im.width*r),int(im.height*r)),Image.LANCZOS)
            cell=Image.new('RGB',(CW,CH),(26,26,28)); cell.paste(z,((CW-z.width)//2,(CH-z.height)//2)); return cell
        row,col=divmod(i,2)
        # 每格上下两行：REF 与 V7 各占半高
        y=GAP+row*(CH+LBL+GAP); x=GAP+col*(CW+GAP)
        d.text((x+4,y),f'SHOT {c}  {a:.1f}-{b:.1f}s   REF (above)  |  V7 (below)',fill=(255,212,121),font=F)
        half=fit(ref).resize((CW,CH//2),Image.LANCZOS)
        half2=fit(v7).resize((CW,CH//2),Image.LANCZOS)
        combo=Image.new('RGB',(CW,CH),(26,26,28)); combo.paste(half,(0,0)); combo.paste(half2,(0,CH//2))
        sheet.paste(combo,(x,y+LBL))
    out=f'/tmp/wf_report/v7_parallel_p{page+1}.jpg'; sheet.save(out,quality=90)
    print('SHEET',out,sheet.size,os.path.getsize(out))
