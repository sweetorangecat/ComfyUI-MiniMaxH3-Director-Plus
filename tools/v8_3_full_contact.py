import json, glob, os
from PIL import Image, ImageDraw

V8DIR = '/tmp/wf_report/v83full'
ROOT = '/Users/daweibamao/AI-Project/ComfyUI-MiniMaxH3-Director-Plus'
S = json.load(open(f'{ROOT}/templates/fengyunjue_v8_3_39s_shots.json'))['shots']
TS = ['0.5', '2.0', '3.4']
CW, CH, LAB, GAP = 300, 171, 22, 4

for page, chunk in enumerate([S[:15], S[15:]], 1):
    sheet = Image.new('RGB', (len(TS) * (CW + GAP) + 110, len(chunk) * (CH + LAB)), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for r, s in enumerate(chunk):
        sid = s['id']
        y = r * (CH + LAB)
        cp = (s.get('cast_pictures') or ['T2VA'])[0][:12]
        d.text((6, y + 74), f"{sid}\n{cp}\n{s['dur']:.1f}s", fill=(255, 214, 110))
        for c, t in enumerate(TS):
            p = f'{V8DIR}/{sid}_{t}.jpg'
            x = 110 + c * (CW + GAP)
            if os.path.exists(p):
                im = Image.open(p).convert('RGB')
                sheet.paste(im.resize((CW, CH), Image.LANCZOS), (x, y + LAB))
            d.text((x + 4, y + 4), f'{sid}  t={t}s', fill=(120, 220, 255))
    out = f'/tmp/wf_report/diag/v83_full_contact_p{page}.jpg'
    sheet.save(out, quality=90)
    print('saved', out, sheet.size)
