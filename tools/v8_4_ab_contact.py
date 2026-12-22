#!/usr/bin/env python3
"""V8.4 运镜/光斑探针 A/B 接触表：每镜一行，左 A（基线原句）右 B（补丁）。

帧来源：远端抽帧 `A_<id>_<t>.jpg` / `B_<id>_<t>.jpg`（同 seed 11000+id）。
默认只出**有效 A/B 的 2 镜**（07 光斑 / 08 运镜）；其余 4 镜的 B 版任务在
11:42 被并行的「8 角色归位」批次清理，不纳入对照。可用 --ids 指定其他镜。

用法： python3 tools/v8_4_ab_contact.py [--ids 07,08] [--out <jpg>]
"""
import argparse, os
from PIL import Image, ImageDraw

FRAMES = '/tmp/wf_report/v84frames'
TS = ['0.5', '2.0', '3.5']
VAR = {'07': 'BG 正向替代', '08': 'CAM large', '16': 'BG 正向替代',
       '21': 'CAM large', '23': 'CAM large', '25': 'CAM large'}
CW, CH, LAB, GAP = 260, 148, 20, 3
LEFT = 108


def build(ids, out):
    sheet = Image.new('RGB', (LEFT + 6 * (CW + GAP) + 4, len(ids) * (CH + LAB) + LAB), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    d.text((6, 4), 'A  V8.3 / V8.4 基线（同 seed）', fill=(160, 200, 220))
    d.text((LEFT + 3 * (CW + GAP) + 6, 4), 'B  补丁（large-handheld / positive BG）', fill=(255, 214, 110))
    for r, sid in enumerate(ids):
        y = LAB + r * (CH + LAB)
        d.text((6, y + 58), f'{sid}\n{VAR.get(sid, "")}', fill=(255, 214, 110))
        for side in ('A', 'B'):
            off = 0 if side == 'A' else 3
            for c, t in enumerate(TS):
                x = LEFT + (off + c) * (CW + GAP)
                p = f'{FRAMES}/{side}_{sid}_{t}.jpg'
                if os.path.exists(p):
                    sheet.paste(Image.open(p).convert('RGB').resize((CW, CH), Image.LANCZOS), (x, y))
                d.text((x + 4, y + 4), f'{side} {sid} t={t}s',
                       fill=(120, 220, 255) if side == 'A' else (255, 190, 120))
        sx = LEFT + 3 * (CW + GAP) - 2
        d.line([(sx, y), (sx, y + CH)], fill=(90, 90, 90), width=2)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out, quality=92)
    print('saved', out, sheet.size)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', default='07,08')
    ap.add_argument('--out', default='/tmp/wf_report/diag/v84_cam_bg_ab.jpg')
    a = ap.parse_args()
    build([x for x in a.ids.split(',') if x], a.out)
