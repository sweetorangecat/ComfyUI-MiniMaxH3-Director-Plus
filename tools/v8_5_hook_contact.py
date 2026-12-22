#!/usr/bin/env python3
"""V8.5 钩子探针 A/B/G 接触表：每镜一行四帧（0.5/1.5/2.5/3.5s）。

A = FYJ83_<id>_seed<11000+id> 基线源片段
B = FYJ85H 钩子补丁（01 视线向画外+人影 / 29 一次性爆发 / 30 结尾留白）
G = FYJ85G 01 镜光斑正向替代独立变体（只 01 行有图）

帧来源：远端 `v85h_frames.sh` 抽出的 `A_<id>_<t>.jpg` / `B_<id>_<t>.jpg` /
`G_01_<t>.jpg`，下载到 `--frames` 目录。

用法： python3 tools/v8_5_hook_contact.py [--frames <dir>] [--out <jpg>]
"""
import argparse, os
from PIL import Image, ImageDraw

TS = ['0.5', '1.5', '2.5', '3.5']
ROWS = [
    ('01', 'A 基线 / B 钩子：视线向画外 + 人影掠过 / G 光斑正向替代'),
    ('29', 'A 基线 / B 钩子：拳锋一次性爆发并定住'),
    ('30', 'A 基线 / B 钩子：双手滑出画外留空镜'),
]
CW, CH, LAB, GAP, LEFT = 240, 135, 22, 3, 112
COLORS = {'A': (120, 220, 255), 'B': (255, 190, 120), 'G': (170, 235, 160)}


def build(frames, out):
    ncol = len(TS) * 3
    w = LEFT + ncol * (CW + GAP) + 4
    sheet = Image.new('RGB', (w, len(ROWS) * (CH + LAB) + LAB + 16), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    for k, side in enumerate('ABG'):
        x = LEFT + k * len(TS) * (CW + GAP)
        d.text((x + 4, 3), {'A': 'A = V8.3/V8.4 基线 (同 seed)',
                            'B': 'B = V8.5 钩子补丁 FYJ85H',
                            'G': 'G = 01 光斑正向替代 FYJ85G'}[side],
               fill=COLORS[side])
    for r, (sid, label) in enumerate(ROWS):
        y = LAB + r * (CH + LAB)
        d.text((5, y + 30), sid, fill=(255, 214, 110))
        d.text((5, y + 46), label[:15], fill=(140, 155, 165))
        for k, side in enumerate('ABG'):
            for c, t in enumerate(TS):
                x = LEFT + (k * len(TS) + c) * (CW + GAP)
                p = f'{frames}/{side}_{sid}_{t}.jpg' if side != 'G' else f'{frames}/G_01_{t}.jpg'
                if side == 'G' and sid != '01':
                    continue
                if os.path.exists(p):
                    sheet.paste(Image.open(p).convert('RGB').resize((CW, CH), Image.LANCZOS), (x, y))
                d.text((x + 4, y + 4), f'{side} {sid} t={t}s', fill=COLORS[side])
            sx = LEFT + (k + 1) * len(TS) * (CW + GAP) - 2
            d.line([(sx, y), (sx, y + CH)], fill=(90, 90, 90), width=2)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out, quality=92)
    print('saved', out, sheet.size)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='/tmp/wf_report/v85hframes')
    ap.add_argument('--out', default='/tmp/wf_report/diag/v85h_hook_abg.jpg')
    a = ap.parse_args()
    build(a.frames, a.out)
