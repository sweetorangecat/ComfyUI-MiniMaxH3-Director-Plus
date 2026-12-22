#!/usr/bin/env python3
"""V9.2 通用后期层执行器：支持 suspense 悬念字幕链（第 1/2 集共用同一渲染口径）。

用法：V92_CFG=/root/fyj_v92/titles_config.json python3 titles.py

层级（字位沿用 V8.5 已验证布局，不压歌词行）：
  subtitle   y=h-96      size 38/40  box black@0.28  （30 条歌词/台词，逐字不动）
  card       y=h*0.36/0.47（双行）或 0.42（单行）  size 62  box black@0.30
  suspense   y=h*0.42    size 46  box black@0.24    （比 card 小一档，区分层级）
  nameplate  x=w-text_w-36:y=h-170  size 30  box black@0.38
"""
import json
import os
import subprocess

CFG = os.environ.get('V92_CFG', '/root/fyj_v92/titles_config.json')
c = json.load(open(CFG))
FONT, SRC, OUT = c['font'], c['source_video'], c['out_video']
PREV = c['preview']
W = os.path.dirname(PREV)
os.makedirs(W, exist_ok=True)


def esc(s):
    return s.replace('\\', '\\\\').replace("'", "\\'").replace(':', '\\:').replace('%', '\\%')


def dt(text, size, pos, col, box, t0, t1):
    return (f"drawtext=fontfile={FONT}:text='{esc(text)}':fontsize={size}:fontcolor={col}"
            f":{pos}:shadowcolor=black@0.65:shadowx=2:shadowy=2{box}"
            f":enable='between(t,{t0:.3f},{t1:.3f})'")


F = []
for s in c['subtitles']:
    size, col = (40, 'white@0.94') if s['kind'] == 'line' else (38, 'white@0.92')
    F.append(dt(s['text'], size, 'x=(w-text_w)/2:y=h-96', col,
                ':box=1:boxcolor=black@0.28:boxborderw=10', s['t0'], s['t1']))

for card in c['cards']:
    lines = card['text'].split('\n')
    for i, line in enumerate(lines):
        y = 0.36 + 0.11 * i if len(lines) > 1 else 0.42
        F.append(dt(line, 62, f'x=(w-text_w)/2:y=h*{y:.2f}', 'white@0.95',
                    ':box=1:boxcolor=black@0.30:boxborderw=14', card['t0'], card['t1']))

for s in c.get('suspense', []):
    F.append(dt(s['text'], 46, 'x=(w-text_w)/2:y=h*0.42', 'white@0.88',
                ':box=1:boxcolor=black@0.24:boxborderw=10', s['t0'], s['t1']))

for n in c['nameplates']:
    F.append(dt(n['text'], 30, 'x=w-text_w-36:y=h-170', 'white@0.88',
                ':box=1:boxcolor=black@0.38:boxborderw=8', n['t0'], n['t1']))

vf = ','.join(F)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', SRC, '-vf', vf,
                '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
                '-c:a', 'copy', OUT], check=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', OUT,
                '-vf', 'scale=640:-2', '-c:v', 'libx264', '-preset', 'veryfast',
                '-crf', '26', '-c:a', 'aac', '-b:a', '64k', PREV], check=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', PREV,
                '-vf', 'fps=1,scale=320:180,tile=8x5', '-frames:v', '1', '-q:v', '2',
                f'{W}/timeline_v91.jpg'], check=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', PREV,
                '-vf', 'fps=2,scale=320:180,tile=10x8', '-frames:v', '1', '-q:v', '2',
                f'{W}/contact_2fps.jpg'], check=True)
print('TITLED_V92_OK', os.path.getsize(OUT), 'PREVIEW', os.path.getsize(PREV),
      'FILTERS', len(F), 'CARDS', len(c['cards']),
      'SUSPENSE', len(c.get('suspense', [])), 'NAMES', len(c['nameplates']))
