#!/usr/bin/env python3
"""V8.5 后期层执行器：把剧本层配置翻译成 drawtext，出「剧本层示意版」39s。

纯后期、不重跑 GPU。目的是让用户先看到「加了钩子 / 章节 / 反转字卡」后的戏的形状，
再决定要不要按 rerun_shots 重跑那 3 镜。剧本逻辑全在 v8_5_build_script.py，
本脚本只负责渲染，不写死任何文案。

用法（AutoDL）： python3 /root/fyj_v85/titles.py
"""
import json, os, subprocess

CFG = os.environ.get('V85_CFG', '/root/fyj_v85/titles_config.json')
c = json.load(open(CFG))
FONT, SRC, OUT = c['font'], c['source_video'], c['out_video']
PREV, W = c['preview'], '/root/fyj_v85'
os.makedirs(W, exist_ok=True)


def esc(s):
    """ffmpeg drawtext filtergraph 里的单引号/冒号转义。"""
    return s.replace('\\', '\\\\').replace("'", "\\'").replace(':', '\\:').replace('%', '\\%')


def dt(text, size, pos, col, box, t0, t1):
    return (f"drawtext=fontfile={FONT}:text='{esc(text)}':fontsize={size}:fontcolor={col}"
            f":{pos}:shadowcolor=black@0.65:shadowx=2:shadowy=2{box}"
            f":enable='between(t,{t0:.3f},{t1:.3f})'")


F = []
for s in c['subtitles']:
    if s['kind'] == 'line':
        size, col = 40, 'white@0.94'
    else:
        size, col = 38, 'white@0.92'
    F.append(dt(s['text'], size, 'x=(w-text_w)/2:y=h-96', col,
                ':box=1:boxcolor=black@0.28:boxborderw=10', s['t0'], s['t1']))

for card in c['cards']:
    # 多行卡拆成多条 drawtext，绕开 filtergraph 的 \n 转义坑
    lines = card['text'].split('\n')
    for i, line in enumerate(lines):
        y = 0.36 + 0.11 * i if len(lines) > 1 else 0.42
        F.append(dt(line, 62, f'x=(w-text_w)/2:y=h*{y:.2f}', 'white@0.95',
                    ':box=1:boxcolor=black@0.30:boxborderw=14', card['t0'], card['t1']))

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
                f'{W}/timeline_storyboard.jpg'], check=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', PREV,
                '-vf', 'fps=2,scale=320:180,tile=10x8', '-frames:v', '1', '-q:v', '2',
                f'{W}/contact_2fps.jpg'], check=True)
print('TITLED_V85_OK', os.path.getsize(OUT), 'PREVIEW', os.path.getsize(PREV),
      'FILTERS', len(F), 'CARDS', len(c['cards']), 'NAMES', len(c['nameplates']))
