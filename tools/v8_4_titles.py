#!/usr/bin/env python3
"""V8.4 剧本层字幕/名牌重建（纯后期，不重跑 GPU）。

修 V8.3 三处剧本错位：
  1. 「你们怎么可以对张真人这么无礼？」原压在东方不败脸上 → 移到 04 道袍镜（张三丰）
  2. 「侠之大者，为国为民」原落在 21 黑衣剑客 → 移到 13 弯弓镜（郭靖）
  3. 13 镜字幕「剑影」而画面是弓 → 改「弯弓」
并新增：
  4. 8 位角色首次出场镜右下角名牌（回答「这人是谁」）
  5. 11 镜 1.4s 纯红幕叠「世人皆有武侠梦」章节卡，消除短剧空窗

依据 docs/风云决-剧本层人物身份诊断与V8.4纠偏.md
"""
import json, subprocess, os

W = '/root/fyj_v84/post'
FONT = '/root/ComfyUI/custom_nodes/ComfyUI-ZMG-Nodes/fonts/Songti.ttc'
cuts = json.load(open('/root/fyj_v7_7/cuts_v7.json'))

SUB = {
 '01': ('风往哪里吹', 'lyric'),
 '02': ('吹到海角天涯之巅', 'lyric'), '03': ('云往哪里飞', 'lyric'),
 '04': ('你们怎么可以对张真人这么无礼？', 'line'),
 '05': ('茫茫人海中', 'lyric'), '06': ('何处是停歇', 'lyric'),
 '07': ('究竟为了谁', 'lyric'), '08': ('为谁在留恋', 'lyric'),
 '09': ('为谁在留恋', 'lyric'), '10': ('寻寻觅觅', 'lyric'),
 '11': ('人间', 'lyric'), '12': ('刀光', 'lyric'),
 '13': ('弯弓', 'lyric'), '14': ('人心', 'lyric'),
 '15': ('看似终点', 'lyric'), '16': ('又回到起点', 'lyric'),
 '17': ('在你怀里', 'lyric'), '18': ('我沉睡到永远', 'lyric'),
 '19': ('命运的手', 'lyric'), '20': ('推我向前', 'lyric'),
 '21': ('我随你而摇', 'lyric'), '22': ('随你而飞', 'lyric'),
 '23': ('爱恨纠结', 'lyric'), '24': ('难分难解', 'lyric'),
 '25': ('又何苦再缠绵', 'lyric'), '26': ('等待了你', 'lyric'),
 '27': ('誓言了我', 'lyric'), '28': ('既然要追寻', 'lyric'),
 '29': ('又何必后悔', 'lyric'), '30': ('天上一天 地下万年', 'lyric'),
}
# 名句/章节字卡：镜号 -> 文本
CARD = {'11': '世人皆有武侠梦', '13': '侠之大者，为国为民'}
# 人物名牌：首次出场镜 -> 人物名
NAME = {
 '01': '东方不败', '04': '张三丰', '07': '杨过', '09': '小龙女',
 '13': '郭靖', '17': '黄蓉', '21': '令狐冲', '28': '乔峰',
}
assert len(SUB) == 30 and len(cuts) == 30

# 逐镜时间窗
WIN = {}
acc = 0.0
for c in cuts:
    cid = c['id']; WIN[cid] = (acc, round(acc + c['dur'], 3)); acc = WIN[cid][1]

def dt(text, size, pos, col, box, t0, t1):
    return (f"drawtext=fontfile={FONT}:text='{text}':fontsize={size}:fontcolor={col}"
            f":{pos}:shadowcolor=black@0.65:shadowx=2:shadowy=2{box}"
            f":enable='between(t,{t0:.3f},{t1:.3f})'")

F = []
for c in cuts:
    cid = c['id']; t0, t1 = WIN[cid]
    txt, kind = SUB[cid]
    if kind == 'card':
        size, pos, col, box = 62, 'x=(w-text_w)/2:y=h*0.42', 'white@0.95', ''
    else:
        size = 38 if kind == 'lyric' else 40
        pos, col, box = 'x=(w-text_w)/2:y=h-96', 'white@0.92', ':box=1:boxcolor=black@0.28:boxborderw=10'
    F.append(dt(txt, size, pos, col, box, t0, t1))
    if cid in CARD:
        F.append(dt(CARD[cid], 62, 'x=(w-text_w)/2:y=h*0.42',
                    'white@0.95', ':box=1:boxcolor=black@0.30:boxborderw=14', t0, t1))
    if cid in NAME:
        F.append(dt(NAME[cid], 30, 'x=w-text_w-36:y=h-170',
                    'white@0.88', ':box=1:boxcolor=black@0.38:boxborderw=8', t0, t1))

vf = ','.join(F)
out = os.environ.get('V84_OUT', '/root/ComfyUI/output/FYJ84_final_39s_titled.mp4')
# 默认挂到 V8.4 五镜定点重拼后的成片；传 V84_SRC 可回到 V8.3 底片做 A/B
src = os.environ.get('V84_SRC', '/root/ComfyUI/output/FYJ84_final_39s.mp4')
os.makedirs(W, exist_ok=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-vf', vf,
                '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
                '-c:a', 'copy', out], check=True)
prev = f'{W}/preview_titled_640.mp4'
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', out,
                '-vf', 'scale=640:-2', '-c:v', 'libx264', '-preset', 'veryfast',
                '-crf', '26', '-c:a', 'aac', '-b:a', '64k', prev], check=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', prev,
                '-vf', 'fps=1,scale=320:180,tile=8x5', '-frames:v', '1', '-q:v', '2',
                f'{W}/timeline_titled.jpg'], check=True)
print('TITLED_V84_OK', os.path.getsize(out), 'PREVIEW', os.path.getsize(prev),
      'FILTERS', len(F))
