#!/usr/bin/env python3
"""V9 第2集字卡层编译器（后期预案，不执行 ffmpeg）。

V9 文档要求字卡层由 V9 重编：第 1 集结尾不再是「第八个人，是你」，
第 2 集新增集首设问「谁发的英雄帖？」与集尾事件层反转字卡。
**V9.1 爆款审核（并行成果 `4fbeff1`）又把数字统一为「第九个人，是你」、
升级三组「下一秒」集尾钩子、补 12 条悬念字幕链**，故本编译器以
`fengyunjue_v9_1_release.json` 的 `cards` / `suspense` 为字卡层权威来源，
90 镜剧本档只提供字幕 / 名牌 / 时间码，避免两个基线打架。
时间轴为本集内 0–40s；`suspense` 与 `card` 同区，同镜不得并存（编译器自检）。

用法： python3 tools/v9_ep2_titles.py
产出： templates/fengyunjue_v9_ep2_titles_config.json
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = json.load(open(ROOT / 'templates' / 'fengyunjue_v9_120s_script.json'))
RELEASE = json.load(open(ROOT / 'templates' / 'fengyunjue_v9_1_release.json'))
OUT = ROOT / 'templates' / 'fengyunjue_v9_ep2_titles_config.json'
FONT = '/root/ComfyUI/custom_nodes/ComfyUI-ZMG-Nodes/fonts/Songti.ttc'

# 字卡角色与落点（V9 三集架构：每集前 3 秒钩子 + 每集结尾强悬念）
CARDS = {
    '31': ('episode_hook', 0.0, 1.7),
    '50': ('line', None, None),
    '60': ('ending_hook', 38.8, 40.04),
}
REL_CARDS = {c['id']: c for c in RELEASE['cards']}
REL_SUSPENSE = {x['id']: x for x in RELEASE['suspense']}


def main():
    shots = [s for s in SCRIPT['shots'] if s['episode'] == 2]
    assert len(shots) == 30 and abs(shots[0]['t_in'] - 40.0) < 1e-6
    assert abs(shots[-1]['t_out'] - 80.0) < 1e-6

    subs, cards, names, suspense = [], [], [], []
    by = {s['id']: s for s in shots}
    for s in shots:
        t0, t1 = round(s['t_in'] - 40.0, 3), round(s['t_out'] - 40.0, 3)
        subs.append(dict(text=s['subtitle'], t0=t0, t1=t1, id=s['id'], kind='lyric'))
        if s['nameplate']:
            names.append(dict(text=s['nameplate'], t0=t0, t1=t1, id=s['id']))
        if s['id'] in CARDS:
            role, c0, c1 = CARDS[s['id']]
            cards.append(dict(text=REL_CARDS[s['id']]['text'],
                              t0=t0 if c0 is None else c0,
                              t1=t1 if c1 is None else c1, role=role, id=s['id']))
        if s['id'] in REL_SUSPENSE:
            suspense.append(dict(text=REL_SUSPENSE[s['id']]['text'], t0=t0, t1=t1,
                                 id=s['id'], function=REL_SUSPENSE[s['id']]['function']))

    cfg = dict(
        source_video='/root/ComfyUI/output/FYJ9E2_final_40s.mp4',
        out_video='/root/ComfyUI/output/FYJ9E2_final_40s_storyboard.mp4',
        preview='/root/fyj_v9e2/preview_storyboard_640.mp4',
        font=FONT, subtitles=subs, cards=cards, nameplates=names, suspense=suspense,
    )
    # ---- 自检：与剧本档逐镜对齐、与 V9.1 字卡总表一致
    assert len(subs) == 30 and len(cards) == 3 and len(names) == 10 and len(suspense) == 4
    assert {c['id'] for c in cards} == set(CARDS) == {c['id'] for c in RELEASE['cards']
                                                     if c['id'] in by}
    assert {n['id'] for n in names} == {s['id'] for s in shots if s['nameplate']}
    assert not ({c['id'] for c in cards} & {x['id'] for x in suspense})  # 同区不并存
    for x in subs + names + suspense:
        s = by[x['id']]
        assert abs(x['t0'] - (s['t_in'] - 40)) < 1e-6
        assert abs(x['t1'] - (s['t_out'] - 40)) < 1e-6
    for x in subs + names:
        assert x['text'] in (by[x['id']]['subtitle'], by[x['id']]['nameplate'])
    for c in cards:
        assert c['text'] == REL_CARDS[c['id']]['text']
    for x in suspense:
        assert x['text'] == REL_SUSPENSE[x['id']]['text']
    hook = [c for c in cards if c['role'] == 'episode_hook'][0]
    end = [c for c in cards if c['role'] == 'ending_hook'][0]
    assert hook['text'] == '谁发的英雄帖？' and hook['t0'] == 0.0
    assert '第八个人，是你' not in [c['text'] for c in cards]
    assert '第八个人，是你' in RELEASE['number_rule']['forbidden']
    assert '不在八人之中' in end['text'] and '下一秒，红幕就要掀开' in end['text']
    assert abs(end['t1'] - 40.04) < 1e-6

    OUT.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
    print('V9_EP2_TITLES_OK subs=%d cards=%d nameplates=%d suspense=%d out=%s'
          % (len(subs), len(cards), len(names), len(suspense), OUT))
    for c in cards:
        print('  CARD %s %s %.2f-%.2f %s' % (c['id'], c['role'], c['t0'], c['t1'],
                                            c['text'].replace('\n', ' / ')))
    for x in suspense:
        print('  SUSP %s %.1f-%.1f %s' % (x['id'], x['t0'], x['t1'], x['text']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
