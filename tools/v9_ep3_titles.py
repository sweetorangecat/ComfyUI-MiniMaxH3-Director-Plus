#!/usr/bin/env python3
"""V9 第3集字卡层编译器（后期预案，不执行 ffmpeg）。

与 `v9_ep2_titles.py` 同口径：以 `fengyunjue_v9_1_release.json` 的
`cards` / `suspense` 为字卡层权威来源，90 镜剧本档只提供字幕 / 名牌 / 时间码，
避免两个基线打架。时间轴为本集内 0–40s（全局 80–120s）。

本集两处关键覆盖：
  * 61 集首钩子采用 V9.1 新增的「不是来赴约的」（动机层反转前置）
  * 90 主题层反转采用 V9.1 统一后的「第九个人，是你 / 这张帖，是你发的」，
    **不采用 90 镜剧本档里旧的「第八个人，是你」**。

已知待确认项（立此存照，不擅自改总表）：V9.1 suspense 的 86/88 文案与 V9 剧本
第 3 集画面内容存在对调式错位，详见本脚本 `DIAGNOSE` 与复核文档。

用法： python3 tools/v9_ep3_titles.py
产出： templates/fengyunjue_v9_ep3_titles_config.json
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = json.load(open(ROOT / 'templates' / 'fengyunjue_v9_120s_script.json'))
RELEASE = json.load(open(ROOT / 'templates' / 'fengyunjue_v9_1_release.json'))
OUT = ROOT / 'templates' / 'fengyunjue_v9_ep3_titles_config.json'
FONT = '/root/ComfyUI/custom_nodes/ComfyUI-ZMG-Nodes/fonts/Songti.ttc'
OFFSET = 80.0

CARDS = {
    '61': ('episode_hook', 0.0, 1.7),
    '90': ('ending_hook', 38.8, 40.04),
}
REL_CARDS = {c['id']: c for c in RELEASE['cards']}
REL_SUSPENSE = {x['id']: x for x in RELEASE['suspense']}

# V9.1 字幕链与 V9 剧本画面内容的语义错位（只诊断、不改数据）
DIAGNOSE = {
    '86': ('剑落在石台上，没人拾', '灯影渐定'),
    '88': ('灯灭了，帖还在', '落剑'),
}


def main():
    shots = [s for s in SCRIPT['shots'] if s['episode'] == 3]
    assert len(shots) == 30 and abs(shots[0]['t_in'] - 80.0) < 1e-6
    assert abs(shots[-1]['t_out'] - 120.0) < 1e-6

    subs, cards, names, suspense = [], [], [], []
    by = {s['id']: s for s in shots}
    for s in shots:
        t0, t1 = round(s['t_in'] - OFFSET, 3), round(s['t_out'] - OFFSET, 3)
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
        source_video='/root/ComfyUI/output/FYJ9E3_final_40s.mp4',
        out_video='/root/ComfyUI/output/FYJ9E3_final_40s_storyboard.mp4',
        preview='/root/fyj_v9e3/preview_storyboard_640.mp4',
        font=FONT, subtitles=subs, cards=cards, nameplates=names, suspense=suspense,
        diagnosis=[dict(id=k, suspense_text=v[0], shot_beat=v[1],
                        note='V9.1 字幕链与本集画面语义疑似对调，装配前需确认')
                   for k, v in DIAGNOSE.items()],
    )
    # ---- 自检：与剧本档逐镜对齐、与 V9.1 字卡总表一致
    assert len(subs) == 30 and len(cards) == 2 and len(names) == 5 and len(suspense) == 4
    assert {c['id'] for c in cards} == set(CARDS) == {c['id'] for c in RELEASE['cards']
                                                     if c['id'] in by}
    assert {n['id'] for n in names} == {s['id'] for s in shots if s['nameplate']}
    assert {x['id'] for x in suspense} == {'75', '86', '88', '89'}
    assert not ({c['id'] for c in cards} & {x['id'] for x in suspense})
    for x in subs + names + suspense:
        s = by[x['id']]
        assert abs(x['t0'] - (s['t_in'] - OFFSET)) < 1e-6
        assert abs(x['t1'] - (s['t_out'] - OFFSET)) < 1e-6
    for x in subs + names:
        assert x['text'] in (by[x['id']]['subtitle'], by[x['id']]['nameplate'])
    for c in cards:
        assert c['text'] == REL_CARDS[c['id']]['text']
    for x in suspense:
        assert x['text'] == REL_SUSPENSE[x['id']]['text']
    hook = [c for c in cards if c['role'] == 'episode_hook'][0]
    end = [c for c in cards if c['role'] == 'ending_hook'][0]
    assert hook['text'] == '不是来赴约的' and hook['t0'] == 0.0
    assert end['text'] == '第九个人，是你\n这张帖，是你发的'
    assert '第八个人，是你' not in [c['text'] for c in cards]
    assert '第八个人，是你' in RELEASE['number_rule']['forbidden']
    assert '这张帖，是你发的' in end['text']
    assert abs(end['t1'] - 40.04) < 1e-6

    OUT.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
    print('V9_EP3_TITLES_OK subs=%d cards=%d nameplates=%d suspense=%d out=%s'
          % (len(subs), len(cards), len(names), len(suspense), OUT))
    for c in cards:
        print('  CARD %s %s %.2f-%.2f %s' % (c['id'], c['role'], c['t0'], c['t1'],
                                            c['text'].replace('\n', ' / ')))
    for x in suspense:
        print('  SUSP %s %.1f-%.1f %s' % (x['id'], x['t0'], x['t1'], x['text']))
    for d in cfg['diagnosis']:
        print('  DIAG %s 字幕「%s」 vs 画面「%s」' % (d['id'], d['suspense_text'], d['shot_beat']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
