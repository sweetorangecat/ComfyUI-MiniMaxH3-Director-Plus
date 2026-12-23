#!/usr/bin/env python3
"""V9 第3集字卡层编译器（后期预案，不执行 ffmpeg）。

与 `v9_ep2_titles.py` 同口径：以 `fengyunjue_v9_1_release.json` 的
`cards` / `suspense` 为字卡层权威来源，90 镜剧本档只提供字幕 / 名牌 / 时间码，
避免两个基线打架。时间轴为本集内 0–40s（全局 80–120s）。

本集两处关键覆盖：
  * 61 集首钩子采用 V9.1 新增的「不是来赴约的」（动机层反转前置）
  * 90 主题层反转采用 V9.1 统一后的「第九个人，是你 / 这张帖，是你发的」，
    **不采用 90 镜剧本档里旧的「第八个人，是你」**。

V9.3（12-23）已裁定 86/88 对调：权威源 `fengyunjue_v9_1_release.json` 的
`suspense_fix` 与 `tools/v9_1_build_release.py` 的 `SUSPENSE_ALIGN` 把 88 改回
「剑落在石台上，没人拾」、86 精确改「灯影定了，帖还在」。本脚本不再挂
diagnosis 待确认项，改为 `resolved` 记录并加语义对齐断言。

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

# V9.3 裁定后的字幕 ↔ 画面语义对齐（权威源：release.json 的 suspense_fix）
ALIGN = {
    '86': ('灯影定了，帖还在', '灯笼渐定 / 光静成一汪'),
    '88': ('剑落在石台上，没人拾', '短剑落石台、无人拾'),
}
OLD_TEXT = {'86': '剑落在石台上，没人拾', '88': '灯灭了，帖还在'}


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
        resolved=[dict(id=k, suspense_text=v[0], shot_beat=v[1], status='V9.3 已裁定',
                       note='字幕与本镜画面语义一致，装配前无需再确认')
                  for k, v in ALIGN.items()],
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
    # V9.3 86/88 语义对齐：字幕文本须等于裁定文本、等于权威源、且不再是旧句
    sus_by = {x['id']: x['text'] for x in suspense}
    for sid, (text, _beat) in ALIGN.items():
        assert sus_by[sid] == text == REL_SUSPENSE[sid]['text'], ('裁定未落地', sid)
        assert sus_by[sid] != OLD_TEXT[sid]
        assert len(text) <= 16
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
    for d in cfg['resolved']:
        print('  ALIGN %s 字幕「%s」 = 画面「%s」' % (d['id'], d['suspense_text'], d['shot_beat']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
