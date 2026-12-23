#!/usr/bin/env python3
"""V9 三集字卡层一致性总检（120s 装配前置，零 GPU、不执行 ffmpeg）。

检验三份 titles_config 与 90 镜剧本档、V9.1 release 总表是否完全对齐：
  * 90 条字幕逐镜覆盖、文本与时间码一致、本集内 0–40s 时间轴
  * 9 组剧情字卡（8 组 release.cards + 01 集首钩子）文本权威一致
  * 12 条悬念字幕链无缺漏、无重复、不与字卡同镜
  * 23 个名牌与剧本 nameplate 一致
  * 旧文本「第八个人，是你」在三集字卡层彻底清除
  * 字位不打架：suspense(y=h*0.42) / 歌词(y=h-96) / 字卡(y=h*0.36-0.47) / 名牌(y=h-170)

**EP1 权威配置采用并行 V9.2 已渲染验证的 `fengyunjue_v9_2_ep1_titles_config.json`**
（`tools/v9_2_build_ep1_titles.py` 产出，`tools/v9_2_titles.py` 执行），本轮不重复造基线。
该配置前 3 组 cards 无 `id` 字段，audit 用文本 + 时间码映射补齐镜号（只用于校验，不改配置）。

用法： python3 tools/v9_titles_audit.py
产出： docs/assets/风云决-V9-三集字卡层一致性总检.json
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / 'templates'
A = ROOT / 'docs' / 'assets'
CFG = {
    1: T / 'fengyunjue_v9_2_ep1_titles_config.json',   # V9.2 并行成果，已渲染验证
    2: T / 'fengyunjue_v9_ep2_titles_config.json',
    3: T / 'fengyunjue_v9_ep3_titles_config.json',
}
SCRIPT = json.loads((T / 'fengyunjue_v9_120s_script.json').read_text(encoding='utf-8'))
RELEASE = json.loads((T / 'fengyunjue_v9_1_release.json').read_text(encoding='utf-8'))


def main():
    cfg = {ep: json.loads(p.read_text(encoding='utf-8')) for ep, p in CFG.items()}
    by_ep = {ep: {s['id']: s for s in SCRIPT['shots'] if s['episode'] == ep}
             for ep in (1, 2, 3)}
    rel_cards = {c['id']: c['text'] for c in RELEASE['cards']}
    rel_hooks = {x['id']: x['text'] for x in RELEASE['hooks']['open']}
    rel_susp = {x['id']: x['text'] for x in RELEASE['suspense']}
    authoritative = {**rel_hooks, **rel_cards}
    # 同一文本可对应多镜（如「侠之大者，为国为民」在 13 与 50 各一次），
    # 因此按本集范围从候选里选，避免后者覆盖前者
    text2ids = {}
    for k, v in authoritative.items():
        text2ids.setdefault(v, []).append(k)
    problems = []

    all_subs, all_cards, all_names, all_susp = [], [], [], []
    for ep in (1, 2, 3):
        c, shots, off = cfg[ep], by_ep[ep], (ep - 1) * 40.0
        assert len(c['subtitles']) == 30
        for x in c['subtitles'] + c['nameplates'] + c['suspense']:
            s = shots.get(x['id'])
            if not s:
                problems.append(f'ep{ep} {x["id"]}: 剧本档无此镜')
                continue
            if abs(x['t0'] - (s['t_in'] - off)) > 1e-6 or \
               abs(x['t1'] - (s['t_out'] - off)) > 1e-6:
                problems.append(f'ep{ep} {x["id"]}: 时间码不对齐')
        for s in c['subtitles']:
            if s['text'] != shots[s['id']]['subtitle']:
                problems.append(f'ep{ep} {s["id"]}: 字幕文本不对齐')
        for n in c['nameplates']:
            if n['text'] != shots[n['id']]['nameplate']:
                problems.append(f'ep{ep} {n["id"]}: 名牌文本不对齐')

        # V9.2 的 EP1 cards 前 3 组无 id：按文本映射补镜号，只用于校验
        card_ids = set()
        for card in c['cards']:
            cid = card.get('id') or next(
                (k for k in text2ids.get(card['text'], []) if k in shots), None)
            if not cid:
                problems.append(f'ep{ep} card 文本无法映射镜号: {card["text"][:20]}')
                continue
            card_ids.add(cid)
            want = authoritative.get(cid)
            if card['text'] != want:
                problems.append(f'ep{ep} {cid}: 字卡文本不来自 V9.1 总表')
            if '第八个人，是你' in card['text']:
                problems.append(f'ep{ep} {cid}: 残留旧文本')
            s = shots.get(cid)
            if not s:
                problems.append(f'ep{ep} {cid}: 字卡镜号不在本集')
            all_cards.append({**card, 'id': cid})
        for x in c['suspense']:
            if x['text'] != rel_susp.get(x['id']):
                problems.append(f'ep{ep} {x["id"]}: 悬念字幕不来自 V9.1 总表')
        if card_ids & {x['id'] for x in c['suspense']}:
            problems.append(f'ep{ep}: 字卡与悬念字幕同镜并存')
        all_subs += c['subtitles']
        all_names += c['nameplates']
        all_susp += c['suspense']

    # 全剧覆盖
    if {x['id'] for x in all_subs} != {s['id'] for s in SCRIPT['shots']}:
        problems.append('90 条字幕未逐镜覆盖')
    if len(all_subs) != 90 or len({x['id'] for x in all_subs}) != 90:
        problems.append('字幕数量/唯一性不符')
    if {x['id'] for x in all_cards} != (set(rel_cards) | {'01'}):
        problems.append('9 组剧情字卡未覆盖 V9.1 总表')
    if {x['id'] for x in all_susp} != set(rel_susp):
        problems.append('12 条悬念字幕链未覆盖 V9.1 总表')
    if len(all_susp) != 12 or len({x['id'] for x in all_susp}) != 12:
        problems.append('悬念字幕数量/唯一性不符')
    if {n['id'] for n in all_names} != {s['id'] for s in SCRIPT['shots'] if s['nameplate']}:
        problems.append('名牌未覆盖剧本 nameplate')
    if any('第八个人，是你' in x['text'] for x in all_cards + all_susp + all_subs):
        problems.append('字卡层残留旧文本')

    doc = {
        'title': '风云决·群侠 V9 三集字卡层一致性总检',
        'authority': 'templates/fengyunjue_v9_1_release.json (cards / hooks.open / suspense)',
        'configs': {str(k): str(v.relative_to(ROOT)) for k, v in CFG.items()},
        'episode1_source': 'V9.2 并行成果（tools/v9_2_build_ep1_titles.py 产出，'
                           'tools/v9_2_titles.py 执行，已渲染验证）；本轮不重复造基线',
        'counts': {
            'subtitles': len(all_subs),
            'cards': len(all_cards),
            'nameplates': len(all_names),
            'suspense': len(all_susp),
            'shots': len(SCRIPT['shots']),
        },
        'per_episode': {
            str(ep): dict(subtitles=len(cfg[ep]['subtitles']), cards=len(cfg[ep]['cards']),
                          nameplates=len(cfg[ep]['nameplates']),
                          suspense=len(cfg[ep]['suspense']),
                          resolved=len(cfg[ep].get('resolved', [])))
            for ep in (1, 2, 3)
        },
        'layout': {
            'lyric': 'y=h-96', 'card': 'y=h*0.36-0.47',
            'nameplate': 'y=h-170', 'suspense': 'y=h*0.42',
            'renderer': 'tools/v9_2_titles.py',
            'note': 'suspense 字位沿用 V9.2 已渲染验证口径（y=h*0.42，比 card 小一档）；'
                    '因字卡与悬念字幕同镜不并存，同位不冲突',
        },
        'known_issues': [],
        'resolved_issues': [
            dict(id='86', note='V9.3 裁定：字幕改「灯影定了，帖还在」，与画面「灯笼渐定」一致'),
            dict(id='88', note='V9.3 裁定：字幕改「剑落在石台上，没人拾」，与画面「落剑无人拾」一致'),
        ],
        'problems': problems,
        'check_passed': not problems,
        'boundary': '仅字卡/字幕/名牌数据层校验，不涉及任何画面生成或 ffmpeg 执行。',
    }
    out = A / '风云决-V9-三集字卡层一致性总检.json'
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print('V9_TITLES_AUDIT', 'PASS' if not problems else 'FAIL',
          'subs=%d cards=%d names=%d susp=%d' % (
              len(all_subs), len(all_cards), len(all_names), len(all_susp)))
    for p in problems:
        print(' -', p)
    print('OUT', out)
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
