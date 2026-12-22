#!/usr/bin/env python3
"""V9.2 第 1 集 40s 字卡层验证配置编译器。

零 GPU 验证 V9.1 悬念链：在 V8.6 已交付的**无字版** 40s 画面上，
只替换字卡层，其余 30 字幕 + 3 组卡 + 8 名牌逐字不动。

精确 diff（相对 V8.6 字卡版）：
  删  @37.85–40.04「第八个人，是你」
  加  @38.80–40.04「谁有资格让这八个人同时动身？/ 下一秒，帖就到了」（集尾下一秒钩子）
  加  4 条 suspense 悬念字幕链（05 / 10 / 22 / 28），字位与 card 同区、字号更小

输出：templates/fengyunjue_v9_2_ep1_titles_config.json
依赖：templates/fengyunjue_v8_6_titles_config.json（baseline）
      templates/fengyunjue_v8_6_40s_cuts.json（时间窗）
      templates/fengyunjue_v9_1_release.json（V9.1 生效文案）
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, 'templates')
BASE = json.load(open(os.path.join(T, 'fengyunjue_v8_6_titles_config.json')))
CUTS = json.load(open(os.path.join(T, 'fengyunjue_v8_6_40s_cuts.json')))
REL = json.load(open(os.path.join(T, 'fengyunjue_v9_1_release.json')))
DST = os.path.join(T, 'fengyunjue_v9_2_ep1_titles_config.json')

# 镜号 → 精确时间窗（从 40s cuts 累加，不手抄）
WIN = {}
acc = 0.0
for c in CUTS:
    WIN[c['id']] = (round(acc, 3), round(acc + c['dur'], 3))
    acc += c['dur']
assert abs(acc - 40.0) < 1e-6, acc

out = {
    'source_video': '/root/ComfyUI/output/FYJ86_final_40s.mp4',
    'out_video': '/root/ComfyUI/output/FYJ92_final_40s_v91.mp4',
    'preview': '/root/fyj_v92/preview_v91_640.mp4',
    'font': BASE['font'],
    'subtitles': BASE['subtitles'],
    'nameplates': BASE['nameplates'],
    'cards': [],
    'suspense': [],
}
# 1. baseline 卡片：保留前 3 组，删掉旧结句卡
for card in BASE['cards']:
    if card['role'] == 'ending_hook':
        continue
    out['cards'].append(dict(card))
assert len(out['cards']) == 3

# 2. 集首钩子：baseline 已有 01 hook 卡，与 V9.1 逐字一致则复用，不再追加（避免叠字）
ep1_hook = [h for h in REL['hooks']['open'] if int(h['id']) <= 30]
assert len(ep1_hook) == 1 and ep1_hook[0]['id'] == '01'
base_hook = [c for c in out['cards'] if c['role'] == 'hook']
assert len(base_hook) == 1 and base_hook[0]['text'] == ep1_hook[0]['text'], '集首钩子与 V9.1 不一致'
# 集尾下一秒钩子（30）替换 V8.6 旧结句
for c in REL['cards']:
    if int(c['id']) > 30:
        continue
    t0, t1 = WIN[c['id']]
    if c['type'] == '集尾钩子':
        out['cards'].append({'text': c['text'], 't0': 38.8, 't1': 40.04,
                             'role': 'ending_hook', 'id': c['id']})
out['cards'].sort(key=lambda x: x['t0'])

# 3. 悬念字幕链：按镜窗落位，字号 46（小于 card 62）
for s in REL['suspense']:
    if int(s['id']) > 30:
        continue
    t0, t1 = WIN[s['id']]
    out['suspense'].append({'text': s['text'], 't0': round(t0, 3), 't1': round(t1, 3),
                            'id': s['id'], 'function': s['function']})

# ── 自检 ───────────────────────────────────────────────────────────────
def check():
    assert len(out['subtitles']) == 30, '歌词/台词字幕应 30 条'
    assert len(out['nameplates']) == 8, '名牌应 8 位'
    assert len(out['cards']) == 4, '卡片应 4 组（3 baseline 含集首钩子 + 集尾下一秒钩子）'
    texts = [c['text'] for c in out['cards']]
    assert len(set(texts)) == len(texts), '卡片文案重复会造成叠字'
    assert len(out['suspense']) == 4, '第1集悬念链应 4 条'
    assert [s['id'] for s in out['suspense']] == ['05', '10', '22', '28']
    # 数字统一：生效文案不得出现旧句
    active = ''.join([c['text'] for c in out['cards']] +
                     [s['text'] for s in out['suspense']])
    for bad in REL['number_rule']['forbidden']:
        assert bad not in active, ('残留旧数字句', bad)
    assert '下一秒，帖就到了' in active
    # 悬念链与卡片不同镜（同区会叠字）
    card_ids = {c.get('id') for c in out['cards']}
    susp_ids = {s['id'] for s in out['suspense']}
    assert not (card_ids & susp_ids), ('同镜并存 card 与 suspense', card_ids & susp_ids)
    # 时间窗合法且不与 card 重叠（按镜窗判断）
    for s in out['suspense']:
        assert s['t1'] > s['t0'] and s['t1'] <= 40.04
    # 集尾钩子指向 31 镜
    eh = [c for c in out['cards'] if c['role'] == 'ending_hook']
    assert len(eh) == 1 and eh[0]['id'] == '30'
    # 与 baseline 的字幕/名牌逐字一致
    assert out['subtitles'] == BASE['subtitles']
    assert out['nameplates'] == BASE['nameplates']
    return {
        'subtitles': len(out['subtitles']), 'cards': len(out['cards']),
        'suspense': len(out['suspense']), 'nameplates': len(out['nameplates']),
        'filters': len(out['subtitles']) + sum(c['text'].count('\n') + 1 for c in out['cards'])
                   + len(out['suspense']) + len(out['nameplates']),
        'removed': '第八个人，是你 @37.85–40.04',
        'added': '集尾下一秒钩子 @38.80–40.04 + 4 条悬念链',
    }


if __name__ == '__main__':
    summary = check()
    json.dump(out, open(DST, 'w'), ensure_ascii=False, indent=2)
    print('WROTE', os.path.relpath(DST, ROOT))
    print('CHECK', json.dumps(summary, ensure_ascii=False))
    for c in out['cards']:
        print('  CARD', c.get('id', '-'), c['role'], c['t0'], c['t1'], repr(c['text']))
    for s in out['suspense']:
        print('  SUSP', s['id'], s['t0'], s['t1'], repr(s['text']))
