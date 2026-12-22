#!/usr/bin/env python3
"""V8.5 钩子探针补丁：在 V8.4 主模板上做「逐字最小替换」，用于同 seed A/B。

背景：V8.5 剧本层（`b36782d`，`templates/fengyunjue_v8_5_39s_script.json`）判定
前 3 秒钩子、情绪峰值、结尾留白必须重跑 01/29/30 三镜；示意版只是字卡层把戏的
形状显形，不是修复。本脚本把 `rerun_hint` 落成**可生成的提示词增量**。

设计（严格单变量，A 版 = 远端现存 `FYJ83_<id>_seed<11000+id>_*.mp4`）：
  * seed_base 11000、参考图/造型锚/运镜幅度/景深句/声音段/固定尾句逐字不动；
  * 只替换 `[Shot 1]` 内的动作/背景描述，其余字符不变；
  * **不带 large amplitude / handheld**：V8.4 5 镜 A/B 已证 2/3 无效
    （`docs/assets/风云决-V8.4-运镜光斑AB结论.json`）；
  * 一律用正向描述，不写否定词，规避 82a54c1 candle-triggering negation 坑。

两组独立变体（各自对照 A，互不混合）：
  HOOK 01/29/30：视线向画外 + 人影掠过 / 一次性爆发并定住 / 结尾留白
  BG   01      ：灯笼光斑正向替代（把 07/16 已验证的方法推到开场镜）
    01bg 与 01 是两个 B 版，分别只带一个变量。

产出（均在 `output/v8_5_hook_probe/` 下，不覆盖任何主模板）：
  fengyunjue_v8_5_hook_shots.json   probe_ids=['01','29','30']
  fengyunjue_v8_5_bg_shots.json     probe_ids=['01']

用法： python3 tools/v8_5_build_hook_patch.py
"""
from __future__ import annotations
import importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'templates' / 'fengyunjue_v8_4_39s_shots.json'
OUT = ROOT / 'output' / 'v8_5_hook_probe'

spec = importlib.util.spec_from_file_location('v83', ROOT / 'tools' / 'v8_3_build_ref2va.py')
v83 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v83)
lint = v83.v6c.lint

# ---- HOOK：把 rerun_hint 落成可生成的一次性动作（单变量：钩子冲突源 / 情绪爆发 / 结尾留白）
HOOK_PATCH = {
    '01': [
        ('In a frontal medium close shot the crimson-and-black heroine lifts her eyes '
         'from the ground to the lens in one slow movement, her black mantle and one '
         'loose strand of hair lifting in a single gust, a thin wisp of mist crossing '
         'the lower frame while lantern bokeh drifts behind her; her shoulders stay '
         'square and her chin stays level.',
         'In a frontal medium close shot the crimson-and-black heroine lifts her eyes '
         'from the ground toward someone off frame in one slow movement, her black '
         'mantle and one loose strand of hair lifting in a single gust, a thin wisp of '
         'mist crossing the lower frame while lantern bokeh drifts behind her and one '
         'dark figure passes across the far street in the opening moment; her shoulders '
         'stay square and her chin stays level.'),
    ],
    '29': [
        ('The dark-clothed swordsman glares into the lens, one gust throwing loose hair '
         'across his forehead, his eyes narrowing and the brow furrow deepening.',
         'The dark-clothed swordsman glares into the lens, one clenched fist driving once '
         'toward the lens and stopping there as a single gust throws loose hair and his '
         'sleeve hem outward, his eyes narrowing and the brow furrow deepening before '
         'everything holds still.'),
    ],
    '30': [
        ('A flash close-up of two hands: one grips a sword hilt and turns the wrist, the '
         'other lifts a flute to the light, a second figure blurred beside them, warm '
         'gold light running along metal and fabric.',
         'A flash close-up of two hands: one grips a sword hilt and turns the wrist, the '
         'other lifts a flute to the light, a second figure blurred beside them, warm '
         'gold light running along metal and fabric, then both hands slide out of frame '
         'leaving the warm gold light on empty air for the closing beat.'),
    ],
}

# ---- BG：01 的独立第二变体，灯笼虚化光斑正向替代（07/16 已验证方法）
BG_PATCH = {
    '01': [
        ('a thin wisp of mist crossing the lower frame while lantern bokeh drifts behind '
         'her;',
         'a thin wisp of mist crossing the lower frame while a smooth warm haze drifts '
         'behind her;'),
        ('Warm out-of-focus lantern rows line a night street behind her, cold mist '
         'drifting low across the paving.',
         'A smooth even wash of warm gold light lies on the night street behind her, '
         'cold mist drifting low across the paving.'),
    ],
}

PROBE_IDS = sorted(HOOK_PATCH)
NEGATION = ('no lantern', 'no bokeh', 'without', 'never', 'do not', 'avoid')


def apply_patch(text, sid, table):
    """精确替换；每段 old 在该镜提示词中必须恰好命中一次。"""
    audit = []
    for i, (old, new) in enumerate(table):
        n = text.count(old)
        if n != 1:
            raise ValueError(f'{sid} patch#{i}: 期望 1 处命中，实际 {n} 处')
        # 新增文本不得引入否定词（固定尾句原有的 no ... 不计入）
        bad = [w for w in NEGATION if w in new.lower()]
        if bad:
            raise ValueError(f'{sid} patch#{i}: 新增文本含否定词 {bad}')
        text = text.replace(old, new)
        audit.append((len(old), len(new)))
    return text, audit


def build(table, probe_ids, title, mechanism):
    data = json.loads(SRC.read_text(encoding='utf-8'))
    before = {s['id']: s['h3_prompt'] for s in data['shots']}
    audit, fails = [], []
    for s in data['shots']:
        if s['id'] not in table:
            continue
        new, changes = apply_patch(s['h3_prompt'], s['id'], table[s['id']])
        if s['flow']['mode'] != 'REF2VA':
            fails.append((s['id'], '探针镜必须是 REF2VA'))
        s['h3_prompt'] = new
        audit.append((s['id'], len(before[s['id']]), len(new), changes))
        rc, log = lint(new, s['h3_mode'], s['flow']['duration'], 'v85_' + s['id'])
        if rc:
            fails.append((s['id'], 'lint: ' + log.strip()[:400]))
        if 'large amplitude' in new or 'handheld' in new.lower():
            fails.append((s['id'], '不得带入已证无效的 large/handheld 升级'))
    # 未改动的镜必须逐字不变
    touched = {a[0] for a in audit}
    for s in data['shots']:
        if s['id'] not in touched and s['h3_prompt'] != before[s['id']]:
            fails.append(('untouched', f"未改动镜 {s['id']} 出现漂移"))
    # BG 变体不得残留触发词（只查画面描述段；overall_soundscape 的
    # "paper lantern shades rustle" 是声音层且 A/B 逐字一致，不召唤视觉光斑）
    if table is BG_PATCH:
        p = next(s['h3_prompt'] for s in data['shots'] if s['id'] == '01')
        visual = p.split('detailed_description:')[-1].split('overall_soundscape:')[0]
        bad = [w for w in ('lantern', 'bokeh', 'out of focus') if w in visual.lower()]
        if bad:
            fails.append(('01', f'画面描述段仍含触发词 {bad}'))
    data['title'] = title
    data['mechanism'] = mechanism
    data['probe_ids'] = probe_ids
    data['patch_audit'] = [dict(id=a, chars_before=b, chars_after=c,
                                segments=[dict(before=x, after=y) for x, y in d])
                           for a, b, c, d in audit]
    return data, audit, fails


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fails_all = []
    for name, table, ids, title, mech in (
        ('fengyunjue_v8_5_hook_shots.json', HOOK_PATCH, PROBE_IDS,
         '风云决·群侠 V8.5 钩子探针（01/29/30 单变量 A/B）',
         'V8.4 main template + 3-shot single-variable hook patch; seed_base 11000; '
         'A = FYJ83 source clips; no large/handheld amplitude upgrade'),
        ('fengyunjue_v8_5_bg_shots.json', BG_PATCH, ['01'],
         '风云决·群侠 V8.5 开场镜光斑正向替代探针（01bg 单变量 A/B）',
         'V8.4 main template + 1-shot positive-rewrite background patch on shot 01; '
         'independent second B variant, seed_base 11000, A = FYJ83_01'),
    ):
        data, audit, fails = build(table, ids, title, mech)
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                encoding='utf-8')
        print(f'=== {name} ===  探针镜 {ids}')
        for sid, a, b, changes in audit:
            print(f'  {sid}: {a} -> {b} chars, {len(changes)} 段替换')
        print('  lint/漂移/触发词失败:', len(fails))
        for sid, log in fails:
            print('   ---', sid, log)
        fails_all += [(name, *f) for f in fails]
    print('产出目录', OUT)
    return 1 if fails_all else 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
