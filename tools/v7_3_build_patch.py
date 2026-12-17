#!/usr/bin/env python3
"""V7.3 · 7 镜局部精修：只重生成 V7.2 全量复核里未对上原片的镜。

依据 docs/风云决-V7.2-39s验证片全量复核.md 第 5 节遗留项：
  07/29 黑衣散发男侠被生成成蓝衣男；09 白衣女侧脸变成浅色模糊物；
  15/16 华丽红金女被生成成双辫少女；18 白衣扬袖变成蓝衣人持物；
  30 持剑/持笛手部闪切变成白衣袖影。

其余 23 镜完全沿用 V7.2（FYJ7T），不重跑、不换 seed、不动画风宪法。
只在这 7 镜强化造型文字身份证 + 专用负面句，保持同一套柔光宪法与接续锚。

产出 templates/fengyunjue_v7_3_patch_shots.json（7 镜）
"""
from __future__ import annotations
import importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

v6c = load('v6c', 'v6_h3_compile.py')
p72 = load('p72', 'v7_2_build_probe.py')

PATCH_IDS = ['07', '09', '15', '16', '18', '29', '30']

CORE = {
 '07': 'A dark-robed swordsman with high-bound black hair and an embroidered dark collar lifts his eyes in a tight close-up, loose black hair strands across his forehead, a blurred foreground object masking one side of the frame and warm light on his face',
 '09': 'A white-robed swordswoman with a silver hairpin turns her cheek in a soft profile close-up, blurred blossom branches and gauze softening the foreground, warm-white glow on her skin, her face clearly readable',
 '15': 'A crimson-and-gold robed lady with dangling step-ornaments, beaded earrings and an elaborate gold hairpiece emerges from a blurred foreground into a frontal close-up, warm amber light on her face',
 '16': 'The same crimson-and-gold robed lady in a tighter close-up, bead tassels and dangling step-ornaments swaying beside her cheek as her eyes shift slightly, warm gold bokeh behind',
 '18': 'The white-robed swordswoman sweeps a wide white sleeve upward in one continuous billowing arc beside a round bronze mirror and onlookers, cool blue light, the white fabric clearly readable mid-motion',
 '29': 'The same dark-robed swordsman with high-bound black hair glares into the lens in a close-up, loose hair strands flying across his face, warm gold backlight making a bright rim on dark fabric',
 '30': 'An extreme close-up of hands only: one hand gripping a sword hilt with a metal guard, the other holding a bamboo flute beside a second figure, warm gold light on metal and fabric, a 0.2-second flash cut',
}
EXTRA_NEG = {
 '07': 'No blue-grey robe, no smooth center-parted hair, no pale blue costume.',
 '09': 'No empty fabric blur, no object-only frame, no faceless close-up.',
 '15': 'No twin buns, no pale green-white robe, no girlish plain costume.',
 '16': 'No twin buns, no pale green-white robe, no girlish plain costume.',
 '18': 'No seated figure, no blue-grey robe, no static portrait.',
 '29': 'No blue-grey robe, no smooth center-parted hair, no pale blue costume.',
 '30': 'No face, no full figure, no wide sleeve only, no empty bokeh.',
}

def main():
    src = {s['id']: s for s in p72.S}
    shots = []
    for cid in PATCH_IDS:
        s = dict(src[cid]); s['en'] = CORE[cid]
        d = p72.compile_one(s)
        # 专用负面句追加到 integrated_multimodal_description 末尾（自然句，非 SD 式 negative:）
        p = d['h3_prompt']
        head, rest = p.split('\n\n', 1)
        head += ' ' + EXTRA_NEG[cid]
        d['h3_prompt'] = head + '\n\n' + rest
        shots.append(d)
    assert len(shots) == 7
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v73_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    out = dict(title='风云决 V7.3 7 镜局部精修（造型身份证强化）',
               source='2026-12-17 V7.2 全量复核第 5 节',
               aspect='16:9 / 1344x768 / 768p H3', shot_count=7,
               check_passed=not fails, patch_ids=PATCH_IDS, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_3_patch_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('I2VA', sum(1 for s in shots if s['h3_mode'] == 'i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode'] == 't2va'),
          'first_image_set', sum(1 for s in shots if s['flow']['first_image']))
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
