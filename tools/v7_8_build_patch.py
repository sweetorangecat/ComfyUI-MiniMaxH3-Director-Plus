#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V7.8 · 按原片设计法则做的定点补丁（角色锚 / 宪法瘦身 / 一次性动作 / 正面枚举画面）。

依据：docs/风云决-原片设计法则解析与V7.8对照.md

与 V7.5/V7.6 的机制差别：
  1. 角色锚：4 个造型各给「发式 + 服色 + 兵器/道具 + 脸部特征」唯一三件套，
     写成同一句逐镜重复注入正文，替换空泛的 IDENTITY（旧版角色名从未进提示词）。
  2. 宪法瘦身：删掉全片强制 "a blurred foreground element framing one side"，
     改由镜头按镜指定；负面句按正文裁剪，只留 1-2 条相关否定。
  3. 动作一次性：sweep / arc / turn / spin 一律改「主体 + 部位/兵器 + 方向 +
     接触点 + 环境回应」，并写明端点。
  4. 正面枚举画面内容：对易被 H3 补主体的镜，先写「画面里只有什么」，再写否定。

产出 templates/fengyunjue_v7_8_patch_shots.json
"""
from __future__ import annotations
import importlib.util, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

v6c = load('v6c', 'v6_h3_compile.py')
p72 = load('p72', 'v7_2_build_probe.py')
v71 = load('v71', 'v7_1_build_39s.py')
v75 = load('v75', 'v7_5_build_120s.py')

# ---------- 4 个造型：唯一视觉锚，逐镜同一句重复 ----------
CAST = {
 'red':  ('The same red-and-black heroine throughout the film: a young woman in '
          'embroidered crimson robes under a black mantle, dark hair pinned high with '
          'a floral forehead ornament and dangling pearl hairpins, a straight slender '
          'sword at her hip, clear full face with steady eyes'),
 'white':('The same white-sleeved swordswoman throughout the film: a young woman in '
          'plain wide-sleeved white robes with a single silver hairpin, long black hair '
          'loosely tied, a thin straight sword, cool detached expression and clear full face'),
 'black':('The same dark-clothed swordsman throughout the film: a young man with '
          'loose black hair and high-bound topknot in dark fitted clothes with an '
          'embroidered collar, a long sword, sharp brows and an intense clear full face'),
 'taoist':('The same white-haired Taoist grandmaster throughout the film: an elder '
           'with long white hair and beard in black-and-white wide robes, a horse-tail '
           'whisk in hand, bronze incense burner nearby, calm clear full face'),
}

# ---------- 定点镜 ----------
# id: (源, 造型, CORE, 专用否定, LINK 锚句, 是否保留强制虚化前景)
PATCH = {
 '13': ('30', 'red',
   'In three-quarter profile, a young archeress in dark leather-and-cloth armour '
   'draws a curved longbow toward the pale blue sky: one hand grips the upright bow '
   'stave while the other pulls the string back to her cheek, the nocked arrow aimed '
   'high and stopping there; battle banners and a dense crowd of soldiers fill the '
   'ground, a hawk crossing the sky, the bow direction carrying over from the sword '
   'held across the face in the previous shot',
   'No spear, no lance, no long pole held like a bow, no bow-spear hybrid, '
   'no view from directly behind the archer, no second archer in the film',
   'The gaze and weapon direction match those of the previous shot.', False),

 '46': ('60', None,
   'Only a paper lantern, its woven shade, one candle flame, a dark timber beam and '
   'a blurred row of unlit lanterns are in the frame; a gust of air pushes the flame '
   'down to a single golden thread and it goes out, leaving one bright ring on the '
   'paper shade before the shadow closes in; static macro extreme close-up',
   'The frame contains no person, no face, no hand holding a glowing orb, '
   'no magic light sphere, no energy effect, no CG glow, no 3D rendered object',
   'This shot is a clean visual breath that separates two blocks of action.', False),

 '55': ('60', None,
   'Only a taut bowstring, one set of knuckles, part of a curved bow stave, a speck '
   'of dust shaken off the string and blurred banner cloth behind are in the frame; '
   'the string is pulled to full tension in one line and stops there, cool blue dawn '
   'light from one side with one narrow highlight on the string and fingernail; '
   'static macro extreme close-up',
   'The frame contains no visible face, no head, no torso, no full figure, '
   'no archer seen in profile or from behind, no second person, no drawing-a-bow '
   'medium shot, no 3D rendered object',
   'The motion direction continues directly from the previous shot.', False),

 '56': ('60', 'black',
   'A broad-shouldered warrior in fur-trimmed dark robes stands in a morning drill '
   'ground and drives one palm straight forward at chest height, palm flat and '
   'facing out, the arm stopping fully extended; the force bends a whole row of '
   'banners backward in the same direction at once and lifts one sheet of dust off '
   'the ground, low dawn side-backlight turning the dust into a bright haze',
   'No spinning, no twirling, no pirouette, no full-body turn, no whirling cloak, '
   'no swinging a long pole or staff, no repeated circular sleeve-swinging',
   'The motion direction continues directly from the previous shot.', False),

 '57': ('60', None,
   'Five wuxia figures stand shoulder to shoulder facing camera on a city-gate stair, '
   'each in a clearly different robe color, hairstyle and weapon, their poses '
   'individually different and all standing still; banner-bearing guards and a '
   'denser crowd of individually different onlookers behind them; warm dawn light '
   'raking from the side against cool blue-grey brick',
   'No duplicated identical faces, no mannequin-like crowd, no glowing rim outline, '
   'no symmetrical row of identical figures, no CG or 3D rendered figure',
   'The gaze and weapon direction match those of the previous shot.', False),

 '66': ('60', 'taoist',
   'One solitary white-robed figure stands on a roof corner at the left of the frame '
   'and a hawk perches on the eave at the right, the two facing each other across a '
   'slowly rolling sea of clouds; layered ridgelines and cold white sky behind, '
   'cold white dawn light on the cloud tops, the figure and the hawk both sharply '
   'readable and completely still',
   'No long pole or staff, no sleeve swung across the frame, no spinning, '
   'no figure striding or leaping, no missing hawk',
   'This shot is a clean visual breath that separates two blocks of action.', True),

 '90': ('60', None,
   'Eight wuxia figures in clearly different robe colors and hairstyles walk away '
   'from camera down a long lantern-lit night street at slightly different paces and '
   'spacing, a few turning their heads to one another, growing smaller while the '
   'camera stays still; tiled eaves and receding depth, the far end of the street '
   'warm and bright, the composition slightly off-centre',
   'No duplicated identical silhouettes, no glowing rim outline, no strict '
   'symmetrical row, no mannequin-like crowd, no CG or 3D rendered figure',
   'The gaze and weapon direction match those of the previous shot.', False),
}

# 角色亮相镜：验证锚表是否真的让同一张脸复现
APPEAR = {
 '37': ('60', 'white'), '39': ('60', 'taoist'), '47': ('60', 'taoist'),
 '68': ('60', 'black'), '32': ('60', 'red'),
}

STYLE_SLIM = ('Live-action wuxia photographed on 35mm film with fine grain and gentle '
              'halation, soft high-key glow, hazy mist and dust, shallow depth of field, '
              'delicate naturalistic film palette, real fabric weight and visible '
              'embroidery, slightly uneven location-shot framing')
FG = ('; a blurred foreground element frames one side of the frame' )
TAIL_SLIM = ('The frame keeps layered foreground, midground and background depth with '
             'open bright midtones, legible shadow detail and one genuinely bright '
             'highlight source')
NEG_BASE = ('No crushed black shadows, no murky underexposure, no garish saturated '
            'reds, no oversaturated teal-orange grading, no game CG, no anime, '
            'no ink-wash painting, no plastic AI skin, no symmetrical concept-art '
            'composition, no text, no subtitle and no watermark anywhere in the frame')

def source_shots(src):
    if src == '30':
        d = json.loads((ROOT / 'templates/fengyunjue_v7_2_39s_shots.json').read_text(encoding='utf-8'))
        v77 = json.loads((ROOT / 'templates/fengyunjue_v7_7_patch_shots.json').read_text(encoding='utf-8'))
        m = {s['id']: s for s in d['shots']}
        m.update({s['id']: s for s in v77['shots']})
        return m
    d = json.loads((ROOT / 'templates/fengyunjue_v7_5_120s_shots.json').read_text(encoding='utf-8'))
    return {s['id']: s for s in d['shots']}

def build(sid, spec, src_map, core=None, extra_neg=None, link=None, keep_fg=False, cast=None):
    s = dict(src_map[sid])
    core = core or s['en_core'].strip().rstrip('.')
    cast = cast if cast is not None else None
    style = STYLE_SLIM + (FG if keep_fg else '')
    anchor = CAST[cast] if cast else ''
    neg = NEG_BASE.rstrip('.') + '. ' + (extra_neg or '')
    desc = (f"[Shot 1] {style}. {link or 'The gaze and weapon direction match those of the previous shot.'}"
            f" {core}. {anchor} {v6c.camera_natural(s.get('camera') or '', s['kind'])} {TAIL_SLIM}. {neg}")
    prompt = (f'integrated_multimodal_description: {desc}\n\n'
              f'overall_soundscape: {s["soundscape"]}\n\n'
              f'non_diegetic_music: {s["non_diegetic_music"]}')
    s['h3_prompt'] = prompt
    s['en_core'] = core
    s['cast_anchor'] = cast or ''
    return s

def main():
    m30, m60 = source_shots('30'), source_shots('60')
    shots = []
    for sid, (src, cast, core, neg, link, fg) in PATCH.items():
        shots.append(build(sid, None, m30 if src == '30' else m60,
                           core=core, extra_neg=neg, link=link, keep_fg=fg, cast=cast))
    # 亮相镜：只注入角色锚，正文与负面句沿用，但去掉强制虚化前景
    for sid, (src, cast) in APPEAR.items():
        m = m60 if src == '60' else m30
        s = dict(m[sid])
        desc = s['h3_prompt'].split('overall_soundscape:')[0].replace(
            'integrated_multimodal_description: ', '').strip()
        desc = desc.replace(', shallow depth of field with a blurred foreground element framing one side',
                            ', shallow depth of field')
        # 在核心正文后插入锚句：接续锚句之后、相机描述之前
        desc = desc.replace(' The camera ', f' {CAST[cast]}. The camera ', 1) if ' The camera ' in desc \
               else desc + ' ' + CAST[cast] + '.'
        # 负面句按正文裁剪：去掉 PURITY_NEG / NO_LANTERN_NEG 等堆叠加持
        desc = re.split(r' No crushed black shadows,', desc)[0] + '. ' + NEG_BASE
        s['h3_prompt'] = ('integrated_multimodal_description: ' + desc + '\n\n'
                          f'overall_soundscape: {s["soundscape"]}\n\n'
                          f'non_diegetic_music: {s["non_diegetic_music"]}')
        s['cast_anchor'] = cast
        shots.append(s)

    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v78_' + s['id'])
        if rc: fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails: print('FAIL', f)
    print('角色锚注入:', [s['id'] for s in shots if s.get('cast_anchor')])
    print('保留虚化前景:', [s['id'] for s in shots if 'blurred foreground element frames' in s['h3_prompt']])
    print('PURITY_NEG 残留:', [s['id'] for s in shots if 'No person jumping into' in s['h3_prompt']])
    out = dict(title='风云决 V7.8 定点补丁（角色锚/宪法瘦身/一次性动作/正面枚举）',
               source='docs/风云决-原片设计法则解析与V7.8对照.md',
               aspect='16:9 / 1344x768 / 768p H3', shot_count=len(shots),
               check_passed=not fails, patch_ids=sorted(PATCH),
               appear_ids=sorted(APPEAR), cast_anchors=CAST, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_8_patch_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
