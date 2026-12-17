#!/usr/bin/env python3
"""V7.5 · 120s 全片扩量：后 60 镜（31–90）按 V7.4 语法重编译。

前 30 镜完全复用 V7.4 最终 39s 验证片（22×FYJ7T + 3×FYJ7U + 4×FYJ7V），不重跑。
后 60 镜沿用 templates/fengyunjue_v6_120s_shots.json 的剧作层（场景/角色/动作/运镜/切点），
但提示词层按 V7.4 验证过的语法重写：
  - STYLE72 柔光宪法（无重复句号）、接续锚前置、零首帧 T2VA
  - 角色约束不再写死景别（V7.4 根因：特写镜与「不要脸部特写」冲突），
    改为只写「服色块 / 发饰 / 兵器与本片前次出现一致」
  - 灯笼降为配色词：正文没写 lantern 的镜一律加 NO_LANTERN_NEG
  - combat/动作镜加 ACTION_NEG，但特写/极特写镜不加（避免二次冲突）
  - 61/63/66 三个高调镜沿用 V6 的 HIGH_KEY_NOTE
  - 90 镜切点表：前 30 用 V7 原片实测 dur，31–90 用 V6 剧作 dur，累计重算

产出：
  templates/fengyunjue_v7_5_120s_shots.json（60 镜）
  templates/fengyunjue_v7_5_probe_shots.json（4 镜探针：31/34/45/61）
  templates/fengyunjue_v7_5_120s_cuts.json（90 镜切点）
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

V6 = json.loads((ROOT / 'templates' / 'fengyunjue_v6_120s_shots.json').read_text(encoding='utf-8'))['shots']
V7CUTS = json.loads((ROOT / 'templates' / 'fengyunjue_v7_39s_cuts.json').read_text(encoding='utf-8'))
if isinstance(V7CUTS, dict):
    V7CUTS = V7CUTS.get('cuts', V7CUTS.get('shots'))

CLOSEUP = {'极特写', '特写', '近景'}
COMBAT_KW = ('剑', '刀', '棍', '掌', '拳', '踢', '跃', '翻', '击中', '劈', '斩',
             '刺', '扫', '招', '打斗', '交手', '旋身', '腾空', '气浪', '水柱')

def is_combat(s):
    return any(k in s['action'] or k in s['en_core'] for k in COMBAT_KW)

def pseudo_link(s, prev):
    if s['kind'] in ('转场', '空镜'):
        return '气口'
    if prev and s['role'] != 'none' and s['role'] == prev['role']:
        return '同人连切'
    if prev and s['palette'] == prev['palette']:
        return '同色块'
    if is_combat(s):
        return '动作接续'
    return '视线接续'

IDENTITY = ('The costume color block, hair ornament and weapon of this figure stay '
            'consistent with its previous appearance in the film.')

# 用户验收反馈（2026-12-17）的动作层净化：四类病不许带进 120s 扩量
#  1 有人直接跳/落进水里（无主体剑气击水被 H3 补成人体入水）
#  2 反复转圈（spin / 醉步旋身母题）
#  3 CG/3D 描边人、复制脸群像
#  4 拿长枪做弯弓（自造兵器 bow-spear）
PURITY_NEG = ('No person jumping into, falling into or standing in water, no figure inside '
              'a water column or spray, no spinning or twirling of the whole body, no '
              'pirouette, no repeated circular sleeve-swinging, no CG or 3D rendered figure, '
              'no glowing rim outline on a face or costume, no duplicated identical faces in '
              'a crowd, no mannequin-like extras, no spear or long pole held in a bow-drawing '
              'pose, no mixing a bow with a spear, no invented hybrid weapon.')

# 剧作层里明确会致病的 3 处，改写成可执行身体动作（其余镜只靠 PURITY_NEG 兜底）
EN_FIX = {
 '52': 'A visible thin sword-qi light blade streaks in from the left edge across an empty '
       'bamboo path and slices off a whole row of bamboo leaves, the leaves hanging in the air '
       'for one instant; deep stalks behind; cold white daylight through the gaps with '
       'backlit leaf edges forming a line of highlights; static medium shot, foreground falling leaves',
 '81': 'The wandering swordsman in blue-green robes takes one long stagger-step forward and '
       'flips the sword tip up from lower left to upper right, knocking three hanging lanterns '
       'upward at once, passers-by visibly stepping aside; night street lined with lantern rows '
       'and alley depth; rows of lanterns as a broad warm highlight with cool blue night at '
       'the far end',
 '51': 'Seven or eight distinctly costumed wuxia figures cross a bamboo grove in different '
       'directions at normal walking speed, sleeves brushing the leaves; deep layered stalks '
       'behind; warm slanted light through the gaps as key against cool green shadow, '
       'scattered highlights on robe edges and leaf gaps; group medium shot',
}

def compile_one(s, prev):
    core = EN_FIX.get(s['id'], s['en_core']).strip().rstrip('.')
    style = p72.STYLE72.rstrip('.')
    neg = p72.NEG + ' ' + PURITY_NEG
    if 'lantern' not in core.lower():
        neg = neg + ' ' + v71.NO_LANTERN_NEG
    if is_combat(s) and s['kind'] not in CLOSEUP:
        neg = neg + ' ' + v71.ACTION_NEG
    cast = IDENTITY if s['role'] != 'none' else ''
    desc = (f"[Shot 1] {style}. {v71.link_anchor(pseudo_link(s, prev))}{core}. "
            f"{cast} {v6c.camera_natural(s['camera'], s['kind'])} {p72.TAIL} {neg}")
    if s['id'] in ('61', '63', '66'):
        desc += ' ' + v6c.HIGH_KEY_NOTE
    snd = v6c.soundscape(dict(action=s['action'], scene_head=s['scene_head']))
    prompt = (f'integrated_multimodal_description: {desc}\n\n'
              f'overall_soundscape: {snd}\n\n'
              f'non_diegetic_music: {v6c.NON_DIEGETIC}')
    flow = dict(
        mode='T2VA', duration=4,
        aspect_ratio='16:9', custom_width=16, custom_height=9,
        resolution_preset='768p H3', width=1344, height=768,
        community_lora_profile='combat' if is_combat(s) else 'continuity',
        performance_preset='质量优先二采样',
        voice_mode='none', target_dialogue='',
        timeline_data='{"version":1,"items":[]}',
        motion_smoothing='off', postprocess_mode='ai_upscale',
        first_image='', reference_images=[], seed=None,
    )
    return dict(id=s['id'], h3_mode='t2va', h3_prompt=prompt, flow=flow,
                soundscape=snd, non_diegetic_music=v6c.NON_DIEGETIC,
                role=s['role'], kind=s['kind'], link=pseudo_link(s, prev),
                action=s['action'], scene_head=s['scene_head'], en_core=core,
                t_in=s['t_in'], t_out=s['t_out'], dur=s['dur'])

def cuts_90():
    out = []
    acc = 0.0
    for i, s in enumerate(V6):
        d = V7CUTS[i]['dur'] if i < 30 else s['dur']
        t0 = round(acc, 3); acc = round(acc + d, 3)
        out.append(dict(id=s['id'], t_in=t0, t_out=acc, dur=round(d, 3),
                        scene=s['scene'], act=s['act'], kind=s['kind'],
                        role=s['role'], lyric=s.get('lyric', ''), card=s.get('card', '')))
    return out

def main():
    tail = V6[30:]
    assert len(tail) == 60 and tail[0]['id'] == '31' and tail[-1]['id'] == '90'
    shots = [compile_one(s, tail[i-1] if i else None) for i, s in enumerate(tail)]
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v75_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    cuts = cuts_90()
    print('CUTS', len(cuts), 'TOTAL', cuts[-1]['t_out'], 's',
          'FIRST30', cuts[29]['t_out'], 's')
    head = dict(title='风云决 V7.5 120s 全片扩量（后 60 镜，V7.4 语法）',
                source='2026-12-17 V7.4 最终 39s 验证片过线后扩量',
                aspect='16:9 / 1344x768 / 768p H3', shot_count=60,
                id_range='31-90', check_passed=not fails, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_5_120s_shots.json').write_text(
        json.dumps(head, ensure_ascii=False, indent=2), encoding='utf-8')
    PROBE = ['31', '34', '45', '51', '61']
    p = dict(head, title='风云决 V7.5 5 镜扩量探针（大全景/极特写/特写/群像combat/高调）',
             shot_count=5, probe_ids=PROBE,
             shots=[s for s in shots if s['id'] in PROBE])
    (ROOT / 'templates' / 'fengyunjue_v7_5_probe_shots.json').write_text(
        json.dumps(p, ensure_ascii=False, indent=2), encoding='utf-8')
    (ROOT / 'templates' / 'fengyunjue_v7_5_120s_cuts.json').write_text(
        json.dumps(dict(title='风云决 V7.5 120s 90 镜切点表',
                        total=round(cuts[-1]['t_out'], 3), shot_count=90,
                        cuts=cuts), ensure_ascii=False, indent=2), encoding='utf-8')
    print('I2VA', sum(1 for s in shots if s['h3_mode'] == 'i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode'] == 't2va'),
          'combat', sum(1 for s in shots if s['flow']['community_lora_profile'] == 'combat'),
          'first_image_set', sum(1 for s in shots if s['flow']['first_image']))
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
