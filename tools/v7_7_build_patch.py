#!/usr/bin/env python3
"""V7.7 · 3 镜动作层收口补丁（06 水中央人影 / 13 拉弓姿势 / 21 白背景与灯笼消失）。

V7.6 逐帧复核结论（原片 / V7.4 / V7.6 三行 × 每镜 4 帧）：
  17 ✅ CG 群像消失，真实皮肉 + 两三个姿态各异的虚化路人，不再有发光描边和复制脸
  21 ✅ 转圈消失，改为前跨一步 + 肩半转 + 直劈端点
  06 ⚠️ 「跳河动作」消失，但水中央仍站一个持光刃的白衣人；两股水柱而非单股
  13 ⚠️ 贯穿画面的长杆混合兵器没了，但「双手举杆」不是拉弓，且写成背影偏离原片侧脸拉弓

根因（与 V7.4 的 cast_hint 冲突同类）：宪法负面句与镜头正文打架、以及同一句里
堆叠了过多以 person 为主语的否定，反而把「人」这个概念反复激活：
  1. v7_6_build_patch.py 无差别给 06/13/21 加了 NO_LANTERN_NEG，
     而 21 的正文写 "beside a hanging lantern"、"warm orange and teal night light"，
     灯笼被硬禁掉 → 夜街消失，只剩 STYLE72 的 pale daylight mist 高调白背景（实测 L184）。
     对齐 v7_5 已验证的写法：只在正文不含 lantern 时才加 NO_LANTERN_NEG。
  2. 06 同时叠了 core 内否定 + EXTRA_NEG + PURITY_NEG + ACTION_NEG 四重
     "No person jumping into / falling into / standing in / no motionless standing figure"，
     等于四次提醒模型画面里该有个人；改为「正面枚举画面里只有什么 + 一句明确否定」，
     并对该镜省略 PURITY_NEG / ACTION_NEG。
  3. 13 的 "Seen from behind" 偏离原片勘验（第 13 镜是女子三分之二侧脸拉弓、
     弦到脸颊、背景战阵旗幡苍鹰），按原片改写，同时保留禁长枪/弓枪混合。

同 seed 9006/9013/9021，其余 27 镜不重跑，可直接逐帧 A/B。
产出 templates/fengyunjue_v7_7_patch_shots.json（3 镜）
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
v71 = load('v71', 'v7_1_build_39s.py')
v75 = load('v75', 'v7_5_build_120s.py')

PATCH_IDS = ['06', '13', '21']

CORE = {
 '06': ('Only still water, a blurred pine branch in the foreground, a stone water basin '
        'and upward spray are in the frame; a visible thin sword-qi light blade streaks in '
        'from the left edge and strikes the water in the middle ground, throwing up one '
        'single tall white column of spray and droplets with a clean ring of ripples '
        'spreading outward; bright daylight haloing the water'),
 '13': ('In three-quarter profile, a young archeress in dark leather-and-cloth armour '
        'draws a curved longbow toward the pale blue sky: one hand grips the upright bow '
        'stave while the other pulls the string back to her cheek, the nocked arrow aimed '
        'high; battle banners and a dense crowd of soldiers fill the ground, a hawk '
        'crossing the sky'),
 '21': ('On a night street lined with rows of warm orange paper lanterns, the dark-robed '
        'young swordsman takes one long step forward with a half-turn of the shoulder and '
        'drives the clearly visible long sword from lower left to upper right in one '
        'straight diagonal slash, the blade tip stopping at a clear endpoint beside a '
        'hanging lantern; warm lantern light catching the moving steel against cool teal '
        'night shadows'),
}

EXTRA_NEG = {
 '06': ('The frame contains no person at any point, no human silhouette or reflection, '
        'no figure inside the spray or water column, and no second water column.'),
 '13': ('No spear, no lance, no long pole held like a bow, no bow-spear hybrid, '
        'no arrow held in place of a sword, no mixing bow-drawing with a thrusting '
        'pole weapon, no view from directly behind the archer.'),
 '21': ('No spinning, no twirling, no pirouette, no full-body turn, no circling the '
        'sword around the body, no repeated circular sleeve-swinging, no dance-like '
        'pose, no washed-out white daylight background.'),
}

def compile_one(s: dict) -> dict:
    core = CORE[s['id']].rstrip('.')
    style = p72.STYLE72.rstrip('.')
    # 与 v7_5 已验证写法一致：正文含 lantern 的镜不加 NO_LANTERN_NEG
    neg = p72.NEG
    if s['id'] != '06':          # 06 用精简负面，避免多重 person 否定
        neg += ' ' + v75.PURITY_NEG
    neg += ' ' + EXTRA_NEG[s['id']]
    if 'lantern' not in core.lower():
        neg += ' ' + v71.NO_LANTERN_NEG
    if s['id'] in p72.COM and s['id'] != '06':
        neg += ' ' + v71.ACTION_NEG
    cast = v75.IDENTITY if s['role'] else ''
    desc = (f"[Shot 1] {style}. {v71.link_anchor(s['link'])}{core}. "
            f"{cast} {v6c.camera_natural(s['camera'], s['kind'])} {p72.TAIL} {neg}")
    if s['id'] in p72.HIGH_KEY_IDS:
        desc += ' ' + p72.HIGH_KEY_NOTE
    snd = v6c.soundscape(dict(action=s['action'], scene_head=s['scene_head']))
    prompt = (f'integrated_multimodal_description: {desc}\n\n'
              f'overall_soundscape: {snd}\n\n'
              f'non_diegetic_music: {v6c.NON_DIEGETIC}')
    flow = dict(
        mode='T2VA', duration=4,
        aspect_ratio='16:9', custom_width=16, custom_height=9,
        resolution_preset='768p H3', width=1344, height=768,
        community_lora_profile='combat' if s['id'] in p72.COM else 'continuity',
        performance_preset='质量优先二采样',
        voice_mode='none', target_dialogue='',
        timeline_data='{"version":1,"items":[]}',
        motion_smoothing='off', postprocess_mode='ai_upscale',
        first_image='', reference_images=[], seed=None,
    )
    return dict(id=s['id'], h3_mode='t2va', h3_prompt=prompt, flow=flow,
                soundscape=snd, non_diegetic_music=v6c.NON_DIEGETIC,
                role=s['role'], kind=s['kind'], link=s['link'],
                action=s['action'], scene_head=s['scene_head'], en_core=core,
                t_in=s['t'], t_out=round(s['t'] + s['dur'], 2), dur=s['dur'])

def main():
    src = {s['id']: s for s in p72.S}
    shots = [compile_one(src[i]) for i in PATCH_IDS]
    assert len(shots) == 3
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v77_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    print('NO_LANTERN_NEG 命中', [s['id'] for s in shots
                              if 'No paper lanterns' in s['h3_prompt']])
    print('PURITY_NEG 命中', [s['id'] for s in shots
                          if 'No person jumping into' in s['h3_prompt']])
    out = dict(title='风云决 V7.7 3 镜动作层收口补丁（水中央人影/拉弓姿势/白背景）',
               source='2026-12-17 V7.6 三行逐帧复核 + 宪法负面句冲突诊断',
               aspect='16:9 / 1344x768 / 768p H3', shot_count=3,
               check_passed=not fails, patch_ids=PATCH_IDS, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_7_patch_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
