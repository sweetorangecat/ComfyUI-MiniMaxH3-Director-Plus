#!/usr/bin/env python3
"""V7.6 · 4 镜动作层定点补丁（用户验收反馈：跳河 / 转圈 / 3D 人 / 长枪弯弓）。

2026-12-17 用户看片后指出四个「物理不可信」问题。逐 0.5s 抽帧定位：

  跳河    → 镜 06（8.1–10.1s）：提示词写 "an unseen sword strike hits the water"，
            无主体事件被 H3 补成白衣人入水/水柱中央人影（8.5–10.0s 实测）。
  长枪弯弓 → 镜 13（16.1–17.5s）：中文 "持弓枪瞄准" 硬翻成不存在的 "long bow-spear"，
            原片勘验实为「持弓者 / 桅杆远景人影」，H3 只能把长杆演成拉弓（16.2–17.4s 实测）。
  3D 人   → 镜 17（20.3–22.3s）：蓝调夜市群像出 CG 描边、复制脸、塑料肤（20.5–22.0s 实测）。
  转圈    → 镜 21（27.1–28.6s）："spins into a long-sword opening stance ... drawing one clean arc"
            被演成全身转圈；叠加全片 7 处 sweep/arc 与 120s 剧作层「醉步旋身」三次的母题。

修法：把抽象意象词换成「谁 + 什么兵器/身体部位 + 朝哪 + 碰到什么 + 环境怎么回应」，
并给这 4 镜各加专用负面句 + 全片动作净化负面句（与 v7_5 PURITY_NEG 同源）。
其余 26 镜不重跑，同 seed 9006/9013/9017/9021 便于逐镜 A/B。

产出 templates/fengyunjue_v7_6_patch_shots.json（4 镜）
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

PATCH_IDS = ['06', '13', '17', '21']

CORE = {
 '06': ('A pine branch occludes the blurred foreground; a visible thin sword-qi light blade '
        'streaks in from the left edge and strikes the still water in the middle ground, '
        'throwing up a single tall white column of spray and droplets with a clean ring of '
        'ripples spreading outward; bright daylight haloing the water, no human body anywhere '
        'in the frame'),
 '13': ('Seen from behind, a blue-grey robed archer draws a longbow toward the pale blue sky: '
        'one hand holds the bow stave upright while the other pulls the string back to his '
        'cheek, the arrow nocked and aimed high; battle banners and a dense crowd of soldiers '
        'fill the ground, a hawk crossing the pale blue sky'),
 '17': ('One twin-bun young heroine in pale green-white robes turns her head to smile back at '
        'the camera in a blue-toned night market, her face and buns sharply in focus; genuine '
        'street passers-by carrying paper lanterns blur softly far behind her, only two or '
        'three of them, each in different clothes and poses'),
 '21': ('The dark-robed swordsman takes one long step forward with a half-turn of the shoulder '
        'and drives the long sword up from lower left to upper right in one straight diagonal '
        'slash, the blade tip stopping at a clear endpoint beside a hanging lantern; warm '
        'orange and teal night light on the moving blade'),
}

EXTRA_NEG = {
 '06': ('No person jumping into, falling into, standing in or silhouetted inside the water, '
        'no figure inside the spray or water column, no swimmer, no reflection of a person, '
        'no unseen strike with an unexplained cause.'),
 '13': ('No spear, no lance, no long pole held like a bow, no bow-spear hybrid, no arrow '
        'held in place of a sword, no mixing bow-drawing with a thrusting pole weapon.'),
 '17': ('No CG or 3D rendered figure, no glowing rim outline on a face or costume, no '
        'duplicated identical faces, no mannequin-like crowd, no plastic AI skin, no '
        'symmetrical row of identical women.'),
 '21': ('No spinning, no twirling, no pirouette, no full-body turn, no circling the sword '
        'around the body, no repeated circular sleeve-swinging, no dance-like pose.'),
}

def compile_one(s: dict) -> dict:
    core = CORE[s['id']].rstrip('.')
    style = p72.STYLE72.rstrip('.')
    neg = p72.NEG + ' ' + v75.PURITY_NEG + ' ' + EXTRA_NEG[s['id']]
    if s['id'] not in p72.WARM_LIGHT_IDS:
        neg = neg + ' ' + v71.NO_LANTERN_NEG
    if s['id'] in p72.COM:
        neg = neg + ' ' + v71.ACTION_NEG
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

def v7_HK_NOTE():
    return v71.HIGH_KEY_NOTE if hasattr(v71, 'HIGH_KEY_NOTE') else ''

def main():
    src = {s['id']: s for s in p72.S}
    shots = [compile_one(src[i]) for i in PATCH_IDS]
    assert len(shots) == 4
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v76_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    out = dict(title='风云决 V7.6 4 镜动作层定点补丁（跳河/转圈/3D人/长枪弯弓）',
               source='2026-12-17 用户逐秒看片反馈 + 0.5s 接触表定位',
               aspect='16:9 / 1344x768 / 768p H3', shot_count=4,
               check_passed=not fails, patch_ids=PATCH_IDS, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_6_patch_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('I2VA', sum(1 for s in shots if s['h3_mode'] == 'i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode'] == 't2va'),
          'first_image_set', sum(1 for s in shots if s['flow']['first_image']))
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
