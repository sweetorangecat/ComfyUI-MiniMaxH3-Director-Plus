#!/usr/bin/env python3
"""V7.2 · 6 镜探针：验证「零首帧全 T2VA + 统一柔光宪法」能否同时拿到画风统一与人物识别。

V7.1 复核结论（docs/风云决-V7.1-39s验证片逐镜复核.md）：
  8 张 V4 定妆首帧全是「暗调人像 + 成串暖灯笼」，I2VA 首帧压制文字，
  9 个 I2VA 镜与 21 个 T2VA 镜被撕成两套画风（亮度逐镜 std 36.21 vs 原片 25.28）。

本探针只改生成端素材与语法，不动 30 镜时间码、造型锚点、功法清单：
  1. 6 镜全部 T2VA，first_image 清空，彻底去掉灯笼定妆首帧。
  2. 统一柔光宪法升级：全片同一套柔光、禁成串灯笼、禁暗调青绿人像、禁同脸复用。
  3. 接续锚前置到描述主体（原 V7.1 只挂在提示词尾部）。
  4. 灯笼只作为配色词出现在原片确有暖灯的镜，其余镜负面句硬禁。

产出 templates/fengyunjue_v7_2_probe_shots.json（可被 build_fengyunjue_v7.py 组流）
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
v7 = load('v7', 'v7_build_39s.py')
v71 = load('v71', 'v7_1_build_39s.py')

S = v7.S
STYLE, TAIL, NEG = v7.STYLE, v7.TAIL, v7.NEG
ROLE_EN, COM = v7.ROLE_EN, v7.COM
HIGH_KEY_NOTE, DIALOGUE_BLOCK = v7.HIGH_KEY_NOTE, v7.DIALOGUE_BLOCK
CURTAIN_TAIL, CURTAIN_NEG = v71.CURTAIN_TAIL, v71.CURTAIN_NEG
SKY_BURST_NOTE, ACTION_NEG = v71.SKY_BURST_NOTE, v71.ACTION_NEG
NO_LANTERN_NEG, link_anchor = v71.NO_LANTERN_NEG, v71.link_anchor

PROBE_IDS = ['01', '02', '03', '06', '11', '14']
# 原片确有暖灯的镜（配色词而非母题），其余硬禁灯笼
WARM_LIGHT_IDS = {'01'}
HIGH_KEY_IDS = {'06', '14'}

STYLE72 = (STYLE + '. The entire film shares one identical soft high-key lighting scheme '
           'with pale daylight mist and blue-hour haze; warm lantern glow appears only as '
           'a minor color accent, never as a repeated backdrop, and no two cuts repeat the '
           'same face under identical portrait lighting.')

def cast_hint(role):
    if not role:
        return ''
    return (f'{ROLE_EN[role].capitalize()} is the only figure in frame, shown at full or '
            f'three-quarter body scale rather than a face close-up; the costume color block, '
            f'hair ornament and weapon read clearly at a distance as the identity cue. ')

def compile_one(s: dict) -> dict:
    core = s['en'].rstrip('.')
    tail = CURTAIN_TAIL if s['id'] == '11' else TAIL
    neg = NEG
    if s['id'] == '11':
        neg = neg + ' ' + CURTAIN_NEG
    if s['id'] not in WARM_LIGHT_IDS:
        neg = neg + ' ' + NO_LANTERN_NEG
    if s['id'] in COM:
        neg = neg + ' ' + ACTION_NEG
    # 接续锚前置：先告诉模型本镜与上镜的关系，再给画面正文
    desc = (f"[Shot 1] {STYLE72}. {link_anchor(s['link'])}{core}. "
            f"{cast_hint(s['role'])}"
            f"{v6c.camera_natural(s['camera'], s['kind'])} {tail} {neg}")
    if s['id'] in HIGH_KEY_IDS:
        desc += ' ' + (SKY_BURST_NOTE if s['id'] == '14' else HIGH_KEY_NOTE)
    if s['id'] == '01':
        desc += ' ' + DIALOGUE_BLOCK
    snd = v6c.soundscape(dict(action=s['action'], scene_head=s['scene_head']))
    prompt = (f'integrated_multimodal_description: {desc}\n\n'
              f'overall_soundscape: {snd}\n\n'
              f'non_diegetic_music: {v6c.NON_DIEGETIC}')
    flow = dict(
        mode='T2VA', duration=4,
        aspect_ratio='16:9', custom_width=16, custom_height=9,
        resolution_preset='768p H3', width=1344, height=768,
        community_lora_profile='combat' if s['id'] in COM else 'continuity',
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
    src = {s['id']: s for s in S}
    shots = [compile_one(src[i]) for i in PROBE_IDS]
    assert len(shots) == 6
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v72_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    out = dict(title='风云决 V7.2 6 镜探针（零首帧全 T2VA）',
               source='2026-12-17 V7.1 逐镜复核结论',
               aspect='16:9 / 1344x768 / 768p H3', shot_count=6,
               check_passed=not fails, probe_ids=PROBE_IDS, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_2_probe_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('I2VA', sum(1 for s in shots if s['h3_mode'] == 'i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode'] == 't2va'),
          'first_image_set', sum(1 for s in shots if s['flow']['first_image']))
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
