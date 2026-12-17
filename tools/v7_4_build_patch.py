#!/usr/bin/env python3
"""V7.4 · 4 镜补丁：修 V7.3 补丁后仍偏移的 07 / 09 / 16 / 29。

V7.3 三行并排（REF / V7.2 / V7.3）判读：
  15 已拿到红金衣 + 珠钗（成功）；18 白衣街市背影（基本成立）；30 手部持笛特写（成立）。
  仍偏移：07/29 仍是蓝灰衣束发男；09 仍是空镜纱帘；16 变成黄裙（应为红金重绣）。

根因（V7.3 提示词复查发现）：
  compile_one 的 cast_hint 对每条有 role 的镜都写死
  「shown at full or three-quarter body scale rather than a face close-up」，
  与特写镜正文「in a tight close-up」直接冲突，模型在两者间摇摆：
  09 干脆丢掉人脸变空镜，07/29 退回首帧式蓝衣男。外加 STYLE72 末尾句号导致「..」。

本补丁只修 4 镜：
  1. 特写镜改用 close-up 版 cast_hint（脸占画面、肩线入画、发饰与衣领边缘可读）。
  2. 07/29 去「swordsman」式古装套话，改具体皮甲/胡茬/半束发，破蓝衣先验。
  3. 09 把脸放句首、花枝缩成左下角单枝虚化，破「纱帘空镜」先验。
  4. 16 明确「红底金线密绣 + 珠串步摇」，破黄裙先验。
  5. 顺手吃掉 STYLE72 结尾重复句号。

产出 templates/fengyunjue_v7_4_patch_shots.json（4 镜，可被 build_fengyunjue_v7.py 组流）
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

PATCH_IDS = ['07', '09', '16', '29']

CORE = {
 '07': ('A man in his thirties in a black leather-shouldered coat over a black robe, '
        'his long black hair half-tied with loose strands falling across his brow, '
        'thick eyebrows and faint stubble along his jaw, lifts his eyes straight into '
        'the lens in a tight close-up, a blurred dark wooden post masking the left edge, '
        'warm amber side light rimming his cheek'),
 '09': ('A close-up of a young woman in left profile, white silk collar and a silver hairpin '
        'with a small pearl pinning up her black hair, her cheek, lashes and lips clearly '
        'lit by soft warm-white light, one out-of-focus pale blossom twig crossing the '
        'lower-left corner, her face filling most of the frame'),
 '16': ('The same lady in a crimson robe densely embroidered with gold thread, a gold hairpin '
        'with swinging pearl tassels beside her temple, her face tilted three-quarter toward '
        'the lens in a tight close-up, her eyes gliding sideways, warm amber light on her '
        'skin and soft gold bokeh far behind'),
 '29': ('The same man in a black leather-shouldered coat, long black hair half-tied with loose '
        'strands whipping across his face, glaring straight into the lens in a close-up, '
        'warm gold backlight blazing along the edge of his hair and shoulder'),
}

EXTRA_NEG = {
 '07': 'No blue-grey robe, no smooth center-parted hair, no pale blue costume, no full-body framing.',
 '09': 'No empty blur, no faceless frame, no scenery-only shot, no missing head.',
 '16': 'No yellow dress, no plain robe, no twin buns, no girlish plain costume.',
 '29': 'No blue-grey robe, no smooth center-parted hair, no pale blue costume, no full-body framing.',
}

CLOSEUP_CAST = ('{role} is the only figure in frame, the face filling the frame in a tight '
                'close-up at shoulder scale, the hair ornament and collar edge readable '
                'at the frame border.')

def compile_one(s: dict) -> dict:
    core = CORE[s['id']].rstrip('.')
    style = p72.STYLE72.rstrip('.')
    tail = p72.TAIL
    neg = p72.NEG
    if s['id'] not in p72.WARM_LIGHT_IDS:
        neg = neg + ' ' + p72.NO_LANTERN_NEG
    if s['id'] in p72.COM:
        neg = neg + ' ' + p72.ACTION_NEG
    neg = neg + ' ' + EXTRA_NEG[s['id']]
    cast = CLOSEUP_CAST.format(role=p72.ROLE_EN[s['role']])
    desc = (f"[Shot 1] {style}. {p72.link_anchor(s['link'])}{core}. "
            f"{cast} {v6c.camera_natural(s['camera'], s['kind'])} {tail} {neg}")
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
    assert len(shots) == 4
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v74_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    out = dict(title='风云决 V7.4 4 镜补丁（特写 cast 冲突修复 + 造型去套话）',
               source='2026-12-17 V7.3 7 镜三行并排复核', 
               aspect='16:9 / 1344x768 / 768p H3', shot_count=4,
               check_passed=not fails, patch_ids=PATCH_IDS, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_4_patch_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('I2VA', sum(1 for s in shots if s['h3_mode'] == 'i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode'] == 't2va'),
          'first_image_set', sum(1 for s in shots if s['flow']['first_image']))
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
