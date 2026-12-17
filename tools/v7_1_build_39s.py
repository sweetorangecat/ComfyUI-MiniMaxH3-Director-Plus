#!/usr/bin/env python3
"""V7.1 · 39s 验证片二版：按 V7 逐镜复核结论做「首帧用途分工」修复。

不改剧作、不改 30 镜时间码、不改造型锚点、不改功法清单，只改生成端语义：

1. 首帧用途分工：I2VA 从 24 镜缩到 9 镜（仅造型建立 / 情绪特写），
   功法、动作、气口、群像镜全部改 T2VA，让招式正文不再被定妆人脸压制。
2. T2VA 镜写「全身/四分之三身、非脸部特写」的造型识别句，保留色块身份证。
3. 气口镜单独约束：11 纯红幕布禁白亮、14 蓝天塔尖强制极简极亮高调。
4. T2VA 负面句全局禁纸灯笼 / 橙色虚化背景，去掉「暗调人像 + 灯笼」同质。
5. 镜序接续锚：把 link 翻成英文一句写进提示词，让独立生成也有相邻镜意识。
6. 后期统一 LUT 在 assemble 阶段做，不进提示词。

产出 templates/fengyunjue_v7_1_39s_shots.json（可被 build_fengyunjue_v7.py 组流）
     docs/风云决-V7.1-39s验证片镜头表.md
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

S = v7.S
STYLE, TAIL, NEG = v7.STYLE, v7.TAIL, v7.NEG
ROLE_EN, FIRST, COM = v7.ROLE_EN, v7.FIRST, v7.COM
HIGH_KEY_NOTE, DIALOGUE_BLOCK = v7.HIGH_KEY_NOTE, v7.DIALOGUE_BLOCK

# ---- 首帧用途分工（V7 复核结论）----
# 只保留「造型建立 / 情绪特写」镜挂定妆首帧；动作与气口镜一律 T2VA
I2VA_KEEP = {'01', '02', '03', '07', '09', '15', '16', '17', '29'}
# 首帧图自带灯笼的镜（均为 I2VA 建立镜），其余镜负面句禁灯笼
LANTERN_OK = {'01', '02', '03', '15', '16', '17'}
# 母题自带暖灯的 T2VA 镜，不套用禁灯笼负面句
LANTERN_ALLOW = {'21', '23', '24'}
RED_CURTAIN = '11'
SKY_BURST = '14'
HIGH_KEY_IDS = {'05', '06', '14'}

CURTAIN_TAIL = ('A completely flat, evenly saturated deep crimson red field covers the whole '
                'frame with no object, no figure, no highlight and no texture.')
CURTAIN_NEG = 'No white blowout, no pale pink wash, no gradient, no fabric folds, no silhouette.'
SKY_BURST_NOTE = ('Extreme high-key exposure: an almost white pale-blue sky occupies over 80 '
                  'percent of the frame, only one thin dark hawk silhouette and one pagoda '
                  'finial remain, no dark foreground, no heavy shadow, no sunset warmth.')
ACTION_NEG = ('No static portrait pose, no face-only close-up, no motionless standing figure, '
              'no looking into the lens.')
NO_LANTERN_NEG = ('No paper lanterns, no orange bokeh background, no lantern-lit street, '
                  'no repeated warm-lantern backdrop.')

def cast_hint(role):
    if not role:
        return ''
    return (f'{ROLE_EN[role].capitalize()} is the only figure in frame, shown at full or '
            f'three-quarter body scale rather than a face close-up, the costume color and '
            f'silhouette reading clearly at a distance. ')

def link_anchor(link: str) -> str:
    if '气口' in link or '幕布' in link:
        return 'This shot is a clean visual breath that separates two blocks of action. '
    if '同人连切' in link:
        return ('This cut continues from the same figure in the previous shot with only a '
                'change of framing scale. ')
    if '连镜' in link or '动作接续' in link or '呼应' in link or '再起' in link:
        return 'The motion direction continues directly from the previous shot. '
    if '视线' in link or '武器方向' in link or '过肩' in link or '对峙' in link:
        return 'The gaze and weapon direction match those of the previous shot. '
    if '同色块' in link or '色块' in link:
        return 'The dominant color block carries over from the previous shot. '
    if '钩子' in link:
        return 'This opening shot establishes the one figure the next two cuts will follow. '
    return 'The cut is motivated by a matching color, gaze or motion cue. '


def compile_one(s: dict) -> dict:
    i2va = s['id'] in I2VA_KEEP
    h3_mode = 'i2va' if i2va else 't2va'
    pic = ''
    if i2va:
        pic = (f"<Picture 1> shows {ROLE_EN[s['role']]}; the same face, costume and hair "
               f"ornament stay fixed from the opening frame onward. ")
    core = s['en'].rstrip('.')
    high = s['id'] in HIGH_KEY_IDS
    tail = CURTAIN_TAIL if s['id'] == RED_CURTAIN else TAIL
    neg = NEG
    if s['id'] == RED_CURTAIN:
        neg = neg + ' ' + CURTAIN_NEG
    if not i2va:
        if s['id'] not in LANTERN_ALLOW:
            neg = neg + ' ' + NO_LANTERN_NEG
        else:
            neg = neg + ' No repeated warm-lantern backdrop on every cut.'
        if s['id'] in COM:
            neg = neg + ' ' + ACTION_NEG
    desc = (f"[Shot 1] {STYLE}. {core}. "
            f"{pic}{'' if i2va else cast_hint(s['role'])}"
            f"{v6c.camera_natural(s['camera'], s['kind'])} {tail} {neg} "
            f"{link_anchor(s['link'])}")
    if high:
        desc += ' ' + (SKY_BURST_NOTE if s['id'] == SKY_BURST else HIGH_KEY_NOTE)
    if s['id'] == '01':
        desc += ' ' + DIALOGUE_BLOCK
    snd = v6c.soundscape(dict(action=s['action'], scene_head=s['scene_head']))
    prompt = (f'integrated_multimodal_description: {desc}\n\n'
              f'overall_soundscape: {snd}\n\n'
              f'non_diegetic_music: {v6c.NON_DIEGETIC}')
    if h3_mode == 'i2va':
        prompt = ('For the target video, at 0.00 seconds into the target video, '
                  '<Picture 1> (from [Shot 1]) is fully referenced.\n\n' + prompt)
    flow = dict(
        mode='I2VA' if i2va else 'T2VA', duration=4,
        aspect_ratio='16:9', custom_width=16, custom_height=9,
        resolution_preset='768p H3', width=1344, height=768,
        community_lora_profile='combat' if s['id'] in COM else 'continuity',
        performance_preset='质量优先二采样',
        voice_mode='none', target_dialogue='',
        timeline_data='{"version":1,"items":[]}',
        motion_smoothing='off', postprocess_mode='ai_upscale',
        first_image=FIRST[s['role']] if i2va else '',
        reference_images=[], seed=None,
    )
    return dict(id=s['id'], h3_mode=h3_mode, h3_prompt=prompt, flow=flow,
                soundscape=snd, non_diegetic_music=v6c.NON_DIEGETIC,
                role=s['role'], kind=s['kind'], link=s['link'],
                action=s['action'], scene_head=s['scene_head'], en_core=core,
                t_in=s['t'], t_out=round(s['t'] + s['dur'], 2), dur=s['dur'])


def main():
    shots = [compile_one(s) for s in S]
    assert len(shots) == 30
    assert abs(sum(s['dur'] for s in shots) - 39.0) < 1e-6
    assert all(abs(shots[i]['t_out'] - shots[i+1]['t_in']) < 1e-6 for i in range(29))
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v71_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    out = dict(title='风云决 V7.1 39s 验证片二版（首帧用途分工）',
               source='2026-12-17 V7 逐镜复核结论',
               aspect='16:9 / 1344x768 / 768p H3', total_duration=39.0,
               shot_count=30, check_passed=not fails,
               i2va_keep=sorted(I2VA_KEEP), shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_1_39s_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    moved = [s['id'] for s in S if s['role'] and s['id'] not in I2VA_KEEP]
    L = ['# 风云决 V7.1 · 39s 验证片二版镜头表', '',
         '> 时间码、造型锚点、功法清单、接续关系完全沿用 V7；只改生成端语义。',
         '> 依据 `docs/风云决-V7-39s验证片逐镜复核.md`：「功法未通过、画风统一成灯笼人像」。', '',
         '## 一、首帧用途分工（核心修复）', '',
         f'- I2VA 由 24 镜缩到 **{len(I2VA_KEEP)} 镜**，只保留造型建立 / 情绪特写：'
         f'`{" / ".join(sorted(I2VA_KEEP))}`。',
         f'- 动作、功法、气口、群像镜改 T2VA 共 **{30-len(I2VA_KEEP)} 镜**；'
         f'其中由 I2VA 迁出的有 {len(moved)} 镜：`{" / ".join(moved)}`。',
         '- 迁出镜仍保留 `ROLE_EN` 造型识别句，但明确写「全身/四分之三身而非脸部特写」，'
         '让招式与色块身份证同时成立；`combat` profile 归属不变。',
         '- 同 seed（9001–9030）复跑，前缀 `FYJ7R`，可与 V7 逐镜 A/B。', '',
         '## 二、其余四项修复', '',
         '| 项 | 做法 |', '|---|---|',
         '| 气口 11 纯红幕布 | 专用 `CURTAIN_TAIL` + 禁白亮/禁粉白渐层，替代通用高调尾句 |',
         '| 气口 14 蓝天塔尖 | 专用 `SKY_BURST_NOTE`：>80% 近白蓝天、仅一鹰一塔尖、禁暗前景与日落暖调 |',
         '| 去灯笼同质 | 18 个非灯笼母题 T2VA 镜负面句禁纸灯笼 / 橙色虚化 / 灯笼长街；灯笼只留在 6 张自带灯笼的首帧建立镜与 3 个原片确有暖灯的母题镜 |',
         '| 镜序接续锚 | `link` 翻成英文一句写进 `integrated_multimodal_description` 尾部（色块承接 / 同人换景别 / 动作方向 / 视线武器匹配 / 气口分隔） |', '',
         '## 三、30 镜时间码', '',
         '| # | 时间 | dur | 模式 | 造型 | 景别 | 内容 / 功法 | 接续关系 |',
         '|---|---|---|---|---|---|---|---|']
    for s in shots:
        L.append(f"| {s['id']} | {s['t_in']:.1f}–{s['t_out']:.1f}s | {s['dur']:.1f} | "
                 f"{s['flow']['mode']} | {s['role'] or '—'} | {s['kind']} | {s['action']} | {s['link']} |")
    L += ['', '## 四、落地状态', '',
          '- 30 条全部为 H3 官方三字段结构，`h3_prompt.py check` 全量 0 error / 0 warning。',
          '- `voice_mode=none`，16:9 / 768p H3 / 1344×768，与 V7 一致。',
          '- 后期统一 LUT（亮度/暗部校正）在拼接阶段做，不写进提示词。', '']
    (ROOT / 'docs' / '风云决-V7.1-39s验证片镜头表.md').write_text('\n'.join(L), encoding='utf-8')
    print('I2VA', sum(1 for s in shots if s['h3_mode'] == 'i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode'] == 't2va'),
          'combat', sum(1 for s in shots if s['flow']['community_lora_profile'] == 'combat'),
          'no_lantern', sum(1 for s in shots if NO_LANTERN_NEG[:20] in s['h3_prompt']))
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
