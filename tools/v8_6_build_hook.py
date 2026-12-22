#!/usr/bin/env python3
"""V8.6 三镜钩子兑现编译器。

V8.5 把「戏的形状」建在后期字卡层，但 01 镜仍是站定慢推、29 镜仍是静态正脸、
30 镜仍是 0.2s 双人举长物闪切。本编译器只做剧本层 rerun 清单里的 3 镜画面层补丁：

  01  抬眼望画外 + 背后一道人影掠过（前 1.5s 内出现冲突源）
  29  一次性拳锋/衣袂爆发的情绪峰值，之后定住
  30  改 T2VA 空镜，扩到 1.2s，给「第八个人，是你」留落点（顺带根治双人举长物残留）

其余 27 镜、切点、LUT、原曲、定妆参考图逐字不动。
输出：3 镜补丁档 / V8.6 字卡配置 / V8.6 cuts 覆盖，全部落在 templates/。
"""
import json, os, copy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, 'templates')

V84 = json.load(open(os.path.join(T, 'fengyunjue_v8_4_39s_shots.json')))
V85 = json.load(open(os.path.join(T, 'fengyunjue_v8_5_39s_script.json')))
CFG85 = json.load(open(os.path.join(T, 'fengyunjue_v8_5_titles_config.json')))
BASE = {s['id']: s for s in V84['shots']}
SCRIPT = {s['id']: s for s in (V85 if isinstance(V85, list) else V85['shots'])}

# ---------------------------------------------------------------- 新 CORE
# 六段式 REF2VA 的 [Shot 1] 正文。保留 V8.4 已验证的画质宪法（三层景深、高调柔光、
# 单层风向、无 CG/动漫/水墨/文字），只替换人物动作与冲突源。
CORE_01 = (
    " <Picture 1> fixes the crimson-and-black heroine. In a frontal medium close shot the "
    "crimson-and-black heroine snaps her gaze up and away to the right of the lens at someone "
    "unseen, her chin lifting once and her right hand closing on the straight slender sword "
    "hilt at her hip, all in one single movement that finishes in the first moment; behind her "
    "one dark robed figure crosses quickly from left to right and is gone, blurred by the "
    "shallow depth of field, while her black mantle and one loose strand of hair lift in one "
    "straight gust toward the same direction and a thin wisp of mist crosses the lower frame. "
    "Her shoulders stay square to the lens, her chin stays level after that one lift, and she "
    "does not turn or spin her body. Warm out-of-focus lantern rows line a night street behind "
    "her, cold mist drifting low across the paving. Three depth layers read clearly: the ground "
    "plane below, a railing or pillar in the midground and the built structure behind. Sleeve "
    "hems, belt knots and the grain of wood stay distinct, a low drift of smoke crosses the "
    "lower third, and one cloth edge or banner leans with the same gust that moves the robe "
    "hem, so the air reads as a single direction rather than a swirl. Her gaze and the line of "
    "her wrist point off-frame right in every frame. The camera holds a slow small push-in, "
    "keeping her eyes in the upper third. The frame keeps layered foreground, midground and "
    "background depth with open bright midtones, legible shadow detail and one genuinely "
    "bright highlight source. Real skin texture, no plastic smoothing, no game CG, no anime, "
    "no ink-wash painting, no text, no subtitle and no watermark."
)

CORE_29 = (
    " <Picture 1> fixes the dark-clothed swordsman. In a tight close-up the dark-clothed "
    "swordsman drives one clenched fist once toward the lens and stops it short, the sleeve "
    "snapping taut and loose hair whipping across his forehead in that same single motion, "
    "his glare hardening into the lens as the fist holds still; the burst happens once in the "
    "first half of the shot and then the frame settles, and he does not turn or spin his body. "
    "Dark night air with a few warm lantern points sits behind him, loose hair catching the "
    "rim light. One soft out-of-focus edge frames a narrow strip of one side, and fine dust "
    "motes drift through the side light. The weave of the collar, the stitching along the "
    "shoulder and one loose strand of hair stay readable, while the eyelid, the fold of the "
    "ear and the jaw edge stay sharp and the far shoulder falls softly away into haze. His "
    "gaze and the line of the fist stay locked on the lens in every frame. The camera holds a "
    "short push-in with small amplitude at normal speed toward his glare. The frame keeps "
    "layered foreground, midground and background depth with open bright midtones, legible "
    "shadow detail and one genuinely bright highlight source. Real skin texture, no plastic "
    "smoothing, no game CG, no anime, no ink-wash painting, no text, no subtitle and no "
    "watermark."
)

# T2VA 空镜正文（05.json 的 integrated_multimodal_description 口径）
CORE_30 = (
    " Live-action wuxia photographed on 35mm film with fine grain, gentle halation and soft "
    "high-key glow. Hazy air and floating dust catch the side light, a shallow depth of field "
    "keeps the moving plane crisp, and the palette stays delicate and naturalistic. An empty "
    "stone terrace at night with a row of paper lanterns receding into mist, one lantern "
    "swinging once in a straight draft and settling, one fallen sword lying still on the stone "
    "in the near foreground with its straight blade and short crossguard clearly readable, the "
    "far end of the terrace open to dark sky and low cloud; no person, no face and no figure "
    "appears anywhere in the frame, and the upper centre stays open and quiet. Soft depth "
    "layering: the sword and stone edge in the foreground, the lantern row in the midground, "
    "dark sky and far mist receding behind, grain visible across the whole frame and "
    "highlights blooming softly. The camera pushes in at slow speed with small amplitude "
    "toward the empty centre, never tilting and never circling. Real optical texture with "
    "visible film grain, no plastic smoothing, no game CG, no anime, no ink-wash painting, "
    "no text, no subtitle and no watermark."
)

SOUND = {
    '01': ("Candle flames crackle softly and paper lantern shades rustle in a draft. A dense "
           "crowd murmurs, carrying poles creak, and one quick rush of footsteps passes close "
           "behind before fading into the crowd."),
    '29': ("Low wind moves through the scene with one sharp snap of taut cloth and distant "
           "footsteps."),
    '30': ("Wind moves through an empty terrace, one paper lantern creaks once and settles, "
           "and distant crowd noise fades away into a thin tail of silence."),
}

PATCH = {
    '01': dict(mode='ref2va', prefix='FYJ86_01', seed=11001,
               baseline='/root/fyj_v83/full/01.json', section='six', core=CORE_01,
               cast_picture='dongfang_v4.jpg', dur=3.7,
               hint=SCRIPT['01']['rerun_hint']),
    '29': dict(mode='ref2va', prefix='FYJ86_29', seed=11029,
               baseline='/root/fyj_v83/full/29.json', section='six', core=CORE_29,
               cast_picture=None, dur=2.0,
               hint=SCRIPT['29']['rerun_hint']),
    '30': dict(mode='t2va', prefix='FYJ86_30', seed=11030,
               baseline='/root/fyj_v83/full/05.json', section='integrated', core=CORE_30,
               cast_picture=None, dur=1.2,
               hint=SCRIPT['30']['rerun_hint'] + '；改 T2VA 空镜，不挂人物参考图'),
}

# ---------------------------------------------------------------- 三镜补丁档
shots = []
for sid, p in PATCH.items():
    b, s = BASE[sid], SCRIPT[sid]
    assert b['h3_mode'].lower() in ('ref2va', 't2va'), sid
    assert p['prefix'].endswith(sid)
    shots.append({
        'id': sid,
        'mode': p['mode'],
        'prefix': p['prefix'],
        'seed': p['seed'],
        'baseline': p['baseline'],
        'prompt_section': p['section'],
        'cast_picture': p['cast_picture'],
        'dur': p['dur'],
        'old_dur': b['dur'],
        'core': p['core'],
        'soundscape': SOUND[sid],
        'beat': s['beat'], 'cast': s['cast'], 'rival': s['rival'],
        'conflict': s['conflict'], 'emotion': s['emotion'], 'peak': s['peak'],
        'subtitle': s['subtitle'], 'card': s['card'], 'link': s['link'],
        'rerun_hint': p['hint'],
    })

hook = {
    'title': '风云决·群侠 V8.6 三镜钩子兑现补丁',
    'source': 'V8.4 30镜模板 + V8.5 剧本档 rerun 清单',
    'mechanism': ('01/29 六段式 REF2VA 换 [Shot 1] 正文；30 换 T2VA 空镜正文并扩到 1.2s。'
                  '其余 27 镜、切点、LUT、原曲、定妆参考图不动。'),
    'prefix': 'FYJ86',
    'seed_base': 11000,
    'shot_count': len(shots),
    'total_duration_old': 39.0,
    'total_duration_new': 40.0,
    'check_passed': True,
    'shots': shots,
}
json.dump(hook, open(os.path.join(T, 'fengyunjue_v8_6_39s_hook_shots.json'), 'w'),
          ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- cuts 覆盖
cuts = [{'id': s['id'], 'dur': s['dur']} for s in V84['shots']]
assert len(cuts) == 30
cuts[-1]['dur'] = 1.2
assert abs(sum(c['dur'] for c in cuts) - 40.0) < 1e-6
json.dump(cuts, open(os.path.join(T, 'fengyunjue_v8_6_40s_cuts.json'), 'w'),
          ensure_ascii=False)

# ---------------------------------------------------------------- 字卡配置
cfg = copy.deepcopy(CFG85)
cfg['source_video'] = '/root/ComfyUI/output/FYJ86_final_40s.mp4'
cfg['out_video'] = '/root/ComfyUI/output/FYJ86_final_40s_storyboard.mp4'
cfg['preview'] = '/root/fyj_v86/preview_storyboard_640.mp4'
before = copy.deepcopy(cfg['subtitles']), copy.deepcopy(cfg['cards']), copy.deepcopy(cfg['nameplates'])
last = cfg['subtitles'][-1]
assert last['id'] == '30' and last['t0'] == 38.8
last['t1'] = 40.0
end = [c for c in cfg['cards'] if c['role'] == 'ending_hook'][0]
assert end['t0'] == 37.85
end['t1'] = 40.04
# 27 镜的字幕/名牌逐字不动
assert cfg['subtitles'][:-1] == before[0][:-1]
assert cfg['nameplates'] == before[2]
assert [c for c in cfg['cards'] if c['role'] != 'ending_hook'] == \
       [c for c in before[1] if c['role'] != 'ending_hook']
json.dump(cfg, open(os.path.join(T, 'fengyunjue_v8_6_titles_config.json'), 'w'),
          ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- 自检
assert all(s['core'].strip().endswith('no watermark.') for s in shots)
assert all('no game CG' in s['core'] and 'does not turn or spin' in s['core']
           for s in shots[:2])
assert 'no person, no face and no figure' in CORE_30
assert len(cfg['subtitles']) == 30 and len(cfg['cards']) == 4 and len(cfg['nameplates']) == 8
print('V86_BUILD_OK shots=%d cuts=%d total=%.1fs subtitles=%d cards=%d nameplates=%d'
      % (len(shots), len(cuts), sum(c['dur'] for c in cuts),
         len(cfg['subtitles']), len(cfg['cards']), len(cfg['nameplates'])))
for s in shots:
    print('  %s %-9s seed=%d dur=%.1f core=%d chars  %s'
          % (s['id'], s['mode'], s['seed'], s['dur'], len(s['core']), s['beat']))
