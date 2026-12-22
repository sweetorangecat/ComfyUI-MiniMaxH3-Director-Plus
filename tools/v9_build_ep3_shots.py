#!/usr/bin/env python3
"""V9 第 3 集《谁发的英雄帖·终章》30 镜「可生成档」编译器。

与 `tools/v9_build_ep2_shots.py` 共用同一套已验证的通用构建函数
（build_ref2va / build_t2va / 8 张定妆图映射 / lint 自检 / flow 组流字段），
只换 episode=3 的逐镜英文表 SPEC 与输出路径，保证两集口径完全一致。

机制分配（沿用 V8.3–V8.6、V9-EP2 五镜探针实测结论）：
  * cast_pictures 非空 → REF2VA（单参考，按剧本顺序接 <Picture 1>）
  * cast_pictures 为空 → T2VA，不挂人物参考图，避免参考图把人吸进空镜
  * 「八人」群像 84/85 走 T2VA 远景小剪影，不锁脸（AI 友好，免八人同框大调度）
  * 有效变量只用「一次性动作 / 冲突对象 / 时序措辞 / 换 T2VA 机制」；
    V8.4 5 镜已证 large amplitude / handheld 2/3 无效，一律不铺
  * BG 一律正向替代，不写灯笼虚化光斑簇（V8.4 A/B 结论）
  * 63 短剑镜直接采用 39 镜同 seed A/B/C 探针胜出的机制（见复核文档），
    不再重复 V8.4 21 镜 C 版姿态法（该法在 39 已证换场景后复发）
  * 68/88 道具特写、75/82/83/86/87/89/90 空镜一律写无人声明

自检：v6_h3_compile.lint（ref2va / t2va, duration 4）+ <Picture N> 编号、
reference_images、seed 唯一性、禁用触发词，全过才写盘（build-all-then-write）。

用法： python3 tools/v9_build_ep3_shots.py
产出： templates/fengyunjue_v9_ep3_40s_shots.json
"""
from __future__ import annotations
import importlib.util, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ep2 = load('v9ep2', 'v9_build_ep2_shots.py')
v6c, v8, v83 = ep2.v6c, ep2.v8, ep2.v83
PIC_BY_KEY = ep2.PIC_BY_KEY
LINK_ACTION, LINK_FACE = ep2.LINK_ACTION, ep2.LINK_FACE
MUSIC = ep2.MUSIC
SCRIPT = ep2.SCRIPT
OUT = ROOT / 'templates' / 'fengyunjue_v9_ep3_40s_shots.json'

# ---------------------------------------------------------------- 逐镜英文表
# core = 一次性动作 + 冲突对象 + 时序措辞；bg 正向替代；cam 只用 small/medium amplitude。
SPEC = {
 # ------------------------------------------------------ T2VA 11 镜
 '68': dict(t2=True, detail='close', no_person=True,
  core='One folded hero-post letter drops once into the dust of a stone floor and lies there '
       'with its wet vermilion seal facing up, a thin veil of dust lifting in the first moment '
       'and settling flat around the paper while nobody reaches for it, no person, no face and '
       'no figure appears anywhere in the frame',
  detail_text='The fibrous paper grain, the ridged vermilion ink, the coarse stone and the '
              'settling dust stay sharp under a low side light, a single wooden post leg '
              'receding into cool haze behind, film grain visible across the whole frame.',
  cam='The camera holds a slow small push-in toward the seal, never circling.',
  sound='One soft papery landing, a faint grit hiss of settling dust, low wind and no voices.'),
 '75': dict(t2=True, detail='empty', no_person=True,
  core='One low veil of dust crosses an empty stone terrace in a single straight direction '
       'and one banner leans once with the same draft in the first moment, then both settle, '
       'no person, no face and no figure appears anywhere in the frame',
  detail_text='Wet stone slabs in the foreground, the banner edge in the midground and a far '
              'bank of cool mist recede behind, one bright highlight on the dust and visible '
              'grain across the whole frame.',
  cam='The camera pans right with small amplitude at slow speed following the dust, never '
      'tilting and never circling.',
  sound='Low wind across stone, one soft snap of cloth, a distant blade ring and no voices.'),
 '82': dict(t2=True, detail='empty', no_person=True,
  core='One large bronze bell trembles once after a single strike and a thin veil of dust '
       'drifts horizontally off its rim in the first moment, the tremor fading to stillness, '
       'no person, no face and no figure appears anywhere in the frame',
  detail_text='The scored bronze surface in the foreground, the drifting dust in the midground '
              'and a far timber hall receding into haze, soft halation around one bright '
              'source and visible film grain.',
  cam='The camera holds a slow small push-in toward the bell rim, never circling.',
  sound='One deep bronze strike, a long low decay, a faint dust tick and low wind.'),
 '83': dict(t2=True, detail='empty', no_person=True,
  core='Eight folded hero-post letters are lifted together by one gust at the same moment '
       'and turn over toward the same direction in the first half of the shot, then spread '
       'flat and drift down out of frame, no person, no face and no figure appears anywhere '
       'in the frame',
  detail_text='Only the named elements are present: eight pale paper rectangles, one clean '
              'diagonal gust line and a far wash of cool sky, with clear depth between the '
              'near letters and the far haze and visible grain.',
  cam='The camera pans right with medium amplitude at normal speed following the shared '
      'direction, never tilting and never circling.',
  sound='One hard crack of air, eight papery flaps overlapping, low wind and a distant drum.'),
 '84': dict(t2=True, detail='wide', no_person=False,
  core='A wide distant view of eight small silhouettes and their banners all leaning once '
       'in the same straight gust at the same moment, the line settling to a still horizon '
       'in the first half of the shot, no close face and no front-facing portrait anywhere '
       'in the frame',
  detail_text=v83.DETAIL['wide'],
  cam='The camera holds a slow small push-in toward the leaning line, never circling.',
  sound='One gust across open ground, banners snapping together once, low wind and a distant '
        'drum.'),
 '85': dict(t2=True, detail='wide', no_person=False,
  core='A wide distant view where one tall column of white water, one line of banners and '
       'one sweep of lantern light all answer the same single beat at the same moment, the '
       'column hanging at its peak in the first half of the shot then breaking into spray '
       'while the small distant silhouettes stay in one line, no close face and no '
       'front-facing portrait anywhere in the frame',
  detail_text=v83.DETAIL['wide'],
  cam='The camera pushes in with medium amplitude at normal speed toward the rising column, '
      'never tilting and never circling.',
  sound='One hard crack of water, a heavy rush of spray, banners snapping once, one deep drum '
        'accent and low wind.'),
 '86': dict(t2=True, detail='empty', no_person=True,
  core='The hanging lanterns come to rest one after another in the first half of the shot '
       'and their light settles into one still pool on the stone, the last sway finishing in '
       'the first moment, no person, no face and no figure appears anywhere in the frame',
  detail_text='Wet stone slabs in the foreground, a row of quiet lantern shapes in the '
              'midground and a far bank of night haze, one warm highlight on the stone and '
              'visible film grain across the whole frame.',
  cam='The camera holds a slow small push-in toward the still pool of light, never circling.',
  sound='One faint creak of a settling cord, low night wind and a distant fading drum.'),
 '87': dict(t2=True, detail='empty', no_person=True,
  core='One veil of water mist falls back onto a still water surface in the first half of '
       'the shot and the last droplets land in a single straight direction, the ripples '
       'widening once and then flattening, no person, no face and no figure appears '
       'anywhere in the frame',
  detail_text='The near water plane, the falling mist and a far bank of cool haze give three '
              'readable depth layers, one bright highlight on the droplets and visible grain.',
  cam='The camera holds a slow small push-in toward the flattening ripples, never circling.',
  sound='A soft patter of droplets, one low lap of water and faint wind.'),
 '88': dict(t2=True, detail='close', no_person=True,
  core='One short jian sword with a round crossguard drops once onto a bare stone slab and '
       'lies still with its tip pointing off frame in the first moment, a little dust lifting '
       'at the hilt and settling, nobody picks it up, no person, no face and no figure '
       'appears anywhere in the frame',
  detail_text='The wrapped hilt, the scored crossguard, the coarse stone and the settling dust '
              'stay sharp under a low side light, a far timber eave receding into cool haze '
              'and visible film grain.',
  cam='The camera holds a slow small push-in toward the crossguard, never circling.',
  sound='One dry metal landing on stone, a faint grit hiss, low wind and no voices.'),
 '89': dict(t2=True, detail='empty', no_person=True,
  core='An empty stone terrace with one bare slab at its centre keeps a clean open space in '
       'the middle of the frame while a few quiet lantern shapes and slow night clouds hold '
       'still in the first moment, no person, no face and no figure appears anywhere in '
       'the frame',
  detail_text='The bare slab in the foreground, one timber pillar in the midground and a far '
              'wash of night sky recede behind, open bright midtones around the central space '
              'and visible film grain.',
  cam='The camera holds a slow small push-in toward the empty centre, never circling.',
  sound='Low night wind, a faint distant room tone and no voices.'),
 '90': dict(t2=True, detail='empty', no_person=True,
  core='An empty stone terrace at first light keeps one clean open space in the centre of '
       'the frame while a single hanging lantern goes dim in the first moment and the mist '
       'holds still, no person, no face and no figure appears anywhere in the frame',
  detail_text='The bare stone in the foreground, one quiet lantern shape in the midground and '
              'a far bank of pale dawn haze, open bright midtones with a large clean area '
              'above the centre for a title card and visible film grain.',
  cam='The camera holds a slow small push-in toward the open centre, never circling.',
  sound='Low dawn wind, one faint metal tick and a long soft room tone with no voices.'),
 # ------------------------------------------------------ REF2VA 19 镜
 '61': dict(detail='mid', link=LINK_FACE,
  core='In a medium shot the blue-green robed swordsman steps once through a lifting red '
       'stage curtain into still air and stops facing one crimson-and-black figure already '
       'standing opposite him, the curtain finishing its single lift in the first moment '
       'and the two of them holding that fixed distance, he does not turn or spin his body',
  bg='A plain timber stage with cool dawn light on dark framing and a far wall of smooth '
     'grey haze, no lantern rows anywhere in the frame.',
  cam='The camera pushes in with small amplitude at normal speed toward the gap between them, '
      'never circling.',
  sound='One hard crack of heavy cloth, a low room tone, one heel on boards and no voices.'),
 '62': dict(detail='close', link=LINK_FACE,
  core='In an over-shoulder close shot the white-sleeved swordswoman turns her gaze once '
       'away from the person in front of her and holds that cold profile in the first moment, '
       'one loose strand lifting a beat later and settling, neither of them turns or spins '
       'their body',
  bg='A pale stone corridor with cool light and a far wall of smooth grey haze, one soft '
     'out-of-focus edge framing a narrow band of distance between them.',
  cam='The camera holds a slow small push-in toward her eyes in the upper third, never '
      'circling.',
  sound='A faint rustle of one sleeve, low stone-hall air and no voices.'),
 '63': dict(detail='close', link=LINK_ACTION,
  # 39 镜同 seed A/B/C 探针胜出机制（几何约束 / 贴身近景），不复用已复发的姿态法
  core='In a tight close shot on his right fist and one timber post the blue-green robed '
       'swordsman makes one compact forward jab that drives the blade tip into the wood, the '
       "round crossguard and wrapped hilt staying against his chest and the tip stopping "
       "within one forearm's reach, his left hand out of frame, then the blade holds still "
       'against the wood; he does not turn or spin his body',
  bg='A plain timber veranda with cool daylight and a far bank of mist, no lantern rows '
     'anywhere in the frame.',
  cam='The camera pushes in with small amplitude at normal speed toward the crossguard, '
      'never circling.',
  sound='One short thud of a blade tip into wood, a faint hiss of a sleeve, low wind and '
        'a distant blade ring.'),
 '64': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the crimson-and-black heroine closes one fist into a single palm '
       'seal in the first moment and holds it at her chest, one sleeve edge lifting once '
       'with the same draft and settling, she does not turn or spin her body',
  bg='An open stone terrace with cool dawn light on dark timber framing and a far wall of '
     'smooth grey haze, no lantern rows anywhere in the frame.',
  cam='The camera pushes in with small amplitude at slow speed toward the sealed fist, '
      'never circling.',
  sound='One soft clap of fabric under tension, low wind, a distant crowd hush and no voices.'),
 '65': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the white-sleeved swordswoman lifts both wide sleeves once from '
       'stillness in a single direction and lets them fall flat in the first moment, one '
       'low band of dust answering the same gust, she does not turn or spin her body',
  bg='An open stone terrace with cold dawn mist low across the paving and a far line of bare '
     'trees, no lantern rows anywhere in the frame.',
  cam='The camera holds a slow small push-in toward the falling sleeve hems, never circling.',
  sound='One soft rush of heavy silk, low wind over stone and a distant blade ring.'),
 '66': dict(detail='mid', link=LINK_FACE,
  core='In a medium close shot the blue-green robed swordsman makes one compact diagonal '
       'flick from upper left to lower right with the blade tip stopping just above his own '
       'shoulder in the first moment, then holds the blade on a fixed slant, his left hand '
       'empty and his gaze matching the previous shot, he does not turn or spin his body',
  bg='A plain timber veranda with cool daylight and a far bank of mist, no lantern rows '
     'anywhere in the frame.',
  cam='The camera pushes in with small amplitude at normal speed toward the fixed slant, '
      'never circling.',
  sound='One short blade hiss, a faint sleeve rustle, low wind and no voices.'),
 '67': dict(detail='close', link=LINK_FACE,
  core='In a close shot the white-sleeved swordswoman lifts her eyes once toward someone off '
       'frame in the first moment and holds that level gaze without either figure turning, '
       'one loose strand settling a beat later, neither of them turns or spins their body',
  bg='A pale stone corridor with cool light and a far wall of smooth grey haze, one soft '
     'out-of-focus edge framing the space between them.',
  cam='The camera holds a slow small push-in keeping her eyes in the upper third, never '
      'circling.',
  sound='Low stone-hall air, one faint rustle of a sleeve and no voices.'),
 '69': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the white-sleeved swordswoman makes one high kick that is blocked '
       'once by a blue-green sleeve in the first moment, her foot landing flat and the dust '
       'from the landing rising in a single straight line, neither of them turns or spins '
       'their body',
  bg='An open parade ground with cold dawn light on rough paving and a far bank of smooth '
     'dust haze, no lantern rows anywhere in the frame.',
  cam='The camera pushes in with small amplitude at normal speed toward the landing foot, '
      'never circling.',
  sound='One crisp cloth-on-cloth block, one heel on stone, a low grit hiss and low wind.'),
 '70': dict(detail='close', link=LINK_FACE,
  core='In an extreme close shot two short blades meet once and lock at the crossguards in '
       'the first moment, a single burst of sparks and dust lifting off the locked point and '
       'settling, the two hands holding still afterwards, neither of them turns or spins '
       'their body',
  bg='A dark timber hall with warm orange side light on rough wood and a smooth grey haze '
     'behind, no lantern rows anywhere in the frame.',
  cam='The camera holds a slow small push-in toward the locked crossguards, never circling.',
  sound='One hard metal clash, a short spark tick, low room tone and no voices.'),
 '71': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the white-sleeved swordswoman sends one wide sleeve gust across a '
       'single hanging lantern in the first moment, the lantern swinging once in a straight '
       'arc and settling while its light slides across the paving, she does not turn or '
       'spin her body',
  bg='A quiet market corner in soft daylight with pale timber stalls and a far wall of '
     'smooth haze, no lantern rows anywhere in the frame.',
  cam='The camera pans right with medium amplitude at normal speed following the single arc, '
      'never tilting and never circling.',
  sound='One soft rush of silk, a single creak of a cord, low wind and a distant crowd hush.'),
 '72': dict(detail='close', link=LINK_ACTION,
  core='In a close shot the fur-collared warrior brings one heavy palm down once onto a low '
       'wooden desk in the first moment, a wine bowl jumping and a ring of dust lifting off '
       'the boards, then leaves the hand resting flat, he does not turn or spin his body',
  bg='A rough tavern corner with one shuttered window, warm side light on dark timber and a '
     'low haze of dust.',
  cam='The camera pushes in with small amplitude at normal speed toward the bowl as it lands, '
      'never circling.',
  sound='One heavy palm on wood, a short bowl clatter, a low grit hiss and no voices.'),
 '73': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the dark-clothed swordsman blocks once with a short blade and takes '
       'half a step back in the first moment, his shoe sole raising one thin line of dust '
       'that settles behind him, he does not turn or spin his body',
  bg='An open stone terrace with cool dawn light on dark timber framing and a far wall of '
     'smooth grey haze, no lantern rows anywhere in the frame.',
  cam='The camera pushes in with small amplitude at slow speed toward the settling dust line, '
      'never circling.',
  sound='One short blade tap, a scuff of a sole on stone, a faint grit hiss and low wind.'),
 '74': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the white-sleeved swordswoman sweeps one wide sleeve once across '
       'the ground in the first moment, a low veil of dust skimming the paving in a single '
       'straight direction behind it and settling flat, she does not turn or spin her body',
  bg='An open parade ground with cold dawn light on rough paving and a far bank of smooth '
     'dust haze, no lantern rows anywhere in the frame.',
  cam='The camera pans right with medium amplitude at normal speed following the single '
      'direction, never tilting and never circling.',
  sound='One soft rush of silk, a low grit hiss, low wind over open ground and no voices.'),
 '76': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the white-haired Taoist grandmaster raises one open palm toward '
       'the sky in a single slow lift in the first moment and holds it there, the other '
       'sleeve following once and then falling still, he does not turn or spin his body',
  bg='A quiet temple courtyard with one bronze incense burner and cool morning light on '
     'grey timber framing.',
  cam='The camera pushes in with small amplitude at slow speed toward the raised palm, '
      'never circling.',
  sound='A faint rustle of two sleeves, low temple air, one distant bell and no voices.'),
 '77': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the fur-collared warrior brings one heavy palm down once onto a low '
       'wooden desk in the first moment, a wine bowl jumping and a ring of dust lifting off '
       'the boards, then leaves the hand resting flat, he does not turn or spin his body',
  bg='A rough tavern corner with one shuttered window, warm side light on dark timber and a '
     'low haze of dust.',
  cam='The camera pushes in with small amplitude at normal speed toward the bowl as it lands, '
      'never circling.',
  sound='One heavy palm on wood, a short bowl clatter, a low grit hiss and no voices.'),
 '78': dict(detail='close', link=LINK_ACTION,
  core='In a close shot the white-haired Taoist grandmaster sweeps a horsetail whisk once '
       'across within one sleeve reach in the first moment and lets it rest flat, the '
       'white hairs settling in a single straight direction, he does not turn or spin his '
       'body',
  bg='A quiet temple courtyard with one bronze incense burner and cool morning light on '
     'grey timber framing.',
  cam='The camera holds a slow small push-in toward the resting whisk, never circling.',
  sound='One soft hiss of whisk hairs, a faint sleeve rustle, low temple air and no voices.'),
 '79': dict(detail='close', link=LINK_FACE,
  core='In an extreme close shot the dark-clothed swordsman fixes one angry level stare '
       'straight at the lens in the first moment, a few loose hairs lifting once with the '
       'same draft and settling, he does not turn or spin his body',
  bg='A dark timber hall with cool side light on rough wood and a smooth grey haze behind, '
     'no lantern rows anywhere in the frame.',
  cam='The camera pushes in with small amplitude at slow speed toward his eyes, never '
      'circling.',
  sound='Low room tone, one faint rustle of fabric and no voices.'),
 '80': dict(detail='close', link=LINK_ACTION,
  core='In an extreme close shot one fist drives once toward the lens in the first moment '
       'and stops there, the knuckles holding still afterwards while a thin veil of dust '
       'catches the side light, the blue-black sleeve does not turn or spin',
  bg='A dark timber hall with cool side light on rough wood and a smooth grey haze behind, '
     'no lantern rows anywhere in the frame.',
  cam='The camera pushes in with small amplitude at normal speed toward the stopped fist, '
      'never circling.',
  sound='One short rush of air, a faint fabric snap, low room tone and no voices.'),
 '81': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the crimson-and-black heroine closes one fist into a single palm '
       'seal in the first moment and rises once into a fixed stance, one sleeve edge lifting '
       'with the same draft and settling, she does not turn or spin her body',
  bg='An open stone terrace with cool dawn light on dark timber framing and a far wall of '
     'smooth grey haze, no lantern rows anywhere in the frame.',
  cam='The camera pushes in with small amplitude at normal speed toward the sealed fist, '
      'never circling.',
  sound='One soft clap of fabric under tension, low wind, a distant drum and no voices.'),
}


def main():
    shots = [x for x in SCRIPT['shots'] if x['episode'] == 3]
    assert len(shots) == 30 and abs(sum(x['dur'] for x in shots) - 40.0) < 1e-6
    assert set(SPEC) == {x['id'] for x in shots}, set(SPEC) ^ {x['id'] for x in shots}

    out, fails, seen_seeds, detailed = [], [], {}, {}
    for s in shots:
        sid, spec = s['id'], SPEC[s['id']]
        t2 = spec.get('t2', False)
        assert t2 == (len(s['cast_pictures']) == 0), (sid, 'mode/cast_pictures 不一致')
        if t2:
            prompt, dd = ep2.build_t2va(s, spec)
            mode, refs = 't2va', []
        else:
            prompt, dd = ep2.build_ref2va(s, spec)
            mode = 'ref2va'
            refs = [v8.CAST[PIC_BY_KEY[k][0]]['file'] for k in s['cast_pictures']]
        detailed[sid] = dd

        flow = {
            'mode': 'T2VA' if t2 else 'REF2VA',
            'duration': 4,
            'aspect_ratio': '16:9', 'custom_width': 16, 'custom_height': 9,
            'resolution_preset': '768p H3', 'width': 1344, 'height': 768,
            'community_lora_profile': 'continuity',
            'performance_preset': '质量优先二采样',
            'voice_mode': 'none', 'target_dialogue': '',
            'timeline_data': '{"version":1,"items":[]}',
            'motion_smoothing': 'off', 'postprocess_mode': 'ai_upscale',
            'first_image': '', 'reference_images': refs,
            'seed': 12000 + int(sid),
        }
        # ---- 静态契约自检（与 EP2 同口径）
        used = {int(m) for m in re.findall(r'<Picture\s+(\d+)>', prompt)}
        expected = set(range(1, len(refs) + 1))
        if used != expected:
            fails.append(f'{sid}: <Picture N> {sorted(used)} != {sorted(expected)}')
        if flow['seed'] in seen_seeds:
            fails.append(f'{sid}: seed 重复 {flow["seed"]}')
        seen_seeds[flow['seed']] = sid
        for banned in ('large amplitude', 'handheld', 'negative:', 'cinematic',
                       'lantern bokeh', 'paper lantern'):
            if banned in dd.lower():
                fails.append(f'{sid}: 详细正文出现禁用触发词 {banned}')
        if not re.search(r'one single|once|one clean movement|one slow breath|in the first '
                         r'moment|in the first half|at the same moment|stands still|sits '
                         r'motionless|one compact|one short single-handed', spec['core'], re.I):
            fails.append(f'{sid}: 缺一次性动作/时序语法（或有意静镜声明）')
        if t2 and spec['no_person'] and 'no person, no face and no figure' not in spec['core']:
            fails.append(f'{sid}: T2VA 空镜缺无人声明')
        if not t2 and not re.search(r'turn or spin|neither turning|neither of them turns',
                                   spec['core']):
            fails.append(f'{sid}: REF2VA 缺禁转圈句式')
        rc, log = v6c.lint(prompt, mode, 4, 'v9ep3_' + sid)
        if rc:
            fails.append(f'{sid}: lint\n{log.strip()[:300]}')

        rec = dict(s)
        rec.update({
            'h3_mode': mode, 'h3_prompt': prompt, 'flow': flow,
            'soundscape': spec['sound'], 'non_diegetic_music': MUSIC,
            'role': s['cast_pictures'][0] if s['cast_pictures'] else None,
            'action': spec['core'], 'scene_head': spec.get('bg', spec.get('detail_text')),
            'en_core': spec['core'],
            'source_prompt_v9': True,
            'v9_hint': s['ai_video_hint'],
            'baseline': '',
        })
        out.append(rec)

    doc = {
        'title': '风云决·群侠 V9 第3集《终章》40s/30镜 可生成档',
        'source': 'templates/fengyunjue_v9_120s_script.json (episode=3)',
        'mechanism': ('REF2VA 19 shots（按剧本 cast_pictures 顺序接 1 张定妆图）'
                      '+ T2VA 11 shots（道具/空镜/远景群像，不挂人物参考图）；'
                      '有效变量只用一次性动作 / 冲突对象 / 时序措辞 / 换机制，'
                      '不铺 large amplitude 与 handheld；'
                      '63 短剑镜采用 39 镜同 seed A/B/C 探针胜出的几何约束机制。'),
        'aspect': '16:9 / 1344x768 / 768p H3',
        'total_duration': 40.0,
        'shot_count': len(out),
        'check_passed': not fails,
        'probe_ids': ['61', '63', '85', '88', '90'],
        'casts': sorted(PIC_BY_KEY),
        'seed_base': 12000,
        'prefix': 'FYJ9E3',
        'shots': out,
    }
    print('镜头数', len(out), 'REF2VA', sum(1 for x in out if x['h3_mode'] == 'ref2va'),
          'T2VA', sum(1 for x in out if x['h3_mode'] == 't2va'))
    print('自检失败', len(fails))
    for f in fails:
        print(' -', f)
    if fails:
        return 1
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print('V9_EP3_SHOTS_OK', OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
