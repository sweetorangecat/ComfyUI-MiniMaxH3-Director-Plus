#!/usr/bin/env python3
"""V9 第 2 集《谁发的英雄帖》30 镜「可生成档」编译器。

V9 剧本层（`templates/fengyunjue_v9_120s_script.json`）给的是中文剧作信息：
beat / cast / conflict / ai_video_hint / cast_pictures / 时间码。
本编译器把它落到真正能投 ComfyUI 的 H3 六段式提示词与 flow 组流字段，
不生成视频、不改任何已交付成片。

机制分配（沿用 V8.3–V8.6 已实测的结论）：
  * cast_pictures 非空 → REF2VA，按剧本顺序把 1–2 张定妆图接成 <Picture N>
  * cast_pictures 为空 → T2VA，不挂人物参考图，避免参考图把人吸进空镜
  * 「八人」群像 44/59 也走 T2VA，但只写远景小剪影，不锁脸（AI 友好，免八人同框大调度）
  * 有效变量只用「一次性动作 / 冲突对象 / 时序措辞 / 换 T2VA 机制」；
    V8.4 5 镜已证 large amplitude / handheld 2/3 完全无效，一律不铺
  * 短剑镜沿用 V8.4 的「贴胸 + 护格可辨 + 不举过肩」姿态法，压住长杆先验
  * 纯空镜一律写 `no person, no face and no figure`，31 手部特写写 `no second person and no face`

自检：`v6_h3_compile.lint`（ref2va / t2va, duration 4）+ <Picture N> 编号、
reference_images、seed 唯一性、禁用触发词，全过才写盘（build-all-then-write）。

用法： python3 tools/v9_build_ep2_shots.py
产出： templates/fengyunjue_v9_ep2_40s_shots.json
"""
from __future__ import annotations
import importlib.util, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v84 = load('v84', 'v8_4_build_ref2va.py')      # 提供 8 张定妆图 CAST / KEY2NUM
v83 = v84.v83                                  # DETAIL / T2_STYLE / T2_TAIL
v8 = v84.v8                                    # STYLE / TAIL / LINK_NOTE
v6c = v8.v6c

SCRIPT = json.load(open(ROOT / 'templates' / 'fengyunjue_v9_120s_script.json'))
OUT = ROOT / 'templates' / 'fengyunjue_v9_ep2_40s_shots.json'
PIC_BY_KEY = {c['key']: (num, c) for num, c in v8.CAST.items()}
assert len(PIC_BY_KEY) == 8

# ---------------------------------------------------------------- 逐镜英文表
# core = 一次性动作 + 冲突对象 + 时序措辞；bg 一律正向替代，不写灯笼虚化光斑簇；
# cam 只用 small/medium amplitude（V8.4 已证 large/handheld 2/3 无效）。
LINK_ACTION = 'The motion direction continues directly from the previous shot.'
LINK_FACE = 'The gaze and weapon direction match those of the previous shot.'

SPEC = {
 # ------------------------------------------------ T2VA 12 镜（含 31/44/59 例外）
 '31': dict(t2=True, detail='close', no_person=False,
  core='An extreme close-up of one hand slapping a folded hero-post letter down onto a dark '
       'wooden desk, the vermilion seal still wet with one single character readable on the '
       'paper, the impact finishing in the first moment; the fingers flatten once and stay '
       'flat, one paper corner lifting a beat later and settling, no second person and no '
       'face anywhere in the frame',
  detail_text='The fibrous paper grain, the ridged vermilion ink and the worn wood grain stay '
              'sharp under a soft side light, dust motes drifting through one bright beam, the '
              'far edge of the desk falling away into haze.',
  cam='The camera holds a slow small push-in toward the wet seal, keeping the letter in the '
      'upper third and never circling.',
  sound='One sharp slap of paper on wood, a low room tone, a faint rustle of the settling '
        'corner and a distant wind outside.'),
 '43': dict(t2=True, detail='empty', no_person=True,
  core='An empty river ferry landing at dawn with a low band of mist sliding horizontally '
       'across the water, one mooring rope swaying once in a straight draft and settling, '
       'no person, no face and no figure appears anywhere in the frame',
  detail_text='Wet stone steps in the foreground, the rope and a single wooden post in the '
              'midground, a far bank of reeds receding into mist, film grain visible across '
              'the whole frame.',
  cam='The camera pans right with small amplitude at slow speed following the mist, never '
      'tilting and never circling.',
  sound='Water lapping softly at stone, one creak of the rope, low wind and a distant bell.'),
 '44': dict(t2=True, detail='wide', no_person=False,
  core='A wide distant view of eight riders crossing an open ridge in one direction, small '
       'silhouettes against bright sky, their banners all leaning in the same straight gust, '
       'no close face and no front-facing portrait anywhere in the frame, the riders passing '
       'in the first half of the shot and the ridge settling to empty afterwards',
  detail_text=v83.DETAIL['wide'],
  cam='The camera holds a slow small push-in toward the passing riders, never circling.',
  sound='A low swell of hoofbeats passing once, banners snapping in one gust, wind over open '
        'ground.'),
 '45': dict(t2=True, detail='empty', no_person=True,
  core='One thin bright sword-trail cuts horizontally across a sea of cloud and is gone, the '
       'cloud bank closing behind it in the first moment, no person, no face and no figure '
       'appears anywhere in the frame',
  detail_text='Only the named elements are present: one single scored line of light, a moving '
              'cloud edge and fine grain across the whole frame, with clear depth between the '
              'near mist and the far sky.',
  cam='The camera pans left with small amplitude at normal speed following the single '
      'horizontal line, never circling.',
  sound='A short high blade ring, low wind across cloud and a fading airy wash.'),
 '46': dict(t2=True, detail='empty', no_person=True,
  core='A sword-strike hits the surface of still water and throws one tall column of white '
       'water straight up in the first moment, the column hanging at its peak then breaking '
       'into a wide ring of spray and mist while one bright light catches it, no person, no '
       'face and no figure appears anywhere in the frame',
  detail_text='The near water plane, the rising column and a far bank of haze give three '
              'readable depth layers, droplets catching one bright highlight and film grain '
              'visible across the whole frame.',
  cam='The camera pushes in with small amplitude at normal speed toward the rising column, '
      'never tilting and never circling.',
  sound='One hard crack of water, a heavy rising rush of spray, then a soft patter settling '
        'into wind.'),
 '47': dict(t2=True, detail='empty', no_person=True,
  core='One eagle passes once across a pagoda spire against an almost white bright sky, its '
       'wings held level, and is gone in the first moment, no person, no face and no figure '
       'appears anywhere in the frame',
  detail_text='The spire tip in the foreground, the eagle path in the midground and a far wash '
              'of blown-out sky recede behind, with soft halation around the bright source and '
              'visible grain.',
  cam='The camera holds a small pan right following the eagle at slow speed, never circling.',
  sound='One distant cry, high thin wind around the spire and a faint rustle of banners.'),
 '48': dict(t2=True, detail='empty', no_person=True,
  core='A large bronze bell trembles once after a single strike, a thin veil of dust drifting '
       'diagonally across its face in one straight draft, no person, no face and no figure '
       'appears anywhere in the frame',
  detail_text='The bell rim in the foreground, the dust veil in the midground and a dark timber '
              'hall receding behind, highlights blooming softly and grain visible across the '
              'whole frame.',
  cam='The camera holds a slow small push-in toward the bell rim, never tilting and never '
      'circling.',
  sound='One deep bell stroke with a long decay, a faint dry rustle of dust and low room tone.'),
 '51': dict(t2=True, detail='empty', no_person=True,
  core='One small eagle drifts once across a wide open blue sky, a thin high cloud sliding in '
       'the same direction, no person, no face and no figure appears anywhere in the frame',
  detail_text='Only the named elements are present: a small dark silhouette, one thin cloud '
              'line and an open bright sky, with soft halation and visible grain across the '
              'whole frame.',
  cam='The camera holds a very slow small pan right following the silhouette, never circling.',
  sound='High thin wind, one distant cry and a faint rustle of far banners.'),
 '52': dict(t2=True, detail='empty', no_person=True,
  core='A row of tall banners leans once in a single straight gust and holds that slant, a low '
       'band of dust sliding along the ground in the same direction, no person, no face and no '
       'figure appears anywhere in the frame',
  detail_text='Banner hems in the foreground, the low dust band in the midground and a far pale '
              'wall receding behind, one bright highlight source and visible grain across the '
              'whole frame.',
  cam='The camera holds a slow small push-in along the line of banners, never circling.',
  sound='One gust of wind through heavy cloth, a dry hiss of dust and a distant low drum.'),
 '58': dict(t2=True, detail='empty', no_person=True,
  core='Eight identical hero-post letters lie in eight directions on a stone surface, one '
       'corner of each lifting at the same moment in a single straight gust and settling flat '
       'again, no person, no face and no figure appears anywhere in the frame',
  detail_text='Only the named elements are present: eight paper corners, the vermilion seals '
              'and scored stone, with a shallow depth of field keeping the near letter crisp '
              'and the far ones soft.',
  cam='The camera holds a slow small push-in toward the nearest wet seal, never tilting and '
      'never circling.',
  sound='One short gust across paper, eight faint rustles overlapping, and low wind over stone.'),
 '59': dict(t2=True, detail='wide', no_person=False,
  core='A wide distant view of one crossroads where eight riders pass through one after '
       'another in the same direction, small silhouettes never filling the frame together, the '
       'last rider leaving in the first moment of the closing beat, no close face and no '
       'front-facing portrait anywhere in the frame',
  detail_text=v83.DETAIL['wide'],
  cam='The camera holds a slow small pan right across the crossroads, never circling.',
  sound='Hoofbeats passing in eight small clusters, one low gust of wind and a distant blade '
        'ring.'),
 '60': dict(t2=True, detail='empty', no_person=True,
  core='Eight hero-post letters slide together into one single stack in one clean movement, the '
       'top letter showing one wet vermilion seal, then the stack lies still on dark wood, no '
       'person, no face and no figure appears anywhere in the frame',
  detail_text='Only the named elements are present: the stacked paper edges, one vermilion seal '
              'and worn wood grain, with a shallow depth of field and one bright highlight on '
              'the wet ink.',
  cam='The camera holds a slow small push-in toward the single seal, keeping the upper centre '
      'open and quiet, never circling.',
  sound='Eight soft paper slides converging into one, a low wooden room tone and a distant '
        'wind outside.'),

 # ------------------------------------------------ REF2VA 18 镜
 '32': dict(detail='mid', link=LINK_ACTION,
  core='In a medium close shot the white-haired Taoist grandmaster sweeps a horse-tail whisk '
       'once across a low table, the hero-post letter lifting and landing flat in his palm, '
       'his white hair and beard barely moving, the whole movement finishing in the first '
       'moment and the frame settling afterwards; he does not turn or spin his body',
  bg='A quiet temple courtyard with one bronze incense burner behind him, cool morning light '
     'on grey timber framing, the far wall a smooth grey haze.',
  cam='The camera pushes in with small amplitude at slow speed toward the letter in his palm.',
  sound='One soft whisk of the whisk through air, paper landing in a palm, a low temple room '
        'tone and a distant bell.'),
 '33': dict(detail='close', link=LINK_FACE,
  core='In a tight close-up the dark-clothed swordsman lifts the tip of a short straight blade '
       'one inch to catch the corner of a hero-post letter, his eyes dropping once to the wet '
       'vermilion character and then fixing back on the lens, all in one single movement that '
       'finishes in the first moment; the blade never rises above his own shoulder and he does '
       'not turn or spin his body',
  bg='Dark night air with a few small warm light points sits behind him, one soft '
     'out-of-focus edge at the side of the frame.',
  cam='The camera holds a short push-in with small amplitude at slow speed toward his eyes.',
  sound='A faint blade ring, one small scrape of paper, fabric moving close to the microphone '
        'and low night wind.'),
 '34': dict(detail='close', link=LINK_ACTION,
  core='In a close-up the brown-clad archer presses a bowstring down once onto a hero-post '
       'letter on a wooden table, his knuckles tightening and then holding still, the bow used '
       'only as a weight and no arrow anywhere in the frame, the movement finishing in the '
       'first moment; he does not turn or spin his body',
  bg='A plain campaign table with a coil of rope and a low lamp, cold dawn light on rough '
     'timber behind.',
  cam='The camera pushes in with small amplitude at slow speed toward the tightening knuckles.',
  sound='One soft creak of bowstring, paper pressing flat, a low room tone and distant '
        'hoofbeats.'),
 '35': dict(detail='mid', link=LINK_ACTION,
  core='In a medium close shot the fur-collared warrior brings one heavy palm down once onto a '
       'low wooden desk, a wine bowl jumping half an inch and the hero-post letter beside it '
       'staying flat, the bowl settling again in the first moment and then the frame holds '
       'still; he does not turn or spin his body',
  bg='A rough tavern corner with one shuttered window, warm side light on dark timber and a '
     'low haze of dust.',
  cam='The camera pushes in with small amplitude at normal speed toward the bowl as it lands.',
  sound='One heavy palm on wood, a wine bowl ringing once, a short ring of dust settling and '
        'low tavern room tone.'),
 '36': dict(detail='close', link=LINK_FACE,
  core='In a medium close shot the white-sleeved swordswoman draws one wide sleeve inward once, '
       'the hero-post letter sliding into the sleeve and her face turning slightly to a soft '
       'side light, the movement finishing in the first moment and the sleeve falling still '
       'afterwards; she does not turn or spin her body',
  bg='A pale stone corridor with cool light and a soft out-of-focus foreground edge, the far '
     'end a smooth grey haze.',
  cam='The camera holds a slow small push-in toward her calm profile.',
  sound='One soft rustle of wide silk, a faint slide of paper, low stone-hall air and a '
        'distant wind.'),
 '37': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the crimson-and-black heroine sits still on a black horse while one '
       'hoof comes down once onto a hero-post letter in the near foreground, the dark horse '
       'shoulder passing across part of the frame in the same movement and her face staying '
       'clear above it, the hoof landing in the first moment; she does not turn or spin her body',
  bg='An open road at dawn with cold mist low across the paving and a far line of bare trees, '
     'no lantern rows anywhere in the frame.',
  cam='The camera holds a slow small push-in keeping her eyes in the upper third.',
  sound='One hard hoof on stone, a short snort, a low gust across open ground and a faint '
        'rustle of the mantle.'),
 '38': dict(detail='mid', link=LINK_ACTION,
  core='In a medium close shot the twin-bun young heroine bends down once to pick up a '
       'hero-post letter from the ground, both braids swinging once and settling, a small '
       'unspoken smile on her face as she straightens, the whole movement finishing in the '
       'first moment; she does not turn or spin her body',
  bg='A quiet market corner in soft daylight with pale timber stalls and a far wall of smooth '
     'haze, no lantern rows anywhere in the frame.',
  cam='The camera pushes in with small amplitude at slow speed toward her smile.',
  sound='One soft rustle of cloth as she bends, a faint lift of paper, low market air and a '
        'distant blade ring.'),
 '39': dict(detail='mid', link=LINK_ACTION,
  # 收敛版：同 seed A/B/C 探针（FYJ9F）胜出的 B 版，逐字沿用已验证 CORE。
  # 旧版「贴胸 + 护格 + 不举过肩」姿态法换场景后复发出一人长直剑；
  # B 版改用贴身近景 + 刀尖入木 + 一臂可及的几何约束压住 H3 兵器长度先验。
  # 见 docs/风云决-V9-第三集可生成档与39镜短剑收敛.md
  core='In a tight close shot on the right fist and the timber post the blue-green '
       'robed swordsman makes one short forward jab that drives the blade tip and the '
       'hero-post letter into the wood, the round crossguard and wrapped hilt staying '
       "against his chest and the tip stopping in the post within one forearm's reach, "
       'his left hand out of frame, then the blade holds still against the wood; he '
       'does not turn or spin his body',
  bg='A plain timber veranda with cool daylight and a far bank of mist, no lantern rows '
     'anywhere in the frame.',
  cam='The camera pushes in with small amplitude at normal speed toward the pinned letter.',
  sound='One short thud of a blade tip into wood, a faint paper rustle, a low gust and a '
        'distant blade ring.'),
 '40': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the crimson-and-black heroine completes one single mounting movement '
       'onto a black horse, her crimson mantle lifting once in a straight gust and settling as '
       'she settles in the saddle, the movement finishing in the first moment and the frame '
       'holding still afterwards; she does not turn or spin her body',
  bg='An open road at dawn with cold mist low across the paving and a far line of bare trees, '
     'no lantern rows anywhere in the frame.',
  cam='The camera holds a slow small push-in keeping her in the upper third.',
  sound='One leather creak, a short hoof shift, a low gust across open ground and the mantle '
        'settling.'),
 '41': dict(detail='wide', link=LINK_ACTION,
  core='In a wide medium shot the dark-clothed swordsman passes once at a low crouch across a '
       'flight of stone steps, his robe hem and loose hair all leaning in one single direction, '
       'the crossing finishing in the first moment and the steps left empty afterwards; he does '
       'not turn or spin his body',
  bg='Grey stone steps with cold morning mist and a far timber gate receding into haze.',
  cam='The camera pans right with medium amplitude at normal speed following the single '
      'direction of the crossing.',
  sound='One quick rush of footsteps on stone, a short gust of wind, fabric passing close to '
        'the microphone and low open air.'),
 '42': dict(detail='wide', link=LINK_ACTION,
  core='In a medium shot the dark-clothed swordsman and the white-sleeved swordswoman make one '
       'single leap in the same direction through a forest path, both robe hems leaning in one '
       'straight gust, neither crossing the other line and neither turning, the leap finishing '
       'in the first moment and both landing still; they do not turn or spin their bodies',
  bg='A wooded path with pale trunks receding into cool mist and a low band of drifting haze.',
  cam='The camera pans right with medium amplitude at normal speed following the shared '
      'direction.',
  sound='One shared rush of footsteps and cloth, a short gust through leaves, low forest air '
        'and a distant blade ring.'),
 '49': dict(detail='wide', link=LINK_FACE,
  core='In a wide shot the brown-clad archer stands still with a strung longbow held low, one '
       'eye fixed on a point beyond the frame, while a dense formation of armoured soldiers '
       'and tall banners sits motionless behind him, no charge and no one moving in the '
       'background, and he does not turn or spin his body',
  bg='An open parade ground with a receding line of armoured soldiers, banners all leaning in '
     'the same straight gust and a far bank of dust, cold sky light above.',
  cam='The camera holds a slow small push-in toward the still bow, never circling.',
  sound='A low massed room tone of armour, one gust through heavy banners, distant hoofbeats '
        'and a faint blade ring.'),
 '50': dict(detail='wide', link=LINK_ACTION,
  core='In a medium wide shot the brown-clad archer draws a longbow to full in one single pull, '
       'the string taut at his cheek and the nocked arrow pointing up and right, one eye '
       'narrowed along the shaft, the pull finishing in the first moment and the drawn bow held '
       'perfectly still afterwards without releasing the arrow; he does not turn or spin his '
       'body',
  bg='An open parade ground with banners leaning in one straight gust and a far bank of dust, '
     'cold sky light above and warm light below.',
  cam='The camera pushes in with small amplitude at normal speed toward the narrowed eye.',
  sound='One hard creak of the bowstring drawn to full, a low gust through banners, then a '
        'held silence with distant armour.'),
 '53': dict(detail='mid', link=LINK_FACE,
  core='In a medium close shot the crimson-and-black heroine lifts her gaze once to a point '
       'beyond the lens and holds it, the pearl tassels at her hairpin staying perfectly still, '
       'one slow breath and then the frame settles, the movement finishing in the first '
       'moment; she does not turn or spin her body',
  bg='An open stone terrace with cool dawn light on dark timber framing and a far wall of '
     'smooth grey haze, no lantern rows anywhere in the frame.',
  cam='The camera holds a slow small push-in keeping her eyes in the upper third.',
  sound='A low open-air room tone, one faint rustle of the mantle, a distant blade ring and '
        'low wind.'),
 '54': dict(detail='mid', link=LINK_ACTION,
  core='In a medium shot the white-haired Taoist grandmaster raises one open palm upward once '
       'in a Taiji opening, the other sleeve following and then falling still, his beard and '
       'hem settling after the lift, the movement finishing in the first moment; he does not '
       'turn or spin his body',
  bg='A quiet temple courtyard with one bronze incense burner and cool morning light on grey '
     'timber framing.',
  cam='The camera pushes in with small amplitude at slow speed toward the raised palm.',
  sound='One soft rush of wide cloth, a low temple room tone, a faint breath and a distant '
        'bell.'),
 '55': dict(detail='mid', link=LINK_FACE,
  core='In a medium close shot the twin-bun young heroine turns back once over one shoulder '
       'with a quick bright smile, both braids swinging once and settling, her ribbon ends '
       'lifting in the same straight gust, the movement finishing in the first moment and her '
       'gaze holding afterwards; she does not turn or spin her body',
  bg='A quiet market corner in soft daylight with pale timber stalls and a far wall of smooth '
     'haze, no lantern rows anywhere in the frame.',
  cam='The camera holds a slow small push-in toward her smile.',
  sound='One soft rustle of cloth and braids, low market air, a faint breath and distant '
        'hoofbeats.'),
 '56': dict(detail='mid', link=LINK_FACE,
  core='In a medium shot the brown-clad archer lowers a longbow once and looks back over one '
       'shoulder, the bow coming to rest at his side and the armoured formation staying still '
       'behind him, the movement finishing in the first moment and the frame holding '
       'afterwards; he does not turn or spin his body',
  bg='An open parade ground with a receding line of armoured soldiers, banners leaning in one '
     'straight gust and a far bank of dust.',
  cam='The camera pushes in with small amplitude at slow speed toward the glance back.',
  sound='One soft creak of the bowstring easing, a low massed room tone of armour and one gust '
        'through banners.'),
 '57': dict(detail='close', link=LINK_FACE,
  core='In a medium close shot the white-sleeved swordswoman holds a calm profile on one side '
       'of the frame while the dark-clothed swordsman lifts his eyes once on the other side, '
       'the two of them never looking at each other and never crossing the frame, both held '
       'apart by a soft out-of-focus band of haze, the single lift finishing in the first '
       'moment; neither of them turns or spins their body',
  bg='A pale stone corridor with cool light and a far wall of smooth grey haze.',
  cam='The camera holds a slow small push-in toward the narrow band of haze between them.',
  sound='A low stone-hall air, one faint rustle of two sleeves, a distant blade ring and no '
        'voices.'),
}

MUSIC = ('A mid-tempo Mandarin rock arrangement drives a steady kick drum on every beat, '
         'with rapid plucked-string arpeggios and a sustained bowed string line above it. '
         'The drum accent lands on each cut and the final phrase thins out into a fade.')


def build_ref2va(s, spec):
    pics = [PIC_BY_KEY[k][0] for k in s['cast_pictures']]
    labels = [f'<Picture {i}>' for i in range(1, len(pics) + 1)]
    defs = [f'<Picture {i}> is a generic reference image, not a first or last frame: '
            f'the {v8.CAST[p]["label"]}, {v8.CAST[p]["desc"]}; this shot must reproduce the '
            f'same face, hairstyle and robe colour.' for i, p in enumerate(pics, 1)]
    summ = ('[reference generation] ' + ', '.join(labels) +
            ' fix the identity and costume of the figures in this shot while the camera, '
            'lighting, setting and action are generated fresh; the reference images constrain '
            'who appears, not the background or the motion.')
    ret = '\n'.join(f'{lab}: fully_preserved - preserve identity, clothing and hairstyle only; '
                    f'the background, lighting and framing of the picture are not copied.'
                    for lab in labels)
    ident = ', '.join(f'{lab} fixes the {v8.CAST[p]["label"]}'
                      for lab, p in zip(labels, pics))
    dd = (f'{v8.STYLE}\n[Shot 1] {ident}. {spec["core"]}. {spec["bg"]} '
          f'{v83.DETAIL[spec["detail"]]} {spec["link"]} {spec["cam"]} {v8.TAIL}')
    return ('subject_definitions:\n' + '\n'.join(defs) + '\n\n'
            'summary:\n' + summ + '\n\n'
            'retention_analysis:\n' + ret + '\n\n'
            'detailed_description:\n' + dd + '\n\n'
            'overall_soundscape:\n' + spec['sound'] + '\n\n'
            'non_diegetic_music:\nN/A\n'), dd


def build_t2va(s, spec):
    dd = (f'[Shot 1] {v83.T2_STYLE} {spec["core"]}. {spec["detail_text"]} {spec["cam"]} '
          f'{v83.T2_TAIL}')
    return ('integrated_multimodal_description:\n' + dd + '\n\n'
            'overall_soundscape:\n' + spec['sound'] + '\n\n'
            'non_diegetic_music:\nN/A\n'), dd


def main():
    shots = [x for x in SCRIPT['shots'] if x['episode'] == 2]
    assert len(shots) == 30 and abs(sum(x['dur'] for x in shots) - 40.0) < 1e-6
    assert set(SPEC) == {x['id'] for x in shots}

    out, fails, seen_seeds, detailed = [], [], {}, {}
    for s in shots:
        sid, spec = s['id'], SPEC[s['id']]
        t2 = spec.get('t2', False)
        assert t2 == (len(s['cast_pictures']) == 0), (sid, 'mode/cast_pictures 不一致')
        if t2:
            prompt, dd = build_t2va(s, spec)
            mode, refs = 't2va', []
        else:
            prompt, dd = build_ref2va(s, spec)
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
        # ---- 静态契约自检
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
                         r'motionless|one compact|one short single-handed|'
                         r'one short forward jab|holds still', spec['core'], re.I):
            fails.append(f'{sid}: 缺一次性动作/时序语法（或有意静镜声明）')
        if t2 and spec['no_person'] and 'no person, no face and no figure' not in spec['core']:
            fails.append(f'{sid}: T2VA 空镜缺无人声明')
        if not t2 and not re.search(r'turn or spin|neither turning|neither of them turns',
                                   spec['core']):
            fails.append(f'{sid}: REF2VA 缺禁转圈句式')
        rc, log = v6c.lint(prompt, mode, 4, 'v9ep2_' + sid)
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
            'baseline': '',  # 账本由 v9_build_ledger.py 从 u11_api.json 生成
        })
        out.append(rec)

    doc = {
        'title': '风云决·群侠 V9 第2集《谁发的英雄帖》40s/30镜 可生成档',
        'source': 'templates/fengyunjue_v9_120s_script.json (episode=2)',
        'mechanism': ('REF2VA 18 shots（按剧本 cast_pictures 顺序接 1–2 张定妆图）'
                      '+ T2VA 12 shots（道具/空镜/远景群像，不挂人物参考图）；'
                      '有效变量只用一次性动作 / 冲突对象 / 时序措辞 / 换机制，'
                      '不铺 large amplitude 与 handheld；短剑沿用贴胸姿态法。'),
        'aspect': '16:9 / 1344x768 / 768p H3',
        'total_duration': 40.0,
        'shot_count': len(out),
        'check_passed': not fails,
        'probe_ids': ['31', '32', '39', '46', '60'],
        'casts': sorted(PIC_BY_KEY),
        'seed_base': 12000,
        'prefix': 'FYJ9E2',
        'shots': out,
    }
    print('镜头数', len(out), 'REF2VA', sum(1 for x in out if x['h3_mode'] == 'ref2va'),
          'T2VA', sum(1 for x in out if x['h3_mode'] == 't2va'))
    print('自检失败', len(fails))
    for f in fails[:15]:
        print('---', f)
    if fails:
        return 1
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    print('产出', OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
