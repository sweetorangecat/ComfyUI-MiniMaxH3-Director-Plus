#!/usr/bin/env python3
"""V8.3 · 混合模式 REF2VA + T2VA，修 V8.2 四条残留。

V8.2 实测（`docs/风云决-V8.2-实测复核与39s验证片交付.md`）后剩余的
四个问题，根因都在编译器而不是模型：

1. 空镜 05（云海）、14（鹰）近乎静止：
   - `SHOT_DETAIL['empty']` 末尾写死 `the camera stays completely still
     for the whole shot`，直接压掉 CAM 表的运镜；
   - 这类镜只挂了红色造型参考图，没有真正主体，REF2VA 的
     `spatial continuity` 又把它按在灯笼街背景上。
   修法：05/06/11/14 四个无人物镜改为 T2VA（不挂参考图，人物不再被
   参考图吸进画面：V8.2 里 06 水柱前出现红衣女子、11 红幕布里站了
   一个黑衣人，就是这个原因），正文改为「具体运动物 + 运镜」。
2. 04 道人身后的灯笼街、07/09/10 背景一律灯笼格栅：
   - `SHOT_DETAIL['close'/'mid']` 里硬编码了 paper lantern / row of
     hanging lanterns，与镜头本身的场景无关；
   - `retention_analysis` 写的是 `preserve ... spatial continuity`，
     等于要求复制参考图（定妆图是灯笼夜景）的背景。
   修法：`SHOT_DETAIL` 只写景深/材质/焦点，不再点名场景道具；
   逐镜用 `BG` 给背景（04 改庭院香炉）；`retention_analysis` 改为
   「只保留身份、服装、发型，不复制参考图的背景与打光」。
3. 运镜幅度偏保守：action 镜改成 medium 幅度 + normal/fast，
   并写清运镜的来源与终点（跟袖、跟踢、跟棍头）。
4. 13 镜为男性弓手，原片是女子四分之三侧脸拉弓：造型改挂白衣
   剑客参考图，正文改为白袖女子侧脸满弓。

其余 26 镜沿用 V8.2 已实测过的造型锚、一次性动作与六段式，
只替换背景句、景深句、retention 句与运镜句。

用法： python3 tools/v8_3_build_ref2va.py
产出： templates/fengyunjue_v8_3_39s_shots.json
"""
from __future__ import annotations
import importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'templates' / 'fengyunjue_v8_2_39s_shots.json'
OUT = ROOT / 'templates' / 'fengyunjue_v8_3_39s_shots.json'


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v8 = load('v8', 'v8_build_ref2va.py')
v82 = load('v82', 'v8_2_build_ref2va.py')
v6c = v8.v6c

# 无人物镜改走 T2VA：不挂参考图，画面里不该出现的人就不会被吸进来
T2VA_IDS = {'05', '06', '11', '14'}

# 13 镜原片是女子侧脸拉弓，造型改挂白衣剑客（xiaolongnv_v4）
CAST_PIC_OVERRIDE = {'13': 'white'}

# 景深/材质句：只写焦点与质感，不点名任何场景道具（V8.2 的灯笼就是从这里漏进全片的）
DETAIL = {
    'close': ('One soft out-of-focus edge frames a narrow strip of one side, and fine dust '
              'motes drift through the side light. The weave of the collar, the stitching '
              'along the shoulder and one loose strand of hair stay readable, while the '
              'eyelid, the fold of the ear and the jaw edge stay sharp and the far '
              'shoulder falls softly away into haze.'),
    'mid': ('Three depth layers read clearly: the ground plane below, a railing or pillar '
            'in the midground and the built structure behind. Sleeve hems, belt knots and '
            'the grain of wood stay distinct, a low drift of smoke crosses the lower '
            'third, and one cloth edge or banner leans with the same gust that moves the '
            'robe hem, so the air reads as a single direction rather than a swirl.'),
    'wide': ('Tiled eaves, a receding ground plane and a far bank of mist mark the '
             'distance, small lights receding toward the vanishing point. Banners, cart '
             'wheels and onlookers stay individually separable rather than merging into '
             'one dark mass, with cold sky light above and warm light below.'),
    'empty': ('Only the named elements are present: one thin dark silhouette, a single '
              'scored line, drifting mist and moving water, grain visible across the '
              'whole frame.'),
}

# 逐镜背景（替代 V8.2 的全局灯笼句）：只写该镜实际所在的场地
BG = {
    '01': 'Warm out-of-focus lantern rows line a night street behind her, cold mist '
          'drifting low across the paving.',
    '02': 'Snow-dusted blossom branches and a row of warm lanterns sit behind her, petals '
          'loosening in the wind.',
    '03': 'A bleached pale sky and blown-out backlight fill the space behind her, the '
          'horizon dissolving into haze.',
    '04': 'Grey roof tiles and pine boughs stand behind the courtyard, and no lanterns '
          'and no street appear anywhere in the frame.',
    '07': 'A lattice of warm paper lanterns slides out of focus behind his head, dark '
          'timber framing the edges.',
    '08': 'A timber balcony corridor with hanging lanterns rushes past behind him, rails '
          'and posts streaking into blur.',
    '09': 'Soft warm lantern glow and a blurred lattice sit behind her cheek, the night '
          'air slightly hazy.',
    '10': 'Warm candle-lantern light falls on dark lacquer behind the qin, the room '
          'falling into soft shadow.',
    '12': 'A dark timber wall with one warm lantern out of focus sits behind him, the '
          'steel edge catching a cool glint.',
    '13': 'Battle banners, a line of armoured soldiers and a pale blue sky fill the '
          'background, taut canvas snapping in the wind.',
    '15': 'Warm lantern light and blurred red pillars sit behind her, a foreground lamp '
          'softening one edge of the frame.',
    '16': 'Soft warm lantern bokeh and a blur of red silk sit behind her, the tassels '
          'catching the light.',
    '17': 'A blurred night-market crowd and warm lantern stalls drift behind her, ribbon '
          'ends lifting.',
    '18': 'A bronze mirror stand and hanging white drapes sit inside a hall, onlookers '
          'soft behind her.',
    '19': 'A temple courtyard with golden leaf light spots and moving tree shadows sits '
          'behind the raised hand, backlight edging the sleeve.',
    '20': 'A sun-dappled grove with soft green foliage and flickering leaf light sits '
          'behind the two runners.',
    '21': 'A lantern-lit stone bridge with banners sits behind him, night mist lying low '
          'over the paving.',
    '22': 'A blurred foreground shoulder frames one edge and pale cloth layers fall away '
          'behind the turning head.',
    '23': 'A stone courtyard with banners and onlookers soft behind them, dust lifting '
          'at ground level.',
    '24': 'A great bronze bell hangs on its timber frame among lit lanterns, warm light '
          'on the cast bronze.',
    '25': 'Battle banners and a night crowd stand behind him, dust kicked up low across '
          'the paving.',
    '26': 'A lantern-lit bridge with dark banners sits behind the two fighters, mist '
          'curling at their feet.',
    '27': 'Red lacquered pillars and a soft night crowd sit behind her, dust lifting '
          'from the flagstones.',
    '28': 'Blossom branches hang above and a low desk holds a qin, warm lanterns soft '
          'behind the seated figure.',
    '29': 'Dark night air with a few warm lantern points sits behind him, loose hair '
          'catching the rim light.',
    '30': 'Warm gold light and dark fabric out of focus sit behind the hands, metal and '
          'cloth catching the glow.',
}

# 运镜：action 镜提到 medium 幅度 + normal/fast，并写清跟的是什么
CAM = {
    '01': 'The camera pushes in with small amplitude at slow speed, keeping her eyes in the upper third.',
    '02': 'The camera trucks right with medium amplitude at normal speed, following the shoulder turn as petals cross the lens.',
    '03': 'The camera drifts left with medium amplitude at slow speed, letting the horse head slide out of frame.',
    '04': 'The camera trucks left with medium amplitude at normal speed, keeping pace with the wide sleeve as incense smoke streams past.',
    '07': 'The camera pushes in with medium amplitude at normal speed toward his eyes.',
    '08': 'The camera trucks right with medium amplitude at fast speed, running level with the dash as rails streak past.',
    '09': 'The camera pushes in with small amplitude at slow speed toward her cheek.',
    '10': 'The camera trucks right with medium amplitude at normal speed across the qin strings.',
    '12': 'The camera pushes in with medium amplitude at normal speed toward the blade edge.',
    '13': 'The camera tilts up with medium amplitude at normal speed behind the archer as the bow bends.',
    '15': 'The camera pushes in with medium amplitude at normal speed as the figure emerges.',
    '16': 'The camera pushes in with small amplitude at slow speed on the swaying tassels.',
    '17': 'The camera trucks left with medium amplitude at normal speed, following her look back.',
    '18': 'The camera tilts up with medium amplitude at normal speed with the rising sleeve.',
    '19': 'The camera tilts up with medium amplitude at normal speed following the raised hand.',
    '20': 'The camera trucks right with medium amplitude at fast speed, keeping both runners in frame.',
    '21': 'The camera pushes in with medium amplitude at normal speed as the blade rises.',
    '22': 'The camera trucks left with medium amplitude at normal speed as the foreground shoulder clears.',
    '23': 'The camera shakes with medium amplitude at fast speed on the kick impact.',
    '24': 'The camera pushes in with medium amplitude at normal speed toward the bell as it rocks.',
    '25': 'The camera whips right with medium amplitude at fast speed, following the staff head.',
    '26': 'The camera pushes in with medium amplitude at fast speed on the crossed staffs.',
    '27': 'The camera pushes in with medium amplitude at normal speed toward the sealed hands and the dust ring.',
    '28': 'The camera trucks left with medium amplitude at slow speed across the qin.',
    '29': 'The camera pushes in with medium amplitude at normal speed toward his glare.',
    '30': 'The camera pushes in with medium amplitude at fast speed for the flash close-up.',
}

# 覆盖 V8.2 的逐镜正文：只改 04（场景）、13（改成女子侧脸满弓）
CORE_PATCH = {
    '04': 'A white-bearded Taoist grandmaster in black-and-white wide robes brings one wide '
          'sleeve and a horse-tail whisk across the frame in a single horizontal pass from '
          'left to right inside a grey stone temple courtyard, his beard and hem trailing '
          'after the stroke, one bronze incense burner venting a ribbon of smoke that '
          'bends with the same gust, then lets the sleeve fall still.',
    '13': 'In three-quarter profile a white-sleeved swordswoman draws a longbow to full, '
          'the bowstring taut at her cheek, the nocked arrow pointing up and right, one '
          'eye narrowed along the shaft; battle banners and a dense crowd of soldiers sway '
          'behind her.',
}

# 跨镜接续句：去掉「空间连续性」，改为一律以身份/器械方向为准
LINK_FIX = {
    '04': 'The sleeve and whisk travel in the same direction as the previous figure\'s turn.',
    '05': 'The scored line rises along the same diagonal as the raised hand before it.',
    '11': 'This shot is a clean visual colour breath that separates two blocks of action.',
    '13': 'The bow and arrow point the same way as the blade\'s direction in the previous shot.',
    '14': 'The hawk glides in the same direction the arrow was aimed.',
}

# ---------- T2VA 空镜：具体运动物 + 运镜，写死「没有人」的边界 ----------
T2_CORE = {
    '05': 'A low cloud sea rolls steadily past a temple roof eave from right to left, its '
          'surface folding over the dark tile lip, while one thin sword-qi light trail '
          'cuts straight across the cloud layer in a single horizontal pass from left to '
          'right and scores a bright line in the haze that glows, thins and fades. The '
          'cloud bank keeps moving after the trail is gone, and no person and no weapon '
          'appears anywhere in the frame.',
    '06': 'A pine branch occludes the foreground; below it a single unseen sword strike '
          'cuts into the lake and throws up one huge white column of spray in one upward '
          'burst, droplets hang in the air, then the column falls back and rings spread '
          'outward across the water. No person, no figure and no shadow stands on or '
          'above the water.',
    '11': 'A pure deep crimson field fills the whole frame edge to edge as a colour '
          'curtain, one flat saturated red with a faint warm glow at its centre and '
          'slightly darker edges, empty from corner to corner. Only a barely perceptible '
          'breathing shift of the red tone slides from left to right, and the fabric '
          'surface holds nothing in front of it.',
    '14': 'A hawk glides from left to right past a single dark pagoda finial, wings held '
          'wide and still, one slow wingbeat in the middle of the pass, its small shadow '
          'sweeping across the finial. The sky behind it is almost entirely blown out to '
          'pale white and the bird stays one thin dark silhouette.',
}
T2_CAM = {
    '05': 'The camera tilts down at slow speed with medium amplitude, riding the slope '
          'of the cloud bank as far mist streams sideways across the frame.',
    '06': 'The camera jolts once at normal speed with medium amplitude on the impact, '
          'then steadied as the spray fills the midground.',
    '11': 'The camera drifts right at slow speed with small amplitude across the flat '
          'red field.',
    '14': 'The camera pans right at normal speed with medium amplitude, tracking the bird '
          'across the white sky until the finial slides out of the left edge.',
}
T2_DETAIL = {
    '05': 'Soft depth layering: lit cloud in the foreground, the eave edge in the '
          'midground, cloud and far mist receding behind, grain visible across the whole '
          'frame and highlights blooming softly.',
    '06': 'Layered depth: the blurred pine branch in front, the bright column of water in '
          'the middle distance, dark treeline and mist behind; every droplet edge catches '
          'the daylight.',
    '11': 'A completely flat, evenly saturated deep crimson field with no gradient, no '
          'vignette and no texture other than faint film grain.',
    '14': 'Almost the entire frame is open white sky with one thin dark silhouette, the '
          'finial softly grey, grain visible and highlights blooming.'
}
T2_SOUND = {
    '11': 'Low wind and a faint cloth rustle at the edge of hearing, no voices and no '
          'footsteps.'
}

# 新 retention：只保留身份，不复制参考图背景
RET = ('fully_preserved - preserve identity, clothing and hairstyle only; the background, '
       'lighting and framing of the picture are not copied.')


def pics_for(s):
    ov = CAST_PIC_OVERRIDE.get(s['id'])
    if ov:
        return [{'red': 1, 'white': 2, 'black': 3, 'taoist': 4}[ov]]
    return v8.pics_for(s)


def detail_for(kind):
    k = kind or ''
    if '特写' in k:
        return DETAIL['close']
    if '远景' in k:
        return DETAIL['wide']
    if '空镜' in k or '转场' in k:
        return DETAIL['empty']
    return DETAIL['mid']


def core_of(s):
    if s['id'] in CORE_PATCH:
        return CORE_PATCH[s['id']]
    return v82.CORE_OVERRIDE[s['id']]


def build_ref2va(s):
    pics = pics_for(s)
    labels = [f'<Picture {i}>' for i in range(1, len(pics) + 1)]
    defs = []
    for i, p in enumerate(pics, 1):
        c = v8.CAST[p]
        defs.append(f'<Picture {i}> is a generic reference image, not a first or last '
                    f'frame: the {c["label"]}, {c["desc"]}; this shot must reproduce the '
                    f'same face, hairstyle and robe colour.')
    summ = ('[reference generation] ' + ', '.join(labels) +
            ' fix the identity and costume of the figures in this shot while the '
            'camera, lighting, setting and action are generated fresh; the reference '
            'images constrain who appears, not the background or the motion.')
    ret = '\n'.join(f'{lab}: {RET}' for lab in labels)
    ident = ', '.join(f'{lab} fixes the {v8.CAST[p]["label"]}' for lab, p in zip(labels, pics))
    link = LINK_FIX.get(s['id'], v8.LINK_NOTE.get(s.get('link'), v8.LINK_NOTE['face']))
    core = core_of(s).rstrip('. ')
    dd = (f'{v8.STYLE}\n[Shot 1] {ident}. {core}. {BG[s["id"]]} '
          f'{detail_for(s.get("kind"))} {link} {CAM[s["id"]]} {v8.TAIL}')
    sound = s.get('soundscape') or ('Lantern-lit night air with a low room tone, one '
                                    'distant blade ring, fabric and hair moving close to '
                                    'the microphone, and a soft swell of wind.')
    return ('subject_definitions:\n' + '\n'.join(defs) + '\n\n'
            'summary:\n' + summ + '\n\n'
            'retention_analysis:\n' + ret + '\n\n'
            'detailed_description:\n' + dd + '\n\n'
            'overall_soundscape:\n' + sound + '\n\n'
            'non_diegetic_music:\nN/A\n')


T2_STYLE = ('Live-action wuxia photographed on 35mm film with fine grain, gentle '
            'halation and soft high-key glow. Hazy air and floating dust catch the side '
            'light, a shallow depth of field keeps the moving plane crisp, and the '
            'palette stays delicate and naturalistic.')
T2_TAIL = ('Real optical texture with visible film grain, no plastic smoothing, no game '
           'CG, no anime, no ink-wash painting, no text, no subtitle and no watermark.')


def build_t2va(s):
    sid = s['id']
    core = T2_CORE[sid].rstrip('. ')
    dd = (f'[Shot 1] {T2_STYLE} {core}. {T2_DETAIL[sid]} {T2_CAM[sid]} {T2_TAIL}')
    sound = T2_SOUND.get(sid) or s.get('soundscape') or 'Low wind and a faint rustle.'
    return ('integrated_multimodal_description:\n' + dd + '\n\n'
            'overall_soundscape:\n' + sound + '\n\n'
            'non_diegetic_music:\nN/A\n')


def main():
    data = json.loads(SRC.read_text(encoding='utf-8'))
    out, fails = [], []
    for s in data['shots']:
        t = dict(s)
        fl = dict(t['flow'])
        if t['id'] in T2VA_IDS:
            t['h3_mode'] = 't2va'
            t['h3_prompt'] = build_t2va(t)
            fl['mode'] = 'T2VA'
            fl['reference_images'] = []
            fl['first_image'] = ''
            fl['voice_mode'] = 'none'
            t['cast_pictures'] = []
            mode, dur = 't2va', 4
        else:
            pics = pics_for(t)
            t['h3_mode'] = 'ref2va'
            t['h3_prompt'] = build_ref2va(t)
            fl['mode'] = 'REF2VA'
            fl['first_image'] = ''
            fl['voice_mode'] = 'none'
            fl['reference_images'] = [v8.CAST[p]['file'] for p in pics]
            t['cast_pictures'] = [v8.CAST[p]['key'] for p in pics]
            mode, dur = 'ref2va', 4
        t['flow'] = fl
        rc, log = v6c.lint(t['h3_prompt'], mode, dur, 'v83_' + t['id'])
        if rc:
            fails.append((t['id'], log.strip()[:400]))
        out.append(t)
    print('镜头数', len(out), 'REF2VA', sum(1 for x in out if x['h3_mode'] == 'ref2va'),
          'T2VA', sum(1 for x in out if x['h3_mode'] == 't2va'))
    print('自检失败', len(fails))
    for sid, log in fails[:8]:
        print('---', sid, '\n', log)
    data['shots'] = out
    data['title'] = '风云决·群侠 V8.3 39s（混合 REF2VA/T2VA，无灯笼串场，重写运镜）'
    data['mechanism'] = 'REF2VA 26 shots + T2VA 4 empty shots; per-shot BG; identity-only retention'
    data['check_passed'] = not fails
    data['probe_ids'] = ['04', '05', '06', '11', '13', '14']
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print('产出', OUT)
    return 1 if fails else 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
