#!/usr/bin/env python3
"""V8 · 机制换轨：REF2VA 定妆参考图 + 39s 单遍验证片（30 镜）。

背景：V7.2–V7.8 全部是零首帧 T2VA，90 个独立片段每镜重抽一张脸，本质是
「90 张互不相干的明信片」。V7 曾用 24 个静态定妆首帧 I2VA，被静态半身像
压掉动作；V7.1 用 9 个 I2VA 与 T2VA 混拼，画风硬拼。本版改用 U11 工作流
原生支持的 REF2VA（U22 混合底模已在节点 2），把 4 张定妆图放进
reference_image_1..N：模型逐镜被同一张脸约束，但不受首帧构图束缚。

提示词改 H3 REF2VA 六段式（subject_definitions / summary /
retention_analysis / detailed_description / overall_soundscape /
non_diegetic_music），并继承 V7.8 已验证的三条修法：风格宪法瘦身、
负面句按正文裁剪、抽象持续动作改一次性动作。

用法： python3 tools/v8_build_ref2va.py
产出： templates/fengyunjue_v8_39s_ref2va_shots.json
"""
from __future__ import annotations
import importlib.util, json, re, sys, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'templates' / 'fengyunjue_v7_2_39s_shots.json'
OUT = ROOT / 'templates' / 'fengyunjue_v8_39s_ref2va_shots.json'


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v6c = load('v6c', 'v6_h3_compile.py')

# ---------- 4 个固定造型：定妆图 → 视觉锚 ----------
# 文件名为 ComfyUI input/ 下已存在的 V4 定妆图（V7.1 的 9 个 I2VA 用过并出片）
CAST = {
    1: dict(file='dongfang_v4.jpg', key='red',
            label='crimson-and-black heroine',
            desc='a young woman in embroidered crimson robes under a black mantle, '
                 'dark hair pinned high with a floral forehead ornament and dangling '
                 'pearl hairpins, a straight slender sword at her hip, clear full face '
                 'with steady eyes'),
    2: dict(file='xiaolongnv_v4.jpg', key='white',
            label='white-sleeved swordswoman',
            desc='a young woman in plain wide-sleeved white robes with a single silver '
                 'hairpin, long black hair loosely tied, a thin straight sword, cool '
                 'detached expression and clear full face'),
    3: dict(file='yangguo_v4.jpg', key='black',
            label='dark-clothed swordsman',
            desc='a young man with loose black hair and a high-bound topknot in dark '
                 'fitted clothes with an embroidered collar, a long sword, sharp brows '
                 'and an intense clear full face'),
    4: dict(file='zhangsanfeng_v4.jpg', key='taoist',
            label='white-haired Taoist grandmaster',
            desc='an elder with long white hair and beard in black-and-white wide '
                 'robes, a horse-tail whisk in hand, calm clear full face'),
}

ROLE2PIC = {'red': 1, 'gold': 1, 'twin': 2, 'white': 2,
            'black': 3, 'blue': 3, 'fur': 3, 'taoist': 4}

# 需要两个造型同框的镜（原片靠色块并置建立关系）
DUAL = {'20': [3, 2], '23': [2, 3], '26': [3, 3], '28': [3, 2]}

# 空镜 / 无角色镜：带主调造型做色彩与空间连续性参照
NO_ROLE_FALLBACK = {'05': 1, '06': 1, '11': 1, '14': 1, '30': 3}

STYLE = ('Live-action wuxia photographed on 35mm film with fine grain, gentle '
         'halation and soft high-key glow. Hazy mist and floating dust catch the '
         'side light, shallow depth of field keeps faces legible, and the palette '
         'stays delicate and naturalistic with real fabric weight and visible '
         'embroidery.')

TAIL = ('The frame keeps layered foreground, midground and background depth with '
        'open bright midtones, legible shadow detail and one genuinely bright '
        'highlight source. Real skin texture, no plastic smoothing, no game CG, '
        'no anime, no ink-wash painting, no text, no subtitle and no watermark.')

LINK_NOTE = {
    'face': 'The gaze and weapon direction match those of the previous shot.',
    'action': 'The motion direction continues directly from the previous shot.',
    'breath': 'This shot is a clean visual breath that separates two blocks of action.',
}

# 按景别补具体可见元素（不是风格宪法）：镜头里真实存在的物件、光位与材质
SHOT_DETAIL = {
    'close': ('A paper lantern with a visible woven bamboo rib sits out of focus behind '
              'the head, its candle throwing one warm oval onto the cheek. Fine dust '
              'motes cross the light beam, the weave of the collar and the stitching '
              'along the shoulder stay readable, and a single stray hair catches the '
              'rim light. The eyelid, the fold of the ear and the edge of the jaw are '
              'sharp while the far shoulder falls softly away into the haze.'),
    'mid': ('Stone paving, a timber balcony rail and a row of hanging lanterns give '
            'three readable depth layers, with the nearest lantern slightly soft at '
            'one edge of the frame. Sleeve hems, belt knots and the grain of the wood '
            'are all distinct, and a low drift of woodsmoke crosses the lower third. '
            'One banner behind leans with the same gust that moves the robe hem, so '
            'the air in the frame reads as a single direction rather than a swirl.'),
    'wide': ('Tiled eaves, a receding flagstone street and a far bank of mist mark the '
             'distance, while a few small lanterns recede in size toward the vanishing '
             'point. Banners, a cart wheel and the silhouettes of onlookers stay '
             'individually separable rather than merging into one dark mass. Cold '
             'sky light sits above and warm lantern light sits below, giving two '
             'separate colour temperatures inside one frame.'),
    'empty': ('Only the named objects are present: a paper lantern shade, one candle '
              'flame, a dark timber beam, a patch of mist and the edge of a tiled eave. '
              'The candle bends once under a gust and the light on the paper shade '
              'narrows to a single ring before settling. No figure, no face, no hand '
              'and no glowing orb enters the frame, and the camera stays completely '
              'still for the whole shot.'),
}


def detail_for(kind):
    k = kind or ''
    if '特写' in k:
        return SHOT_DETAIL['close']
    if '空镜' in k or '转场' in k:
        return SHOT_DETAIL['empty']
    if '远景' in k:
        return SHOT_DETAIL['wide']
    return SHOT_DETAIL['mid']

# ---------- 抽象持续动作 → 一次性动作（V7.8 已验证） ----------
CLEAN = [
    (r'\bspins into\b', 'steps into'),
    (r'\bspins\b', 'steps once'),
    (r'\btwirls?\b', 'lifts once'),
    (r'\bturns back\b', 'looks back over one shoulder'),
    (r'\bturns her cheek\b', 'holds her cheek in three-quarter profile'),
    (r'\bsweeps?\b', 'drives'),
    (r'\bin one fast arc\b', 'in one straight line'),
    (r'\bswinging\b', 'lifting'),
    (r'\bwhirling\b', 'single'),
    (r'\barc\b', 'straight line'),
]

# 需要精确枚举画面内容的镜：防止模型自由补主体
CORE_OVERRIDE = {
    '01': 'In a frontal medium close shot the crimson-and-black heroine stands '
          'still in a lantern-lit night street, looking straight into the lens '
          'with her chin level and both shoulders square, warm lantern bokeh '
          'behind her and one thin wisp of mist crossing the lower frame.',
    '02': 'The same crimson-and-black heroine looks back over one shoulder under '
          'snowy blossom branches; one corner of her black mantle lifts once and '
          'stops, a few white petals fall past her sleeve, no full-body rotation.',
    '07': 'A tight close-up of the dark-clothed swordsman lifting his eyes to the '
          'lens, loose strands of hair crossing one temple, cool dawn light on one '
          'cheek and clear brow and eyelid detail.',
    '08': 'The dark-clothed swordsman ducks low and dashes along a wooden balcony '
          'in one short burst from left to right, one hand on his sword hilt, the '
          'hem of his robe pulled straight behind him, balcony rails blurring past.',
    '09': 'A close-up of the white-sleeved swordswoman holding her cheek in '
          'three-quarter profile, the single silver hairpin and one loose strand '
          'of hair sharply readable against soft lantern glow.',
    '12': 'The dark-clothed swordsman holds a bare blade horizontally across his '
          'own face, one hand gripping the hilt, eyes visible above the steel, '
          'the blade stopping at a fixed angle with a narrow highlight along its edge.',
    '21': 'The dark-clothed swordsman steps into a long-sword opening stance on a '
          'lantern-lit stone bridge: the right foot plants once, the blade rises to '
          'a fixed diagonal and stops, no repeated circular motion, banners behind '
          'him leaning in the same direction as the blade.',
    '29': 'The dark-clothed swordsman glares into the lens in a close-up, loose '
          'hair blown across his forehead by one gust, both eyes and the brow '
          'furrow sharply readable, lantern light catching one side of his face.',
}

PROBE = ['01', '02', '07', '08', '09', '12', '21', '29']


def pics_for(s):
    sid = s['id']
    if sid in DUAL:
        p = [x for x in dict.fromkeys(DUAL[sid])]
        return p[:3]
    pic = ROLE2PIC.get(s.get('role'))
    if pic is None:
        pic = NO_ROLE_FALLBACK.get(sid, 1)
    return [pic]


def clean_core(text):
    for pat, rep in CLEAN:
        text = re.sub(pat, rep, text, flags=re.I)
    return text


def build_prompt(s, pics):
    labels = [f'<Picture {i}>' for i in range(1, len(pics) + 1)]
    defs = []
    for i, p in enumerate(pics, 1):
        c = CAST[p]
        defs.append(f'<Picture {i}> is a generic reference image, not a first or '
                    f'last frame: the {c["label"]}, {c["desc"]}; this shot must '
                    f'reproduce the same face, hairstyle and robe colour.')
    summ = ('[reference generation] ' + ', '.join(labels) +
            ' fix the identity and costume of the figures in this shot while the '
            'camera, lighting and action are generated fresh; the reference images '
            'constrain who appears, not the composition or the motion.')
    ret = '\n'.join(f'{lab}: fully_preserved - preserve identity, clothing, '
                    f'hairstyle and spatial continuity.' for lab in labels)

    core = CORE_OVERRIDE.get(s['id']) or clean_core(s.get('en_core', '').strip())
    if not core:
        core = clean_core(s.get('scene_head', '') or 'A wuxia figure holds a still stance.')
    core = core.rstrip('. ')
    ident = ', '.join(f'{lab} fixes the {CAST[p]["label"]}' for lab, p in zip(labels, pics))
    link = LINK_NOTE.get(s.get('link'), LINK_NOTE['face'])
    # V8 镜头表不含 camera 字段（只有景别 kind），传 (kind, kind) 会让
    # camera_natural 全部落到 fallback "The camera holds a static shot."，
    # 30 镜退化成「会呼吸的定妆照」。生成行为保持不变，仅显式告警，
    # 避免以后复用本编译器时再次静默踩坑；逐镜运镜见 v8_2_build_ref2va.py。
    camera_line = v6c.camera_natural(s.get('kind'), s.get('kind'))
    if 'static shot' in camera_line:
        warnings.warn(
            f'V8 镜 {s["id"]} 镜头表无 camera 字段，运镜回落静态；'
            'V8.2 已用逐镜 CAM 表取代本编译器',
            RuntimeWarning, stacklevel=2)
    dd = (f'{STYLE}\n[Shot 1] {ident}. {core}. {detail_for(s.get("kind"))} '
          f'{link} {camera_line} {TAIL}')
    sound = ('Lantern-lit night air with a low room tone, one distant blade ring, '
             'fabric and hair moving close to the microphone, and a soft swell of '
             'wind under the action.')
    music = 'N/A'
    return ('subject_definitions:\n' + '\n'.join(defs) + '\n\n'
            'summary:\n' + summ + '\n\n'
            'retention_analysis:\n' + ret + '\n\n'
            'detailed_description:\n' + dd + '\n\n'
            'overall_soundscape:\n' + sound + '\n\n'
            'non_diegetic_music:\n' + music + '\n')


def main():
    data = json.loads(SRC.read_text(encoding='utf-8'))
    shots = data['shots']
    out = []
    fails = []
    for s in shots:
        t = dict(s)
        pics = pics_for(t)
        t['h3_mode'] = 'ref2va'
        t['h3_prompt'] = build_prompt(t, pics)
        f = dict(t['flow'])
        f['mode'] = 'REF2VA'
        f['duration'] = 4
        f['first_image'] = ''
        f['reference_images'] = [CAST[p]['file'] for p in pics]
        f['voice_mode'] = 'none'
        f['community_lora_profile'] = 'continuity'
        t['flow'] = f
        t['cast_pictures'] = [CAST[p]['key'] for p in pics]
        rc, log = v6c.lint(t['h3_prompt'], 'ref2va', 4, 'v8_' + t['id'])
        if rc:
            fails.append((t['id'], log.strip()[:400]))
        out.append(t)
    print('镜头数', len(out), 'REF2VA', sum(1 for x in out if x['h3_mode'] == 'ref2va'))
    print('造型分布', {k: sum(1 for x in out if k in x['cast_pictures'])
                   for k in ['red', 'white', 'black', 'taoist']})
    print('自检失败', len(fails))
    for sid, log in fails[:6]:
        print('---', sid, '\n', log)
    result = dict(title='风云决·群侠 V8 REF2VA 39s 单遍验证片',
                  source=str(SRC.relative_to(ROOT)),
                  mechanism='REF2VA + 4 fixed costume reference images; no first frame',
                  aspect='16:9', total_duration=data['total_duration'],
                  shot_count=len(out), check_passed=not fails,
                  probe_ids=PROBE, casts={str(k): v['file'] for k, v in CAST.items()},
                  shots=out)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('产出', OUT)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
