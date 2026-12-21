#!/usr/bin/env python3
"""V8.2 · REF2VA 机制补动：逐镜真实运镜 + 一次性动作强化。

V8 探针证明了「同一张脸能复现」，但 30 镜全量看下来有两个结构性毛病：
  1) build_prompt 调 v6c.camera_natural(s.kind, s.kind)，把景别当成运镜传进去，
     30 镜全部落到 fallback `The camera holds a static shot`，画面像静态定妆照；
  2) 多数镜头 en_core 的动作被上一轮「防转圈」改写成「站住不动」，
     再叠加 static camera，整片没有动作。
本版沿用 V8 的造型锚、六段式与参考图接线，只改 detailed_description 的
正文（CORE）与相机句（CAM），保持「单次、有起止」的动作边界防转圈。

用法： python3 tools/v8_2_build_ref2va.py
产出： templates/fengyunjue_v8_2_39s_shots.json
"""
from __future__ import annotations
import importlib.util, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'templates' / 'fengyunjue_v8_39s_ref2va_shots.json'
OUT = ROOT / 'templates' / 'fengyunjue_v8_2_39s_shots.json'


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v8 = load('v8', 'v8_build_ref2va.py')
v6c = v8.v6c

# 逐镜运镜：原片是手持/快推/跟移的剪辑片，没有一镜是三脚架定机位。
CAM = {
    '01': 'The camera pushes in with small amplitude at slow speed, keeping her eyes in the upper third.',
    '02': 'The camera trucks right with small amplitude at normal speed, following the shoulder turn.',
    '03': 'The camera drifts left with small amplitude at slow speed, letting the horse head slide out of frame.',
    '04': 'The camera trucks left with small amplitude at normal speed, keeping pace with the wide sleeve.',
    '05': 'The camera tilts down with small amplitude at slow speed across the cloud bank.',
    '06': 'The camera jolts once at normal speed as the water column rises.',
    '07': 'The camera pushes in with small amplitude at normal speed toward his eyes.',
    '08': 'The camera trucks right with medium amplitude at normal speed, running level with the dash.',
    '09': 'The camera pushes in with small amplitude at slow speed toward her cheek.',
    '10': 'The camera trucks right with small amplitude at slow speed across the qin strings.',
    '11': 'The camera sways with small amplitude at slow speed, handheld.',
    '12': 'The camera pushes in with small amplitude at slow speed toward the blade edge.',
    '13': 'The camera tilts up with small amplitude at slow speed behind the archer.',
    '14': 'The camera pans right with small amplitude at slow speed, following the hawk.',
    '15': 'The camera pushes in with small amplitude at normal speed as the figure emerges.',
    '16': 'The camera pushes in with small amplitude at slow speed on the swaying tassels.',
    '17': 'The camera trucks left with small amplitude at normal speed, following her look back.',
    '18': 'The camera tilts up with small amplitude at normal speed with the rising sleeve.',
    '19': 'The camera tilts up with small amplitude at slow speed following the raised hand.',
    '20': 'The camera trucks right with medium amplitude at normal speed, keeping both runners in frame.',
    '21': 'The camera pushes in with small amplitude at normal speed as the blade rises.',
    '22': 'The camera trucks left with small amplitude at slow speed as the foreground shoulder clears.',
    '23': 'The camera shakes with medium amplitude at normal speed on the kick impact.',
    '24': 'The camera pushes in with small amplitude at slow speed toward the bell.',
    '25': 'The camera whips right with medium amplitude at fast speed, following the staff head.',
    '26': 'The camera pushes in with small amplitude at normal speed on the crossed staffs.',
    '27': 'The camera pushes in with small amplitude at slow speed toward the sealed hands.',
    '28': 'The camera trucks left with small amplitude at slow speed across the qin.',
    '29': 'The camera pushes in with small amplitude at slow speed toward his glare.',
    '30': 'The camera pushes in with small amplitude at fast speed for the flash close-up.',
}

# 逐镜一次性动作：单次、有起止、有环境回应；不写 spin / twirl / arc / sweep
CORE_OVERRIDE = {
    '01': 'In a frontal medium close shot the crimson-and-black heroine lifts her eyes from the '
          'ground to the lens in one slow movement, her black mantle and one loose strand of hair '
          'lifting in a single gust, a thin wisp of mist crossing the lower frame while lantern '
          'bokeh drifts behind her; her shoulders stay square and her chin stays level.',
    '02': 'The same crimson-and-black heroine looks back over one shoulder under snowy blossom '
          'branches; one corner of her black mantle lifts once and stops, a few white petals '
          'falling past her sleeve, no full-body rotation.',
    '03': 'A black horse head fills the blurred foreground as a soft occluding frame and sways '
          'once as it lowers; beyond it the crimson-robed heroine stands in high-key backlight, '
          'her mantle lifting in the wind, the pale sky blowing out behind her.',
    '04': 'A white-bearded Taoist grandmaster in black-and-white wide robes brings one wide sleeve '
          'and a horse-tail whisk across the frame in a single horizontal pass from left to right, '
          'his beard and hem trailing after the stroke, then lets the sleeve settle.',
    '05': 'A cloud sea rolls past a temple eave while one thin sword-qi light trail cuts straight '
          'across the cloud layer in a single horizontal pass, leaving a bright scored line in '
          'the mist that glows and fades.',
    '06': 'A pine branch occludes the blurred foreground; one unseen sword strike cuts into the '
          'water below and throws up one huge white column of spray that rises, hangs and falls '
          'back, rings spreading outward across the surface.',
    '07': 'A tight close-up of the dark-clothed swordsman as he lifts his eyes from under his brow '
          'to the lens, loose strands of hair crossing one temple, cool dawn light on one cheek, '
          'the brow and eyelid sharp.',
    '08': 'The dark-clothed swordsman ducks low and dashes along a wooden balcony in one short '
          'burst from left to right, one hand on his sword hilt, the hem of his robe pulled '
          'straight behind him, balcony rails blurring past.',
    '09': 'A close-up of the white-sleeved swordswoman holding her cheek in three-quarter '
          'profile, her head turning a few degrees toward the lens, one loose strand of hair and '
          'the single silver hairpin sharply readable against soft lantern glow.',
    '10': 'An extreme close-up of white wide sleeves and hands moving across a qin string: one '
          'finger presses a note and plucks upward, the string shivers, the embroidered cuff '
          'sliding back along the wrist.',
    '11': 'A deep crimson silk curtain fills the whole frame, its heavy cloth billowing once from '
          'left to right under a gust, the woven grain and stitched hem briefly readable as the '
          'fabric folds and lifts, then falling still.',
    '12': 'The dark-clothed swordsman raises a bare blade from below into the horizontal across '
          'his own face in one clean lift, the blade stopping at a fixed angle, a narrow '
          'highlight running along its edge while his eyes watch over the steel.',
    '13': 'In three-quarter profile a blue-robed archer draws a longbow to full, the bowstring '
          'taut at the cheek, the nocked arrow pointing up and right; battle banners and a dense '
          'crowd of soldiers sway behind.',
    '14': 'A hawk glides in one steady pass past a single pagoda finial against an almost '
          'entirely blown-out pale blue sky, wings held wide and level.',
    '15': 'A crimson-and-gold robed lady steps out from behind a blurred foreground lantern into '
          'a frontal close-up, the bead tassels of her hair ornament swinging once with the step '
          'and settling against her cheek.',
    '16': 'A tighter close-up of the same crimson-and-gold robed lady, the bead tassels swaying '
          'once beside her cheek as her eyes shift a little to the left and back, one slow blink.',
    '17': 'A twin-bun young heroine in pale green-white robes turns her head over one shoulder '
          'and smiles, the ribbon ends of her hair lifting, a blurred night-market crowd '
          'drifting behind her.',
    '18': 'The white-robed swordswoman lifts one wide sleeve straight upward in a single rising '
          'pass beside a round bronze mirror, the white fabric billowing and then falling back, '
          'onlookers soft behind her.',
    '19': 'A robed figure raises one hand toward the sky in a single upward reach, low angle, '
          'golden light spots and tree shadows behind, backlight edging the sleeve.',
    '20': 'Two figures, one pale and one dark, leap through a sun-dappled grove in one bound from '
          'left to right, robes streaming behind them in mid-air, leaf light spots flickering '
          'across their backs.',
    '21': 'The dark-clothed swordsman steps into a long-sword opening stance on a lantern-lit '
          'stone bridge: the right foot plants once, the blade rises to a fixed diagonal and '
          'holds, banners behind leaning the same direction.',
    '22': 'Over a blurred white-sleeved shoulder in the foreground, a white-robed figure turns '
          'his head back toward someone off-frame, the shoulder clearing to the left as the head '
          'turns.',
    '23': 'A white-robed fighter drives one high kick from the left while a blue-grey robed '
          'fighter snaps his crossed forearms up to block it, contact at the shin, robes flaring '
          'outward from the impact.',
    '24': 'A pale-robed woman lifts one hand and presses her palm against a great bronze bell; '
          'the bell rocks once on its frame and lantern flames around it tremble.',
    '25': 'A dark-robed fighter carries a long staff across the frame in one straight horizontal '
          'pass from right to left, the staff head blurring, battle banners and a crowd behind.',
    '26': 'Two dark figures meet at the crossing of staffs: one drives a forward thrust, the '
          'other snaps a parry, the two weapons locking at the instant of impact, sleeves blown '
          'outward.',
    '27': 'The crimson-and-black heroine brings one fist into her open palm and seals it there, a '
          'short breath of dust lifting from the flagstones at her feet, red pillars and a crowd '
          'behind.',
    '28': 'A fur-trimmed dark-robed warrior bends over a qin on a low desk beneath blossom '
          'branches, both hands moving along the strings, a petal falling onto the lacquer.',
    '29': 'The dark-clothed swordsman glares into the lens, one gust throwing loose hair across '
          'his forehead, his eyes narrowing and the brow furrow deepening.',
    '30': 'A flash close-up of two hands: one grips a sword hilt and turns the wrist, the other '
          'lifts a flute to the light, a second figure blurred beside them, warm gold light '
          'running along metal and fabric.',
}


def build_prompt(s):
    pics = v8.pics_for(s)
    labels = [f'<Picture {i}>' for i in range(1, len(pics) + 1)]
    defs = []
    for i, p in enumerate(pics, 1):
        c = v8.CAST[p]
        defs.append(f'<Picture {i}> is a generic reference image, not a first or '
                    f'last frame: the {c["label"]}, {c["desc"]}; this shot must '
                    f'reproduce the same face, hairstyle and robe colour.')
    summ = ('[reference generation] ' + ', '.join(labels) +
            ' fix the identity and costume of the figures in this shot while the '
            'camera, lighting and action are generated fresh; the reference images '
            'constrain who appears, not the composition or the motion.')
    ret = '\n'.join(f'{lab}: fully_preserved - preserve identity, clothing, '
                    f'hairstyle and spatial continuity.' for lab in labels)
    ident = ', '.join(f'{lab} fixes the {v8.CAST[p]["label"]}' for lab, p in zip(labels, pics))
    link = v8.LINK_NOTE.get(s.get('link'), v8.LINK_NOTE['face'])
    core = CORE_OVERRIDE[s['id']].rstrip('. ')
    dd = (f'{v8.STYLE}\n[Shot 1] {ident}. {core}. {v8.detail_for(s.get("kind"))} '
          f'{link} {CAM[s["id"]]} {v8.TAIL}')
    sound = s.get('soundscape') or ('Lantern-lit night air with a low room tone, one distant '
                                    'blade ring, fabric and hair moving close to the '
                                    'microphone, and a soft swell of wind under the action.')
    if sound.startswith('Lantern-lit'):
        sound = sound
    music = 'N/A'
    return ('subject_definitions:\n' + '\n'.join(defs) + '\n\n'
            'summary:\n' + summ + '\n\n'
            'retention_analysis:\n' + ret + '\n\n'
            'detailed_description:\n' + dd + '\n\n'
            'overall_soundscape:\n' + sound + '\n\n'
            'non_diegetic_music:\n' + music + '\n')


def main():
    data = json.loads(SRC.read_text(encoding='utf-8'))
    out, fails = [], []
    for s in data['shots']:
        t = dict(s)
        t['h3_prompt'] = build_prompt(t)
        t['source_prompt_v8'] = True
        rc, log = v6c.lint(t['h3_prompt'], 'ref2va', 4, 'v82_' + t['id'])
        if rc:
            fails.append((t['id'], log.strip()[:400]))
        out.append(t)
    print('镜头数', len(out), '自检失败', len(fails))
    for sid, log in fails[:8]:
        print('---', sid, '\n', log)
    data['shots'] = out
    data['title'] = '风云决·群侠 V8.2 REF2VA 39s（逐镜运镜 + 动作强化）'
    data['mechanism'] = 'REF2VA + 4 costume refs + per-shot camera move + one-shot action'
    data['check_passed'] = not fails
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print('产出', OUT)
    return 1 if fails else 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
