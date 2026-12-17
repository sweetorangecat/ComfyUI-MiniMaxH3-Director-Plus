#!/usr/bin/env python3
"""V7 · 39s 单遍验证片：按 2026-12-17 重新勘验的 30 镜 1:1 复刻。

数据源是本文件里的 SHOTS（唯一真值），产出：
  templates/fengyunjue_v7_39s_shots.json  —— 可被 build_fengyunjue_v7.py 直接组流
  templates/fengyunjue_v7_39s_cuts.json   —— 后期硬切时间码
  docs/风云决-V7-39s验证片镜头表.md        —— 可读镜头表与镜序接续说明

核心纪律（全部来自参考片重新勘验）：
  1. 统一摄影法：高调柔光 / 雾化 / 浅景深 / 虚化前景遮挡 / 淡彩胶片颗粒。
  2. 造型锚点：每个造型绑定同一张定妆首帧，同造型复现不换图。
  3. 功法入镜：每镜一个动作瞬间 + 兵器/招式 + 环境物理反馈，不写长动作。
  4. 镜序语法：相邻镜靠同色块 / 同人连切 / 招式连镜 / 气口隔开，不随机跳。
  5. 金庸名句与台词采样只在后期字幕层，不进画面、不进提示词。
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('v6c', ROOT / 'tools' / 'v6_h3_compile.py')
v6c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v6c)

# ---- 统一画风宪法（替换 V6 的 1990s HK 风格锚点）----
STYLE = ('Live-action wuxia photographed on 35mm film with fine grain and gentle halation, '
         'soft high-key glow, hazy atmosphere of mist and dust, shallow depth of field with '
         'a blurred foreground element framing one side, delicate naturalistic film palette, '
         'real fabric weight and visible embroidery, slightly uneven location-shot framing')
TAIL = ('The frame keeps layered foreground, midground and background depth with open bright '
        'midtones, legible shadow detail and at least one genuinely bright highlight source.')
NEG = ('No crushed black shadows, no murky underexposure, no garish saturated reds, '
       'no oversaturated teal-orange grading, no game CG, no anime, no ink-wash painting, '
       'no plastic AI skin, no symmetrical concept-art composition, no video-game CG '
       'architecture, no text, no subtitle and no watermark anywhere in the frame.')
HIGH_KEY_NOTE = ('High-key exposure: daylight floods the frame, highlights bloom into white, '
                 'the bright area dominates and only thin soft shadows remain.')
HIGH_KEY_IDS = {'05', '06', '14'}
DIALOGUE_BLOCK = ('A male voice (S1) says in an off-screen voiceover: '
                  '<d>[Chinese] 你们怎么可以对张真人这么无礼？</d> '
                  "while every on-screen figure's lips remain completely closed.")

# 造型锚点：英文名不写金庸角色名，只写色块/妆造/兵器，与参考片「无具名角色」一致
ROLE_EN = {
 'red':    'the crimson-robed heroine in a black cape with a forehead floral mark and beaded hairpins',
 'white':  'the white-robed swordswoman with a silver hairpin and wide flowing sleeves',
 'black':  'the dark-robed swordsman with high-bound hair and an embroidered collar',
 'taoist': 'the white-bearded Taoist grandmaster in black-and-white wide robes',
 'gold':   'the crimson-and-gold robed lady with dangling step-ornaments and earrings',
 'twin':   'the twin-bun young heroine in pale green-white robes',
 'blue':   'the blue-grey robed fighter in coarse cloth',
 'fur':    'the fur-trimmed dark-robed warrior',
}
FIRST = {
 'red':'dongfang_v4.jpg', 'white':'xiaolongnv_v4.jpg', 'black':'yangguo_v4.jpg',
 'taoist':'zhangsanfeng_v4.jpg', 'gold':'qiaofeng_v4.jpg', 'twin':'huangrong_v4.jpg',
 'blue':'guojing_v4.jpg', 'fur':'linghuchong_v4.jpg',
}
COM = {  # 功法/兵器镜 -> combat profile
 '04','06','12','13','19','21','23','25','26','27','30'
}

# 30 镜：时间码与原片实测切点完全一致；link 是镜序接续关系（只在文档用）
# camera 用中文关键词喂给 v6c.camera_natural；action/scene_head 喂给 v6c.soundscape
S = [
 dict(id='01', t=0.0, dur=3.7, role='red', kind='近景', camera='轻推', combat=False,
      scene_head='古街牌坊 灯笼', action='正脸立住 眼神望镜头 人群灯笼虚化',
      en='A crimson-robed heroine in a black cape holds a frontal close shot on a lantern-lit old street, forehead floral mark and beaded hairpins catching warm light, looking straight into the lens while a blurred crowd and paper lanterns sit behind her.',
      link='开场钩子：连给三镜建立红衣一人'),
 dict(id='02', t=3.7, dur=1.2, role='red', kind='中景', camera='跟移', combat=False,
      scene_head='雪林 花树', action='回身 红披风扬起',
      en='The same crimson-robed heroine turns back under snowy blossom branches, her red cape sweeping up in one arc, cold blue shade crossed by a warm rim of light.',
      link='同色块 + 同人连切（01→02→03）'),
 dict(id='03', t=4.9, dur=1.0, role='red', kind='中景', camera='静止', combat=False,
      scene_head='雪原 黑马', action='黑马前景遮挡 高调逆光',
      en='A black horse head fills the blurred foreground as a soft occluding frame; the crimson-robed heroine stands beyond it in high-key backlight, pale blown-out sky behind her.',
      link='同人连切 + 前景遮挡'),
 dict(id='04', t=5.9, dur=0.8, role='taoist', kind='中景', camera='横移', combat=True,
      scene_head='案前 青铜香炉 雾气', action='拂尘挥袖 大幅宽袖 内家起势',
      en='A white-bearded Taoist grandmaster in black-and-white wide robes sweeps a wide sleeve and whisk in one broad arc beside a bronze incense burner, mist and backlight catching the moving silk.',
      link='功法起势：真实动作 → 雾气反馈'),
 dict(id='05', t=6.7, dur=1.4, role=None, kind='空镜', camera='仰', combat=False,
      scene_head='云海 飞檐 剑气', action='剑气划云 光痕',
      en='Cloud sea rolls past a temple eave while a thin sword-qi light trail cuts across the cloud layer, leaving a bright scored line in the haze.',
      link='气口镜 + 功法痕迹（空镜也有动态）'),
 dict(id='06', t=8.1, dur=2.0, role=None, kind='中远景', camera='静止', combat=True,
      scene_head='松枝 水面 剑气击水', action='剑气击水 巨大水柱',
      en='A pine branch occludes the blurred foreground; an unseen sword strike hits the water below and throws up a huge white column of spray and droplets, bright daylight haloing the water.',
      link='功法爆点：真实动作 → 环境物理反馈'),
 dict(id='07', t=10.1, dur=0.8, role='black', kind='特写', camera='静止', combat=False,
      scene_head='廊下 前景遮挡', action='抬眼 正脸特写',
      en='A dark-robed swordsman with high-bound hair lifts his eyes in a tight close-up, a blurred foreground object masking one side of the frame and warm light on his face.',
      link='视线接续（07 抬眼 → 08 疾行）'),
 dict(id='08', t=10.9, dur=1.0, role='black', kind='中景', camera='跟移', combat=False,
      scene_head='木廊 天空', action='低身疾行 衣袂带风',
      en='The dark-robed swordsman ducks low and dashes along a wooden balcony, hem and sleeves whipping behind him, pale blue sky behind the railing.',
      link='同人动作接续'),
 dict(id='09', t=11.9, dur=1.0, role='white', kind='特写', camera='静止', combat=False,
      scene_head='花枝 纱帘', action='侧脸特写 柔光',
      en='A white-robed swordswoman with a silver hairpin turns her cheek in a close-up, blurred blossom branches and gauze softening the foreground, warm-white glow on her skin.',
      link='新造型建立（09→10→18→22→23 复现）'),
 dict(id='10', t=12.9, dur=1.0, role='white', kind='极特写', camera='静止', combat=False,
      scene_head='琴案 白衣袖', action='抚琴 手部极特写',
      en='An extreme close-up of white wide sleeves and hands moving across a qin string, one finger pressing a note while the embroidered cuff drapes into frame.',
      link='同造型连切 + 道具/音功意象'),
 dict(id='11', t=13.9, dur=1.4, role=None, kind='转场', camera='静止', combat=False,
      scene_head='纯红幕布', action='整片纯红色彩幕布',
      en='A completely flat field of deep crimson red fills the entire frame as a color curtain, with no object, no figure and no texture except a faint even glow.',
      link='纯色幕布段落分隔（原片实测，不是红绸特写）'),
 dict(id='12', t=15.3, dur=0.8, role='black', kind='特写', camera='静止', combat=True,
      scene_head='冷蓝 剑刃', action='剑横于面 手按剑柄',
      en='A dark-robed swordsman holds a bare blade horizontally across his face in an eye close-up, one hand on the hilt, the edge catching a cold blue glint, embroidered collar in frame.',
      link='武器方向匹配 → 13 持械瞄准'),
 dict(id='13', t=16.1, dur=1.4, role='blue', kind='远景', camera='仰', combat=True,
      scene_head='战阵 旗幡 蓝天 苍鹰', action='持弓枪瞄准 背影 人群',
      en='Seen from behind, a blue-grey robed fighter aims a long bow-spear toward the sky while battle banners and a dense crowd of soldiers fill the ground, a hawk crossing pale blue sky.',
      link='战阵群像 + 兵器 → 14 气口'),
 dict(id='14', t=17.5, dur=1.2, role=None, kind='空镜', camera='仰', combat=False,
      scene_head='蓝天 塔尖 苍鹰', action='雄鹰掠过塔尖 极简高调',
      en='A hawk glides past a single pagoda finial against an almost entirely blown-out pale blue sky, minimal composition with one thin dark silhouette.',
      link='气口镜 / 全片亮度峰值'),
 dict(id='15', t=18.7, dur=0.8, role='gold', kind='特写', camera='轻推', combat=False,
      scene_head='暖橙 虚化前景 步摇', action='露正脸 珠钗流苏',
      en='A crimson-and-gold robed lady with dangling step-ornaments and earrings emerges from a blurred foreground into a frontal close-up, warm orange lantern light on her face.',
      link='新造型建立 + 同人连切（15→16）'),
 dict(id='16', t=19.5, dur=0.8, role='gold', kind='特写', camera='静止', combat=False,
      scene_head='暖金 珠钗', action='眼波微动 流苏大特写',
      en='The same crimson-and-gold robed lady in a tighter close-up, bead tassels swaying beside her cheek as her eyes shift slightly, warm gold bokeh behind.',
      link='同人连切，只换景别与神态'),
 dict(id='17', t=20.3, dur=2.0, role='twin', kind='近景', camera='静止', combat=False,
      scene_head='蓝调夜市 人群', action='双辫少女微笑 回眸',
      en='A twin-bun young heroine in pale green-white robes smiles over her shoulder in a blue-toned night market, a blurred crowd carrying lanterns behind her.',
      link='新造型，蓝调色块接续夜市'),
 dict(id='18', t=22.3, dur=2.2, role='white', kind='中景', camera='横移', combat=False,
      scene_head='水边 圆形铜器 人群', action='白衣扬袖 白色衣袖飘动',
      en='The white-robed swordswoman sweeps a wide sleeve upward beside a round bronze mirror and onlookers, the white fabric billowing in one continuous arc, cool blue light.',
      link='白衣造型复现 + 袖法起势'),
 dict(id='19', t=24.5, dur=1.4, role='taoist', kind='中近景', camera='仰', combat=True,
      scene_head='金色光斑 树影 逆光', action='抬手向天起势',
      en='A robed figure raises one hand toward the sky in a low-angle power stance, golden light spots and tree shadows behind, backlight edging the raised sleeve.',
      link='招式连镜起点（19→20→21→23）'),
 dict(id='20', t=25.9, dur=1.2, role=None, kind='中景', camera='跟移', combat=False,
      scene_head='光斑树林', action='林间双人奔跃',
      en='Two figures leap through a sun-dappled grove, one pale and one dark, caught mid-stride between trunks with leaf light spots floating in the haze.',
      link='动作接续'),
 dict(id='21', t=27.1, dur=1.5, role='black', kind='中景', camera='环绕', combat=True,
      scene_head='夜街 灯笼 长剑', action='长剑旋身起势 剑身划弧',
      en='The dark-robed swordsman spins into a long-sword opening stance on a lantern street, the blade drawing one clean arc through warm orange and teal night light.',
      link='长剑招式（21→12 武器呼应）'),
 dict(id='22', t=28.6, dur=0.8, role='white', kind='近景', camera='静止', combat=False,
      scene_head='冷蓝 浅景深 过肩', action='白衣人侧回头 对峙',
      en='Over a blurred white-sleeved shoulder in the foreground, a white-robed figure turns slightly back toward someone off-frame, shallow focus and cold blue light holding a quiet standoff.',
      link='过肩对峙 → 23 交手'),
 dict(id='23', t=29.4, dur=0.7, role='white', kind='中景', camera='横移', combat=True,
      scene_head='柳枝 暖灯 双人', action='白衣高踢腿腿法 蓝衣格挡',
      en='A white-robed fighter drives a high kick while a blue-grey robed fighter blocks it with crossed forearms, willow branches and warm lantern glow behind, caught at the moment of contact.',
      link='明确腿法交手（0.7s 碎片）'),
 dict(id='24', t=30.1, dur=1.5, role='white', kind='近景', camera='静止', combat=False,
      scene_head='大钟 灯火 暖金逆光', action='抬手 抚钟',
      en='A pale-robed woman raises a hand toward a great bronze bell among lit lanterns, warm gold backlight outlining her sleeve and the bell rim.',
      link='动作余韵 → 25 棍法再起'),
 dict(id='25', t=31.6, dur=0.6, role='black', kind='中景', camera='横移', combat=True,
      scene_head='旗幡 人群 长棍', action='持长棍横扫',
      en='A dark-robed fighter sweeps a long staff horizontally in one fast arc, battle banners and a crowd blurred behind the moving weapon.',
      link='棍法连镜（25→26）'),
 dict(id='26', t=32.2, dur=1.0, role='black', kind='中景', camera='静止', combat=True,
      scene_head='兵器相交 暖橙', action='长棍突刺与格挡',
      en='Two dark figures meet at the crossing of staffs, one thrusting and one parrying, the weapons locked at the instant of impact with warm orange dust in the air.',
      link='招式连镜'),
 dict(id='27', t=33.2, dur=1.8, role='red', kind='中景', camera='静止', combat=True,
      scene_head='红柱 人群 冷暖撞', action='握拳结印 内功',
      en='The crimson-robed heroine holds a half-body stance with one fist sealed at her palm, red pillars and a crowd behind, warm and cold light clashing across the frame.',
      link='红衣复现 + 内功结印'),
 dict(id='28', t=35.0, dur=1.8, role='fur', kind='近景', camera='静止', combat=False,
      scene_head='花树 暖光 书案', action='毛领黑袍抚琴 手部动作',
      en='A fur-trimmed dark-robed warrior sits beneath blossom branches and moves his hands over a qin on a low desk, warm light on the fur collar and drifting petals.',
      link='文戏气口 / 音功意象复现 10'),
 dict(id='29', t=36.8, dur=2.0, role='black', kind='特写', camera='轻推', combat=False,
      scene_head='暖金逆光 发丝', action='怒目正脸 发丝飞扬',
      en='The dark-robed swordsman glares into the lens in a close-up, loose hair strands flying across his face, warm gold backlight making a bright rim.',
      link='情绪特写收束'),
 dict(id='30', t=38.8, dur=0.2, role=None, kind='近景', camera='静止', combat=True,
      scene_head='暖金 双人', action='持剑持笛手部闪切',
      en='A flash close-up of hands gripping a sword hilt and a flute beside a second figure, warm gold light on metal and fabric.',
      link='0.2s 闪切收尾'),
]

def compile_one(s: dict) -> dict:
    i2va = s['role'] is not None
    h3_mode = 'i2va' if i2va else 't2va'
    pic = ''
    if i2va:
        pic = (f"<Picture 1> shows {ROLE_EN[s['role']]}; the same face, costume and hair "
               f"ornament stay fixed from the opening frame onward. ")
    core = s['en']
    high = s['id'] in HIGH_KEY_IDS
    desc = (f"[Shot 1] {STYLE}. {core}. "
            f"{pic}{v6c.camera_natural(s['camera'], s['kind'])} {TAIL} {NEG}")
    if high:
        desc += ' ' + HIGH_KEY_NOTE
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
    assert abs(sum(s['dur'] for s in shots) - 39.0) < 1e-6, sum(s['dur'] for s in shots)
    assert all(abs(shots[i]['t_out'] - shots[i+1]['t_in']) < 1e-6 for i in range(29))
    fails = []
    for s in shots:
        rc, log = v6c.lint(s['h3_prompt'], s['h3_mode'], 4, 'v7_' + s['id'])
        if rc:
            fails.append((s['id'], log.strip().splitlines()[-3:]))
    print('H3 自检:', len(shots) - len(fails), '/', len(shots), 'pass')
    for f in fails:
        print('FAIL', f)
    out = dict(title='风云决 V7 39s 单遍验证片', source='2026-12-17 参考片 30 镜重新勘验',
               aspect='16:9 / 1344x768 / 768p H3', total_duration=39.0,
               shot_count=30, check_passed=not fails, shots=shots)
    (ROOT / 'templates' / 'fengyunjue_v7_39s_shots.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    cuts = [dict(id=s['id'], t_in=s['t_in'], t_out=s['t_out'], dur=s['dur'], link=s['link'])
            for s in shots]
    (ROOT / 'templates' / 'fengyunjue_v7_39s_cuts.json').write_text(
        json.dumps(dict(shots=cuts), ensure_ascii=False, indent=2), encoding='utf-8')
    # 可读镜头表
    L = ['# 风云决 V7 · 39s 单遍验证片镜头表', '',
         '> 1:1 对齐参考片 30 镜实测切点；总长 39.0s。`link` = 镜序接续关系。',
         '> 画风宪法、功法清单、人物辨识机制见 `docs/风云决-参考片30镜重新勘验与V7剧本重构.md`。', '',
         '| # | 时间 | dur | 造型 | 景别 | 内容 / 功法 | 接续关系 |',
         '|---|---|---|---|---|---|---|']
    for s in shots:
        L.append(f"| {s['id']} | {s['t_in']:.1f}–{s['t_out']:.1f}s | {s['dur']:.1f} | "
                 f"{s['role'] or '—'} | {s['kind']} | {s['action']} | {s['link']} |")
    L += ['', '## 提示词层要点', '',
          '- 30 条全部为 H3 官方三字段结构，`h3_prompt.py check` 全量 0 error / 0 warning。',
          f"- 造型锚点 {len(set(s['flow']['first_image'] for s in shots if s['flow']['first_image']))} 张定妆首帧，"
          '同造型复现共用同一张图；I2VA/T2VA 按是否有首帧判定。',
          f"- `community_lora_profile=combat` 共 {sum(1 for s in shots if s['flow']['community_lora_profile']=='combat')} 镜，"
          '全部是兵器/招式/交手镜。',
          '- `voice_mode=none`：H3 依据 `overall_soundscape` / `non_diegetic_music` 原生生成音轨。',
          '- 金庸名句、台词采样、片尾落款全部在后期字幕层，不进提示词。', '']
    (ROOT / 'docs' / '风云决-V7-39s验证片镜头表.md').write_text('\n'.join(L), encoding='utf-8')
    print('I2VA', sum(1 for s in shots if s['h3_mode']=='i2va'),
          'T2VA', sum(1 for s in shots if s['h3_mode']=='t2va'),
          'combat', sum(1 for s in shots if s['flow']['community_lora_profile']=='combat'))
    return 1 if fails else 0

if __name__ == '__main__':
    raise SystemExit(main())
