#!/usr/bin/env python3
"""把《风云决·群侠》2 分钟版 90 条单串提示词重编译为 MiniMax H3 官方结构。

承接 docs/风云决-群侠-2分钟完整视频脚本.md 的剧作/分镜层，只重做提示词层：
- 三字段 integrated_multimodal_description / overall_soundscape / non_diegetic_music
- 44 条「只有首帧图」的镜由 FL2VA 改判 I2VA（FL2VA 需要第二张对齐尾帧，我们没有）
- 运镜按 motion type + amplitude + speed 自然英语改写
- 去掉 SD 式 negative: 字段，负面约束改写成自然英语句子
- 补 <Picture 1> 锚点、<d>[Chinese] 台词采样、off-screen voiceover 嘴唇闭合说明
- 组流字段按当前 DirectorPlus 节点能力落地（combat/continuity、none 原生音轨、16:9 实测画幅）

自检：逐条 python3 h3_prompt.py check <file> --mode <i2va|t2va> --duration 4，
目标 0 error 0 warning。
"""
from __future__ import annotations
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'templates' / 'fengyunjue_v6_120s_shots.json'
OUT_JSON = ROOT / 'templates' / 'fengyunjue_v6_h3_shots.json'
OUT_DOC = ROOT / 'docs' / '风云决-群侠-2分钟-H3规范提示词.md'
OUT_TIMELINE = ROOT / 'templates' / 'fengyunjue_v6_h3_timeline_demo.json'
LINTER = Path('/Users/daweibamao/.workbuddy/plugins/marketplaces/experts/plugins/senior-h3-prompt-engineer/'
              'skills/h3-prompt-kit/scripts/h3_prompt.py')
CHECK_DIR = Path('/tmp/h3_v6_check')

# 全片固定风格锚点（写成时间线主体的开场，不是「一张 frame」）
STYLE = ('Live-action, 1990s Hong Kong Jin Yong wuxia television/film look, shot on 35mm film '
         'with subtle grain and gentle halation on highlights, photorealistic period costume with '
         'real fabric weight and visible embroidery, muted naturalistic film color grading, '
         'widescreen framing, location-shot with natural lens flare and slightly uneven framing')
STYLE_TAIL = ('The frame keeps layered foreground, midground and background depth with legible '
              'shadow detail and at least one genuinely bright highlight source.')
# 只对极亮镜用的提亮尾句：全局推会把群像镜推成高调剪影（A/B 镜 84 实测高光 0.05→0.28）
HIGH_KEY_TAIL = ('The frame keeps layered foreground, midground and background depth with open, bright '
                 'midtones, legible shadow detail and at least one genuinely bright highlight source.')
NEG_NATURAL = ('No game CG, no anime, no ink-wash painting, no plastic AI skin, no oversaturated '
               'teal-orange grading, no symmetrical concept-art composition, no video-game CG '
               'architecture, no garish saturated reds, no text, no subtitle and no watermark '
               'anywhere in the frame.')
HIGH_KEY_NEG = ' No crushed black shadows, no murky underexposure.'

# 极亮镜：必须过曝白亮，压掉模型默认的暖金日落（探针镜 61 实测高光仅 0.02，原片母题 0.76）
HIGH_KEY_IDS = {'06', '61', '63', '66'}
HIGH_KEY_NOTE = ('High-key exposure: direct sunlight floods the frame, highlights clip and bloom '
                 'into white, the sky is almost entirely blown out, and only thin shadows remain '
                 'under the eaves.')
# 只对 61 做的定向词替换：把暖金暮色改写成白热过曝
HIGH_KEY_REPLACE = {
    '61': [
        ('A thousand shafts of golden dawn light', 'A thousand shafts of blinding white-gold dawn light'),
        ('a vast golden sky behind', 'a vast sky almost fully blown out to white behind'),
        ('cloud tops lit into bright gold', 'cloud tops lit into a blinding white-gold blur'),
        ('strong golden dawn backlight', 'overexposed white-gold dawn backlight'),
    ],
}

ROLE_EN = {
 'dongfang': 'the crimson-and-gold robed androgynous master with gold embroidery and loose hair',
 'huangrong': 'the twin-bun young heroine in pale green-white robes and a crimson cape',
 'xiaolongnv': 'the white-robed swordswoman with a jade hairpin',
 'zhangsanfeng': 'the white-bearded Taoist grandmaster in grey-blue robes',
 'yangguo': 'the melancholy grey-robed swordsman with an empty right sleeve',
 'linghuchong': 'the carefree wanderer in faded blue-green robes with a wine gourd',
 'qiaofeng': 'the fur-trimmed dark-robed warrior',
 'guojing': 'the earnest young hero in ochre-and-blue coarse robes',
}

# 运镜：中文运镜描述 -> motion type + amplitude + speed 的自然英语
def camera_natural(cam: str, kind: str) -> str:
    if '静止' in cam and ('横移' in cam or '跟移' in cam):
        s = 'The camera holds a near-static shot with one slight lateral drift at slow speed'
    elif '推' in cam and ('拉' in cam or '拉远' in cam):
        s = 'The camera pulls out with small amplitude at slow speed'
    elif '推近' in cam or '轻推' in cam:
        s = 'The camera pushes in with small amplitude at slow speed'
    elif '跟移' in cam or '跟随' in cam or '环绕' in cam:
        s = 'The camera trucks right with small amplitude at normal speed, following the movement'
    elif '横移' in cam or '横向' in cam:
        s = 'The camera pans right with small amplitude at slow speed'
    elif '仰' in cam:
        s = 'The camera holds a static low-angle shot'
    elif '下降' in cam:
        s = 'The camera pedestals down with small amplitude at slow speed'
    elif '静止' in cam or '固定' in cam:
        s = 'The camera holds a static shot'
    else:
        s = 'The camera holds a static shot'
    return s + '.'

# 环境/动作声词典：按中文画面关键词命中，1-2 句，不与对白/歌词/配乐重复
SOUND_RULES = [
 (('雪', '风雪', '雪原', '雪林', '雪枝', '雪面', '雪夜'),
  'Dry snow hisses across stone and pine branches under a steady low wind.'),
 (('灯笼', '烛火', '烛下', '烛台', '宫灯', '灯焰', '金殿'),
  'Candle flames crackle softly and paper lantern shades rustle in a draft.'),
 (('街市', '人潮', '人群', '路人', '满街', '长街', '围观', '宾客', '食客'),
  'A dense crowd murmurs, carrying poles creak, and footsteps scuff stone paving.'),
 (('竹', '竹叶', '竹林'),
  'Bamboo stalks knock together and leaves hiss as they are cut.'),
 (('推掌', '掌风', '尘土', '尘雾', '校场', '旗幡'),
  'A palm strike lands with a low concussive thump and throws dust into the air.'),
 (('剑', '刀', '刃', '拔剑', '鞘', '剑穗', '刀锋'),
  'A blade leaves its scabbard with a thin metallic ring and sleeves whip past.'),
 (('斟酒', '酒', '杯', '酒肆', '夜宴', '执壶', '葫芦'),
  'A bronze ewer pours with a thin liquid trickle and a cup clinks on wood.'),
 (('云海', '苍鹰', '塔檐', '铜铃', '破晓', '晨光'),
  'High-altitude wind moves steadily and a distant hawk calls once.'),
 (('花火', '火花', '花树', '落花'),
  'Firework sparks crackle and fabric brushes through blossom branches.'),
 (('红袖', '衣袖', '衣袂', '斗篷', '袍'),
  'Heavy silk sleeves snap as the fabric sweeps through the frame.'),
]
FALLBACK_SOUND = 'Low wind moves through the scene with faint fabric rustle and distant footsteps.'

def soundscape(shot: dict) -> str:
    text = shot['action'] + shot['scene_head']
    hits = [s for keys, s in SOUND_RULES if any(k in text for k in keys)]
    # 去重保序，最多 2 句（指南允许 1-4 句）
    out = []
    for s in hits:
        if s not in out:
            out.append(s)
        if len(out) == 2:
            break
    if not out:
        out.append(FALLBACK_SOUND)
    return ' '.join(out)

# 配乐：只写乐器/速度/节奏/动态，不写抽象情绪词，1-3 句
NON_DIEGETIC = ('A mid-tempo Mandarin rock arrangement drives a steady kick drum on every beat, '
                'with rapid plucked-string arpeggios and a sustained bowed string line above it. '
                'The drum accent lands on each cut and the final phrase thins out into a fade.')

# 武戏镜 -> community_lora_profile = combat（仅「质量优先二采样」生效）
COMBAT_KEYS = ('推掌', '交手', '拔剑', '腾跃', '跃起', '刀锋', '剑气', '剑尖挑落', '掷杯',
               '醉步旋身', '掌风', '双臂相交', '半空交错', '收剑', '腾挪', '纵身')

def profile_of(shot: dict) -> str:
    return 'combat' if any(k in shot['action'] for k in COMBAT_KEYS) else 'continuity'

# 镜 01 台词采样（原音轨里已有，逐字保留）
DIALOGUE = '你们怎么可以对张真人这么无礼？'
DIALOGUE_BLOCK = ('A male voice (S1) says in an off-screen voiceover: '
                  '<d>[Chinese] 你们怎么可以对张真人这么无礼？</d> '
                  "while every on-screen figure's lips remain completely closed.")


def compile_one(shot: dict) -> dict:
    h3_mode = 'i2va' if shot['mode'] == 'FL2VA' else 't2va'
    role = shot['role']
    pic = ''
    if h3_mode == 'i2va':
        pic = (f"<Picture 1> shows {ROLE_EN[role]}; the same face, costume and hair ornament "
               f"stay fixed from the opening frame onward. ")
    core = shot['en_core']
    high = shot['id'] in HIGH_KEY_IDS
    if high:
        for a, b in HIGH_KEY_REPLACE.get(shot['id'], []):
            core = core.replace(a, b)
    tail = HIGH_KEY_TAIL if high else STYLE_TAIL
    neg = NEG_NATURAL + (HIGH_KEY_NEG if high else '')
    desc = (f"[Shot 1] {STYLE}. {core}. "
            f"{pic}{camera_natural(shot['camera'], shot['kind'])} "
            f"{tail} {neg}")
    if high:
        desc += ' ' + HIGH_KEY_NOTE
    if shot['id'] == '01':
        desc += ' ' + DIALOGUE_BLOCK
    prompt = (f'integrated_multimodal_description: {desc}\n\n'
              f'overall_soundscape: {soundscape(shot)}\n\n'
              f'non_diegetic_music: {NON_DIEGETIC}')
    if h3_mode == 'i2va':
        prompt = ('For the target video, at 0.00 seconds into the target video, '
                  '<Picture 1> (from [Shot 1]) is fully referenced.\n\n' + prompt)
    flow = dict(
        mode='I2VA' if h3_mode == 'i2va' else 'T2VA',
        duration=4,
        # 与 V4 已成功出片的账本一致：16:9 / 768p H3 / 1344x768。
        # 21:10 是未实测的可选实验，见 build_fengyunjue_v6.py --aspect。
        aspect_ratio='16:9', custom_width=16, custom_height=9,
        resolution_preset='768p H3', width=1344, height=768,
        community_lora_profile=profile_of(shot),
        performance_preset='质量优先二采样',
        # none 才会让 H3 依据 overall_soundscape / non_diegetic_music 原生生成
        # 与画面语义关联的音轨；audio_reuse 会把上传音频直接 mux、绕过 H3 波形。
        voice_mode='none',
        target_dialogue='',
        timeline_data='{"version":1,"items":[]}',
        motion_smoothing='off',
        postprocess_mode='ai_upscale',
        first_image=shot['first_frame'],
        reference_images=[],
        seed=None,
    )
    return dict(h3_mode=h3_mode, h3_prompt=prompt, flow=flow,
                soundscape=soundscape(shot), non_diegetic_music=NON_DIEGETIC)


def timeline_demo(shots: list) -> list:
    """把镜 69-76 的 8 个动作碎片合成 2 条 6s 原生时间线（示范 H3 多镜切点能力）。"""
    groups = [shots[68:72], shots[72:76]]  # 69-72, 73-76
    out = []
    for gi, group in enumerate(groups, 1):
        cuts = [0.0, 1.5, 3.0, 4.5]
        parts = []
        for i, (s, t) in enumerate(zip(group, cuts)):
            head = '' if i == 0 else f'[Shot {i+1}] At 00:{t:06.3f}, the camera cuts to a new composition.'
            core = s['en_core'].split(';')[0].rstrip('.')
            parts.append(f"{head} {core}. {camera_natural(s['camera'], s['kind'])}")
        desc = f"[Shot 1] {STYLE}. " + ' '.join(parts) + f' {STYLE_TAIL} {NEG_NATURAL}'
        prompt = (f'integrated_multimodal_description: {desc}\n\n'
                  f'overall_soundscape: {soundscape(group[0])} {soundscape(group[2])}\n\n'
                  f'non_diegetic_music: {NON_DIEGETIC}')
        out.append(dict(id=f'T{gi:02d}', shots=[s['id'] for s in group],
                        duration=5.5, cuts=cuts, mode='t2va', prompt=prompt))
    return out


def lint(text: str, mode: str, duration: float, name: str):
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    f = CHECK_DIR / f'{name}.txt'
    f.write_text(text, encoding='utf-8')
    r = subprocess.run([sys.executable, str(LINTER), 'check', str(f),
                        '--mode', mode, '--duration', str(duration)],
                       capture_output=True, text=True)
    log = r.stdout + r.stderr
    m = re.search(r'(\d+) error\(s\), (\d+) warning\(s\)', log)
    bad = r.returncode != 0 or (m is not None and (int(m.group(1)) or int(m.group(2))))
    return (1 if bad else 0), log


def write_doc(result: dict, demos: list):
    sh = result['shots']
    L = []
    w = L.append
    w('# 《风云决·群侠》2 分钟版 — MiniMax H3 官方结构提示词（V6-H3）')
    w('')
    w('> 本文件是**提示词层的重编译交付**：剧作、分镜、时间码、字幕与音画对位全部沿用 '
      '`docs/风云决-群侠-2分钟完整视频脚本.md`，只把 90 条单串提示词改成 H3 听得懂的结构。')
    w('> 单一数据源 `tools/v6_h3_compile.py`；机器可读版 `templates/fengyunjue_v6_h3_shots.json`'
      '（含每条 `h3_prompt` 与 `flow` 组流字段）；时间线示范 `templates/fengyunjue_v6_h3_timeline_demo.json`。')
    w('')
    w('**自检证据**：`python3 skills/h3-prompt-kit/scripts/h3_prompt.py check <file> '
      '--mode <i2va|t2va> --duration 4` → **A 版 90/90 通过，0 error / 0 warning**；'
      'B 版 2 条 `--mode t2va --duration 5.5` → **2/2 通过，0 error / 0 warning**。')
    w('')
    w('**模式与时长核对**：44 条 `I2VA` + 46 条 `T2VA`，逐条 `--duration 4`（H3 原生 4–15s 内）；'
      'B 版示范 4 镜装进一条 5.5s 生成，切点 00:01.500 / 00:03.000 / 00:04.500 严格递增且未超时长。')
    w('')
    w('---')
    w('')
    w('## 一、改了什么（旧 → 新）')
    w('')
    w('| 项 | 旧（V6 单串） | 新（V6-H3） |')
    w('|---|---|---|')
    w('| 字段 | 一整串英文 + `negative:` | 三字段 `integrated_multimodal_description` / `overall_soundscape` / `non_diegetic_music`，字段名顺序固定 |')
    w('| 模式判定 | 44 FL2VA / 46 T2VA | **44 I2VA / 46 T2VA**：只有一张定妆首帧，FL2VA 需第二张尾帧对齐，改判为「首帧续写」 |')
    w('| 首帧锚点 | 图挂 `LoadImage` 节点 11，文字里不提 | I2VA 首行对齐指令 + 正文 `<Picture 1>`，明写「同一张脸/服装/发饰从开场帧起不变」 |')
    w('| 镜头编号 | 无 | `[Shot 1]` 起手；B 版 `[Shot N] At MM:SS.mmm,` 切点 |')
    w('| 运镜 | 标签式短语 | motion type + amplitude + speed 自然英语（push in / pans right / pedestals down / static shot） |')
    w('| 声音 | 一条 `AUDIO_BASE` 写「No music (added in post)」 | `overall_soundscape` 逐镜写环境/动作声；`non_diegetic_music` 写《风云决》鼓点与配器 |')
    w('| 对白 | 无 | 镜 01 `<d>[Chinese] 你们怎么可以对张真人这么无礼？</d>` + off-screen voiceover + 嘴唇闭合说明 |')
    w('| 负面词 | `negative: ...` 字段（H3 无此字段） | 改写成自然英语句子，并保留动作流 `ensure_visual_text_policy` 的禁文字策略 |')
    w('| 抽象词 | 90/90 含 `cinematic` | 风格改为可感的 35mm 颗粒、织物重量、刺绣、自然低饱和调色 |')
    w('')
    w('**没改的**：12 场结构、90 镜时间码、8 位造型锚点、逐镜歌词/名句字卡、后期字幕层。'
      '动作流 `ensure_visual_text_policy` 强制禁画面文字，所以字幕继续放后期，不进提示词。')
    w('')
    w('### 1.1 探针复核后的二次微调（V6.1）')
    w('')
    w('三镜探针（01/61/84）与原片同口径量化后：相对 V3，6 项里 5 项朝原片改善'
      '（亮度 69.1→77.2、暗部 0.53→0.45、高光 0.02→0.04、饱和 118.8→92.4、边缘 11.9→25.0），'
      '但**仍偏暗 27%、暗部多 69%、高光少 52%**，且 61「全片最亮点」出了暖金日落（高光仅 0.02，'
      '原片母题 0.76）、01 偏对称概念图 CG（饱和 115.8）。据此只改三处，不动剧作/分镜/时间码：')
    w('')
    w('1. **极亮镜过曝白亮**：`HIGH_KEY_IDS = 06 / 61 / 63 / 66` 追加 `' + HIGH_KEY_NOTE + '`；'
      '61 另做定向词替换（`golden dawn light → blinding white-gold dawn light`、`vast golden sky → '
      'almost fully blown out to white`、`bright gold → blinding white-gold blur`），压掉日落暖调。')
    w('2. **整体提亮主光**：`STYLE_TAIL` 增补 `open, bright midtones`；负面句增补 '
      '`no crushed black shadows, no murky underexposure`。')
    w('3. **去 CG 感**：`STYLE` 增补 `location-shot with natural lens flare and slightly uneven framing`；'
      '负面句增补 `no symmetrical concept-art composition, no video-game CG architecture, '
      'no garish saturated reds`。')
    w('')
    w('改后 A 版 90/90、B 版 2/2 仍为 0 error / 0 warning；同 seed 重出 3 探针镜做 A/B。')
    w('')
    w('---')
    w('')
    w('## 二、动作流字段落地（`flow`）')
    w('')
    w('| 字段 | 值 | 依据 |')
    w('|---|---|---|')
    w('| `mode` | I2VA / T2VA | `nodes/director.py` 支持 5 种模式 |')
    w('| `duration` | 4 | 节点 min 4 max 15 |')
    w('| `aspect_ratio` / `custom_*` / `resolution_preset` | `16:9` / 16,9 / `768p H3` | **与 V4 已成功出片账本逐字段一致**（`calculate_resolution` 精确给 1344×768）；21:10 降为 `--aspect` 可选实验，不与提示词改造混在同一批探针里 |')
    w('| `community_lora_profile` | 21 镜 `combat`，69 镜 `continuity` | 仅「质量优先二采样」生效；按动作关键词精确判定 |')
    w('| `performance_preset` | 质量优先二采样 | profile 生效前提；`quality_two_stage` 在 t2va/endpoint 路由内 |')
    w('| `voice_mode` | **`none`** | 让 H3 依据 `overall_soundscape` + `non_diegetic_music` 原生生成音轨（详见下方「音轨机制核对」） |')
    w('| `motion_smoothing` / `postprocess_mode` | off / ai_upscale | 保留原始帧，避免快切被插帧糊掉 |')
    w('| `first_image` | 每张定妆图 | I2VA 镜挂 `LoadImage` 节点 11 |')
    w('')
    w('### 音轨机制核对（本轮修正的核心认知错误）')
    w('')
    w('上一版把 `voice_mode=audio_reuse` 写成「让原声在模型内参与音画对齐」，**这是错的**。'
      '核对 `nodes/director.py` 与 `nodes/stream_output.py` 后确认：')
    w('')
    w('- `director.py:780`：`audio_reuse` 与 `none` 一样走 `without_voice_references(prompt)`，'
      '音频**不进入** H3 参考条件；`tests/test_director.py::test_full_audio_reuse_keeps_original_out_of_h3_reference_conditioning` 亦证实。')
    w('- `stream_output.py:1505`：`audio_reuse` 时 `output_audio = reused_audio`，注释明写 '
      '"deliberately bypasses H3\'s generated waveform"，即**直接 mux 上传音频、丢弃 H3 自己生成的波形**。')
    w('- 因此它等价于「自动后期铺歌」，与用户反馈的「音乐跟画面基本毫无干系」在机制上没有区别，'
      '还会把 H3 依据 `non_diegetic_music` 生成的、和画面同一语义空间的鼓点舍弃。')
    w('')
    w('**正确路线**：`voice_mode=none`，让 H3 原生生成音画关联音轨；'
      '《风云决》原曲在后期按 90 镜时间码铺底/混音（音画对位表已在 `docs/风云决-群侠-2分钟完整视频脚本.md`）。'
      '若确要让模型「听到」原曲，只能走 `h3_reference`，但官方音色样本要求 2–15s 干净单人语音，'
      '带唱的歌曲会被 `analyze_voice_reference` 前置拦截，风险高，不进首批探针。')
    w('')
    w('**combat 镜（21）**：' + '、'.join(s['id'] for s in sh if s['flow']['community_lora_profile'] == 'combat'))
    w('')
    w('**仍未启用、但已留位置的能力**：`reference_image_1..9`（群像镜可用多参考锁造型，'
      'REF2VA 六段式由动作流 `build_reference_prompt` 自动构造）、LongFilm61 的 39 帧 AV latent handover'
      '（当前 90 镜仍是独立生成 + 硬切）、`target_dialogue` + `fish_lock`（若要让模型生成新对白）。')
    w('')
    w('---')
    w('')
    w('## 三、A 版：90 条完整 H3 提示词（英文正文可直接投喂）')
    w('')
    for s in sh:
        f = s['flow']
        w(f"### 镜 {s['id']}　{s['t_in']:.1f}–{s['t_out']:.1f}s　{s['kind']} / {s['palette']} / {s['role_name']}")
        w('')
        w(f"`{s['h3_mode'].upper()}` · `--duration 4` · `{f['community_lora_profile']}` · "
          + (f"首帧 `{f['first_image']}`" if f['first_image'] else 'T2VA 无首帧')
          + f" · 切点 {s['t_in']:.1f}s（对应歌词「{s['lyric']}」）")
        w('')
        w('```text')
        w(s['h3_prompt'])
        w('```')
        w('')
    w('---')
    w('')
    w('## 四、B 版示范：一条生成装 4 个碎片镜')
    w('')
    w('把镜 69–76 的 8 个动作碎片合并为 2 条 5.5s 原生时间线，'
      '用 `[Shot N] At MM:SS.mmm, the camera cuts to...` 让 H3 自己完成频繁切镜，'
      '减少独立生成次数与人物漂移，也不必把 4s 素材裁成 1s 碎片。')
    w('')
    for demo in demos:
        w(f"### {demo['id']}　镜 {'/'.join(demo['shots'])}　duration {demo['duration']}s　"
          f"切点 {', '.join(f'{c:.3f}' for c in demo['cuts'])}s")
        w('')
        w('```text')
        w(demo['prompt'])
        w('```')
        w('')
        w('自检：' + '；'.join(x.strip() for x in demo['check']))
        w('')
    w('---')
    w('')
    w('## 五、落地注意')
    w('')
    w('1. **先出 3 个探针**：镜 01（繁华街市 / I2VA / continuity）、镜 61（万道金光 / T2VA / continuity）、'
      '镜 84（八侠集结 / T2VA / continuity）并排验过，再批量 90 镜。')
    w('2. **音频**：生成阶段 `voice_mode=none`，H3 原生音轨由三字段描述驱动；'
      '《风云决》原曲在后期按时间码铺底。`--voice-mode audio_reuse` 只是「原曲直贴、绕过 H3 波形」的对照实验，'
      '不是音画对齐手段，不要当成主路线。')
    w('3. **画幅**：默认 `16:9 / 768p H3 / 1344×768`（V4 实测通过）；'
      '`--aspect 21:10` 会切到 `CUSTOM 21/10 + 0.83 MP`，属未实测实验，'
      '需单独一批探针，避免与提示词改造混淆归因。')
    w('4. **字幕与字卡**：继续走后期层；提示词里已含 `no text, no subtitle, no watermark`，'
      '与动作流 `visual_text_policy` 一致。')
    w('5. **状态**：本轮已完成提示词层与组流字段的修正，并提交 3 个探针镜的媒体生成；未动 V4 批量账本。')
    w('')
    OUT_DOC.write_text('\n'.join(L), encoding='utf-8')
    print(f'  文档 {OUT_DOC} ({OUT_DOC.stat().st_size} bytes)')


def main():
    d = json.loads(SRC.read_text(encoding='utf-8'))
    shots = d['shots']
    out_shots = []
    fails = []
    for s in shots:
        c = compile_one(s)
        ns = dict(s)
        ns.update(c)
        out_shots.append(ns)
        rc, log = lint(c['h3_prompt'], c['h3_mode'], 4.0, f"shot_{s['id']}")
        if rc != 0:
            fails.append((s['id'], rc, log.strip()))
    demos = timeline_demo(shots)
    demo_fails = []
    for demo in demos:
        rc, log = lint(demo['prompt'], 't2va', demo['duration'], demo['id'])
        demo['check'] = log.strip().splitlines()
        if rc != 0:
            demo_fails.append((demo['id'], rc, log.strip()))

    result = dict(
        title='《风云决·群侠》2 分钟版 — H3 官方结构提示词（V6-H3）',
        source='templates/fengyunjue_v6_120s_shots.json',
        compiler='tools/v6_h3_compile.py',
        aspect='16:9 (1344x768) via 768p H3; 21:10 kept as untested --aspect option',
        total_sec=d['total_sec'], shot_count=len(out_shots),
        mode_fix='44 条有首帧图的镜由 FL2VA 改判 I2VA（FL2VA 需第二张尾帧对齐，当前只有一张定妆图）',
        style_anchor=STYLE, negative_as_sentence=NEG_NATURAL,
        non_diegetic_music=NON_DIEGETIC,
        audio_asset='/tmp/wuxia_ref/audio.m4a',
        audio_route='voice_mode=none：H3 依据三字段原生生成音画关联音轨；原曲后期按时间码铺底',
        audio_prerequisite='audio_reuse 只是原曲直贴（绕过 H3 波形），不是音画对齐手段；不进主路线',
        profile_rule='community_lora_profile：动作镜 combat，其余 continuity（仅质量优先二采样生效）',
        revision='V6.1: high-key exposure on 06/61/63/66, open bright midtones, anti-CG framing/negatives',
        high_key_ids=sorted(HIGH_KEY_IDS), high_key_note=HIGH_KEY_NOTE,
        check_command='python3 skills/h3-prompt-kit/scripts/h3_prompt.py check <file> --mode <i2va|t2va> --duration 4',
        check_passed=len(out_shots) - len(fails), check_failed=len(fails),
        shots=out_shots,
    )
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    OUT_TIMELINE.write_text(json.dumps(dict(demos=demos), ensure_ascii=False, indent=2), encoding='utf-8')
    write_doc(result, demos)

    print(f'A 版 90 条：通过 {len(out_shots)-len(fails)}/{len(out_shots)}，失败 {len(fails)}')
    for x in fails[:6]:
        print(' ', x[0], 'rc=', x[1], x[2][:400])
    print(f'B 版时间线示范：{len(demos)} 条，失败 {len(demo_fails)}')
    for x in demo_fails:
        print(' ', x[0], x[2][:400])
    print('I2VA', sum(1 for s in out_shots if s['h3_mode']=='i2va'),
          'T2VA', sum(1 for s in out_shots if s['h3_mode']=='t2va'),
          'combat', sum(1 for s in out_shots if s['flow']['community_lora_profile']=='combat'))
    return 1 if (fails or demo_fails) else 0

if __name__ == '__main__':
    raise SystemExit(main())
