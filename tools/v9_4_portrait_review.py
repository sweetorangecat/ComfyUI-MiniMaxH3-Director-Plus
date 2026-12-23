#!/usr/bin/env python3
"""V9.4 · 三张 P0 定妆图同源重制复核（零 GPU，不覆盖服务器 input/ 与历史档）。

用户 12-23 点名「郭靖杨过黄蓉都很奇怪」，V9.3 诊断为三张定妆图与
东方不败 / 张三丰两张基准「不同源」。V9.4 换原创人物后共走了四轮：
  第一轮 本地文生图出 3 张 P0（aspect_ratio=16:9）；
  第二轮 改走服务端 Qwen-Image 2.1（用户指定通道），先用 EmptySD3LatentImage
         覆盖 latent 出 1344x768 横图；
  第三轮 萧断雁空袖 4 变体 + 防裸露合规验证，用户点名「断臂还漏出来有点过分了」
         → 定案「空袖束腰且完全由黑衣覆盖」；随后用户「确定好杨过被砍的手臂 /
         郭靖不像主角」→ 核出 en4 手袖同侧矛盾、顾长弓换主角版，Qwen 累计 18 张
         对「缺失肢体」不稳定，萧断雁一度回退本地 B 版；
  第四轮 用户「人物更呆了」→ 病根是旧口径写死 front-facing + looking at camera，
         全员证件照站桩。改「动作进行中的一瞬 + 脸清晰可辨」，萧断雁回到 Qwen
         同源通道，三张均为动态版（v2D / v2C / v2B）。

当前三张全部为 Qwen-Image 2.1 同源横图，且全部为动态版口径。

本编译器只做资产复核与机器可读记录：
  * 校验 3 张交付图的存在、尺寸（1344x768，与 V4 群侠定妆逐张一致）、key 映射；
  * 记录逐项目视复核结论、与旧图对照、弃用候选、遗留待修正项；
  * 明确「本轮不替换服务器 input/」——并行会话正装配 EP3 / 120s，动参考图会搅乱队列。

产出： docs/assets/风云决-V9.4-三张P0定妆图同源复核.json
用法： python3 tools/v9_4_portrait_review.py
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = ROOT / 'docs' / 'assets' / 'V9.4原创群侠定妆'
OLD_DIR = ROOT / 'docs' / 'assets' / 'V4群侠定妆'
CAST = ROOT / 'templates' / 'fengyunjue_v9_4_original_cast.json'
OUT = ROOT / 'docs' / 'assets' / '风云决-V9.4-三张P0定妆图同源复核.json'
EXPECTED = (1344, 768)

PORTRAITS = [
    dict(
        key='guojing', name='顾长弓', title='北地弓侠', file='guojing_v4.jpg',
        replaces='郭靖', priority='P0',
        generation='服务端 Qwen-Image 2.1 动态版 guojing__v2D_00001_.png'
                   '（1344x768 横图）→ JPG q95；提示词改「迈步中三份侧身、手握弓带、'
                   '披风与碎发被风掀起、眉微压带自信半笑」+ 赭褐粗织劲装 / 深褐短披肩 / '
                   '宽皮带 / 皮护腕 / 高束发，长弓斜背肩后、弦松弛、未搭箭',
        checks={
            '面部清晰可辨': 'PASS：三份侧脸、浓眉朗目、鼻梁挺直、下颌方正，抬眼带笑意而非瞪镜，'
                           '有主角气也有活人劲（非证件照，非村夫，非奶油小生）',
            '同源光色': 'PASS：暖灯笼散景、高调柔光、浅景深虚化前景、雾化烟尘、35mm 细颗粒，'
                        '与另两张同模型同锚点',
            '色块与造型': 'PASS：赭褐粗织劲装、深褐短披肩（被风掀起）、宽皮带、皮护腕、高束发',
            '兵刃一致': 'PASS：长弓斜背肩后、弓弦清晰松弛、未搭箭；无放箭与弯弓射雕式造型',
            '动态与神情': 'PASS：上身前倾迈步、披风与碎发掀动、手抓弓带吃力，眉眼有戏（非站桩瞪镜）',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无长兵',
        },
        old_problem='旧 guojing_v4.jpg 为暗调写实影视剧照、通用古装男主，缺质朴厚重与大漠/弓的辨识符号；'
                    'Qwen 第一版偏憨厚村夫（用户「不像主角」）；主角版 heroC 换上是「正经站直瞪镜」，'
                    '用户 12-23「人物更呆了」',
        verdict='采用（Qwen 2.1 动态版 v2D）',
        rejected_candidates=[
            'Qwen 方图版 guojing_00001_.png：1024x1024 方图，与 REF2VA 横图参考口径不一致',
            'Qwen 横图版 guojing_00002_.png：偏质朴村夫（用户「不像主角」），已被替换',
            'Qwen heroA / heroB：偏少年单薄 / 偏偶像剧花美男',
            'Qwen heroC：端正英挺但站直瞪镜，用户 12-23「人物更呆了」，弃用',
            'Qwen v2A / v2B：动作活了，但本轮重写时丢了服装句，赭褐色块跑成蓝灰，且仰头过重，弃用',
            'Qwen v2C：赭褐色块与动态都回来了，但脸偏奶油小生、笑意偏甜，不如 v2D 英气，弃用',
        ],
    ),
    dict(
        key='black', name='萧断雁', title='断袖孤剑', file='yangguo_v4.jpg',
        replaces='杨过', priority='P0',
        generation='服务端 Qwen-Image 2.1 动态版 black__v2C_00001_.png'
                   '（1344x768 横图）→ JPG q95；提示词改「上身三份侧对镜头、脸转向观者、'
                   '双肩正面可见、风掀长发、浅浅不服气的笑、剑尖拖地扬起一线尘」，'
                   '并把「右肩与右躯干全由黑衣覆盖 / 无裸肩 / 无裸露 / 无残端 / 无伤口 / '
                   '画面左只有空袖 / 剑只在左手」写成可 lint 的硬约束',
        checks={
            '面部清晰可辨': 'PASS：三份侧脸转向镜头、风沙粗粝面孔、眼尾带笑，有沧桑有戏（非空洞直视）',
            '同源光色': 'PASS：暖灯笼散景、高调柔光、浅景深、雾尘细颗粒，与另两张同模型同锚点'
                        '（已回到 Qwen 2.1 通道，前一轮「跨通道」问题解决）',
            '色块与造型': 'PASS：玄黑劲装；人物右侧（画面左）空袖以布带束于腰侧、袖口收拢；'
                          '右肩与右躯干完全由黑色衣料覆盖，无裸肩、无裸露皮肤、无断臂残端、无伤口',
            '兵刃一致': 'PASS：左手（画面右）单持无锋厚背重剑、剑尖朝下拖地；背后无剑鞘、无横置长物',
            '左右手逻辑': 'PASS：空袖在画面左、握剑手在画面右，两者分居身体两侧，读得出「右臂空、左手持剑」',
            '动态与神情': 'PASS：长发被风掀起、衣摆与尘线同向，肩背有劲，嘴角带一丝不服（非站桩发呆）',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无第二根长杆、无裸露',
        },
        old_problem='旧 yangguo_v4.jpg 为中年浪子脸、灰绿衣、背后自带黑剑鞘（V8.6 29 镜「背后细剑鞘」即由此而来），'
                    '缺空袖与重剑；en4 版虽空袖不裸露但手袖同侧；本地 B 版逻辑自洽却「站直瞪镜发呆」',
        verdict='采用（Qwen 2.1 动态版 v2C）',
        rejected_candidates=[
            '本地 A 版：空袖未生成；本地编辑版：竖构图偏暗、不同源',
            '本地 B 版：左右手自洽、无裸露，但正面站桩瞪镜（用户「人物更呆了」），已由 v2C 取代',
            'Qwen 方图版 black_00001_ / 横图版 black_00002_：两臂齐全（后者背后多横物）',
            'Qwen black__zh：独臂兑现但右肩残端裸露，用户点名「断臂还漏出来有点过分了」，弃用',
            'Qwen black__en2 / en3 / en4：en2/en3 两臂齐全；en4 手袖同侧（握剑手在画面左），弃用',
            'Qwen coverA / coverB：无裸露但两臂齐全',
            'Qwen black__LA / LB / M1–M4 / Q1–Q4：左右手交代、单手、独臂共 10 张全失败'
            '（两臂齐全 / 裸露半肩 / 手袖同侧），弃用',
            'Qwen v2A / v2B：回眸角度过背（锁脸弱）；v2B 两臂齐全；v2A 背身难辨空袖，弃用',
            'Qwen v2D：动作漂亮但两臂齐全、挥剑，与「独臂重剑」设定冲突，弃用',
        ],
    ),
    dict(
        key='huangrong', name='叶灵绡', title='双鬟', file='huangrong_v4.jpg',
        replaces='黄蓉', priority='P0',
        generation='服务端 Qwen-Image 2.1 动态版 huangrong__v2B_00001_.png'
                   '（1344x768 横图）→ JPG q95；提示词改「转身半步、两指捏帖举在脸侧、'
                   '帖角被风掀起、一边挑眉的狡黠笑、眼睛斜瞟观者、辫梢与袖口甩动、玉佩晃」',
        checks={
            '面部清晰可辨': 'PASS：黑发双辫（辫梢带青绿）、明净成年少女面容（明确非女童），'
                           '侧眸带算计的笑（非甜妹迎客笑）',
            '同源光色': 'PASS：暖红灯笼散景、高调柔光、浅景深、雾尘细颗粒，与另两张同模型同锚点',
            '色块与造型': 'PASS：浅绿与月白层叠衫、青绿腰封、两条编辫、腰间玉佩、发丝与辫梢扬起',
            '兵刃一致': 'PASS：两指捏一张折叠英雄帖，不持弓/箭/剑/长兵',
            '动态与神情': 'PASS：转身半步、帖角与辫梢同向翻飞、挑眉斜眸，灵动而不僵',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无女童双丫髻',
        },
        old_problem='旧 huangrong_v4.jpg 为古装女童双丫髻、童颜白衣，与郭靖同框像父女；'
                    'Qwen 第一轮笑得太甜（网红甜妹感），用户 12-23「人物更呆了」',
        verdict='采用（Qwen 2.1 动态版 v2B）',
        rejected_candidates=[
            'Qwen 方图版 huangrong_00001_.png：1024x1024 方图，与 REF2VA 横图参考口径不一致',
            'Qwen 横图版 huangrong_00002_.png：笑容偏甜、姿势偏静，已被动态版替换',
            'Qwen v2A：衣带飘 vs 发色飘成青绿、过于仙气，弃用',
        ],
    ),
]

STYLE_NOTE = (
    '三张共用 V9.4 设定册同一条 STYLE_ANCHOR（v2 动态口径）：35mm 胶片细颗粒、高调柔光、'
    '暖灯笼散景、青金/红金调、candid mid-action moment（抓拍动作瞬间）、脸清晰可辨、'
    '非对称自然构图、微微仰角、浅景深虚化前景、雾化烟尘；'
    '负面侧统一 no 3D render / no CG or plastic skin / no live-action TV drama screenshot look / '
    'no stiff posed mugshot / no deadpan blank stare / no symmetrical front-on standing pose。'
    '服务端通道额外固定相同 UNET/CLIP/VAE、相同 seed 体系与相同 1344x768 latent 尺寸。'
)

BASELINE = {
    'reference_files': ['dongfang_v4.jpg', 'zhangsanfeng_v4.jpg'],
    'conclusion': '三张全部为服务端 Qwen-Image 2.1 同模型、同锚点、同 1344x768 横图尺寸的动态版'
                  '（v2D / v2C / v2B），此前「萧断雁跨通道」的问题已解决；三张与两张历史基准同为'
                  '「暖灯笼散景 + 青金调 + 雾化烟尘」的 AI 国风渲染口径，但镜头语气已由'
                  '「证件照式正面站桩」升级为「动作进行中的一瞬」。',
}

QWEN21_CHANNEL = {
    'port': 6006,
    'models': ['qwen/qwen_image_2.1_int8_convrot.safetensors',
               'qwen3vl_8b_int8_convrot.safetensors',
               'qwen_image_2.1_vae_bf16.safetensors'],
    'payload_compiler': 'tools/v9_4_qwen21.py',
    'landscape_fix': 'TextEncodeQwenImage21 的 resolution 只管参考图缩放，第三路 LATENT 恒为方形；'
                     '用 EmptySD3LatentImage(1344x768) 覆盖 KSampler.latent_image 才出横图',
    'cfg_caveat': 'cfg=1.0 的蒸馏模型下 negative_prompt 几乎不生效，'
                  '禁项（尤其 no bare shoulder / no exposed skin / no amputation stump / no scabbard）'
                  '必须写进正向提示词；v9_4_qwen21.py 与 v9_4_build_cast.py 已加 lint 强制',
    'stiff_caveat': '旧口径 front-facing clear full face + looking at camera 会让全员站桩瞪镜'
                    '（用户 12-23「人物更呆了」）；STYLE_ANCHOR v2 改为 mid-action + 表情动作，'
                    '并在两个 lint 里禁收 looking at camera / held perfectly still 等静止句式',
    'transfer': 'tools/rscp.exp（-P 24312 直连）实测可用，1.9MB 图片约 0.3s；'
                '早期 rput_b64/rget_large 分块不再是首选',
    'batches': [
        {'ids': '232/233/234', 'label': '方图首轮', 'result': '三张 1024x1024，画质好但构图不符，仅作对照'},
        {'ids': '235/236/237', 'label': '横图版', 'result': '顾长弓/叶灵绡采用；萧断雁两臂齐全且背后多横物，弃用'},
        {'ids': '238–241', 'label': '空袖 4 变体', 'result': 'black__zh 裸肩被用户点名弃用；en4 一度采用（手袖同侧，后弃）'},
        {'ids': '242/243', 'label': '防裸露合规验证', 'result': '验证新约束下不再生成裸肩'},
        {'ids': '244–246', 'label': '顾长弓主角版 3 seed', 'result': 'heroC 一度采用（后因「更呆了」被 v2 取代）'},
        {'ids': '247–256', 'label': '萧断雁单手/独臂 10 张', 'result': '两臂齐全 / 裸露半肩 / 手袖同侧，全弃用'},
        {'ids': '257–262', 'label': '动态口径首轮（v2A/v2B × 3 人）', 'result': '全部活了；叶灵绡 v2B 采用；'
                                                                        '顾长弓丢赭褐色块、萧断雁回眸过背，各需修一轮'},
        {'ids': '263–266', 'label': '动态口径修正版（v2C/v2D × 顾/萧）', 'result': '顾长弓 v2D、萧断雁 v2C 采用'},
    ],
    'unstable_case': 'Qwen-Image 2.1 对「缺失肢体」极不稳定：截至 256 号共 18 张尝试里只出现三类结果——'
                     '两臂齐全、裸露残端/半肩、手与空袖同侧。动态口径（v2）之后，v2C 首次在'
                     '「脸朝镜、双肩正面可见、单手持剑」的条件下自然通过了空袖要求（以布带束袖、'
                     '无裸露、剑在左手侧），不再需要回退本地通道。',
}

OPEN_ITEMS = [
    dict(id='I1', level='P1',
         text='萧断雁空袖属「可辨但需细看」的符号强度：v2C 以布带束袖于腰侧、无裸露、剑在左手侧，'
              '但不如裸肩版直白；若镜头里仍看不出断袖，在镜头层补一次「空袖束腰」特写，'
              '不得靠裸露残端强化',
         owner='画面层'),
    dict(id='I2', level='P1',
         text='其余 5 张（red/taoist/white/linghuchong/qiaofeng）仍是 V4 旧图，'
              '且仍是「正面站桩」静态口径；若要 8 张全同源且同语气，按设定册 v2 的 5 条 prompt '
              '用同一 Qwen 2.1 横图通道同批出图',
         owner='资产层'),
    dict(id='I3', level='P0',
         text='本轮未替换服务器 /root/ComfyUI/input/ 的 3 个同名文件，也未重跑任何 REF2VA 镜头；'
              '并行会话正装配 EP3 与 120s，替换参考图会改变已排队任务的锁脸输入',
         owner='后期层'),
    dict(id='I4', level='P2',
         text='Qwen-Image 2.1 在 cfg=1.0 下负面约束弱，后续出图必须沿用'
              '「正向写禁项 + lint 强制」的做法，不能只依赖 negative_prompt',
         owner='通道层'),
    dict(id='I5', level='P2',
         text='动态版三张均为三分之二侧脸（face turned toward viewer），与旧版「正面直视」相比，'
              'REF2VA 锁脸对参考图的正面角度依赖更强；替换 input/ 后须先出接触表确认'
              '13/17/21/28/34/49/50/55 等镜头里人脸是否稳定可认，若漂移则退回一版正面度更高的补充参考',
         owner='画面层'),
]

DEPLOY_STEPS = [
    '1. 等并行会话的 EP3 / 120s 装配完成、队列清空',
    '2. 用 tools/rscp.exp 把 3 张 jpg 上传到 /root/ComfyUI/input/，覆盖同名 guojing_v4.jpg / yangguo_v4.jpg / huangrong_v4.jpg',
    '3. 只重跑受影响的 13/17/21/28/34/49/50/55 等挂这 3 个 key 的镜头（不需要全量 90 镜）',
    '4. 出接触表逐镜目视确认空袖、弓、双辫与人脸稳定度后，再决定是否把剩余 5 张也同源重制',
]


def dims(path: Path):
    out = subprocess.check_output(
        ['sips', '-g', 'pixelWidth', '-g', 'pixelHeight', str(path)],
        text=True)
    nums = [int(l.split(':')[1].strip()) for l in out.splitlines() if 'pixel' in l]
    return tuple(nums)


def lint():
    errs = []
    cast = json.loads(CAST.read_text(encoding='utf-8'))
    keys = {p['key'] for p in cast['portrait_prompts']}
    for p in PORTRAITS:
        f = ASSET_DIR / p['file']
        if not f.exists():
            errs.append(f'缺交付图 {f}')
            continue
        if dims(f) != EXPECTED:
            errs.append(f"{p['file']} 尺寸 {dims(f)} != {EXPECTED}")
        if p['key'] not in keys:
            errs.append(f"{p['name']} key {p['key']} 不在设定册")
        if not (OLD_DIR / p['file']).exists():
            errs.append(f"历史档缺对照 {p['file']}")
        if any(v.startswith('FAIL') for v in p['checks'].values()):
            errs.append(f"{p['name']} 目视复核含 FAIL")
        if '动态与神情' not in p['checks']:
            errs.append(f"{p['name']} 复核记录缺「动态与神情」项（v2 口径）")
    if len(PORTRAITS) != 3 or len({p['key'] for p in PORTRAITS}) != 3:
        errs.append('P0 数量或 key 不唯一')
    leftovers = [f.name for f in ASSET_DIR.iterdir() if f.suffix.lower() == '.png']
    if leftovers:
        errs.append(f'资产目录残留弃用母版 {leftovers}')
    if sorted(f.name for f in ASSET_DIR.iterdir()) != sorted(p['file'] for p in PORTRAITS):
        errs.append('资产目录含非交付文件')
    # 用户 12-23 点名的裸肩问题：复核记录必须明确「无裸露」结论
    black = next(p for p in PORTRAITS if p['key'] == 'black')
    if '无裸肩' not in black['checks']['色块与造型']:
        errs.append('萧断雁复核记录缺「无裸肩」结论')
    for phrase in ('fully covered by black cloth', 'no bare shoulder',
                   'no exposed skin', 'no amputation stump'):
        p = next(x for x in cast['portrait_prompts'] if x['key'] == 'black')
        if phrase not in p['prompt']:
            errs.append(f'设定册 black 提示词缺防裸露约束 {phrase}')
    # 用户 12-23「人物更呆了」：设定册锚点不得再含静止/证照式句式
    for w in ('front-facing', 'looking at camera', 'held perfectly still',
              'perfectly still', 'held still'):
        if w in cast['style_anchor'].lower():
            errs.append(f'设定册 STYLE_ANCHOR 仍含僵硬句式 {w}')
        for p in cast['portrait_prompts']:
            if w in p['prompt'].lower():
                errs.append(f"{p['name']} 定妆提示词仍含僵硬句式 {w}")
    return errs


def main():
    errs = lint()
    if errs:
        for e in errs:
            print('FAIL', e)
        raise SystemExit(1)
    doc = {
        'title': '风云决·群侠 V9.4 三张 P0 定妆图同源重制复核',
        'trigger': '用户 12-23「郭靖杨过 黄蓉都很奇怪」→ V9.3 不同源诊断 → '
                   'V9.4 原创人物 P0 重制 → 用户「断臂还漏出来有点过分了」→ 空袖不裸露定案 → '
                   '用户「确定好杨过被砍的手臂 / 郭靖不像主角」→ 原著核实为右臂、'
                   '查出 en4 手袖同侧矛盾并回退本地 B 版；顾长弓换主角版 heroC → '
                   '用户「人物更呆了」→ 改「动作进行中的一瞬」动态口径（第四轮），'
                   '三张全部换成动态版并全部回到 Qwen 2.1 同源通道',
        'asset_dir': 'docs/assets/V9.4原创群侠定妆/',
        'format': '1344x768 JPG q95，与 docs/assets/V4群侠定妆/ 逐张同尺寸同格式，'
                  '文件名按 REF2VA key 可直接替换',
        'style_note': STYLE_NOTE,
        'baseline': BASELINE,
        'qwen21_channel': QWEN21_CHANNEL,
        'portraits': PORTRAITS,
        'open_items': OPEN_ITEMS,
        'deploy_steps': DEPLOY_STEPS,
        'boundary': '零服务器参考图替换、零 REF2VA 重跑、零视频生成；'
                    '本轮只出本地资产、服务端出图与复核记录',
        'self_check': {'passed': True, 'errors': [], 'count': len(PORTRAITS),
                       'expected_size': list(EXPECTED),
                       'no_exposed_stump': True,
                       'dynamic_v2': True},
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('PASS 三张 P0 复核：', ', '.join(f"{p['name']}({p['key']})" for p in PORTRAITS))
    print('PASS 尺寸 1344x768 / key 映射 / 设定册一致 / 弃用版已清出目录')
    print('PASS 三张全部 Qwen 2.1 同源横图动态版（v2D / v2C / v2B），不再有跨通道')
    print('PASS 萧断雁空袖在画面左、左手持剑在画面右（原著杨过断右臂口径），无裸肩无残端')
    print('边界：未替换服务器 input/，未重跑镜头；剩余 5 张同源列 P1')
    print('产出：', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
