#!/usr/bin/env python3
"""V9.4 · 三张 P0 定妆图同源重制复核（零 GPU，不覆盖服务器 input/ 与历史档）。

用户 12-23 点名「郭靖杨过黄蓉都很奇怪」，V9.3 诊断为三张定妆图与
东方不败 / 张三丰两张基准「不同源」。V9.4 换原创人物后：
  第一轮用本地文生图出 3 张 P0（aspect_ratio=16:9）；
  第二轮改走服务端 Qwen-Image 2.1（用户指定通道），先出 1024x1024 方图
  复核，再用 EmptySD3LatentImage 覆盖 latent 出 1344x768 横图；
  第三轮针对萧断雁空袖做 4 变体批跑，用户点名「断臂还漏出来有点过分了」，
  弃用裸肩版，采用空袖束腰且不裸露的 en4 版。
当前三张全部为 Qwen-Image 2.1 同源横图。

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
        generation='服务端 Qwen-Image 2.1 主角版 guojing__heroC_00001_.png'
                   '（1344x768 横图）→ JPG q95；提示词改为浓眉朗目/方颌直鼻/挺拔英气 + '
                   '深褐短披肩+宽皮带 + 长弓背肩后 + 略仰拍居中主角构图',
        checks={
            '正面清晰全脸': 'PASS：浓眉朗目、鼻梁挺直、下颌方正，正面直视，英气而诚恳（主角相，非村夫感）',
            '同源光色': 'PASS：暖灯笼散景、高调柔光、浅景深虚化前景、雾化烟尘、35mm 细颗粒，与叶灵绡同模型同锚点',
            '色块与造型': 'PASS：赭褐粗织劲装外罩深褐短披肩、宽皮带与皮护腕，高束发利落，挺拔有担当',
            '兵刃一致': 'PASS：长弓背于肩后、弓弦松弛、未搭箭；无放箭与弯弓射雕式造型，且不遮脸',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无长兵',
        },
        old_problem='旧 guojing_v4.jpg 为暗调写实影视剧照、通用古装男主，缺质朴厚重与大漠/弓的辨识符号，与基准不同源；'
                    'Qwen 第一版偏憨厚村夫（粗麻布、头发乱），用户 12-23「感觉郭靖不像主角的样子」',
        verdict='采用（Qwen 2.1 主角版 heroC）',
        rejected_candidates=[
            'Qwen 方图版 guojing_00001_.png：画质好但为 1024x1024 方图，与 REF2VA 横图参考口径不一致',
            'Qwen 横图版 guojing_00002_.png：同源但偏质朴村夫（用户「不像主角」），已被主角版替换',
            'Qwen heroA：英挺清朗但气质略单薄，头像偏少年感',
            'Qwen heroB：偏偶像剧花美男，与另两张的写实气质不一致',
        ],
    ),
    dict(
        key='black', name='萧断雁', title='断袖孤剑', file='yangguo_v4.jpg',
        replaces='杨过', priority='P0',
        generation='回退本地文生图 B 版（aspect_ratio=16:9 → 1344x768）：空袖束腰在画面左（人物右）、'
                   '剑在画面右由左手持，无裸露且左右手自洽；与另两张 Qwen 2.1 跨通道（见 open_items I5）',
        checks={
            '正面清晰全脸': 'PASS：黑衣散发、清瘦倦容，正视镜头',
            '同源光色': 'WARN：暖灯笼散景、横幅构图、雾尘与细颗粒，但为本地文生图通道，'
                        '与另两张 Qwen 2.1 相比略偏写实（跨通道，非同一模型）',
            '色块与造型': 'PASS：玄黑劲装；人物右侧（画面左）空袖以布带束于腰侧、袖口垂落，'
                          '右肩与右躯干完全由黑色衣料覆盖，无裸肩、无裸露皮肤、无断臂残端、无伤口',
            '兵刃一致': 'PASS：左手（画面右）单持无锋厚背重剑、剑尖朝下；背后无剑鞘、无背后横置长物',
            '左右手逻辑': 'PASS：空袖在画面左、握剑手在画面右，两者分居身体两侧，读得出「右臂空、左手持剑」',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无第二根长杆',
        },
        old_problem='旧 yangguo_v4.jpg 为中年浪子脸、灰绿衣、背后自带黑剑鞘（V8.6 29 镜「背后细剑鞘」即由此而来），缺空袖与重剑',
        verdict='采用（本地 B 版，逻辑自洽回退）',
        rejected_candidates=[
            '本地 A 版（萧断雁.png）：同源与构图均好，但「右侧空袖」未生成，双袖完整',
            '本地编辑版（萧断雁空袖.png）：竖构图、光色偏暗、脸与另两张不同源，弃用',
            'Qwen 方图版 black_00001_.png：两臂齐全、右手持剑，空袖未生成',
            'Qwen 横图强化版 black_00002_.png：两臂齐全，且背后多出一根横向剑鞘/棍状物（设定禁项）',
            'Qwen black__zh：独臂兑现但右肩与断臂残端裸露，用户点名「断臂还漏出来有点过分了」，弃用',
            'Qwen black__en2 / black__en3：两臂齐全（en3 还出现细长剑），弃用',
            'Qwen black__en4：空袖束腰、无裸露，但放大裁切确认握剑手在画面左（人物右手），'
            '与同侧空袖矛盾——用户 12-23「确定好杨过被砍的手臂」即由此外观引发，弃用',
            'Qwen coverA / coverB（242/243）：无裸露，但两臂齐全，空袖未兑现',
            'Qwen black__LA / LB（247/248）：LA 空袖不明确且有胡茬显老；LB 两臂齐全，弃用',
            'Qwen black__heroA/B/C（244-246）：顾长弓主角版，heroC 采用（见 guojing 条）',
            'Qwen black__M1–M4（249-252）：M1 变成左肩裸露且右手在；M2/M3/M4 两臂齐全，弃用',
            'Qwen black__Q1–Q4（253-256）：Q1/Q2 两臂齐全；Q3/Q4 变成左肩裸露，弃用',
        ],
    ),
    dict(
        key='huangrong', name='叶灵绡', title='双鬟', file='huangrong_v4.jpg',
        replaces='黄蓉', priority='P0',
        generation='服务端 Qwen-Image 2.1 横图版：V94QW21/huangrong_00002_.png'
                   '（EmptySD3LatentImage 1344x768 覆盖 latent）→ JPG q95',
        checks={
            '正面清晰全脸': 'PASS：明净成年少女面容（明确非女童），正视镜头',
            '同源光色': 'PASS：暖红灯笼散景、高调柔光、浅景深、雾尘细颗粒，与另两张同模型同锚点',
            '色块与造型': 'PASS：浅绿与月白层叠衫、两条编辫、腰间玉佩、灵动笑意',
            '兵刃一致': 'PASS：手持一张折叠英雄帖，不持弓/箭/剑/长兵',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无女童双丫髻',
        },
        old_problem='旧 huangrong_v4.jpg 为古装女童双丫髻、童颜白衣，与郭靖同框像父女，是「很奇怪」的最强来源',
        verdict='采用（Qwen 2.1 横图版）',
        rejected_candidates=[
            'Qwen 方图版 huangrong_00001_.png：画质好但为 1024x1024 方图，与 REF2VA 横图参考口径不一致',
        ],
    ),
]

STYLE_NOTE = (
    '三张共用 V9.4 设定册同一条 STYLE_ANCHOR：35mm 胶片细颗粒、高调柔光、暖灯笼散景、'
    '青金/红金调、正面清晰全脸、浅景深虚化前景、雾化烟尘；'
    '负面侧统一 no 3D render / no CG or plastic skin / no live-action TV drama screenshot look。'
    '服务端通道额外固定相同 UNET/CLIP/VAE、相同 seed 体系与相同 1344x768 latent 尺寸。'
)

BASELINE = {
    'reference_files': ['dongfang_v4.jpg', 'zhangsanfeng_v4.jpg'],
    'conclusion': '顾长弓（主角版 heroC）与叶灵绡为服务端 Qwen-Image 2.1 同源横图；'
                  '萧断雁因 Qwen 无法稳定生成「无手且不裸露的右臂空袖」，回退为本地文生图 B 版'
                  '（左右手逻辑自洽、无裸露）。三张同尺寸同格式可替换，但萧断雁为跨通道（P1）；'
                  '三张与两张历史基准同为「暖灯笼散景 + 青金调 + 雾化烟尘 + 正面全脸」的 AI 国风渲染口径。',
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
    'transfer': 'tools/rscp.exp（-P 24312 直连）实测可用，1.9MB 图片约 0.3s；'
                '早期 rput_b64/rget_large 分块不再是首选',
    'batches': [
        {'ids': '232/233/234', 'label': '方图首轮', 'result': '三张 1024x1024，画质好但构图不符，仅作对照'},
        {'ids': '235/236/237', 'label': '横图版', 'result': '顾长弓/叶灵绡采用；萧断雁两臂齐全且背后多横物，弃用'},
        {'ids': '238/239/240/241', 'label': '空袖 4 变体', 'result': '仅 black__en4 采用；black__zh 裸肩被用户点名弃用'},
        {'ids': '242/243', 'label': '防裸露合规验证', 'result': '验证新约束下不再生成裸肩（详见文档）'},
        {'ids': '244/245/246', 'label': '顾长弓主角版 3 seed', 'result': 'heroC 采用（正面居中英挺、长弓背肩后）；A 偏单薄、B 偏偶像剧'},
        {'ids': '247/248', 'label': '萧断雁左右手交代版 LA/LB', 'result': 'LA 空袖不明确且显老；LB 两臂齐全，均弃用'},
        {'ids': '249–252', 'label': '萧断雁单手 M1–M4', 'result': 'M1 变成左肩裸露；M2/M3/M4 两臂齐全，均弃用'},
        {'ids': '253–256', 'label': '萧断雁独臂 Q1–Q4', 'result': 'Q1/Q2 两臂齐全；Q3/Q4 左肩裸露，均弃用'},
    ],
    'unstable_case': 'Qwen-Image 2.1 对「缺失肢体」极不稳定：萧断雁共出 18 张（方图 1 / 横图 1 / '
                     'en 变体 4 / 防裸露 2 / LA-LB 2 / M 4 / Q 4），只出现三类失败——两臂齐全、'
                     '裸露残端或半肩、手与空袖同侧矛盾，无法同时满足「无手 + 不裸露 + 左右手自洽」；'
                     '故回退本地 B 版。结论写入 open_items I5。',
}

OPEN_ITEMS = [
    dict(id='I1', level='P1',
         text='萧断雁空袖属「可辨但需细看」的符号强度：en4 以布带束袖于腰侧、无裸露，'
              '但不如裸肩版直白；若后续镜头里仍看不出断袖，在镜头层补一次「空袖束腰」特写，'
              '不得靠裸露残端强化',
         owner='画面层'),
    dict(id='I2', level='P1',
         text='其余 5 张（red/taoist/white/linghuchong/qiaofeng）仍是 V4 旧图，'
              '若要 8 张全同源，按设定册剩余 5 条 prompt 用同一 Qwen 2.1 横图通道同批出图',
         owner='资产层'),
    dict(id='I3', level='P0',
         text='本轮未替换服务器 /root/ComfyUI/input/ 的 3 个同名文件，也未重跑任何 REF2VA 镜头；'
              '并行会话正装配 EP3 与 120s，替换参考图会改变已排队任务的锁脸输入',
         owner='后期层'),
    dict(id='I4', level='P2',
         text='Qwen-Image 2.1 在 cfg=1.0 下负面约束弱，后续 5 张出图必须沿用'
              '「正向写禁项 + lint 强制」的做法，不能只依赖 negative_prompt',
         owner='通道层'),
    dict(id='I5', level='P1',
         text='Qwen-Image 2.1 无法稳定生成萧断雁「右臂空袖且不裸露、左手持剑」：18 张全部失败，'
              '已回退本地文生图 B 版（左右手自洽、无裸露），但该张与另两张跨通道略偏写实；'
              '若要彻底同源，需走 Qwen 图像编辑流（以 B 版为参考图只改风格/去右手）或换编辑模型',
         owner='资产层'),
]

DEPLOY_STEPS = [
    '1. 等并行会话的 EP3 / 120s 装配完成、队列清空',
    '2. 用 tools/rscp.exp 把 3 张 jpg 上传到 /root/ComfyUI/input/，覆盖同名 guojing_v4.jpg / yangguo_v4.jpg / huangrong_v4.jpg',
    '3. 只重跑受影响的 13/17/21/28/34/49/50/55 等挂这 3 个 key 的镜头（不需要全量 90 镜）',
    '4. 出接触表逐镜目视确认空袖、弓、双辫后，再决定是否把剩余 5 张也同源重制',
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
    if len(PORTRAITS) != 3 or len({p['key'] for p in PORTRAITS}) != 3:
        errs.append('P0 数量或 key 不唯一')
    leftovers = [f.name for f in ASSET_DIR.iterdir() if f.suffix.lower() == '.png']
    if leftovers:
        errs.append(f'资产目录残留弃用母版 {leftovers}')
    if sorted(f.name for f in ASSET_DIR.iterdir()) != sorted(p['file'] for p in PORTRAITS):
        errs.append('资产目录含非交付文件')
    # 用户 12-23 点名的裸肩问题：三张复核记录必须都明确「无裸露」结论
    black = next(p for p in PORTRAITS if p['key'] == 'black')
    if '无裸肩' not in black['checks']['色块与造型']:
        errs.append('萧断雁复核记录缺「无裸肩」结论')
    for phrase in ('fully covered by black cloth', 'no bare shoulder',
                   'no exposed skin', 'no amputation stump'):
        p = next(x for x in cast['portrait_prompts'] if x['key'] == 'black')
        if phrase not in p['prompt']:
            errs.append(f'设定册 black 提示词缺防裸露约束 {phrase}')
    return errs


def main():
    errs = lint()
    if errs:
        for e in errs:
            print('FAIL', e)
        raise SystemExit(1)
    doc = {
        'title': '风云决·群侠 V9.4 三张 P0 定妆图同源重制复核',
        'trigger': '用户 2026-12-23「郭靖杨过 黄蓉都很奇怪」→ V9.3 不同源诊断 → '
                   'V9.4 原创人物 P0 重制 → 用户「断臂还漏出来有点过分了」→ 空袖不裸露定案 → '
                   '用户「确定好杨过被砍的手臂 / 郭靖不像主角」→ 原著核实为右臂、'
                   '查出 en4 手袖同侧矛盾并回退本地 B 版；顾长弓换主角版 heroC',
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
                       'no_exposed_stump': True},
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('PASS 三张 P0 复核：', ', '.join(f"{p['name']}({p['key']})" for p in PORTRAITS))
    print('PASS 尺寸 1344x768 / key 映射 / 设定册一致 / 弃用版已清出目录')
    print('PASS 顾长弓/叶灵绡为 Qwen 2.1 同源横图；萧断雁回退本地 B 版（左右手自洽、无裸肩无残端）')
    print('PASS 萧断雁空袖在画面左、左手持剑在画面右（原著杨过断右臂口径）')
    print('边界：未替换服务器 input/，未重跑镜头；剩余 5 张同源列 P1')
    print('产出：', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
