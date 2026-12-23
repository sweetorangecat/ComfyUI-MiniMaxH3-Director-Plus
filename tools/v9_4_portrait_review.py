#!/usr/bin/env python3
"""V9.4 · 三张 P0 定妆图同源重制复核（零 GPU，不覆盖服务器 input/ 与历史档）。

用户 12-23 点名「郭靖杨过黄蓉都很奇怪」，V9.3 诊断为三张定妆图与
东方不败 / 张三丰两张基准「不同源」：写实影视剧照、自带剑鞘、女童双丫髻。
V9.4 换原创人物后，按设定册的 8 条同源提示词出了这 3 张 P0。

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

# 与 V9.4 设定册 portrait_prompts 同源，且共用同一条 STYLE_ANCHOR
PORTRAITS = [
    dict(
        key='guojing', name='顾长弓', title='北地弓侠', file='guojing_v4.jpg',
        replaces='郭靖', priority='P0',
        generation='文生图，aspect_ratio=16:9，2688x1536 母版缩至 1344x768',
        checks={
            '正面清晰全脸': 'PASS：方阔诚厚面孔、高束发、风晒肤色，正视镜头',
            '同源光色': 'PASS：暖灯笼散景、高调柔光、浅景深虚化前景、雾化烟尘、35mm 细颗粒',
            '色块与造型': 'PASS：赭褐粗织劲装、皮护腕，无偶像剧男主感',
            '兵刃一致': 'PASS：长弓斜跨胸前、弦松弛、未搭箭；无放箭与弯弓射雕式造型',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无长兵',
        },
        old_problem='旧 guojing_v4.jpg 为暗调写实影视剧照、通用古装男主，缺质朴厚重与大漠/弓的辨识符号，与基准不同源',
        verdict='采用',
    ),
    dict(
        key='black', name='萧断雁', title='断袖孤剑', file='yangguo_v4.jpg',
        replaces='杨过', priority='P0',
        generation='文生图 B 版（把「右臂缺失、空袖束腰」提到提示词首位并强化），aspect_ratio=16:9，缩至 1344x768',
        checks={
            '正面清晰全脸': 'PASS：黑衣散发、清瘦倦容，正视镜头',
            '同源光色': 'PASS：暖灯笼散景、横幅构图、雾尘与细颗粒，与另两张同口径',
            '色块与造型': 'PASS：玄黑劲装；人物右侧（画面左）袖管空瘪束于腰侧，无右手无右前臂',
            '兵刃一致': 'PASS：左手单持无锋厚背重剑、剑尖朝下贴身固定斜角；背后无剑鞘',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无第二根长杆',
        },
        old_problem='旧 yangguo_v4.jpg 为中年浪子脸、灰绿衣、背后自带黑剑鞘（V8.6 29 镜「背后细剑鞘」即由此而来），缺断臂空袖与重剑',
        verdict='采用（B 版）',
        rejected_candidates=[
            'A 版（萧断雁.png）：同源与构图均好，但「右侧空袖」未生成，双袖完整',
            '编辑版（萧断雁空袖.png）：以 A 版作参考做局部重绘，变成竖构图、光色偏暗、脸与另外两张不同源，弃用',
        ],
    ),
    dict(
        key='huangrong', name='叶灵绡', title='双鬟', file='huangrong_v4.jpg',
        replaces='黄蓉', priority='P0',
        generation='文生图，aspect_ratio=16:9，2688x1536 母版缩至 1344x768',
        checks={
            '正面清晰全脸': 'PASS：明净成年少女面容（明确非女童），正视镜头',
            '同源光色': 'PASS：暖红灯笼散景、高调柔光、浅景深、雾尘细颗粒',
            '色块与造型': 'PASS：浅绿与月白层叠衫、两条编辫、腰间玉佩、灵动侧眸',
            '兵刃一致': 'PASS：手持一张折叠英雄帖，不持弓/箭/剑/长兵',
            '禁用项': 'PASS：无 3D/CG 塑料感、无第二人、无转圈姿态、无女童双丫髻',
        },
        old_problem='旧 huangrong_v4.jpg 为古装女童双丫髻、童颜白衣，与郭靖同框像父女，是「很奇怪」的最强来源',
        verdict='采用',
    ),
]

STYLE_NOTE = (
    '三张共用 V9.4 设定册同一条 STYLE_ANCHOR：35mm 胶片细颗粒、高调柔光、暖灯笼散景、'
    '青金/红金调、正面清晰全脸、浅景深虚化前景、雾化烟尘；'
    '负面侧统一 no 3D render / no CG or plastic skin / no live-action TV drama screenshot look。'
)

BASELINE = {
    'reference_files': ['dongfang_v4.jpg', 'zhangsanfeng_v4.jpg'],
    'conclusion': '新三张与两张历史基准同为 AI 国风渲染口径（暖灯笼散景、青金调、雾化烟尘、正面全脸），'
                  '明显优于旧三张的暗调写实影视剧照口径；新图略偏影视写实，但三张彼此同源且可与基准同场',
}

OPEN_ITEMS = [
    dict(id='I1', level='P1',
         text='萧断雁空袖靠提示词强化才兑现，属「可辨但非强符号」；若后续镜头里仍看不出断袖，'
              '需在镜头层补一次「空袖束腰」特写或再重出一版',
         owner='画面层'),
    dict(id='I2', level='P1',
         text='其余 5 张（red/taoist/white/linghuchong/qiaofeng）仍是 V4 旧图，'
              '其中 xiaolongnv_v4 / linghuchong_v4 / qiaofeng_v4 在 V9.3 里标「待校验」；'
              '若要 8 张全同源，按设定册剩余 5 条 prompt 同批出图',
         owner='资产层'),
    dict(id='I3', level='P0',
         text='本轮未替换服务器 /root/ComfyUI/input/ 的 3 个同名文件，也未重跑任何 REF2VA 镜头；'
              '并行会话正装配 EP3 与 120s，替换参考图会改变已排队任务的锁脸输入',
         owner='后期层'),
]

DEPLOY_STEPS = [
    '1. 等并行会话的 EP3 / 120s 装配完成、队列清空',
    '2. 用 tools/rput_b64.exp 把 3 张 jpg 上传到 /root/ComfyUI/input/，覆盖同名 guojing_v4.jpg / yangguo_v4.jpg / huangrong_v4.jpg',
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
    return errs


def main():
    errs = lint()
    if errs:
        for e in errs:
            print('FAIL', e)
        raise SystemExit(1)
    doc = {
        'title': '风云决·群侠 V9.4 三张 P0 定妆图同源重制复核',
        'trigger': '用户 2026-12-23「郭靖杨过 黄蓉都很奇怪」→ V9.3 不同源诊断 → V9.4 原创人物 P0 重制',
        'asset_dir': 'docs/assets/V9.4原创群侠定妆/',
        'format': '1344x768 JPG，与 docs/assets/V4群侠定妆/ 逐张同尺寸同格式，文件名按 REF2VA key 可直接替换',
        'style_note': STYLE_NOTE,
        'baseline': BASELINE,
        'portraits': PORTRAITS,
        'open_items': OPEN_ITEMS,
        'deploy_steps': DEPLOY_STEPS,
        'boundary': '零 GPU 服务器操作、零视频生成、零参考图替换；本轮只出本地资产与复核记录',
        'self_check': {'passed': True, 'errors': [], 'count': len(PORTRAITS),
                       'expected_size': list(EXPECTED)},
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('PASS 三张 P0 复核：', ', '.join(f"{p['name']}({p['key']})" for p in PORTRAITS))
    print('PASS 尺寸 1344x768 / key 映射 / 设定册一致 / 弃用版已清出目录')
    print('边界：未替换服务器 input/，未重跑镜头；剩余 5 张同源与空袖强化列为 P1')
    print('产出：', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
