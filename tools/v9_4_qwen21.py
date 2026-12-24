#!/usr/bin/env python3
"""V9.4 · 服务端 Qwen-Image 2.1 定妆图 API 载荷生成器（不消耗本地出图积分）。

用户 12-23：「或者用服务端的 qwen image 2.1 的工作流去生成」。
服务器 /root/ComfyUI 在 6006 端口跑着 ComfyUI，models/diffusion_models/qwen/ 下
有 qwen_image_2.1_int8_convrot.safetensors 与 turbo 版；原生节点
TextEncodeQwenImage21 输出 positive / negative / LATENT 三路，正好接 KSampler。

本脚本把 V9.4 设定册的 8 条同源 portrait_prompt 编成 ComfyUI /prompt 的
API 格式载荷（UI 工作流 JSON 是 nodes/links 格式，不能直接 POST）：
  UNETLoader -> KSampler(model)
  CLIPLoader -> TextEncodeQwenImage21(clip)
  VAELoader  -> TextEncodeQwenImage21(vae) / VAEDecode
  TextEncodeQwenImage21 -> KSampler(positive, negative, latent_image)
  KSampler -> VAEDecode -> SaveImage

用法：
  python3 tools/v9_4_qwen21.py --keys guojing,black,huangrong --out /tmp/qwen21.json
  # 再 base64 后用 tools/rput_b64.exp 上传，服务端 /root/qwen21_submit.py POST /prompt

不执行 SSH、不提交队列、不生成图片；只产出可复现载荷并自检。
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIBLE = ROOT / 'templates' / 'fengyunjue_v9_4_original_cast.json'

UNET = 'qwen/qwen_image_2.1_int8_convrot.safetensors'
UNET_TURBO = 'qwen/qwen_image_2.1_turbo_int8_convrot.safetensors'
CLIP = 'qwen3vl_8b_int8_convrot.safetensors'
VAE = 'qwen_image_2.1_vae_bf16.safetensors'

# STYLE_ANCHOR 里 "; no 3D render" 之后是负面约束；转成 ComfyUI negative_prompt
NEGATIVE = (
    '3D render, CG render, plastic skin, wax figure, live-action TV drama screenshot, '
    'spinning or twirling pose, extra weapons, long polearm, scabbard on the back, '
    'bare shoulder, exposed skin, amputation stump, visible wound, '
    'background figures, second person, child face, low resolution, blurry face, '
    'deformed limbs, extra fingers, oversaturated, text, watermark'
)
# 用户 12-23：「你这个断臂还漏出来有点过分了」。Qwen 在 cfg=1.0 时
# negative_prompt 几乎不生效（蒸馏模型无有效无条件分支），所以防裸露必须
# 同时写进正向提示词，并用 lint 强制。
COVER_PHRASES = ('fully covered by black cloth', 'no bare shoulder',
                 'no exposed skin', 'no amputation stump',
                 # 12-23 用户「确定好杨过被砍的手臂」：原著断的是右臂，
                 # 画面必须交代空袖在哪侧、剑在哪只手，否则手和空袖同侧会读反
                 'on the viewer left side there is only the empty sleeve',
                 'held only in his left hand')

# 12-24 用户「怎么特么变外国人了」：短空袖返修重摇 seed 后相貌漂移成深目高鼻的
# 西方面孔（ss2 还多出一顶头巾、ss5 直接成了短袖黑 T 恤的白人男模）。cfg=1.0 下
# negative 无效，东亚骨相 + 中式交领袍 + 禁项一律写进正向，并用 lint 强制。
FACE_PHRASES = ('east asian face', 'low straight nose bridge',
                'dark almond-shaped eyes', 'no high nose bridge',
                'no deep-set eyes', 'no caucasian face',
                'no turban', 'no modern t-shirt',
                'chinese robes with a cross collar')

# 12-24 用户「用两个指头握剑啊？」：ss7 里剑柄过粗 + 护手在掌下，画面只露出拇指与
# 食指轮廓，读成「两指捏剑」。cfg=1.0 下 negative 无效，全手五指握持写进正向并 lint 强制。
GRIP_PHRASES = ('full-hand grip', 'all five fingers', 'no two-finger pinch')

# 每位一个固定 seed，保证同源重制可复现；与 H3 镜头的 seed 体系互不干扰
SEEDS = {
    'red': 881234101, 'white': 881234102, 'black': 881234103, 'taoist': 881234104,
    'guojing': 881234501, 'huangrong': 881234502,
    'linghuchong': 881234503, 'qiaofeng': 881234504,
}

FORBIDDEN = ['3d render', 'plastic', 'spin', 'twirl', 'rotate', 'spear',
             'long pole', 'halberd', 'raise a bow', 'above his head', 'above her head']
# 12-23 用户「人物更呆了」：证件照式静止句式一律拒收
STIFF = ['looking at camera', 'front-facing', 'held perfectly still',
         'held still', 'perfectly still', 'standing straight', 'not moving']

# 12-23 复核：TextEncodeQwenImage21 的 resolution 只影响参考图缩放，其第三路
# LATENT 恒为方形（1024x1024）。要出 REF2VA 所需的 1344x768 横图，
# 必须用 EmptySD3LatentImage 覆盖 KSampler.latent_image。
LANDSCAPE_W, LANDSCAPE_H = 1344, 768

# 12-23 用户「太假了」：v2 三张的问题不在构图而在质感——
# 皮肤无毛孔、high-key 棚拍柔光、人人挂笑摆拍、衣料崭新、道具结构崩。
# cfg=1.0 蒸馏模型下 negative 仍无效，所以「不要什么」也必须写成正向句子：
# 真实感锚点把「film frame / 硬阴天侧光 / 半脸阴影 / 毛孔 / 灰土汗 / 旧衣」
# 直接放进正向，并去掉 high-key soft light、face clearly lit、easy to recognise。
REAL_V3_ANCHOR = (
    'a raw frame from a 1990s Hong Kong wuxia film shot on 35mm Kodak color negative, '
    'harsh overcast daylight from one side leaving deep shadow across half the face, '
    'dusty hazy background of old wooden shopfronts and dim red paper lanterns far out '
    'of focus, visible film grain and slight halation, muted desaturated earthy palette, '
    'real skin texture with pores and uneven tone, no beauty retouching, no studio '
    'lighting, candid off-centre framing at chest height with a slightly tilted camera, '
    'shallow focus, one single subject only'
)
# v2 的「好看」词表：在 --real 口径下出现即判失败（它们会把脸拉回偶像剧磨皮）
BEAUTY = ['half-smile', 'grin', 'bright-eyed', 'high-key', 'soft light',
          'clearly lit', 'easy to recognise', 'sparkling', 'idol', 'porcelain']

# 12-23 复核：Qwen-Image 2.1 与本地 ImageGen 一样，对「缺失肢体」理解弱，
# 首轮 black（萧断雁）生成了两臂齐全、右手持剑。把断袖提到首位并换成
# 更具体的画面描述重试（句式参考本地 B 版成功经验）。
SLEEVE_OVERRIDE = {
    'black': (
        'a lean solitary swordsman in plain dark-black close-fitting robes, long '
        'loose hair over the shoulders lifted by a breeze, body turned in '
        'three-quarter mid-stride with his head turning toward the viewer, a quiet '
        'defiant half-smile and steady narrowing eyes, his RIGHT ARM IS MISSING: the '
        'empty right sleeve is folded and tied flat at the waist with a cloth belt, '
        'the right shoulder and the whole right side of the torso fully covered by '
        'black cloth, no bare shoulder, no exposed skin, no amputation stump, no '
        'visible wound, on the viewer left side there is only the empty sleeve, no '
        'hand and no forearm on that side at all; the sword is held only in his left '
        'hand at his left side, onto the viewer right, one blunt thick-backed heavy '
        'iron sword hanging point-down and trailing a thin line of dust where its '
        'tip brushes the ground, no scabbard on the back, no horizontal rod behind '
        'his back'
    ),
}


def base_key(key: str) -> str:
    """变体 key 形如 black__zh，用 __ 后缀区分同角色多轮重试。"""
    return key.split('__', 1)[0]


def build(key: str, prompt: str, style_anchor: str, turbo: bool = False,
          steps: int = 30, prefix: str | None = None, landscape: bool = False,
          seed_shift: int = 0) -> dict:
    pos_style = style_anchor.split('; no 3D render', 1)[0]
    pos_style = pos_style.split('one single subject only')[0].strip().rstrip(',')
    core = prompt.split('AI Chinese wuxia costume portrait')[0].strip().rstrip(',')
    full_prompt = core + ', ' + pos_style + ', one single subject only'
    p = {
        '1': {'class_type': 'UNETLoader',
              'inputs': {'unet_name': UNET_TURBO if turbo else UNET,
                         'weight_dtype': 'default'},
              '_meta': {'title': 'Qwen-Image 2.1 turbo' if turbo else 'Qwen-Image 2.1 int8'}},
        '2': {'class_type': 'CLIPLoader',
              'inputs': {'clip_name': CLIP, 'type': 'qwen_image', 'device': 'default'},
              '_meta': {'title': 'qwen3vl 8b'}},
        '3': {'class_type': 'VAELoader', 'inputs': {'vae_name': VAE}},
        '4': {'class_type': 'TextEncodeQwenImage21',
              'inputs': {'clip': ['2', 0], 'prompt': full_prompt,
                         'negative_prompt': NEGATIVE, 'resolution': 1024,
                         'vae': ['3', 0]}},
        '5': {'class_type': 'KSampler',
              'inputs': {'model': ['1', 0], 'seed': SEEDS[base_key(key)] + seed_shift,
                         'steps': steps,
                         'cfg': 1.0, 'sampler_name': 'euler', 'scheduler': 'simple',
                         'positive': ['4', 0], 'negative': ['4', 1],
                         'latent_image': ['4', 2], 'denoise': 1.0}},
        '6': {'class_type': 'VAEDecode', 'inputs': {'samples': ['5', 0], 'vae': ['3', 0]}},
        '7': {'class_type': 'SaveImage',
              'inputs': {'images': ['6', 0],
                         'filename_prefix': prefix or ('V94QW21/' + key)}},
    }
    if landscape:
        p['8'] = {'class_type': 'EmptySD3LatentImage',
                  'inputs': {'width': LANDSCAPE_W, 'height': LANDSCAPE_H,
                             'batch_size': 1}}
        p['5']['inputs']['latent_image'] = ['8', 0]
    return p


def lint(payloads: dict, bible: dict, landscape: bool = False,
         real: bool = False) -> list[str]:
    errs = []
    allowed = {p['key'] for p in bible['portrait_prompts']}
    for key, p in payloads.items():
        if base_key(key) not in allowed:
            errs.append(f'{key} 不在设定册 portrait_prompts')
        expect_nodes = {'1', '2', '3', '4', '5', '6', '7'}
        if landscape:
            expect_nodes.add('8')
        if set(p) != expect_nodes:
            errs.append(f'{key} 节点数不对')
        pr = p['4']['inputs']['prompt'].lower()
        for w in FORBIDDEN:
            if w in pr:
                errs.append(f'{key} 正向提示词含闯祸词 {w}')
        for w in STIFF:
            if w in pr:
                errs.append(f'{key} 正向提示词含僵硬句式 {w}')
        if 'one single subject only' not in pr:
            errs.append(f'{key} 缺单人约束')
        if real:
            for w in BEAUTY:
                if w in pr:
                    errs.append(f'{key} --real 口径仍含「好看」词 {w}')
            if 'film grain' not in pr and 'pores' not in pr:
                errs.append(f'{key} --real 口径缺真实质感约束（film grain / pores）')
        if base_key(key) == 'black':
            for phrase in COVER_PHRASES:
                if phrase not in pr:
                    errs.append(f'{key} 断袖正向提示词缺防裸露约束 {phrase}')
            for phrase in FACE_PHRASES:
                if phrase not in pr:
                    errs.append(f'{key} 正向提示词缺东亚面孔/中式服装约束 {phrase}')
            for phrase in GRIP_PHRASES:
                if phrase not in pr:
                    errs.append(f'{key} 正向提示词缺全手握剑约束 {phrase}')
        want_latent = ['8', 0] if landscape else ['4', 2]
        if p['5']['inputs']['latent_image'] != want_latent:
            errs.append(f'{key} latent_image 接线不符合 landscape={landscape}')
        if landscape and (p['8']['inputs']['width'], p['8']['inputs']['height']) != (LANDSCAPE_W, LANDSCAPE_H):
            errs.append(f'{key} 横图尺寸不是 {LANDSCAPE_W}x{LANDSCAPE_H}')
        if p['6']['inputs']['samples'] != ['5', 0]:
            errs.append(f'{key} VAEDecode 未接 KSampler')
        if p['7']['inputs']['images'] != ['6', 0]:
            errs.append(f'{key} SaveImage 未接 VAEDecode')
        if NEGATIVE.split(',')[0] not in p['4']['inputs']['negative_prompt']:
            errs.append(f'{key} 负面约束缺失')
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keys', default='guojing,black,huangrong',
                    help='逗号分隔的定妆图 key；默认 3 张 P0')
    ap.add_argument('--out', default='/tmp/qwen21_payloads.json')
    ap.add_argument('--turbo', action='store_true', help='改用 turbo 4 步模型')
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--landscape', action='store_true',
                    help=f'用 EmptySD3LatentImage 出 {LANDSCAPE_W}x{LANDSCAPE_H} 横图（REF2VA 参考图口径）')
    ap.add_argument('--sleeve', action='store_true',
                    help='black 启用断袖强化提示词（首轮两臂齐全的返工）')
    ap.add_argument('--seed-shift', type=int, default=0, help='整体 seed 偏移，用于重试')
    ap.add_argument('--prompt-file', default=None,
                    help='JSON 字典 {key: prompt} 覆盖提示词；key 可带 __变体 后缀')
    ap.add_argument('--real', action='store_true',
                    help='v3「真实电影截帧」口径：换 REAL_V3_ANCHOR 并 lint 拒绝好看词')
    ap.add_argument('--prefix-dir', default=None,
                    help='SaveImage 输出子目录，默认 V94QW21')
    ap.add_argument('--anchor-file', default=None,
                    help='JSON {key: anchor} 按变体覆盖风格锚点；用于同一人物多种画风试片')
    args = ap.parse_args()

    bible = json.loads(BIBLE.read_text(encoding='utf-8'))
    prompts = {p['key']: p['prompt'] for p in bible['portrait_prompts']}
    if args.sleeve:
        prompts.update(SLEEVE_OVERRIDE)
    if args.prompt_file:
        prompts.update(json.loads(Path(args.prompt_file).read_text(encoding='utf-8')))
    default_anchor = REAL_V3_ANCHOR if args.real else bible['style_anchor']
    anchors = json.loads(Path(args.anchor_file).read_text(encoding='utf-8')) if args.anchor_file else {}
    keys = [k.strip() for k in args.keys.split(',') if k.strip()]
    steps = 4 if args.turbo else args.steps
    payloads = {k: build(k, prompts[k], anchors.get(k, default_anchor), args.turbo, steps,
                         prefix=((args.prefix_dir or 'V94QW21') + '/' + k) if args.prefix_dir else None,
                         landscape=args.landscape, seed_shift=args.seed_shift)
                for k in keys}
    errs = lint(payloads, bible, args.landscape, real=args.real)
    if errs:
        for e in errs:
            print('FAIL', e)
        raise SystemExit(1)
    out = Path(args.out)
    out.write_text(json.dumps(payloads, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('PASS', len(payloads), '条载荷 /', 'turbo' if args.turbo else 'int8',
          f'/ {steps} steps / seed 固定 / 负面约束齐全')
    print('模型:', UNET_TURBO if args.turbo else UNET)
    print('构图:', f'{LANDSCAPE_W}x{LANDSCAPE_H} 横图' if args.landscape else '1024x1024 方图')
    print('变体:', 'sleeve 强化' if args.sleeve else '设定册原提示词',
          f'/ seed_shift={args.seed_shift}')
    print('keys:', ', '.join(keys))
    print('产出:', out)
    print('下一步: scp 或 base64 上传，服务端 POST http://127.0.0.1:6006/prompt')


if __name__ == '__main__':
    main()
