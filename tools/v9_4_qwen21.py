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
    'background figures, second person, child face, low resolution, blurry face, '
    'deformed limbs, extra fingers, oversaturated, text, watermark'
)

# 每位一个固定 seed，保证同源重制可复现；与 H3 镜头的 seed 体系互不干扰
SEEDS = {
    'red': 881234101, 'white': 881234102, 'black': 881234103, 'taoist': 881234104,
    'guojing': 881234501, 'huangrong': 881234502,
    'linghuchong': 881234503, 'qiaofeng': 881234504,
}

FORBIDDEN = ['3d render', 'plastic', 'spin', 'twirl', 'rotate', 'spear',
             'long pole', 'halberd', 'raise a bow', 'above his head', 'above her head']


def build(key: str, prompt: str, style_anchor: str, turbo: bool = False,
          steps: int = 30, prefix: str | None = None) -> dict:
    pos_style = style_anchor.split('; no 3D render', 1)[0]
    pos_style = pos_style.split('one single subject only')[0].strip().rstrip(',')
    core = prompt.split('AI Chinese wuxia costume portrait')[0].strip().rstrip(',')
    full_prompt = core + ', ' + pos_style + ', one single subject only'
    return {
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
              'inputs': {'model': ['1', 0], 'seed': SEEDS[key], 'steps': steps,
                         'cfg': 1.0, 'sampler_name': 'euler', 'scheduler': 'simple',
                         'positive': ['4', 0], 'negative': ['4', 1],
                         'latent_image': ['4', 2], 'denoise': 1.0}},
        '6': {'class_type': 'VAEDecode', 'inputs': {'samples': ['5', 0], 'vae': ['3', 0]}},
        '7': {'class_type': 'SaveImage',
              'inputs': {'images': ['6', 0],
                         'filename_prefix': prefix or ('V94QW21/' + key)}},
    }


def lint(payloads: dict, bible: dict) -> list[str]:
    errs = []
    allowed = {p['key'] for p in bible['portrait_prompts']}
    for key, p in payloads.items():
        if key not in allowed:
            errs.append(f'{key} 不在设定册 portrait_prompts')
        if set(p) != {'1', '2', '3', '4', '5', '6', '7'}:
            errs.append(f'{key} 节点数不对')
        pr = p['4']['inputs']['prompt'].lower()
        for w in FORBIDDEN:
            if w in pr:
                errs.append(f'{key} 正向提示词含闯祸词 {w}')
        if 'one single subject only' not in pr:
            errs.append(f'{key} 缺单人约束')
        if p['5']['inputs']['latent_image'] != ['4', 2]:
            errs.append(f'{key} latent_image 未接 TextEncodeQwenImage21 第三路')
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
    args = ap.parse_args()

    bible = json.loads(BIBLE.read_text(encoding='utf-8'))
    prompts = {p['key']: p['prompt'] for p in bible['portrait_prompts']}
    anchor = bible['style_anchor']
    keys = [k.strip() for k in args.keys.split(',') if k.strip()]
    steps = 4 if args.turbo else args.steps
    payloads = {k: build(k, prompts[k], anchor, args.turbo, steps) for k in keys}
    errs = lint(payloads, bible)
    if errs:
        for e in errs:
            print('FAIL', e)
        raise SystemExit(1)
    out = Path(args.out)
    out.write_text(json.dumps(payloads, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('PASS', len(payloads), '条载荷 /', 'turbo' if args.turbo else 'int8',
          f'/ {steps} steps / seed 固定 / 负面约束齐全')
    print('模型:', UNET_TURBO if args.turbo else UNET)
    print('keys:', ', '.join(keys))
    print('产出:', out)
    print('下一步: base64 后 expect tools/rput_b64.exp 上传，服务端 POST http://127.0.0.1:6006/prompt')


if __name__ == '__main__':
    main()
