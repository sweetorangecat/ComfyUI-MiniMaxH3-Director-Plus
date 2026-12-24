#!/usr/bin/env python3
"""61s 主链路化的低显存档位矩阵：参考图/音色不降配，只降画布与窗口。

用户口径（2026-12-24）：
  1. 61s 必须像原 REF2VA 主链路一样能接参考图与参考音色；
  2. 8GB 显存优先试 480p / 768p 低分辨率把 61s 跑下来；
  3. 若 8GB 长片不成立，必须保证原主链路「低显存二采 5s 1080p」可正常出片。

本工具零 GPU：按档位生成 plan / API 工作流 / 区间提示词，并逐条跑静态契约校验。
远端的 /object_info 与 /prompt 真值校验见 docs/风云决-V9-61s与8GB低显存保证清单.md。

用法：
  python3 tools/v9_longfilm_lowvram_profiles.py            # 校验已有产物
  python3 tools/v9_longfilm_lowvram_profiles.py --emit     # 重新生成并写盘
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'docs' / 'assets'
STORY = ROOT / 'templates' / 'u61_longfilm_apex.json'
MATRIX = ASSETS / '风云决-V9-61s主链路化-低显存档位.json'


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


plan_tool = _load('v9_longfilm_r2v_plan_for_profiles', 'v9_longfilm_r2v_plan.py')
wf_tool = _load('v9_longfilm_build_workflow_for_profiles', 'v9_longfilm_build_workflow.py')

REF_IMAGES = wf_tool.DEFAULT_REF_IMAGES
REF_AUDIOS = wf_tool.DEFAULT_REF_AUDIOS

# 8GB 档：更小的 UNET / 文本编码器（均在远端 /object_info 枚举内，本地权重免费）
UNET_8G = 'minimax/minimax_h3_ref2va_pruned_w4a8_mixed.safetensors'
CLIP_8G = 'qwen3vl_32b_minimax_h3_int4_convrot.safetensors'

# 画质守恒的快速档：8step 蒸馏 UNET，仍是 int8_convrot（非 w4a8），
# 且名字带 OmniRef，保留参考图/参考音色条件通路；文本编码器保持基线 int8，不降精度。
UNET_FAST8 = 'minimax/fasth3_omniref_8step_pruned_int8_convrot.safetensors'


def paths(pid: str) -> dict:
    base = '风云决-V9-61s主链路化-%s-' % pid
    return {
        'plan': ASSETS / (base + '执行计划.json'),
        'workflow': ASSETS / (base + '工作流.json'),
        'prompts': ASSETS / (base + '区间提示词.json'),
    }


PROFILES = [
    {
        'id': 'baseline_32gb',
        'name': '32GB 基线（已实测 1-step 探针）',
        'vram_gb': 32, 'resolution_label': '768p H3',
        'canvas': [1344, 768], 'context_length': 362, 'overlap': 39,
        'steps': 30, 'sequential_steps': 0,
        'tiled_decode': False, 'tile_size': None, 'temporal_size': None,
        'unet': wf_tool.UNET, 'clip': wf_tool.CLIP,
        'lowvram_patch': True,
        'prefix': 'FYJ9LF61',
        'artifacts': {
            'plan': ASSETS / '风云决-V9-61s主链路化-R2V执行计划.json',
            'workflow': ASSETS / '风云决-V9-61s主链路化-R2V工作流.json',
            'prompts': ASSETS / '风云决-V9-61s主链路化-区间提示词.json',
        },
        'evidence': ('ComfyUI 0.48.2 / 4080 32GB：/object_info 29 节点真值校验 PASS、'
                     '/prompt node_errors {}；1-step 1106.09s/it、显存 31,849/32,760 MiB；'
                     '全量 VAE 解码阶段 GPU 0% 停滞，已 /interrupt 终止。'),
        'boundary': '默认 30 步仅采样约 9.2h；全量解码是真实瓶颈，不构成可排期的成片配方。',
    },
    {
        'id': 'fast_768p',
        'name': '画质守恒快速档 · 768p H3 / 8step（主推）',
        'vram_gb': 32, 'resolution_label': '768p H3（1344×768 原生）',
        'canvas': [1344, 768], 'context_length': 362, 'overlap': 39,
        'steps': 8, 'sequential_steps': 0,
        'tiled_decode': True, 'tile_size': 512, 'temporal_size': 64,
        'unet': UNET_FAST8, 'clip': wf_tool.CLIP,
        'lowvram_patch': True,
        'prefix': 'FYJ9LF61_FAST768',
        'artifacts': paths('fast_768p'),
        'evidence': ('静态契约 + 远端 /object_info 真值 + /prompt 提交级；'
                     '1-step 短探针量出优化档真实单步耗时（见优化方案文档）。'),
        'boundary': ('与 baseline_32gb 同画布、同 5 窗口、同 3 图 1 音频、同区间提示词，'
                     '因此可直接做同 seed A/B 抽帧比对；唯一变量是 UNET 换 8step 蒸馏'
                     '（int8_convrot，非 w4a8）+ 步数 30→8 + 分块解码。'
                     '8 步画质需 A/B 确认，不预先宣称等同 30 步。'),
    },
    {
        'id': '8gb_480p',
        'name': '8GB 保守档 · 480p（推荐先试）',
        'vram_gb': 8, 'resolution_label': '480p（864×480，32 倍数网格）',
        'canvas': [864, 480], 'context_length': 124, 'overlap': 39,
        'steps': 8, 'sequential_steps': 0,
        'tiled_decode': True, 'tile_size': 512, 'temporal_size': 64,
        'unet': UNET_8G, 'clip': CLIP_8G,
        'lowvram_patch': True,
        'prefix': 'FYJ9LF61_8G480',
        'artifacts': paths('8gb_480p'),
        'evidence': ('静态契约 + 远端 /object_info 真值校验；未在 8GB 真机实测'
                     '（远端为 32GB RTX 4080）。'),
        'boundary': ('17 窗口 / 17 组 R2V conditioning；8 步为蒸馏步数口径，'
                     '须配合已就绪的 turbo/8step 权重，否则画质不可比。'
                     '文本编码器与 UNET 仍需 CPU offload，503GiB 内存是前提。'),
    },
    {
        'id': '8gb_768p',
        'name': '8GB 清晰尝试档 · 768p H3',
        'vram_gb': 8, 'resolution_label': '768p H3（1344×768）',
        'canvas': [1344, 768], 'context_length': 192, 'overlap': 39,
        'steps': 8, 'sequential_steps': 0,
        'tiled_decode': True, 'tile_size': 512, 'temporal_size': 64,
        'unet': UNET_8G, 'clip': CLIP_8G,
        'lowvram_patch': True,
        'prefix': 'FYJ9LF61_8G768',
        'artifacts': paths('8gb_768p'),
        'evidence': '静态契约 + 远端 /object_info 真值校验；未在 8GB 真机实测。',
        'boundary': ('10 窗口但每窗口画布是 480p 档的 2.5 倍，8GB 上采样峰值更高；'
                     '属"能提交但不保证不 OOM"的尝试档，先跑 480p 再加一个变量。'),
    },
]

# 原主链路 8GB 低显存二采兜底（用户要求必须保住的能力）
MAIN_CHAIN_FALLBACK = {
    'preset': '低显存二采', 'internal': 'low_vram_two_stage',
    'resolution_preset': '1080p FHD', 'duration': 5,
    'postprocess_mode': 'ai_upscale', 'motion_smoothing': 'off',
    'constraints': ['4–6 秒 1080p，或最长 10 秒 768p',
                    '总显存 ≥ 7.5GB 且空闲 ≥ 6.0GB',
                    '只能搭配 AI 自动超分的 X2 细节重建',
                    '固定关闭 RIFE 运动平滑'],
    'note': ('该档是原 MiniMaxH3DirectorPlus 主链路的 8GB 真二采能力，'
             '与 61s ContextWindows 档并列，不依赖 0.48 窗口节点；'
             '升级到 0.48.2 后必须回归出片。'),
    'regression': {
        'evidence': 'docs/assets/风云决-V9-低显存二采5s1080p回归.json',
        'prompt_id': '69930f40-8dfc-4176-9824-d931afaa477b',
        'status': 'success (0.48.2)',
        'artifact': 'FYJ9LVR5S_seed12500_00001_audio.mp4',
        'artifact_spec': '1920×1080 / 24fps / 124 帧 / 5.175s / 6,222,198 B',
        'sampling_route': 'trained_latent_fl（8+4 真二采 + ai_upscale X2）',
    },
}

HARDWARE_TRUTH = {
    'remote_gpu': 'RTX 4080 32760 MiB（Ada SM 8.9）',
    'remote_ram': '503 GiB，offload 余量极大',
    'remote_comfyui': '0.48.2 / 前端 1.61.13',
    'width_height_step': 32, 'length_step': 17,
    'context_length_min': 22, 'context_overlap_min': 5,
    'max_ref_images': 9, 'max_ref_audios': 3,
    'declared_limit': ('8GB 档均未在 8GB 硬件上跑完整 61s；'
                       '只有静态契约、/object_info 真值与 /prompt 提交级证据。'),
}


def build_one(p: dict, emit: bool) -> dict:
    story = json.loads(STORY.read_text(encoding='utf-8'))
    plan = plan_tool.build_plan(STORY, len(REF_IMAGES), len(REF_AUDIOS),
                                p['context_length'], p['overlap'])
    wf, prompts = wf_tool.build_workflow(
        plan, story, REF_IMAGES, REF_AUDIOS,
        steps=p['steps'], prefix=p['prefix'], lowvram=p['lowvram_patch'],
        sequential_steps=p['sequential_steps'],
        width=p['canvas'][0], height=p['canvas'][1],
        tiled_decode=p['tiled_decode'],
        tile_size=p['tile_size'] or 512,
        temporal_size=p['temporal_size'] or 64,
        unet=p['unet'], clip_model=p['clip'])

    problems = plan_tool.validate_plan(plan) + wf_tool.validate_workflow(
        wf, plan, prompts, REF_IMAGES, REF_AUDIOS)
    # 档位专属契约
    if p['canvas'][0] % 32 or p['canvas'][1] % 32:
        problems.append('画布不满足 H3 step=32 网格')
    r2v = [v for v in wf.values() if v['class_type'] == 'MiniMaxH3ReferenceToVideo']
    if any(v['inputs']['length'] != plan['length'] for v in r2v):
        problems.append('R2V length 不一致')
    # 参考图/音色不降配：降档也必须 3 图 1 音频全套
    for v in r2v:
        ins = v['inputs']
        if len([k for k in ins if k.startswith('ref_images.ref_image_')]) != 3 \
                or len([k for k in ins if k.startswith('ref_audios.ref_audio_')]) != 1:
            problems.append('降档丢了参考图/参考音色')
    if p['tiled_decode'] and not any(
            v['class_type'] == 'VAEDecodeTiled' for v in wf.values()):
        problems.append('8GB 档未启用分块解码')

    arts = p['artifacts']
    if emit and not problems and p['id'] != 'baseline_32gb':
        for key, doc in (('plan', plan), ('workflow', wf)):
            Path(arts[key]).write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                                       encoding='utf-8')
        Path(arts['prompts']).write_text(json.dumps({
            'title': 'V9 61s 低显存档位 · %s' % p['name'],
            'profile_id': p['id'], 'source_story': str(STORY.relative_to(ROOT)),
            'length': plan['length'], 'fps': 24,
            'sampling_canvas': p['canvas'], 'tiled_decode': p['tiled_decode'],
            'voice_binding_note': wf_tool.VOICE_BINDING_NOTE,
            'windows': plan['windows'],
            'ref_images': REF_IMAGES, 'ref_audios': REF_AUDIOS,
            'intervals': prompts,
        }, ensure_ascii=False, indent=1), encoding='utf-8')

    return {
        'id': p['id'], 'windows': len(plan['windows']), 'nodes': len(wf),
        'intervals': len(prompts), 'length': plan['length'],
        'ref_images': len(REF_IMAGES), 'ref_audios': len(REF_AUDIOS),
        'problems': problems,
    }


def check_existing(p: dict) -> list[str]:
    """读回已落盘产物做契约校验（不重新生成）。"""
    arts = p['artifacts']
    for key in ('plan', 'workflow', 'prompts'):
        if not Path(arts[key]).exists():
            return ['缺产物 %s' % arts[key]]
    plan = json.loads(Path(arts['plan']).read_text(encoding='utf-8'))
    wf = json.loads(Path(arts['workflow']).read_text(encoding='utf-8'))
    doc = json.loads(Path(arts['prompts']).read_text(encoding='utf-8'))
    problems = plan_tool.validate_plan(plan) + wf_tool.validate_workflow(
        wf, plan, doc['intervals'], doc['ref_images'], doc['ref_audios'])
    exp = build_one(p, emit=False)
    if (exp['windows'], exp['nodes'], exp['intervals']) != \
            (len(plan['windows']), len(wf), len(doc['intervals'])):
        problems.append('落盘产物与档位定义不一致')
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--emit', action='store_true')
    a = ap.parse_args()

    results, all_problems = [], []
    for p in PROFILES:
        if p['id'] == 'baseline_32gb':
            probs = check_existing(p)
            r = {'id': p['id'], 'mode': 'check_existing', 'problems': probs}
        else:
            probs = build_one(p, a.emit)['problems'] if a.emit else check_existing(p)
            r = {'id': p['id'], 'mode': 'emit' if a.emit else 'check_existing',
                 'problems': probs}
        results.append(r)
        all_problems += probs

    matrix = {
        'title': 'V9 61s 主链路化 · 低显存档位与参考素材保证矩阵',
        'model_boundary': ('ComfyUI 0.48.2 / MiniMax H3 ref2va 开放权重；'
                           'ContextWindows 窗口化采样，不承诺单次 61s 采样或一次成片'),
        'reference_contract': {
            'ref_images': REF_IMAGES, 'ref_audios': REF_AUDIOS,
            'binding': wf_tool.reference_binding_line(
                ['<Picture %d>' % (i + 1) for i in range(3)], ['<Audio 1>']),
            'voice_binding_note': wf_tool.VOICE_BINDING_NOTE,
            'rule': '每个窗口的 R2V 都接同一套 3 图 + 1 音频（官方 #17425 硬约束）',
        },
        'profiles': [{k: (str(v) if isinstance(v, Path) else
                          {kk: str(vv) if isinstance(vv, Path) else vv
                           for kk, vv in v.items()} if k == 'artifacts' else v)
                      for k, v in p.items()} for p in PROFILES],
        'main_chain_fallback': MAIN_CHAIN_FALLBACK,
        'hardware_truth': HARDWARE_TRUTH,
        'check_results': results,
    }
    if a.emit and not all_problems:
        MATRIX.write_text(json.dumps(matrix, ensure_ascii=False, indent=1),
                          encoding='utf-8')
    print('V9_LONGFILM_PROFILES', 'PASS' if not all_problems else 'FAIL',
          'profiles=%d' % len(PROFILES))
    for r in results:
        print(' ', r['id'], r['mode'], 'PASS' if not r['problems'] else
              'FAIL ' + '; '.join(r['problems'][:4]))
    if a.emit and not all_problems:
        print('OUT', MATRIX.relative_to(ROOT))
    return 0 if not all_problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
