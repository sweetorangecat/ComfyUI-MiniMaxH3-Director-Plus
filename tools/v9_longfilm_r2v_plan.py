#!/usr/bin/env python3
"""61s 档位「主链路化」执行计划生成器（零 GPU，可在本机跑）。

背景：现有 nodes/longfilm*.py 的 61s 档位是独立 FL2VA/Base AV 续接链路，
按设计稿明确不支持 REF2VA 多参考图、3 路参考音色与主链路超分。2026-12 调研
（见 docs/风云决-V9-61s长片档位主链路化优化方案.md）发现 ComfyUI 官方已提供
`MiniMaxH3ContextWindows` + `MiniMaxH3ReferenceToVideo` 的原生组合，可在**同一套
R2V 主链路条件**下把 length 拉到 60s 以上。

本工具把现有 7 卡 / 1464 可见帧的 longfilm story 映射成该组合的可执行计划，
并逐条校验官方约束；它不改动 longfilm 档位本身，也不触碰 GPU。

用法：
  python3 tools/v9_longfilm_r2v_plan.py \
      --story templates/u61_longfilm_apex.json \
      --ref-images 3 --ref-audios 1 \
      --out docs/assets/风云决-V9-61s主链路化-R2V执行计划.json
  python3 tools/v9_longfilm_r2v_plan.py --check docs/assets/风云决-V9-61s主链路化-R2V执行计划.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FPS = 24
LEGACY_VISIBLE_FRAMES = 1464          # 现有 61s 档位的可见帧数（61.000s）
DEFAULT_CONTEXT_LENGTH = 362         # 官方 #17425 示例，训练覆盖上界
DEFAULT_CONTEXT_OVERLAP = 39         # 官方默认值，与 longfilm CONTEXT_FRAMES 一致
AUDIO_RELATIONS = ('reference', 'fully_copy', 'partially_copy', 'weak_reference')
POSTPROCESS_1080P = 'Minimax H3 Latent Upscaler (3D)'


def is_h3_frame_grid(n: int) -> bool:
    """H3 长度必须落在 17k+5 网格（ComfyUI 官方 length / context 合同）。"""
    return isinstance(n, int) and n >= 5 and (n - 5) % 17 == 0


def nearest_h3_length(frames: int) -> int:
    """返回不小于 frames 的最小 17k+5 合法长度。"""
    if frames <= 5:
        return 5
    k = (frames - 5 + 16) // 17
    return 17 * k + 5


def context_windows(length: int, context_length: int, overlap: int) -> list[dict]:
    """按官方「窗口总在前进」规则推窗口起点；每窗口前进 context_length-overlap。"""
    step = context_length - overlap
    starts = []
    s = 0
    while s < length:
        starts.append(s)
        if s + context_length >= length:
            break
        s += step
    return [{'index': i, 'start': s, 'end': min(s + context_length, length)}
            for i, s in enumerate(starts)]


def build_plan(story_path: Path, ref_images: int = 0, ref_audios: int = 0,
               context_length: int = DEFAULT_CONTEXT_LENGTH,
               overlap: int = DEFAULT_CONTEXT_OVERLAP,
               audio_relation: str = 'reference') -> dict:
    src = Path(story_path).resolve()
    story = json.loads(src.read_text(encoding='utf-8'))
    cards = story.get('cards', [])
    visible = int(story.get('total_frames', LEGACY_VISIBLE_FRAMES))
    length = nearest_h3_length(visible)          # 1464 -> 1467（61.125s）
    windows = context_windows(length, context_length, overlap)

    # 官方：每个区间各用一个 R2V 节点编码，positive 串接进 ConditioningCombine，
    # 打开 split_conds_to_windows；区间数取决于提示词数量，须与窗口数一一对应。
    intervals = []
    for i, w in enumerate(windows):
        card = cards[min(i * len(cards) // len(windows), len(cards) - 1)] if cards else {}
        beats = card.get('beats', [])
        intervals.append({
            'index': i,
            'window_start': w['start'], 'window_end': w['end'],
            'card_id': card.get('id', 'card-%d' % (i + 1)),
            'r2v_node': 'MiniMaxH3ReferenceToVideo',
            # 关键约束：每个区间都要接同一套参考，否则中间窗口丢身份。
            'ref_images': ['<Picture %d>' % k for k in range(1, ref_images + 1)],
            'ref_audios': ['<Audio %d>' % k for k in range(1, ref_audios + 1)],
            'beat_actions': [b.get('action', '')[:160] for b in beats],
        })

    return {
        'title': 'V9 61s 档位主链路化计划（R2V + ContextWindows）',
        'source_story': str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
        'model_boundary': 'MiniMax H3 开放权重 ref2va；单次训练覆盖约 124–362 帧（5–15s），长片由上下文窗口采样实现',
        'fps': FPS,
        'legacy_visible_frames': visible,
        'length': length,
        'length_note': ('1464 帧（61.000s）不满足 17k+5 网格；'
                        '新链路 length 取 %d 帧（%.3fs）' % (length, length / FPS)),
        'context_windows_node': 'MiniMaxH3ContextWindows',
        'context_length': context_length,
        'context_overlap': overlap,
        'split_conds_to_windows': True,
        'conditioning_combine': 'ConditioningCombine',
        'windows': windows,
        'intervals': intervals,
        'guide_node': 'MiniMaxH3AddGuide',
        'guide_note': '引导只作用于与其帧重叠的窗口；长片保身份靠 R2V 参考（不绑定时间轴），不靠首尾帧引导',
        'audio_two_pass': {
            'pass1': {'canvas': '32x32', 'steps': '40-50', 'turbo': False,
                      'keep': 'audio only', 'save': 'VAEDecodeAudio -> SaveAudioAdvanced'},
            'pass2': {'load': 'LoadAudio -> ref_audio', 'audio_vae': 'connected',
                      'relation': audio_relation,
                      'prompt_tag': '<Audio 1>'},
            'relation_note': 'reference 只取音色/节奏/语气；fully_copy/partially_copy/weak_reference 见官方指南',
        },
        'resolution_1080p': {
            'sampling_canvas': '1344x768',
            'postprocess': POSTPROCESS_1080P,
            'scale': 2.0, 'denoise': '0.1-0.5',
            'audio_exact': '精修前 VAEDecodeAudio 解码首段音频，接最终 CreateVideo',
            'preset_alt': '主链路 resolution_preset=1080p FHD (1920x1080)',
        },
        'ref_images': ref_images,
        'ref_audios': ref_audios,
        'capability_requirements': {
            'comfyui_min': '0.44.0 (ContextWindows); 0.48.0 (sequential window sampling)',
            'nodes': ['MiniMaxH3ContextWindows', 'MiniMaxH3ReferenceToVideo',
                      'MiniMaxH3AddGuide', 'ConditioningCombine'],
            'weights': ['minimax_h3_ref2va_pruned_int8_convrot',
                        'qwen3vl_32b_minimax_h3_nvfp4_awq',
                        'minimax_h3_video_vae_int8_convrot',
                        'minimax_h3_audio_vae_fp32',
                        'minimax_h3_latent_upscaler_3d_conv_v1_bf16'],
        },
    }


def validate_plan(plan: dict) -> list[str]:
    problems: list[str] = []
    length = plan.get('length')
    cl, ov = plan.get('context_length'), plan.get('context_overlap')
    windows, intervals = plan.get('windows', []), plan.get('intervals', [])

    if not is_h3_frame_grid(length):
        problems.append('length 不满足 17k+5 网格: %r' % length)
    for name, v in (('context_length', cl), ('context_overlap', ov)):
        if not is_h3_frame_grid(v):
            problems.append('%s 不满足 17k+5 网格: %r' % (name, v))
    if isinstance(ov, int) and isinstance(cl, int) and ov > cl - 17:
        problems.append('context_overlap 超过 context_length-17')
    if not windows or windows[-1]['end'] != length:
        problems.append('窗口未覆盖至 length')
    if len(intervals) != len(windows):
        problems.append('提示词区间数(%d)与窗口数(%d)不一致' % (len(intervals), len(windows)))
    if plan.get('split_conds_to_windows') is not True:
        problems.append('未开启 split_conds_to_windows')
    if plan.get('conditioning_combine') != 'ConditioningCombine':
        problems.append('缺少 ConditioningCombine')

    n_img, n_aud = plan.get('ref_images', 0), plan.get('ref_audios', 0)
    for it in intervals:
        if it.get('r2v_node') != 'MiniMaxH3ReferenceToVideo':
            problems.append('区间 %s 未用 R2V 节点' % it.get('index'))
        if len(it.get('ref_images', [])) != n_img or len(it.get('ref_audios', [])) != n_aud:
            problems.append('区间 %s 未接全套参考（中间窗口会丢身份）' % it.get('index'))
    if n_img > 9 or n_aud > 3:
        problems.append('超过官方上限 9 图 / 3 独立音频')
    rel = plan.get('audio_two_pass', {}).get('pass2', {}).get('relation')
    if rel not in AUDIO_RELATIONS:
        problems.append('音频关系非法: %r' % rel)
    if plan.get('resolution_1080p', {}).get('postprocess') != POSTPROCESS_1080P:
        problems.append('1080p 后处理口径不符')
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--story', default='templates/u61_longfilm_apex.json')
    ap.add_argument('--ref-images', type=int, default=3)
    ap.add_argument('--ref-audios', type=int, default=1)
    ap.add_argument('--context-length', type=int, default=DEFAULT_CONTEXT_LENGTH)
    ap.add_argument('--overlap', type=int, default=DEFAULT_CONTEXT_OVERLAP)
    ap.add_argument('--audio-relation', default='reference', choices=AUDIO_RELATIONS)
    ap.add_argument('--out', default='docs/assets/风云决-V9-61s主链路化-R2V执行计划.json')
    ap.add_argument('--check', default='')
    a = ap.parse_args()

    if a.check:
        plan = json.loads(Path(a.check).read_text(encoding='utf-8'))
    else:
        plan = build_plan(Path(a.story), a.ref_images, a.ref_audios,
                          a.context_length, a.overlap, a.audio_relation)
    problems = validate_plan(plan)
    print('V9_LONGFILM_R2V_PLAN', 'PASS' if not problems else 'FAIL',
          'length=%s windows=%d intervals=%d refs=%d/%d' %
          (plan.get('length'), len(plan.get('windows', [])),
           len(plan.get('intervals', [])), plan.get('ref_images', 0),
           plan.get('ref_audios', 0)))
    for p in problems:
        print(' -', p)
    if a.out and not problems and not a.check:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding='utf-8')
        print('OUT', out)
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
