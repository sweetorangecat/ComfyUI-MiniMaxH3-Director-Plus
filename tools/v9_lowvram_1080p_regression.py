#!/usr/bin/env python3
"""构造「原主链路 8GB 低显存二采 · 5s 1080p FHD」回归账本（零 GPU）。

用途：61s 窗口化档位之外，保住用户原有的 8GB 低显存能力。
口径来自 nodes/vram_budget.py / nodes/schema.py：
  低显存二采 4–6 秒 1080p，或最长 10 秒 768p；只能配 ai_upscale；
  固定关闭 RIFE；总显存 ≥7.5GB 且空闲 ≥6.0GB。
该档位在 REF2VA 路线上会被 REFERENCE_UNSAFE_FALLBACKS 降级为 low_vram，
故回归使用 T2VA 路线（与"8GB 专用真二采"档位的原始适用路线一致）。

用法： python3 tools/v9_lowvram_1080p_regression.py [--out PATH]
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / 'output' / 'v9_lowvram_1080p' / 'FYJ9LVR5S_5s1080p.json'
SHOTS = ROOT / 'templates' / 'fengyunjue_v9_ep2_40s_shots.json'


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ledger = _load('v9_build_ledger_for_regression', 'v9_build_ledger.py')

REGRESSION = {
    'mode': 'T2VA',
    'performance_preset': '低显存二采',
    'resolution_preset': '1080p FHD',
    'width': 1920, 'height': 1080,
    'duration': 5,
    'postprocess_mode': 'ai_upscale',
    'motion_smoothing': 'off',
    'voice_mode': 'none',
    # sampling_experiments.validate_sampling_options：非 quality_two_stage
    # 只接受 standard/off，否则抛"高级采样与动作 LoRA 配置仅支持质量优先二采样"
    'sampling_method': 'standard',
    'community_lora_profile': 'off',
    'seed': 12500,
    'filename_prefix': 'FYJ9LVR5S',
}


def build() -> dict:
    shots = json.loads(SHOTS.read_text(encoding='utf-8'))['shots']
    shot = next(s for s in shots if s['flow']['mode'] == 'T2VA')
    d = ledger.build_one(shot, prefix=REGRESSION['filename_prefix'])
    n10 = d['10']['inputs']
    for key, want in REGRESSION.items():
        if key != 'filename_prefix':
            n10[key] = want
    # client_id 不需要；seed/noise_seed 同步
    d['18']['inputs']['noise_seed'] = REGRESSION['seed']
    d['24']['inputs']['filename_prefix'] = REGRESSION['filename_prefix']
    return d


def validate(d: dict) -> list[str]:
    problems = []
    n10 = d['10']['inputs']
    for key, want in REGRESSION.items():
        if key == 'filename_prefix':
            continue
        if n10.get(key) != want:
            problems.append('10.%s = %r，期望 %r' % (key, n10.get(key), want))
    if d['18']['inputs']['noise_seed'] != REGRESSION['seed']:
        problems.append('noise_seed 不同步')
    if d['24']['inputs']['filename_prefix'] != REGRESSION['filename_prefix']:
        problems.append('filename_prefix 不符')
    if any(v['class_type'] in ('LoadImage', 'LoadAudio') for v in d.values()):
        problems.append('T2VA 回归仍残留媒体节点')
    # 悬空引用
    for nid, node in d.items():
        for key, val in node.get('inputs', {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) \
                    and val[0].isdigit() and val[0] not in d:
                problems.append('悬空引用 node %s.%s -> %s' % (nid, key, val[0]))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    a = ap.parse_args()
    d = build()
    problems = validate(d)
    print('V9_LOWVRAM_1080P_LEDGER', 'PASS' if not problems else 'FAIL',
          'nodes=%d preset=%s %s %ss seed=%s' %
          (len(d), REGRESSION['performance_preset'], REGRESSION['resolution_preset'],
           REGRESSION['duration'], REGRESSION['seed']))
    for p in problems:
        print(' -', p)
    if not problems:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding='utf-8')
        print('OUT', out)
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
