#!/usr/bin/env python3
"""用远端 ComfyUI /object_info 快照做 API 工作流的真值校验（零 GPU）。

校验口径与 2026-12-24 的 V9E61_OI_CHECK 一致：节点类型、必需输入、输入名、
枚举值、数值范围、连线目标与输出类型。Autogrow 输入按带点号前缀特判。

用法：
  python3 tools/v9_longfilm_oi_check.py \
      --object-info /tmp/wf_report/oi/oi_now.json \
      docs/assets/风云决-V9-61s主链路化-R2V工作流.json \
      docs/assets/风云决-V9-61s主链路化-8gb_480p-工作流.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

AUTOGROW_PREFIXES = ('ref_images.', 'ref_audios.', 'ref_videos.',
                     'ref_video_audios.')


def _input_defs(node_info: dict) -> dict:
    inp = node_info.get('input', {}) or {}
    return {**inp.get('required', {}), **(inp.get('optional', {}) or {})}


def _check_value(cls: str, name: str, value, spec) -> list[str]:
    """枚举 / 数值范围校验；连线（list 形式）交给上层。"""
    problems = []
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) \
            and isinstance(value[1], int):
        return problems
    typ, opts = spec[0], (spec[1] if len(spec) > 1 else {})
    if isinstance(typ, list):
        if value not in typ:
            problems.append('%s.%s 枚举值非法: %r (可选 %d 项)' %
                            (cls, name, value, len(typ)))
        return problems
    if not isinstance(opts, dict):
        return problems
    if isinstance(value, bool):
        return problems
    if isinstance(value, (int, float)):
        if 'min' in opts and value < opts['min']:
            problems.append('%s.%s 低于 min=%s: %r' % (cls, name, opts['min'], value))
        if 'max' in opts and value > opts['max']:
            problems.append('%s.%s 超过 max=%s: %r' % (cls, name, opts['max'], value))
        if 'step' in opts and isinstance(value, int) and opts['step']:
            base = opts.get('min', 0)
            if (value - base) % opts['step']:
                problems.append('%s.%s 不满足 step=%s(基准 %s): %r' %
                                (cls, name, opts['step'], base, value))
    return problems


def check_workflow(wf: dict, oi: dict) -> list[str]:
    problems: list[str] = []
    ids = set(wf)
    for nid, node in wf.items():
        cls = node.get('class_type')
        info = oi.get(cls)
        if not info:
            problems.append('节点 %s 类型不存在于 /object_info: %s' % (nid, cls))
            continue
        defs = _input_defs(info)
        ins = node.get('inputs', {}) or {}
        for name, spec in defs.items():
            if name not in ins and name in (info.get('input', {}).get('required', {}) or {}):
                problems.append('节点 %s (%s) 缺必需输入 %s' % (nid, cls, name))
        for name, value in ins.items():
            if name in defs:
                problems += ['节点 %s: %s' % (nid, p)
                             for p in _check_value(cls, name, value, defs[name])]
                continue
            if name.startswith(AUTOGROW_PREFIXES):
                root = name.split('.', 1)[0]
                if root not in defs:
                    problems.append('节点 %s 的 %s 无对应 autogrow 输入 %s' %
                                    (nid, name, root))
                continue
            problems.append('节点 %s (%s) 有 /object_info 未声明的输入 %s' %
                            (nid, cls, name))
        for name, value in ins.items():
            if not (isinstance(value, list) and len(value) == 2
                    and isinstance(value[0], str) and isinstance(value[1], int)):
                continue
            src, out_idx = value
            if src not in ids:
                problems.append('节点 %s 的 %s 指向不存在的节点 %s' % (nid, name, src))
                continue
            src_info = oi.get(wf[src]['class_type'], {})
            outs = src_info.get('output', []) or []
            if out_idx >= len(outs):
                problems.append('节点 %s 的 %s 输出索引 %d 越界 (源 %s 共 %d)' %
                                (nid, name, out_idx, src, len(outs)))
                continue
            if name in defs:
                typ = defs[name][0]
                # ComfyUI 通配符 * 与任何类型兼容（PurgeVRAM V2 的 anything/any）
                if isinstance(typ, str) and typ != outs[out_idx] \
                        and typ not in ('COMFY_AUTOGROW_V3',) \
                        and typ != '*' and outs[out_idx] != '*':
                    problems.append('节点 %s 的 %s 连线类型 %s != 源输出 %s' %
                                    (nid, name, typ, outs[out_idx]))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--object-info', default='/tmp/wf_report/oi/oi_now.json')
    ap.add_argument('workflows', nargs='+')
    a = ap.parse_args()
    oi = json.loads(Path(a.object_info).read_text(encoding='utf-8'))
    total, problems = 0, []
    for f in a.workflows:
        wf = json.loads(Path(f).read_text(encoding='utf-8'))
        p = check_workflow(wf, oi)
        total += len(wf)
        problems += ['[%s] %s' % (Path(f).name, x) for x in p]
        print('  %s nodes=%d %s' % (Path(f).name, len(wf),
                                    'PASS' if not p else 'FAIL %d' % len(p)))
    print('V9_OI_CHECK', 'PASS' if not problems else 'FAIL',
          'files=%d nodes=%d' % (len(a.workflows), total))
    for x in problems:
        print(' -', x)
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
