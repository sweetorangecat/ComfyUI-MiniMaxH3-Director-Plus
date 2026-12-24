#!/usr/bin/env python3
"""V9.4 镜头层身份定义同步器（零 GPU，本地/服务器共用）。

背景：EP3 的 REF2VA 载荷里 `subject_definitions` 仍是 V8 旧设定
（"a young man with loose black hair and a high-bound topknot ... a long sword"，
风格口径也还是柔光高调的 A 档），而 12-24 的定妆图已全量换轨 C 清透冷冽，
萧断雁又返修了短空袖 / 东亚骨相 / 全手握剑。只换 input/ 的图、不换镜头层
身份描述，REF2VA 会把旧文字描述和新参考图对着打架，锁脸不稳。

本工具按 LoadImage -> MiniMaxH3DirectorPlus.reference_image_N 的接线反查 cast key，
用 templates/fengyunjue_v9_4_subject_definitions.json 逐句替换 subject_definitions，
**只动身份描述一句**，detailed_description 的动作/机位/声音、seed、prefix 全不动。

用法（服务器上，先上传本脚本与身份表）：
  python3 v9_4_shot_sync.py --apply --probe-dir /root/fyj_v9e3_full/probe --keys black
  python3 v9_4_shot_sync.py --check --probe-dir /root/fyj_v9e3_full/probe --keys black
本地自检（不碰服务器目录）：
  python3 tools/v9_4_shot_sync.py --lint
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEF_FILE = ROOT / 'templates' / 'fengyunjue_v9_4_subject_definitions.json'
DEF_SERVER = Path('/root/v94_subject_definitions.json')

SENT = re.compile(
    r'(<Picture (\d+)> is a generic reference image, not a first or last frame: )'
    r'([^\n]*?)(; this shot must reproduce the same face, hairstyle and robe colour\.)')

# 身份表里必须出现的关键短语（与 tools/v9_4_qwen21.py 的 lint 口径呼应）
MUST = {
    'black': ('East Asian face', 'short sealed pad', 'no bare shoulder',
              'full-hand grip', 'all five fingers', 'no two-finger pinch',
              'cross collar', 'point-down'),
    'red': ('East Asian face', 'no scowl', 'crimson'),
    'white': ('East Asian face', 'pure-white', 'jade bell'),
    'taoist': ('white hair', 'both hands visible'),
    'guojing': ('East Asian face', 'ochre-brown', 'no weapon'),
    'huangrong': ('East Asian face', 'two braided plaits'),
    'linghuchong': ('East Asian face', 'blue-green', 'crossguard'),
    'qiaofeng': ('East Asian face', 'both hands visible', 'fur collar'),
}


def load_defs(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def lint_defs(d: dict) -> list[str]:
    errs = []
    defs, fb = d.get('definitions', {}), d.get('file_by_key', {})
    if set(defs) != set(MUST) or set(fb) != set(MUST):
        errs.append(f'身份表 key 集合不符：defs={sorted(defs)} files={sorted(fb)}')
    if len(set(fb.values())) != 8:
        errs.append('八张参考图文件名有重复')
    for k, phrases in MUST.items():
        desc = defs.get(k, '')
        for p in phrases:
            if p not in desc:
                errs.append(f'{k} 身份描述缺关键短语 {p}')
    return errs


def cast_keys_of(payload: dict, file2key: dict) -> list[str]:
    out = []
    for node in payload.values():
        if node.get('class_type') != 'MiniMaxH3DirectorPlus':
            continue
        links = node.get('inputs', {})
        for name in sorted(k for k in links if re.fullmatch(r'reference_image_\d+', k)):
            ref = links[name]
            if not (isinstance(ref, list) and len(ref) == 2):
                continue
            tgt = payload.get(str(ref[0]))
            if not tgt or tgt.get('class_type') != 'LoadImage':
                continue
            f = tgt['inputs']['image']
            out.append(file2key.get(f, 'UNKNOWN:' + f))
    return out


def rewrite(prompt: str, keys: list[str], defs: dict) -> tuple[str, list[str]]:
    """返回 (新 prompt, 诊断)；身份句数量必须与参考图数量一致。"""
    diags = []
    n = [0]

    def repl(m):
        i = int(m.group(2)) - 1
        n[0] += 1
        if i >= len(keys):
            diags.append(f'<Picture {i+1}> 无对应参考图')
            return m.group(0)
        k = keys[i]
        if k.startswith('UNKNOWN:'):
            diags.append(f'<Picture {i+1}> 参考图未登记：{k}')
            return m.group(0)
        return m.group(1) + defs[k] + m.group(4)

    new = SENT.sub(repl, prompt)
    if n[0] != len(keys):
        diags.append(f'身份句 {n[0]} 条 != 参考图 {len(keys)} 张')
    return new, diags


def iter_probe(probe_dir: Path):
    for p in sorted(probe_dir.glob('*.json')):
        if p.name == 'manifest.json' or p.name.startswith('._'):
            continue
        yield p


def run(probe_dir: Path, dfile: Path, keys: list[str] | None, apply: bool) -> int:
    d = load_defs(dfile)
    errs = lint_defs(d)
    if errs:
        print('FAIL 身份表自检：', *errs, sep='\n  ')
        return 1
    defs, file2key = d['definitions'], {v: k for k, v in d['file_by_key'].items()}
    touched, skipped, bad = [], [], []
    for p in iter_probe(probe_dir):
        payload = json.loads(p.read_text(encoding='utf-8'))
        cks = cast_keys_of(payload, file2key)
        if not cks:
            skipped.append(p.name)
            continue
        if keys and not any(k in keys for k in cks):
            skipped.append(p.name)
            continue
        if any(k.startswith('UNKNOWN:') for k in cks):
            bad.append(f'{p.name}: 参考图未登记 {cks}')
            continue
        changed = False
        for nid, node in payload.items():
            if node.get('class_type') != 'MiniMaxH3DirectorPlus':
                continue
            pr = node['inputs'].get('prompt', '')
            new, diags = rewrite(pr, cks, defs)
            bad += [f'{p.name}: {x}' for x in diags]
            if new != pr:
                changed = True
                if apply:
                    node['inputs']['prompt'] = new
        if changed:
            touched.append(p.name)
            if apply:
                bak = p.with_suffix('.json.bak_v8def')
                if not bak.exists():
                    bak.write_text(p.read_text(encoding='utf-8'), encoding='utf-8')
                p.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + '\n',
                             encoding='utf-8')
    verb = '已同步' if apply else '待同步'
    print(f'{"APPLY" if apply else "CHECK"} {probe_dir}: {verb} {len(touched)} 镜 '
          f'{touched}；跳过 {len(skipped)} 镜；问题 {len(bad)}')
    for x in bad:
        print('  BAD', x)
    if apply:
        return 1 if bad else 0
    # check 模式：任何待同步都算 FAIL
    if touched:
        print(f'FAIL 仍有 {len(touched)} 镜身份定义未同步到 C 定案')
        return 1
    if bad:
        return 1
    print('PASS 范围内载荷身份定义全部与 C 定案一致')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--lint', action='store_true')
    ap.add_argument('--probe-dir', type=Path, default=Path('/root/fyj_v9e3_full/probe'))
    ap.add_argument('--defs', type=Path, default=None)
    ap.add_argument('--keys', default='', help='逗号分隔的 cast key；空=全部')
    a = ap.parse_args()
    if a.lint:
        errs = lint_defs(load_defs(DEF_FILE))
        if errs:
            print('FAIL 身份表自检：', *errs, sep='\n  ')
            return 1
        print('PASS 身份表 8 人齐全、文件名唯一、关键短语齐备')
        return 0
    dfile = a.defs or (DEF_SERVER if DEF_SERVER.exists() else DEF_FILE)
    keys = [x for x in a.keys.split(',') if x] or None
    return run(a.probe_dir, dfile, keys, a.apply)


if __name__ == '__main__':
    sys.exit(main())
