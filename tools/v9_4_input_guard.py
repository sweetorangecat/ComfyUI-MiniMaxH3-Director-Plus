#!/usr/bin/env python3
"""V9.4 input/ 锁脸守卫：保证 REF2VA 提交时读到的还是 C 定案八张。

背景（I3 一直没闭环的根因）：/root/fyj_v9e3/submit.sh 与
/root/fyj_v9e3_full/submit.sh 开头都有
`cp -f /root/fyj_v83/casts/*.jpg /root/ComfyUI/input/`，
那批是 12-21 的 V8.3 老定妆图（只有 4 张：dongfang / xiaolongnv /
yangguo / zhangsanfeng）。只要按历史脚本重跑镜头，就会把 12-24 换轨后的
C 清透冷冽八张覆盖掉，其中 yangguo_v4.jpg 还会直接退回长空袖 + 两指捏剑的
旧图，锁脸输入与已交付资产彻底不一致。

本工具是本地与服务器共用的单一守卫实现：
  * --emit：从本地定妆目录生成 C 定案清单（md5 / 尺寸 / 字节数）
  * --check：逐张核对目标目录与清单，任一不一致即非零退出
提交脚本在 POST /prompt 之前必须调用 --check，失败直接 exit 1。

用法：
  python3 tools/v9_4_input_guard.py --emit \
      --dir docs/assets/V9.4原创群侠定妆 \
      --out docs/assets/风云决-V9.4-input锁脸清单.json
  python3 tools/v9_4_input_guard.py --check \
      --dir /root/ComfyUI/input --manifest /root/v94_input_manifest.json
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

FILES = ('guojing_v4.jpg', 'yangguo_v4.jpg', 'huangrong_v4.jpg',
         'dongfang_v4.jpg', 'zhangsanfeng_v4.jpg', 'xiaolongnv_v4.jpg',
         'linghuchong_v4.jpg', 'qiaofeng_v4.jpg')
EXPECTED_SIZE = [1344, 768]

TITLE = '风云决 V9.4 C 清透冷冽口径 input/ 锁脸清单'
NOTE = ('12-24 C 全量换轨（V94QW34）+ 萧断雁短空袖/东亚骨相（V94QW36/ss7）'
        '+ 全手握剑（V94QW37/gg2）后的八张定案；任何 REF2VA 提交前必须逐张 md5 一致')


def jpeg_size(path: Path) -> list[int]:
    """只读 JPEG SOF 段取宽高，不依赖 PIL（本地 mac 与服务器都能跑）。"""
    b = path.read_bytes()
    i = 2
    while i < len(b) - 9:
        if b[i] != 0xFF:
            i += 1
            continue
        marker = b[i + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seglen = int.from_bytes(b[i + 2:i + 4], 'big')
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h = int.from_bytes(b[i + 5:i + 7], 'big')
            w = int.from_bytes(b[i + 7:i + 9], 'big')
            return [w, h]
        i += 2 + seglen
    return []


def scan(d: Path) -> dict:
    out = {}
    for f in FILES:
        p = d / f
        if not p.is_file():
            out[f] = None
            continue
        b = p.read_bytes()
        out[f] = {'md5': hashlib.md5(b).hexdigest(),
                  'size': jpeg_size(p), 'bytes': len(b)}
    return out


def lint_manifest(m: dict) -> list[str]:
    errs = []
    files = m.get('files', {})
    if set(files) != set(FILES):
        errs.append(f'清单文件集合不符：{sorted(files)}')
    md5s = [v['md5'] for v in files.values() if v]
    if len(md5s) != 8 or len(set(md5s)) != 8:
        errs.append('八张 md5 缺失或有重复')
    for f, v in files.items():
        if v and v.get('size') != EXPECTED_SIZE:
            errs.append(f'{f} 尺寸 {v.get("size")} != {EXPECTED_SIZE}')
    return errs


def emit(d: Path, out: Path) -> int:
    files = scan(d)
    m = {'title': TITLE, 'generated_by': 'tools/v9_4_input_guard.py',
         'note': NOTE, 'target_dir': '/root/ComfyUI/input/', 'files': files}
    errs = lint_manifest(m)
    errs += [f'本地缺 {f}' for f, v in files.items() if v is None]
    if errs:
        print('FAIL 清单生成自检：', *errs, sep='\n  ')
        return 1
    out.write_text(json.dumps(m, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'PASS 已生成 {out}（8 张 1344x768，md5 唯一）')
    for f, v in files.items():
        print(' ', f, v['md5'])
    return 0


def check(d: Path, manifest: Path) -> int:
    if not manifest.is_file():
        print(f'FAIL 找不到清单 {manifest}')
        return 1
    m = json.loads(manifest.read_text(encoding='utf-8'))
    errs = lint_manifest(m)
    actual = scan(d)
    for f in FILES:
        exp, got = m['files'].get(f), actual.get(f)
        if got is None:
            errs.append(f'{f} 目标目录缺文件')
        elif exp and got['md5'] != exp['md5']:
            errs.append(f'{f} md5 漂移：期望 {exp["md5"]}，实际 {got["md5"]}')
    if errs:
        print('FAIL input/ 锁脸守卫（禁止提交）：', *errs, sep='\n  ')
        return 1
    print(f'PASS input/ 锁脸守卫：8 张与 C 定案清单逐张一致（{d}）')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--emit', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--dir', type=Path, default=Path('docs/assets/V9.4原创群侠定妆'))
    ap.add_argument('--out', type=Path, default=Path('docs/assets/风云决-V9.4-input锁脸清单.json'))
    ap.add_argument('--manifest', type=Path, default=Path('docs/assets/风云决-V9.4-input锁脸清单.json'))
    a = ap.parse_args()
    if a.emit:
        return emit(a.dir, a.out)
    if a.check:
        return check(a.dir, a.manifest)
    ap.print_help()
    return 1


if __name__ == '__main__':
    sys.exit(main())
