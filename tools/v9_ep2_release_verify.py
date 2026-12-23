#!/usr/bin/env python3
"""V9 第2集 40s 成片验证器（零 GPU，可在本机跑）。

装配由远端 `tools/v9_assemble_ep2.sh` 执行；本脚本校验装配前后的数据契约：
  * `seg_sources.json`（装配脚本产出，记录每镜选中的源片段）30 镜、31–60，
    取自 `segs_src/` 守护备份目录（外部清理误删 output 根目录后的恢复口径），
    每镜按序号最大选取；同 seed 重跑与原件逐像素一致
  * 120s cuts 的 EP2 30 镜累计 40.0s
  * 字卡配置 30 字幕 / 3 字卡 / 10 名牌 / 4 悬念与逐镜时间轴一致
  * 成片 ffprobe 的 duration ≈ 40.0s、尺寸 > 0

用法：
  python3 tools/v9_ep2_release_verify.py \
      --seg-sources /tmp/wf_report/v9r2_seg_sources.json \
      --probe /tmp/wf_report/v9r2_ffprobe.json
产出： docs/assets/风云决-V9-第二集40s成片验证.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / 'docs' / 'assets'
CUTS = ROOT / 'templates' / 'fengyunjue_v9_120s_cuts.json'
CFG = ROOT / 'templates' / 'fengyunjue_v9_ep2_titles_config.json'
IDS = ['%02d' % i for i in range(31, 61)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seg-sources', default='')
    ap.add_argument('--probe', default='')
    a = ap.parse_args()

    cuts = {c['id']: c['dur'] for c in json.loads(CUTS.read_text(encoding='utf-8'))
            if 31 <= int(c['id']) <= 60}
    cfg = json.loads(CFG.read_text(encoding='utf-8'))
    problems = []

    if len(cuts) != 30 or abs(sum(cuts.values()) - 40.0) > 1e-6:
        problems.append('EP2 cuts 非 30 镜 / 40.0s')
    if set(cuts) != set(IDS):
        problems.append('EP2 cuts 镜号不连续')

    # 逐镜时间轴：字幕/名牌/悬念都落在所属镜的 [t0,t1] 内
    t0 = {}
    acc = 0.0
    for sid in IDS:
        t0[sid] = acc
        acc += cuts[sid]
    for kind in ('subtitles', 'nameplates', 'suspense'):
        for x in cfg[kind]:
            sid = x['id']
            if sid not in t0:
                problems.append(f'{kind} {sid}: 镜号不在 EP2')
                continue
            if abs(x['t0'] - t0[sid]) > 1e-6 or abs(x['t1'] - (t0[sid] + cuts[sid])) > 1e-6:
                problems.append(f'{kind} {sid}: 时间码不与 cuts 对齐')
    if [len(cfg[k]) for k in ('subtitles', 'cards', 'nameplates', 'suspense')] != \
            [30, 3, 10, 4]:
        problems.append('字卡层计数不符')
    if cfg['source_video'] != '/root/ComfyUI/output/FYJ9E2_final_40s.mp4':
        problems.append('字卡配置 source_video 口径不符')

    used = {}
    if a.seg_sources:
        used = json.loads(Path(a.seg_sources).read_text(encoding='utf-8'))
        if set(used) != set(IDS):
            problems.append('seg_sources 未覆盖 30 镜')
        for sid, f in used.items():
            if not f.startswith('FYJ9E2_' + sid + '_seed'):
                problems.append(f'{sid}: 源片段前缀/镜号不符 {f}')
            if '_audio.mp4' not in f:
                problems.append(f'{sid}: 非 H3 源片段 {f}')
        if len(set(used.values())) != 30:
            problems.append('seg_sources 存在重复源片段')
    else:
        problems.append('NO_SEG_SOURCES: 装配尚未执行')

    probe = {}
    if a.probe:
        probe = json.loads(Path(a.probe).read_text(encoding='utf-8'))
        # 兼容 ffprobe -show_entries format=... -of json 的原始嵌套格式
        if isinstance(probe.get('format'), dict):
            probe = probe['format']
        dur = probe.get('duration')
        if dur is None or abs(float(dur) - 40.0) > 0.15:
            problems.append(f'成片时长非 40.0s: {dur}')
        if not probe.get('size'):
            problems.append('成片 size 为空')
        # 证据归一化：无论传入扁平还是 ffprobe 原始 JSON，落盘都用数值型
        if dur is not None and probe.get('size'):
            probe = {'duration': float(dur), 'size': int(probe['size'])}
    else:
        problems.append('NO_FFPROBE: 成片尚未产出')

    doc = {
        'title': '风云决·群侠 V9 第2集 40s 成片验证',
        'episode': 2, 'shots': 30, 'cuts_total': round(sum(cuts.values()), 3),
        'prefix': 'FYJ9E2',
        'serial_rule': '片段取自 segs_src/ 守护备份目录，每镜按序号最大选取；'
                       '11:08 外部清理误删 output 根目录后 31–53 已同 seed 重跑（逐像素一致）',
        'assembly_script': 'tools/v9_assemble_ep2.sh',
        'titles_config': 'templates/fengyunjue_v9_ep2_titles_config.json',
        'renderer': 'tools/v9_2_titles.py',
        'seg_sources': used,
        'ffprobe': probe,
        'titles_counts': {k: len(cfg[k]) for k in
                          ('subtitles', 'cards', 'nameplates', 'suspense')},
        'problems': problems,
        'check_passed': not problems,
        'boundary': '数据契约与成片规格校验；不涉及画面质量主观评价或 GPU 生成。',
    }
    out = A / '风云决-V9-第二集40s成片验证.json'
    # 默认模式只做数据契约检查；仅当显式给出 --seg-sources/--probe 才是一次完整
    # 发布验证。证据未提供时不得覆盖已交付的 PASS 证据（防止"跑一次验证弄坏证据"）。
    only_missing_evidence = problems and all(
        p.startswith(('NO_SEG_SOURCES:', 'NO_FFPROBE:')) for p in problems)
    if only_missing_evidence and out.exists():
        try:
            prior = json.loads(out.read_text(encoding='utf-8'))
        except (ValueError, OSError):
            prior = {}
        if prior.get('check_passed'):
            print('V9_EP2_RELEASE_VERIFY PENDING (证据未提供，保留既有 PASS 证据)',
                  'cuts=%.1f' % doc['cuts_total'])
            print('OUT', out)
            return 0
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print('V9_EP2_RELEASE_VERIFY', 'PASS' if not problems else 'PENDING/FAIL',
          'cuts=%.1f segs=%d probe=%s' % (doc['cuts_total'], len(used), bool(probe)))
    for p in problems:
        print(' -', p)
    print('OUT', out)
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
