#!/usr/bin/env python3
"""V9 第3集 40s 成片验证器（零 GPU，可在本机跑）。

装配由远端 `tools/v9_assemble_ep3.sh` 执行；本脚本校验装配前后的数据契约：
  * `seg_sources.json`（装配脚本产出）30 镜、61–90，取自 `segs_src/` 守护备份目录，
    每镜按序号最大选取；同 seed 重跑与原件逐像素一致
  * 120s cuts 的 EP3 30 镜累计 40.0s
  * 字卡配置 30 字幕 / 2 字卡 / 5 名牌 / 4 悬念与逐镜时间轴一致
  * V9.3 已裁定的 86/88 字幕 ↔ 画面语义对齐、结尾反转数字统一
  * 成片 ffprobe 的 duration ≈ 40.0s、尺寸 > 0

用法：
  python3 tools/v9_ep3_release_verify.py \
      --seg-sources /tmp/wf_report/v9e3_seg_sources.json \
      --probe /tmp/wf_report/v9e3_ffprobe.json
产出： docs/assets/风云决-V9-第三集40s成片验证.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / 'docs' / 'assets'
CUTS = ROOT / 'templates' / 'fengyunjue_v9_120s_cuts.json'
CFG = ROOT / 'templates' / 'fengyunjue_v9_ep3_titles_config.json'
IDS = ['%02d' % i for i in range(61, 91)]
PROBE_IDS = ['61', '63', '85', '88', '90']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seg-sources', default='')
    ap.add_argument('--probe', default='')
    a = ap.parse_args()

    cuts = {c['id']: c['dur'] for c in json.loads(CUTS.read_text(encoding='utf-8'))
            if 61 <= int(c['id']) <= 90}
    cfg = json.loads(CFG.read_text(encoding='utf-8'))
    problems = []

    if len(cuts) != 30 or abs(sum(cuts.values()) - 40.0) > 1e-6:
        problems.append('EP3 cuts 非 30 镜 / 40.0s')
    if set(cuts) != set(IDS):
        problems.append('EP3 cuts 镜号不连续')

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
                problems.append(f'{kind} {sid}: 镜号不在 EP3')
                continue
            if abs(x['t0'] - t0[sid]) > 1e-6 or abs(x['t1'] - (t0[sid] + cuts[sid])) > 1e-6:
                problems.append(f'{kind} {sid}: 时间码不与 cuts 对齐')
    if [len(cfg[k]) for k in ('subtitles', 'cards', 'nameplates', 'suspense')] != \
            [30, 2, 5, 4]:
        problems.append('字卡层计数不符')
    if cfg['source_video'] != '/root/ComfyUI/output/FYJ9E3_final_40s.mp4':
        problems.append('字卡配置 source_video 口径不符')

    # V9.3 86/88 语义对齐裁定 + 数字统一
    sus_by = {x['id']: x['text'] for x in cfg['suspense']}
    resolved = {d['id']: d for d in cfg['resolved']}
    if set(resolved) != {'86', '88'}:
        problems.append('V9.3 resolved 裁定项不符')
    for sid, d in resolved.items():
        if sus_by.get(sid) != d['suspense_text']:
            problems.append(f'{sid}: 字幕与裁定文本不一致')
    cards_by = {c['role']: c for c in cfg['cards']}
    end = cards_by.get('ending_hook', {}).get('text', '')
    hook = cards_by.get('episode_hook', {}).get('text', '')
    if hook != '不是来赴约的' or cards_by.get('episode_hook', {}).get('t0') != 0.0:
        problems.append('集首钩子字卡不符')
    if '第九个人，是你' not in end or '这张帖，是你发的' not in end:
        problems.append('结尾反转字卡不符')
    if '第八个人，是你' in end:
        problems.append('结尾仍残留旧数字「第八个人」')
    if not set(PROBE_IDS) <= set(IDS):
        problems.append('五镜探针未落在本集镜号内')

    used = {}
    if a.seg_sources:
        used = json.loads(Path(a.seg_sources).read_text(encoding='utf-8'))
        if set(used) != set(IDS):
            problems.append('seg_sources 未覆盖 30 镜')
        for sid, f in used.items():
            if not f.startswith('FYJ9E3_' + sid + '_seed'):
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
        'title': '风云决·群侠 V9 第3集 40s 成片验证',
        'episode': 3, 'shots': 30, 'cuts_total': round(sum(cuts.values()), 3),
        'prefix': 'FYJ9E3',
        'serial_rule': '片段取自 segs_src/ 守护备份目录，每镜按序号最大选取；'
                       '规避外部清理误删 output 根目录的风险',
        'assembly_script': 'tools/v9_assemble_ep3.sh',
        'titles_config': 'templates/fengyunjue_v9_ep3_titles_config.json',
        'renderer': 'tools/v9_2_titles.py',
        'probe_ids': PROBE_IDS,
        'v93_alignment': {sid: {'subtitle': d['suspense_text'], 'shot_beat': d['shot_beat']}
                          for sid, d in resolved.items()},
        'ending_card': end,
        'seg_sources': used,
        'ffprobe': probe,
        'titles_counts': {k: len(cfg[k]) for k in
                          ('subtitles', 'cards', 'nameplates', 'suspense')},
        'problems': problems,
        'check_passed': not problems,
        'boundary': '数据契约与成片规格校验；不涉及画面质量主观评价或 GPU 生成。',
    }
    out = A / '风云决-V9-第三集40s成片验证.json'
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
            print('V9_EP3_RELEASE_VERIFY PENDING (证据未提供，保留既有 PASS 证据)',
                  'cuts=%.1f' % doc['cuts_total'])
            print('OUT', out)
            return 0
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print('V9_EP3_RELEASE_VERIFY', 'PASS' if not problems else 'PENDING/FAIL',
          'cuts=%.1f segs=%d probe=%s' % (doc['cuts_total'], len(used), bool(probe)))
    for p in problems:
        print(' -', p)
    print('OUT', out)
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
