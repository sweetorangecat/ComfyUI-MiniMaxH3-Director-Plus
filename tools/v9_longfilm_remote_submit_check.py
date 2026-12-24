#!/usr/bin/env python3
"""在 ComfyUI 主机上做 /prompt 提交级校验，并立即从队列删除（不占用 GPU）。

与 /object_info 静态真值校验互补：/prompt 会走 ComfyUI 的完整节点校验
（输入名、枚举、连线类型、必需项），是"工作流真的能提交"的最轻证据。
默认 --delete：提交拿到 prompt_id 后立刻 POST /queue {"delete":[id]}，
因此不会真的开始采样；如果要跑探针请显式传 --no-delete 并自行改 steps。

用法（在远端 ComfyUI 主机上）：
  python3 v9_longfilm_remote_submit_check.py \
      --files '/root/fyj_v9_lowvram/*工作流.json'
"""
from __future__ import annotations
import argparse
import glob
import json
import urllib.request
from pathlib import Path

HOST = 'http://127.0.0.1:6006'


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        HOST + path, data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode('utf-8')
    # /queue {"delete": ...} 返回 200 + 空 body，不是 JSON
    return json.loads(body) if body.strip() else {}


def get(path: str) -> dict:
    with urllib.request.urlopen(HOST + path, timeout=30) as resp:
        return json.loads(resp.read().decode('utf-8'))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', nargs='+', required=True)
    ap.add_argument('--no-delete', action='store_true')
    a = ap.parse_args()
    files = []
    for pat in a.files:
        files += sorted(glob.glob(pat))
    before = get('/queue')
    print('QUEUE_BEFORE running=%d pending=%d' %
          (len(before.get('queue_running', [])), len(before.get('queue_pending', []))))
    bad = 0
    for f in files:
        wf = json.loads(Path(f).read_text(encoding='utf-8'))
        try:
            r = post('/prompt', {'prompt': wf})
        except Exception as exc:                     # HTTP 400 会带 node_errors
            detail = ''
            if hasattr(exc, 'read'):
                detail = exc.read().decode('utf-8', 'replace')[:600]
            print('SUBMIT', Path(f).name, 'FAIL', exc, detail)
            bad += 1
            continue
        pid, errs = r.get('prompt_id'), r.get('node_errors', {})
        ok = bool(pid) and not errs
        print('SUBMIT', Path(f).name, 'PASS' if ok else 'FAIL',
              'prompt_id=%s node_errors=%s' % (pid, json.dumps(errs, ensure_ascii=False)[:400]))
        if not ok:
            bad += 1
        if pid and not a.no_delete:
            post('/queue', {'delete': [pid]})
            print('  DELETED', pid)
    after = get('/queue')
    print('QUEUE_AFTER running=%d pending=%d' %
          (len(after.get('queue_running', [])), len(after.get('queue_pending', []))))
    print('V9_SUBMIT_CHECK', 'PASS' if not bad else 'FAIL', 'files=%d' % len(files))
    return 0 if not bad else 1


if __name__ == '__main__':
    raise SystemExit(main())
