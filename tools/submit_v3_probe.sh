#!/bin/bash
# 《风云决·侠影》V3 探针：在服务器 /root/fyj_v3 下执行
# 只提交 3 镜（01 正脸大特写 / 20 起手式 / 23 双人交手），验脸后再批量。
set -u
cd /root/fyj_v3 || exit 1
PY=/root/miniconda3/bin/python
API=http://127.0.0.1:6006

echo "=== ComfyUI 存活 ==="
curl -s "$API/queue" | $PY -c "import sys,json;d=json.load(sys.stdin);print('running:',len(d.get('queue_running',[])),'pending:',len(d.get('queue_pending',[])))"

echo "=== FL2VA 首帧节点能力检查 ==="
curl -s "$API/object_info/MiniMaxH3DirectorPlus" | $PY -c "
import sys,json
try:
    d=json.load(sys.stdin)
    n=d.get('MiniMaxH3DirectorPlus',{}).get('input',{})
    req=n.get('required',{}); opt=n.get('optional',{})
    keys=sorted(set(list(req)+list(opt)))
    print('inputs:', ', '.join(keys))
    print('first_image supported:', 'first_image' in keys or 'first_image' in opt)
except Exception as e:
    print('object_info read failed:', e)
"

echo "=== 提交 3 个探针 ==="
for cid in 01 20 23; do
  pid=$(curl -s -X POST "$API/prompt" -H 'Content-Type: application/json' \
    -d "$($PY -c "import json;print(json.dumps({'prompt':json.load(open('$cid.json'))}))")" \
    | $PY -c "import sys,json
try:
    d=json.load(sys.stdin); print(d.get('prompt_id','ERR'),'| node_errors:',len(d.get('node_errors',{})))
except Exception as e: print('ERR',e)" 2>/dev/null)
  echo "$cid -> $pid"
done

echo "=== 队列状态（按 job 判定，不数文件名） ==="
curl -s "$API/queue" | $PY -c "import sys,json;d=json.load(sys.stdin);print('running:',len(d.get('queue_running',[])),'pending:',len(d.get('queue_pending',[])))"
echo "PROBE_SUBMITTED"
