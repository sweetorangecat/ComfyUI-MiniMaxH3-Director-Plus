#!/bin/bash
# 《风云决·群侠》V4 探针：4 个不同角色，验金庸造型锁脸
set -u
cd /root/fyj_v4 || exit 1
PY=/root/miniconda3/bin/python
API=http://127.0.0.1:6006
echo "=== ComfyUI 队列 ==="
curl -s "$API/queue" | $PY -c "import sys,json;d=json.load(sys.stdin);print('running:',len(d.get('queue_running',[])),'pending:',len(d.get('queue_pending',[])))"
echo "=== 提交 4 探针 ==="
for cid in 01 02 07 20; do
  pid=$(curl -s -X POST "$API/prompt" -H 'Content-Type: application/json' \
    -d "$($PY -c "import json;print(json.dumps({'prompt':json.load(open('$cid.json'))}))")" \
    | $PY -c "import sys,json
try:
    d=json.load(sys.stdin); print(d.get('prompt_id','ERR'),'| node_errors:',len(d.get('node_errors',{})),'|',d.get('error',''))
except Exception as e: print('ERR',e)" 2>/dev/null)
  echo "$cid -> $pid"
done
echo "=== 队列状态 ==="
curl -s "$API/queue" | $PY -c "import sys,json;d=json.load(sys.stdin);print('running:',len(d.get('queue_running',[])),'pending:',len(d.get('queue_pending',[])))"
echo "V4_PROBE_SUBMITTED"
