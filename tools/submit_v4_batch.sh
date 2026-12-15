#!/bin/bash
# 批量提交 V4 全 30 镜；按 prompt_id 记账，不数文件名
cd /root/fyj_v4 || exit 1
PY=/root/miniconda3/bin/python
API=http://127.0.0.1:6006
LOG=/root/fyj_v4/batch_submit.log
IDS=/root/fyj_v4/batch_ids.txt
: > "$LOG"; : > "$IDS"

echo "=== 提交前队列 ==="
curl -s "$API/queue" | $PY -c "import sys,json;d=json.load(sys.stdin);print('running:',len(d.get('queue_running',[])),'pending:',len(d.get('queue_pending',[])))"

for cid in $(seq -w 1 30); do
  pid=$(curl -s -X POST "$API/prompt" -H 'Content-Type: application/json' \
    -d "$($PY -c "import json;print(json.dumps({'prompt':json.load(open('$cid.json'))}))")" \
    | $PY -c "import sys,json
try:
    d=json.load(sys.stdin); print(d.get('prompt_id','ERR'),'| errs:',len(d.get('node_errors',{})))
except Exception as e: print('ERR',e)" 2>/dev/null)
  echo "$cid -> $pid" | tee -a "$LOG"
  p=$(echo "$pid" | awk '{print $1}')
  [ "$p" != "ERR" ] && echo "$p" >> "$IDS"
done

echo "=== 提交后队列 / ids ==="
curl -s "$API/queue" | $PY -c "import sys,json;d=json.load(sys.stdin);print('running:',len(d.get('queue_running',[])),'pending:',len(d.get('queue_pending',[])))"
echo "IDS_COUNT=$(wc -l < $IDS)"
echo "BATCH_SUBMITTED"
