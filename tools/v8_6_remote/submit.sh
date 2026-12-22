#!/bin/bash
# V8.6 三镜提交：独立前缀 FYJ86，不与 P/Q/R/S 主流程撞车
set -u
W=/root/fyj_v86
PY=/root/miniconda3/bin/python
API=http://127.0.0.1:6006
cd "$W" || exit 1
$PY "$W/build.py" || exit 1
cp -f /root/fyj_v83/casts/*.jpg /root/ComfyUI/input/ 2>/dev/null
echo "=== 提交前队列 ==="
curl -s -m 10 "$API/queue" | $PY -c "import sys,json;d=json.load(sys.stdin);print('running:',len(d.get('queue_running',[])),'pending:',len(d.get('queue_pending',[])))" 2>/dev/null || echo QUEUE_UNREACHABLE
: > "$W/submit.log"
N=0
for f in "$W"/probe/01.json "$W"/probe/29.json "$W"/probe/30.json; do
  pid=$(curl -s -m 30 -X POST "$API/prompt" -H 'Content-Type: application/json' \
    -d "$($PY -c "import json;print(json.dumps({'prompt':json.load(open('$f'))}))")" \
    | $PY -c "import sys,json
try:
    d=json.load(sys.stdin); print(d.get('prompt_id','ERR'),'| errs:',len(d.get('node_errors',{})))
except Exception as e: print('ERR',e)" 2>/dev/null)
  echo "$(basename "$f") -> $pid" >> "$W/submit.log"
  N=$((N+1))
done
echo "SUBMITTED=$N"
cat "$W/submit.log"
curl -s -m 10 "$API/queue" | $PY -c "import sys,json;d=json.load(sys.stdin);print('running:',len(d.get('queue_running',[])),'pending:',len(d.get('queue_pending',[])))" 2>/dev/null
echo V86_SUBMITTED
