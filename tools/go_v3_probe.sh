#!/bin/bash
# 《风云决·侠影》V3 一键开工：探活 -> 上传资产 -> 提交 3 个探针镜
# 用法：bash tools/go_v3_probe.sh（或复制本文件与 tools/submit_v3_probe.sh 到同一目录后运行）
# 前置（含密码，故意不进仓库）：
#   /tmp/wf_report/rssh.exp、rscp.exp 两个 expect 脚本，密码见 AutoDL 控制台；
#   账本由 tools/build_fengyunjue_v3.py --out "$LEDGER" 生成；
#   定妆图 generated-images/*_16x9.png 被 .gitignore 排除，需单独拷贝或重做。
set -u
BASE=/tmp/wf_report
LEDGER=$BASE/fyj_v3
IMG=/Users/daweibamao/AI-Project/ComfyUI-MiniMaxH3-Director-Plus/generated-images
E=$BASE/rssh.exp
S=$BASE/rscp.exp
R=root@connect.bjb1.seetacloud.com

echo "=== [1/4] 探活 ==="
OUT=$($E "echo ALIVE" 2>&1)
if ! echo "$OUT" | grep -q ALIVE; then
  echo "服务器未就绪，放弃本次开工："
  echo "$OUT" | tail -4
  exit 1
fi
echo ALIVE

echo "=== [2/4] 建目录 + 定位 ComfyUI/input ==="
$E 'mkdir -p /root/fyj_v3; find /root -maxdepth 6 -type d -name input -path "*ComfyUI*" 2>/dev/null | head -5'

echo "=== [3/4] 上传定妆图与 30 镜账本 ==="
$S "$IMG/女侠定妆_16x9.png" "$R:/root/fyj_v3/heroine_v3.png"
$S "$IMG/刀客定妆_16x9.png" "$R:/root/fyj_v3/blade_v3.png"
tar -czf "$BASE/fyj_v3_ledger.tgz" -C "$LEDGER" .
$S "$BASE/fyj_v3_ledger.tgz" "$R:/root/fyj_v3/ledger.tgz"
$S "$BASE/submit_v3_probe.sh" "$R:/root/fyj_v3/submit_v3_probe.sh"
$E 'cd /root/fyj_v3 && tar -xzf ledger.tgz && echo JSON_COUNT=$(ls [0-9][0-9].json | wc -l); IND=$(find /root -maxdepth 6 -type d -name input -path "*ComfyUI*" 2>/dev/null | head -1); echo COMFY_INPUT=$IND; if [ -n "$IND" ]; then cp heroine_v3.png blade_v3.png "$IND"/ && echo PORTRAITS_INSTALLED; else echo "!! ComfyUI/input 未找到，需手动放图"; fi; chmod +x submit_v3_probe.sh'

echo "=== [4/4] 提交 3 个探针镜 ==="
$E 'bash /root/fyj_v3/submit_v3_probe.sh'
