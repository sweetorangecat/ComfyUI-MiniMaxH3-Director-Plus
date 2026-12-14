#!/bin/bash
# 《风云决·侠影》V3 一键开工：探活 -> 上传资产 -> 提交 3 个探针镜
# 用法：bash tools/go_v3_probe.sh
# 前置（含密码，故意不进仓库）：
#   /tmp/wf_report/rssh.exp — 交互式 ssh exec expect 脚本
#   密码可从 WORKBUDDY_SSH_PW 传入；未设置时从 rssh.exp 里自动提取
#   账本由 tools/build_fengyunjue_v3.py --out "$LEDGER" 生成
#   定妆图 generated-images/*_16x9.png 被 .gitignore 排除，需单独拷贝或重做
# ⚠ 网关禁用 SFTP/scp，且单条命令体积有限（>~100KB 会被掐断）；
#   大文件一律走 tools/rput_b64.exp 的「单会话分块 base64」通道。
set -u
BASE=/tmp/wf_report
LEDGER=$BASE/fyj_v3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMG=$ROOT/generated-images
E=$BASE/rssh.exp
PUT=$ROOT/tools/rput_b64.exp
PY=/usr/bin/python3

if [ -z "${WORKBUDDY_SSH_PW:-}" ]; then
  WORKBUDDY_SSH_PW=$(sed -nE 's/.*password:" \{ send "([^"]+)".*/\1/p' "$E" | head -1)
  export WORKBUDDY_SSH_PW
fi
[ -n "$WORKBUDDY_SSH_PW" ] || { echo "缺少 SSH 密码"; exit 1; }

put() {
  local src="$1" dst="$2" b="$BASE/$(basename "$src").b64"
  base64 -i "$src" | tr -d '\n' > "$b"
  echo "--- put $(basename "$src") -> $dst (base64 $(wc -c < "$b") bytes) ---"
  "$PUT" "$b" "$dst"
}

echo "=== [1/5] 探活 ==="
OUT=$($E "echo ALIVE" 2>&1)
if ! echo "$OUT" | grep -q ALIVE; then
  echo "服务器未就绪，放弃本次开工："; echo "$OUT" | tail -4; exit 1
fi
echo ALIVE

echo "=== [2/5] 建目录 + 定位 ComfyUI/input ==="
$E 'mkdir -p /root/fyj_v3; find /root -maxdepth 6 -type d -name input -path "*ComfyUI*" 2>/dev/null | head -5'

echo "=== [3/5] 准备 q95 JPEG 首帧与账本包 ==="
$PY -c "
from PIL import Image
import sys
for src, dst in [('$IMG/女侠定妆_16x9.png', '$BASE/heroine_v3.jpg'),
                 ('$IMG/刀客定妆_16x9.png', '$BASE/blade_v3.jpg')]:
    Image.open(src).convert('RGB').save(dst, 'JPEG', quality=95, optimize=True, subsampling=0)
    print('jpeg:', dst)
"
tar -czf "$BASE/fyj_v3_ledger.tgz" -C "$LEDGER" .

echo "=== [4/5] 分块上传（不用 scp） ==="
put "$BASE/fyj_v3_ledger.tgz" /root/fyj_v3/ledger.tgz
put "$BASE/heroine_v3.jpg" /root/fyj_v3/heroine_v3.jpg
put "$BASE/blade_v3.jpg" /root/fyj_v3/blade_v3.jpg
put "$ROOT/tools/submit_v3_probe.sh" /root/fyj_v3/submit_v3_probe.sh
$E 'cd /root/fyj_v3 && tar -xzf ledger.tgz 2>/dev/null; echo JSON_COUNT=$(ls [0-9][0-9].json | wc -l); cp heroine_v3.jpg blade_v3.jpg /root/ComfyUI/input/ && echo PORTRAITS_INSTALLED; file /root/ComfyUI/input/*v3.jpg; chmod +x submit_v3_probe.sh'

echo "=== [5/5] 提交 3 个探针镜 ==="
$E 'bash /root/fyj_v3/submit_v3_probe.sh'
