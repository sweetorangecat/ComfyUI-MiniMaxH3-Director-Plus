#!/usr/bin/env python3
"""ComfyUI 任务状态检查：按 prompt_id 判定，单次输出，不轮询、不数文件名。

在 ComfyUI 所在机器上执行（默认 127.0.0.1:6006），避免出现 ssh 命令回显
污染本地 grep 匹配、CRLF 让 `grep -qx` 失效等问题（见 V3 文档附录 B.6）。

用法:
    python comfy_job_watch.py 163dea89-... 39b0ae5e-...
    python comfy_job_watch.py --ids-file /root/fyj_v3/probe_ids.txt
    python comfy_job_watch.py --api http://127.0.0.1:6006 --ids-file ...

退出码: 0 = 全部成功; 1 = 仍有未完成; 2 = 存在错误或接口不可达
输出为纯状态行，可直接被外部低频调度器消费。
"""
import argparse
import json
import sys
import urllib.request

DEF_API = "http://127.0.0.1:6006"


def get(api: str, path: str):
    with urllib.request.urlopen(api + path, timeout=15) as r:
        return json.load(r)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("ids", nargs="*", help="prompt_id 列表")
    p.add_argument("--ids-file", help="每行一个 prompt_id 的文件")
    p.add_argument("--api", default=DEF_API)
    p.add_argument("--history-items", type=int, default=200)
    a = p.parse_args()

    ids = list(a.ids)
    if a.ids_file:
        with open(a.ids_file) as f:
            ids += [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    if not ids:
        p.error("需要至少一个 prompt_id")

    try:
        q = get(a.api, "/queue")
        hist = get(a.api, f"/history?maxItems={a.history_items}")
    except Exception as e:
        print("API_ERROR", e)
        return 2

    done, failed, pending = 0, [], []
    for pid in ids:
        st = (hist.get(pid) or {}).get("status", {})
        if st.get("status_str") == "success" and st.get("completed"):
            done += 1
            n_out = len((hist.get(pid) or {}).get("outputs", {}))
            print(f"OK {pid} outputs={n_out}")
        elif st.get("status_str") == "error":
            failed.append(pid)
            print(f"ERROR {pid}")
        else:
            pending.append(pid)
            print(f"PENDING {pid}")

    print(f"QUEUE running={len(q.get('queue_running', []))} "
          f"pending={len(q.get('queue_pending', []))}")
    print(f"DONE={done}/{len(ids)}")
    if failed:
        print("HAS_ERRORS", ",".join(failed))
        return 2
    if done == len(ids):
        print("ALL_DONE")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
