#!/usr/bin/env python3
"""V8.3 成片逐镜帧间运动量复核 + 提示词运镜幅度错配检查。

与远端源片段口径（v8_3_motion_probe.py）互补：本脚本直接在本地 640 预览成片上
按 cuts_v7 切点逐镜测帧间灰度平均绝对差，并交叉对照镜头表 h3_prompt 里实际
写入的运镜幅度/速度。用于识别「提示词写了 medium/fast 但画面仍静」的错配镜，
以及澄清源片段口径与成片口径的差值（裁切、LUT、缩放、拼接边界）。

用法： python3 tools/v8_3_motion_recheck.py [--json 输出路径]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "output" / "风云决-群侠-V8.3-39s验证片-预览640.mp4"
CUTS = ROOT / "templates" / "fengyunjue_v7_2_39s_shots.json"
SHOTS = ROOT / "templates" / "fengyunjue_v8_3_39s_shots.json"


def camera_attributes(prompt: str):
    match = re.search(r"(The camera [^.]*\.)", prompt)
    line = match.group(1) if match else ""
    amp = re.search(r"\b(small|medium|large)\b amplitude", line)
    spd = re.search(r"\b(slow|normal|fast)\b speed", line)
    return {
        "line": line,
        "amplitude": amp.group(1) if amp else "?",
        "speed": spd.group(1) if spd else "?",
    }


def read_gray_frames(path: Path, size=(320, 180)):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(
            cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY).astype(np.float32)
        )
    cap.release()
    return frames, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", dest="json_out", default="")
    args = ap.parse_args()

    cuts = json.loads(CUTS.read_text(encoding="utf-8"))["shots"]
    shots = json.loads(SHOTS.read_text(encoding="utf-8"))["shots"]
    cam = {s["id"]: camera_attributes(s.get("h3_prompt", "")) for s in shots}
    frames, fps = read_gray_frames(VIDEO)
    print(f"成片帧数 {len(frames)}  fps {fps}  时长 {len(frames) / fps:.3f}s")

    rows = []
    for s in cuts:
        sid = s["id"]
        a = int(s["t_in"] * fps)
        b = min(int((s["t_in"] + s["dur"]) * fps), len(frames))
        diffs = [float(np.abs(frames[i] - frames[i - 1]).mean()) for i in range(a + 1, b)]
        mean = float(np.mean(diffs)) if diffs else 0.0
        info = cam.get(sid, {"line": "", "amplitude": "?", "speed": "?"})
        rows.append({
            "id": sid,
            "motion": round(mean, 2),
            "amplitude": info["amplitude"],
            "speed": info["speed"],
            "camera": info["line"],
        })

    for r in rows:
        print(f'{r["id"]} {r["motion"]:5.2f}  {r["amplitude"]:6s} {r["speed"]:6s}')
    mean = float(np.mean([r["motion"] for r in rows]))
    print(f"\n成片逐镜均值 {mean:.2f}（远端源片段口径 7.71）")

    mismatches = [r for r in rows if r["amplitude"] == "medium" and r["motion"] < 4]
    print(f"\n错配（medium 但运动量 < 4）: {[r['id'] for r in mismatches] or '无'}")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "video": str(VIDEO.relative_to(ROOT)),
            "fps": fps,
            "frames": len(frames),
            "duration": round(len(frames) / fps, 3),
            "mean_motion": round(mean, 2),
            "source_clip_mean": 7.71,
            "mismatches": [r["id"] for r in mismatches],
            "shots": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print("指标已写出", out)


if __name__ == "__main__":
    main()
