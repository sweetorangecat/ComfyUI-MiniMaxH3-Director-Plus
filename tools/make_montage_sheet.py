#!/usr/bin/env python3
"""《山河·武侠梦》成片逐镜核对图生成器（可复用）。

按 build_wuxia_montage.SHOTS 的每镜裁剪时长累加出切点，从硬切成片里
每镜抽中帧，拼 4x4 总表；再把所有群像镜(g)各抽 首/中/尾 3 帧，拼专项图，
用来验证「群像是否全程多人、会不会中途塌回一人」。

Usage:
  python tools/make_montage_sheet.py \
      --video /path/to/final.mp4 --out-dir /path/to/Downloads
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_wuxia_montage import SHOTS  # noqa: E402

# 镜号 -> 中文场景短名（仅用于图上标注）
LABELS = {
    "01": "雪夜独立", "02": "云海山门", "03": "草原群骑", "04": "竹海晨雾",
    "05": "花枝侧影", "06": "荒原独骑", "07": "雨巷红灯", "08": "悬山宫阙",
    "09": "秋苑落叶", "10": "雾湖孤舟", "11": "崖畔群骑", "12": "古城长阶",
    "13": "苔石剑特写", "14": "林缘驻足", "15": "崖望山村", "16": "湖畔收束",
}
KIND = {"s": "单人", "g": "群像", "v": "大远景"}
TONE = {"cold": "冷蓝", "warm": "暖金", "clash": "冷暖撞"}


def load_font(size):
    for p in ("/System/Library/Fonts/PingFang.ttc",
              "/System/Library/Fonts/STHeiti Light.ttc",
              "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


F_BIG = load_font(20)
F_SM = load_font(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"video: {W}x{H} fps={fps:.3f} frames={total} dur={total/fps:.2f}s")

    def frame_at(t):
        idx = min(max(int(t * fps), 0), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        return Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) if ok else None

    starts, acc = [], 0.0
    for shot in SHOTS:
        starts.append(acc)
        acc += shot[1]
    print(f"镜头总时长 {acc:.1f}s / 成片 {total/fps:.2f}s / 共 {len(SHOTS)} 镜")

    # 图 1：全部镜头逐镜总表（按实际镜数排成近方形网格）
    cols = 4
    rows = (len(SHOTS) + cols - 1) // cols
    TW, GAP, LH = 210, 8, 46
    TH = int(H * TW / W)
    sheet = Image.new("RGB", (cols * (TW + GAP) + GAP,
                              rows * (TH + LH + GAP) + GAP), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for i, ((cid, dur, kind, tone, *_rest), st) in enumerate(zip(SHOTS, starts)):
        im = frame_at(st + dur / 2)
        if im is None:
            continue
        im = im.resize((TW, TH), Image.LANCZOS)
        x = (i % cols) * (TW + GAP) + GAP
        y = (i // cols) * (TH + LH + GAP) + GAP
        sheet.paste(im, (x, y))
        is_grp = kind == "g"
        bar = (150, 82, 30) if is_grp else (32, 36, 44)
        draw.rectangle([x, y + TH, x + TW, y + TH + LH], fill=bar)
        txt = (255, 236, 200) if is_grp else (235, 238, 245)
        draw.text((x + 6, y + TH + 3), f"{cid}  {KIND[kind]} · {TONE[tone]}",
                  font=F_BIG, fill=txt)
        draw.text((x + 6, y + TH + 25),
                  LABELS.get(cid, "") + ("  ★群像验证" if is_grp else ""),
                  font=F_SM, fill=(255, 214, 150) if is_grp else (160, 168, 182))
        if is_grp:
            draw.rectangle([x, y, x + TW - 1, y + TH - 1],
                           outline=(255, 170, 70), width=3)
    out_all = outdir / "抽帧_山河武侠梦_16镜逐镜核对.png"
    sheet.save(out_all)
    print("saved", out_all, sheet.size)

    # 图 2：群像镜专项（每镜首/中/尾 3 帧）
    group_ids = [s[0] for s in SHOTS if s[2] == "g"]
    if group_ids:
        GW, GGAP, GLH = 300, 10, 40
        GH = int(H * GW / W)
        grp = Image.new("RGB", (len(group_ids) * (GW + GGAP) + GGAP,
                                3 * (GH + GLH + GGAP) + GGAP), (18, 20, 24))
        gd = ImageDraw.Draw(grp)
        for col, gid in enumerate(group_ids):
            idx = [s[0] for s in SHOTS].index(gid)
            cid, dur = SHOTS[idx][0], SHOTS[idx][1]
            st = starts[idx]
            for row, frac in enumerate((0.2, 0.5, 0.8)):
                t = st + dur * frac
                im = frame_at(t)
                if im is None:
                    continue
                im = im.resize((GW, GH), Image.LANCZOS)
                x = col * (GW + GGAP) + GGAP
                y = row * (GH + GLH + GGAP) + GGAP
                grp.paste(im, (x, y))
                gd.rectangle([x, y + GH, x + GW, y + GH + GLH], fill=(150, 82, 30))
                gd.text((x + 8, y + GH + 8),
                        f"{cid} {LABELS.get(cid,'')}  {t:.1f}s  [{['首','中','尾'][row]}]",
                        font=F_BIG, fill=(255, 236, 200))
        out_grp = outdir / "抽帧_山河武侠梦_群像专项.png"
        grp.save(out_grp)
        print("saved", out_grp, grp.size, "群像镜:", group_ids)
    cap.release()


if __name__ == "__main__":
    main()
