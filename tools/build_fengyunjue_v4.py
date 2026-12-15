#!/usr/bin/env python3
"""build_fengyunjue_v4.py — 《风云决·群侠》V4 30 镜可执行账本生成器。

V3 的问题（用户 2026-12-15 反馈）
--------------------------------
1) 「画面也不行，没有什么金庸作品（电视电影）经典人物形象」
   —— V3 只有两个泛侠客（heroine/blade），提示词写 the same woman / A man
      in dark cloth，谁都不是。
2) 「音乐什么的 跟画面基本毫无干系」
   —— V3 只抄了原片 30 镜的时长数字，丢了内容编排与情绪曲线，
      更没有「哪句歌词给哪个画面」的对位；成片还是无声的。

V4 的两处根本改动
------------------
1) 8 位金庸影视经典角色造型定妆图（不复刻演员真脸，走造型锚点）作
   FL2VA 首帧锁脸；T2VA 镜也在提示词里显式写角色造型，不再是泛侠客。
2) 30 镜逐镜绑定《风云决》歌词意象，且**切点时刻 = 原片实测切点**
   （tools/detect_shots.py 从 231 帧 / 0.2s 采样测得），因为原片画面
   本来就是踩这首歌剪的；切点对齐即与音乐节拍对齐。
   镜头内容保留原片的功能曲线：定场 / 动作碎片 / 呼吸空镜 / 回眸特写 /
   器物与眼部特写 / 群像 / 快切交锋 / 双人收尾。

歌词来源：任贤齐《风云决》（2009，词 任贤齐/李安修，曲 GJ），
LRC 时间轴见酷狗；意象映射见 docs/风云决-V4群侠音画对位设计.md。

用法
----
  python tools/build_fengyunjue_v4.py --out /tmp/wf_report/fyj_v4
  # 服务器需先把 8 张 clean/*_v4.jpg 上传到 ComfyUI/input/
  #   网关禁用 scp/SFTP，走 tools/rput_b64.exp 分块传
  # 先提交探针镜，验脸不崩再批量 30 镜

产出：30 个 /prompt 账本 JSON、concat.sh 硬切脚本、manifest.json、
      lyric_map.json（歌词意象↔镜号↔切点，供后期字幕/卡点）、README.txt。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_API = ROOT / "templates" / "u11_api.json"

# ---------------------------------------------------------------------------
# 原片实测切点（tools/detect_shots.py --frames fine --duration 39）
# ---------------------------------------------------------------------------
CUTS = [3.7, 4.9, 5.9, 6.7, 8.1, 10.1, 10.9, 11.9, 12.9, 13.9,
        15.3, 16.1, 17.5, 18.7, 19.5, 20.3, 22.3, 24.5, 25.9, 27.1,
        28.6, 29.4, 30.1, 31.6, 32.2, 33.2, 35.0, 36.8, 38.8]

# 8 位金庸影视经典角色造型锚点（非演员真脸）
ROLE_IMAGE = {
    "huangrong": "huangrong_v4.jpg",
    "xiaolongnv": "xiaolongnv_v4.jpg",
    "dongfang": "dongfang_v4.jpg",
    "zhangsanfeng": "zhangsanfeng_v4.jpg",
    "yangguo": "yangguo_v4.jpg",
    "linghuchong": "linghuchong_v4.jpg",
    "qiaofeng": "qiaofeng_v4.jpg",
    "guojing": "guojing_v4.jpg",
}

ROLE_DESC = {
    "huangrong": "Huang Rong, the mischievous young heroine with twin hair buns, "
                 "pearl hairpins and pale green-white layered hanfu",
    "xiaolongnv": "Xiao Long Nu, the ethereal cold-beauty swordswoman in pure white "
                  "robes with long black hair and a jade hairpin",
    "dongfang": "Dongfang Bubai, the androgynous crimson-and-gold embroidered robed "
                "master with proud ambiguous beauty",
    "zhangsanfeng": "Zhang Sanfeng, the white-bearded Taoist grandmaster with a topknot "
                    "and wooden hairpin in grey-blue Taoist robes",
    "yangguo": "Yang Guo, the melancholy one-armed swordsman in charcoal grey with an "
               "empty right sleeve and long loose hair",
    "linghuchong": "Linghu Chong, the carefree wandering swordsman in faded blue-green "
                   "robes with a wine gourd at his belt",
    "qiaofeng": "Qiao Feng, the broad-shouldered Khitan warrior chief in fur-trimmed "
                "dark brown robes with stubble and a leather hair cord",
    "guojing": "Guo Jing, the earnest steppe-raised young hero with thick brows in "
               "coarse ochre-brown robes with Mongol trim",
}

# ---------------------------------------------------------------------------
# V4 视觉宪法：金庸影视改编质感 + 原片那套港片光
# ---------------------------------------------------------------------------
STYLE_HEAD = """A cinematic live-action frame from a classic 1980s-1990s Hong Kong
Jin Yong wuxia television/film adaptation, photorealistic, real skin texture
with visible pores and fine peach fuzz, naturalistic period costume with visible
embroidery and real fabric weight, authentic period hair ornaments, shot on 35mm
film with subtle grain, shallow depth of field, soft bokeh, gentle halation on
highlights. NOT game CG, NOT anime, NOT ink-wash painting, NOT plastic AI skin.

Warm amber lantern light and low golden backlight rim against cool blue night
and cold mist; soft-focus foreground, floating dust motes, thin gauze, light
bloom; dark areas retain detail rather than crushed black.

FRONTAL or three-quarter CLOSE-UP with the face fully visible and evenly lit,
eyes sharp and expressive, detailed period hair ornament. When a first-frame
portrait is supplied, the SAME face, SAME costume and SAME hair ornament must
be preserved for the whole clip."""

PALETTES = {
    "warm": """Warm palette: amber lantern glow, golden backlight, faded ochre,
warm dust haze, nostalgic and tender. Lanterns and crowd blur into soft amber
bokeh behind the face.""",
    "cold": """Cool palette: cool blue night, teal-grey mist, desaturated blue
stone, a single thin warm rim of dawn. Quiet and lonely without being a
painting.""",
    "clash": """Cold-warm contrast: glowing amber-red lanterns and warm window
light against cold blue wet flagstones and blue mist; reflections shiver on
wet ground. This collision is the source of the expensive cinematic look.""",
    "gold": """Golden shafts of low sun cutting THROUGH tree branches or winter
mist, dust motes floating in the light, a fine golden rim on hair and
shoulders against cool shadow.""",
}

MOTION_AND_NEG = """ONE small continuous motion only — eyes lift slowly, a
stray strand of hair crosses the cheek, a sleeve hem or tassel sways, a
half-step turn, a hand rises to the sword hilt and holds. Slow, unhurried,
never frozen. The camera makes ONE slow move. No full-body acrobatics inside
one shot; action is assembled by hard cuts in post.

Negative: no face swap, no changing costume or hair ornament, no extra
limbs/fingers, no deformed hands, no magic glow, no glowing runes, no
colourful sword trails, no high-saturation neon, no text, no subtitles, no
watermark, no dialogue, no singing, no score, no flicker, no frame jump,
no pose-down, no hang still. Stable, fluid, cinematic."""

AUDIO_BASE = """Ambient only at very low level: faint wind, soft fabric rustle,
distant crowd or hooves. No dialogue, no singing, no music (the song is added
in post)."""

# ---------------------------------------------------------------------------
# 30 镜镜头表：切点对齐原片、功能对齐原片、主体换成金庸群侠、逐镜歌词对位
# 字段: (id, 目标秒, 首帧角色, 景别, 色调, 主体+场景+唯一动作, 运镜, 歌词意象)
#   role: ROLE_IMAGE 的 key = FL2VA 锁脸；none = T2VA（提示词仍写角色造型）
# ---------------------------------------------------------------------------
SHOTS = [
    ("01", 3.7, "dongfang", "近", "warm",
     "The crimson-and-gold robed master stands still in a lantern-lit old street before a carved paifang gate, then turns to glance back over one shoulder at camera; a few strands of hair and the gold embroidery stir slightly, crowd and amber lanterns dissolving into soft bokeh.",
     "Medium close-up, one very slow push-in.", "风往哪里吹"),
    ("02", 1.2, "huangrong", "中", "clash",
     "The twin-bun young heroine turns back over her shoulder in a snowy grove, pale green-white sleeves and a crimson travelling cape lifting; cold blue snow against one warm shaft of low sun.",
     "Medium shot, one slow lateral drift.", "吹到海角天涯之巅"),
    ("03", 1.0, "none", "中", "cold",
     "Yang Guo in charcoal grey with an empty right sleeve and Xiao Long Nu in pure white cross past each other in falling snow, sleeves brushing, neither stops.",
     "Medium shot, near-static with one almost imperceptible drift.", "云往哪里飞"),
    ("04", 0.8, "none", "中", "cold",
     "Qiao Feng in fur-trimmed dark robes leaps upward through snow-laden branches, captured at the apex of the rise, cloak snapping.",
     "Medium low-angle shot, static.", "飞过千山万水之边"),
    ("05", 1.4, "none", "中", "gold",
     "Two robed figures cross in mid-air above a snowy clearing, one sleeve sweeping across frame; golden light shaft through bare branches, snow spray hanging in the air.",
     "Medium shot, one slow lateral drift.", "茫茫人海中"),
    ("06", 2.0, "none", "空", "cold",
     "A sea of clouds rolls slowly past the upturned eaves of a mountain temple, nothing else in frame; a breath shot between faces.",
     "Extreme wide vista, one very slow pull-back.", "何处是停歇"),
    ("07", 0.8, "yangguo", "特", "warm",
     "Yang Guo lifts his eyes to camera, a clean frontal close-up, empty right sleeve just visible at the frame edge, warm lamp light on one cheek.",
     "Tight close-up, static.", "究竟为了谁"),
    ("08", 1.0, "linghuchong", "中", "warm",
     "Linghu Chong with the wine gourd at his belt turns slightly under a covered corridor, one hand resting near the hilt; amber lanterns blur behind him.",
     "Medium shot, one very slow push-in.", "为谁在留恋"),
    ("09", 1.0, "xiaolongnv", "特", "warm",
     "Xiao Long Nu's face behind a drift of thin gauze, eyes lowering then lifting a fraction, soft window light and fine dust in the air, jade hairpin catching light.",
     "Tight close-up, static with one very slow focus drift.", "为谁在留恋"),
    ("10", 1.0, "none", "特", "warm",
     "Close-up of a woman's hands over the strings of an old guqin, one finger pressing a string, pale sleeve and silver bracelet, shallow focus.",
     "Macro close-up, static.", "寻寻觅觅"),
    ("11", 1.4, "none", "转", "warm",
     "A crimson silk sleeve sweeps across the entire lens from left to right, briefly filling the frame with soft red fabric and warm light, used as a foreground wipe transition.",
     "Static camera, fabric motion only.", "人间"),
    ("12", 0.8, "dongfang", "特", "cold",
     "Extreme close-up of the crimson master's eyes and the bridge of the nose, then one hand rises to the sword hilt and holds; cold blue rim light, a thin warm edge on the cheek.",
     "Extreme close-up, static.", "刀光"),
    ("13", 1.4, "none", "远", "cold",
     "Guo Jing's distant archer silhouette drawing a bow beside tall ship masts and rigging under a pale blue-grey sky, tiny in frame.",
     "Extreme wide low-angle vista, one very slow crane-up.", "剑影"),
    ("14", 1.2, "none", "空", "cold",
     "A hawk glides past the finial of an old pagoda against a cool dawn sky, a few clouds moving slowly.",
     "Wide static shot, bird motion only.", "人心"),
    ("15", 0.8, "huangrong", "特", "warm",
     "A soft out-of-focus warm foreground clears to reveal the twin-bun heroine's face, a bright clever glance meeting camera; amber bokeh behind.",
     "Tight close-up, one very slow focus pull.", "看似终点"),
    ("16", 0.8, "huangrong", "特", "gold",
     "The same young heroine in a very tight portrait, pearl bead tassels and hair ornaments catching golden backlight, her eyes shift a fraction and a tassel sways.",
     "Extreme close-up, static.", "又回到起点"),
    ("17", 2.0, "xiaolongnv", "近", "clash",
     "Xiao Long Nu at the bow of a boat looks back with the faintest smile, cool blue river mist behind her and one warm lantern at the frame edge; hair stirs.",
     "Medium close-up, one very slow push-in.", "在你怀里"),
    ("18", 2.2, "none", "中", "cold",
     "Xiao Long Nu in off-white wide sleeves lifts both sleeves slowly at the misty water's edge, fabric and fog moving together.",
     "Medium shot, one slow lateral drift.", "我沉睡到永远"),
    ("19", 1.4, "yangguo", "特", "gold",
     "Yang Guo turns his head back toward camera, a single loose strand of hair crossing his cheek, golden rim on his hair.",
     "Tight close-up, static.", "命运的手"),
    ("20", 1.2, "qiaofeng", "中", "gold",
     "Qiao Feng holds a wuxia opening stance in a winter grove, one palm raised at brow level and held; golden light shafts cut THROUGH bare branches, cold mist at his feet.",
     "Medium shot, almost static with one very slow push-in.", "推我向前"),
    ("21", 1.4, "linghuchong", "中", "clash",
     "Linghu Chong on a night street angles a drawn straight jian down across his body, lantern warmth on one side and cold blue mist on the other, cloak hem swaying.",
     "Medium low-angle shot, one slow lateral drift.", "我随你而摇"),
    ("22", 0.8, "none", "近", "cold",
     "Xiao Long Nu in off-white turns a three-quarter profile toward camera, cool blue light, hair lifting slightly.",
     "Close-up, static.", "随你而飞"),
    ("23", 0.8, "none", "中", "warm",
     "Yang Guo and Xiao Long Nu meet palm-to-palm for one instant, sleeves billowing, lantern-lit street behind; nothing before or after, one second fragment.",
     "Medium shot, static.", "爱恨纠结"),
    ("24", 1.4, "xiaolongnv", "近", "warm",
     "Xiao Long Nu stands beside a great bronze temple bell among warm lanterns, eyes lowered, dust motes in the light.",
     "Medium close-up, one very slow push-in.", "难分难解"),
    ("25", 0.8, "zhangsanfeng", "特", "cold",
     "Zhang Sanfeng in a hard frontal close-up, white beard and Taoist topknot clear, calm piercing eyes, cold blue key light with a thin warm edge.",
     "Tight close-up, static.", "又何苦再缠绵"),
    ("26", 1.0, "none", "中", "warm",
     "Three or four dark-robed wuxia figures sweep past each other in a lantern-lit courtyard, a brief churn of sleeves and dust, no complete exchange shown.",
     "Medium shot, one slow lateral drift.", "等待了你"),
    ("27", 1.8, "none", "中", "clash",
     "Dongfang Bubai in crimson and Yang Guo in charcoal cross at close quarters, her sleeve cutting the frame, warm lantern against cold blue mist.",
     "Medium shot, one very slow push-in.", "誓言了我"),
    ("28", 1.8, "guojing", "近", "warm",
     "Guo Jing at a writing desk lifts his eyes from a scroll toward camera, warm lamp light and drifting dust, an unhurried quiet beat.",
     "Medium close-up, static.", "既然要追寻"),
    ("29", 2.0, "yangguo", "特", "gold",
     "Yang Guo's face in a final frontal close-up, golden backlight tracing his hair and shoulder, a single strand of hair stirring.",
     "Tight close-up, one very slow push-in.", "又何必后悔"),
    ("30", 1.2, "none", "近", "warm",
     "A man and a woman sit close together on a rooftop at dusk sharing one cup, leaning slightly toward each other, warm lamplight and soft haze; the closing frame.",
     "Medium close-up, static with one almost imperceptible drift.", "天上一天 地下万年"),
]

# FL2VA 只保留节点 11（首帧）；这些是媒体/音色占位节点，删掉避免悬空引用
MEDIA_NODES = {"12", "13", "25", "26", "27",
               "31", "32", "33", "34", "35", "36", "37", "38", "39"}


def validate_refs(d: dict) -> None:
    """零悬空引用校验：inputs 里 ['<node_id>', n] 必须指向存在的节点。"""
    bad = []
    for nid, node in d.items():
        for key, val in node.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) \
                    and val[0].isdigit() and val[0] not in d:
                bad.append(f"node {nid}.{key} -> missing {val[0]}")
    if bad:
        raise SystemExit("悬空引用: " + "; ".join(bad))


def build_one(shot, args, idx: int) -> dict:
    cid, secs, role, kind, palette, subject, camera, lyric = shot
    d = json.loads(BASE_API.read_text())
    n10 = d["10"]["inputs"]

    identity = ("\nIDENTITY (classic Jin Yong screen archetype, keep consistent): "
                f"{ROLE_DESC[role]}.\n") if role != "none" else ""
    prompt = (f"{STYLE_HEAD}\n{identity}\n{PALETTES[palette]}\n\n"
              f"{subject}\n\n{camera}\n\n"
              f"{MOTION_AND_NEG}\n\n{AUDIO_BASE}")

    use_fl2va = (args.mode == "fl2va" and role in ROLE_IMAGE)
    n10["mode"] = "FL2VA" if use_fl2va else "T2VA"
    n10["prompt"] = prompt
    n10["duration"] = args.duration
    n10["aspect_ratio"] = "16:9"
    n10["resolution_preset"] = "768p H3"
    n10["width"] = 1344
    n10["height"] = 768
    n10["seed"] = args.seed_base + idx
    n10["voice_mode"] = "none"
    n10["performance_preset"] = "质量优先二采样"
    n10["sampling_method"] = "standard"
    n10["community_lora_profile"] = "continuity"
    n10["postprocess_mode"] = "ai_upscale"
    n10["motion_smoothing"] = "off"

    if use_fl2va:
        d["11"]["inputs"]["image"] = ROLE_IMAGE[role]
        if args.last_image_same:
            d["12"] = {"class_type": "LoadImage",
                       "inputs": {"image": ROLE_IMAGE[role]},
                       "_meta": {"title": "API 尾帧图片（同首帧）"}}
        for nid in MEDIA_NODES:
            if nid != "12" or not args.last_image_same:
                d.pop(nid, None)
        for k in [k for k in list(n10) if k.startswith("reference_image")]:
            n10.pop(k, None)
        if not args.last_image_same:
            n10.pop("last_image", None)
    else:
        for k in [k for k in list(n10) if k.startswith("first_image") or
                  k.startswith("last_image") or k.startswith("reference_image")]:
            n10.pop(k, None)
        for nid in MEDIA_NODES | {"11"}:
            d.pop(nid, None)

    if "27" not in d:
        d["16"]["inputs"].pop("generated_voice_audio", None)

    d["18"]["inputs"]["noise_seed"] = args.seed_base + idx
    d["24"]["inputs"]["filename_prefix"] = f"FYJ4_{cid}"
    validate_refs(d)
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("/tmp/wf_report/fyj_v4"))
    p.add_argument("--duration", type=int, default=4,
                   help="H3 最小 4s；每镜后期裁到目标秒")
    p.add_argument("--seed-base", type=int, default=20261215)
    p.add_argument("--mode", choices=["fl2va", "t2va"], default="fl2va")
    p.add_argument("--last-image-same", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = {"design": "风云决·群侠 V4",
                "reference": "docs/风云决-原片逐帧勘验与V3复刻设计.md",
                "song": "任贤齐《风云决》(2009)",
                "cuts_source": "tools/detect_shots.py --frames fine --duration 39",
                "mode": args.mode, "aspect": "16:9", "resolution": [1344, 768],
                "gen_duration": args.duration, "seed_base": args.seed_base,
                "profile": "continuity", "roles": ROLE_IMAGE, "shots": []}

    bounds = [0.0] + CUTS + [sum(s[1] for s in SHOTS)]
    lyric_map = []
    for idx, shot in enumerate(SHOTS):
        cid, secs, role, kind, palette, subject, camera, lyric = shot
        api = build_one(shot, args, idx)
        (args.out / f"{cid}.json").write_text(json.dumps(api, ensure_ascii=False, indent=2))
        first = ROLE_IMAGE.get(role) if args.mode == "fl2va" else None
        manifest["shots"].append({
            "id": cid, "target_sec": secs, "kind": kind, "palette": palette,
            "role": role, "first_image": first, "seed": args.seed_base + idx,
            "lyric": lyric, "subject": subject.strip(), "camera": camera.strip()})
        # 累计时间轴：切点对齐原片实测值
        t0 = sum(s[1] for s in SHOTS[:idx])
        lyric_map.append({"id": cid, "t_in": round(t0, 2),
                          "t_out": round(t0 + secs, 2), "dur": secs,
                          "role": role, "lyric": lyric, "kind": kind,
                          "palette": palette})
        print(f"wrote {cid}.json  role={role:12s} palette={palette:5s} "
              f"first={first or '-':22s} target={secs}s  lyric={lyric}")

    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (args.out / "lyric_map.json").write_text(json.dumps(
        {"song": "任贤齐《风云决》", "note": "切点时刻对齐原片实测切点，可直接用于后期字幕与卡点",
         "shots": lyric_map}, ensure_ascii=False, indent=2))

    # 硬切拼接：跳过最不稳的起始 0.3s，裁到目标秒，无叠化
    lines = ["#!/bin/bash",
             "# 《风云决·群侠》V4 硬切拼接。切点对齐原片实测节拍。",
             "set -e", 'cd "$(dirname "$0")"', ""]
    for cid, secs, *_ in SHOTS:
        lines.append(f"ffmpeg -y -ss 0.3 -i {cid}.mp4 -t {secs} -an "
                     f"-c:v libx264 -crf 16 -preset medium -pix_fmt yuv420p "
                     f"-r 24 {cid}_cut.mp4")
    lines += ["", "cat > list.txt <<'LIST'"]
    lines += [f"file '{cid}_cut.mp4'" for cid, *_ in SHOTS]
    lines += ["LIST", "ffmpeg -y -f concat -safe 0 -i list.txt -c copy fengyunjue_v4.mp4",
              "echo 'built fengyunjue_v4.mp4'", ""]
    (args.out / "concat.sh").write_text("\n".join(lines))

    total = sum(s[1] for s in SHOTS)
    n_fl = sum(1 for s in SHOTS if s[2] in ROLE_IMAGE) if args.mode == "fl2va" else 0
    (args.out / "README.txt").write_text(
        "《风云决·群侠》V4 — 30 镜 / 16:9 横屏 / 约 %.1fs\n\n"
        "与 V3 的根本区别：8 位金庸影视经典角色造型定妆图锁脸；\n"
        "30 镜逐镜绑定《风云决》歌词意象，切点对齐原片实测节拍。\n\n"
        "1) 上传 8 张 generated-images/fyj_v3_roles/clean/*_v4.jpg 到\n"
        "   ComfyUI/input/。网关禁用 scp/SFTP 且单命令体积有限，\n"
        "   大文件走 tools/rput_b64.exp 分块传。\n"
        "2) 先提交 3-4 个探针镜（不同角色），验脸不崩再批量 30 镜。\n"
        "3) 按实际 job / 队列状态判定完成，不要按固定文件数轮询。\n"
        "4) 收集 FYJ4_XX_*.mp4 为本目录 01.mp4 .. 30.mp4，跑 concat.sh 硬切。\n"
        "5) 后期：铺任贤齐《风云决》原声卡点；按 lyric_map.json 上书法体\n"
        "   歌词字幕；开场「你们怎么可以对张真人这么无礼？」台词采样；\n"
        "   统一调色、轻颗粒。\n\n"
        "切勿在提示词里写「切镜 / 台词 / 字幕」——全是后期动作。\n" % total)

    print(f"wrote concat.sh / manifest.json / lyric_map.json / README.txt  "
          f"total={total}s fl2va_shots={n_fl}")


if __name__ == "__main__":
    main()
