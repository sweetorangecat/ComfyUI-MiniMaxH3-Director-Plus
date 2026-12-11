#!/usr/bin/env python3
"""Generate a hard-cut shot sequence for the Longmen Inn wuxia clip.

Design principle (validated against New Dragon Gate Inn editing grammar and
short-video wuxia hits): DO NOT ask the model to "cut" inside one prompt.
Instead generate each 0.8-1.5s fragment as an INDEPENDENT T2VA clip, then
hard-cut them together in post. Each fragment draws exactly one instant, so
diffusion error never accumulates and the audience's montage fills in the
causality the model cannot render.

Usage:
  python tools/build_longmen_cuts.py --out /tmp/wf_report/longmen_cuts
  # then submit each *.json to /prompt, collect the mp4s, run concat.sh
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_API = ROOT / "templates" / "u11_api.json"

# Shared skin. Reused verbatim across every fragment so cuts never swap
# faces / costumes / lighting. Only [ACTION] and [CAMERA] change.
STYLE = """1990s Hong Kong wuxia cinema, Shaw Brothers grain, Kodak 2383 film LUT,
35mm film grain, faded ochre and dust-grey palette, high-contrast hard
side-light, shallow depth of field, matte fabrics, photoreal live action.

Inside a lone desert inn: rammed-earth walls, a faded wine banner, rough
timber beams, long wooden benches, clay wine jars, swaying red lanterns,
a shaft of amber window light cutting through floating dust, sand blowing
in horizontally through the open door.

A lone swordsman: lean, carved bamboo conical hat pulled low, black face
veil showing only the eyes, matte black narrow-sleeved robe, leather
bracers, a long slightly curved dao with a tasselled sheath. One opponent
only, a grey-robed swordsman across the table. Their costumes, weapons,
builds and effect colours never swap; no extra figures."""

NEGATIVE = """No face swap, no costume or weapon swap, no extra limbs, no
grappling, no teleporting, no causeless explosions, no flicker or frame
jumps. Stable fluid motion, consistent faces, unified lighting, clean
stereo, no electrical crackle."""

AUDIO = """Low desert wind, a creaking door, one distant metallic blade ring,
the soft crack of splitting wood, a single low xun flute note, no dialogue,
no score."""

# Each cut: (id, seconds, action, camera, seed_suffix)
# Slow cuts on the build-up, fast cuts on the burst. ~8.1s total, 8 hard cuts.
CUTS = [
    ("05a", 1.0, "One single instant: a thumb presses onto the dao guard, knuckles whitening; nothing else moves.",
     "Extreme close-up on the hand and guard, camera holds completely static.", 0),
    ("05b", 0.8, "One single instant: the swordsman's eyes lift beneath the low conical hat brim; nothing else moves.",
     "Extreme close-up on the eyes, camera holds completely static.", 1),
    ("05c", 0.8, "One single instant: the dao leaves its sheath by one inch, a thin line of cold light appears; nothing else moves.",
     "Close-up on the blade and sheath mouth, camera holds completely static.", 2),
    ("05d", 1.2, "One single instant: a ribbon of sand-gold blade light sweeps across the frame; nothing else moves.",
     "Medium shot, camera holds completely static, slow motion on drifting sand.", 3),
    ("05e", 0.8, "One single instant: a pale cold sword glare rises to meet it; nothing else moves.",
     "Medium shot, camera holds completely static, slow motion on drifting sand.", 4),
    ("05f", 1.5, "One single suspended instant: the sand-gold blade light meets the pale cold sword glare in the amber light shaft, both forces hang still, dust motes frozen in the light. This is the hero frame.",
     "Low-angle medium-close shot, one very slow dolly-in on the suspended light.", 5),
    ("05g", 0.8, "One single instant: the wine banner splits and drops, a clay jar tips, dust and wood splinters hang mid-air; nothing else moves.",
     "Close-up on the environment debris, camera holds completely static.", 6),
    ("05h", 1.2, "One single instant: dust settles, the dao is already back in its sheath, the hand still rests on the guard; nothing else moves.",
     "Medium shot, camera holds completely static.", 7),
]


def build_one(cut, base_duration: int, seed_base: int) -> dict:
    cid, _suggested, action, camera, suffix = cut
    d = json.loads(BASE_API.read_text())
    n10 = d["10"]["inputs"]

    prompt = f"{STYLE}\n\n{action}\n\n{camera}\n\n{AUDIO}\n\n{NEGATIVE}"

    n10["mode"] = "T2VA"
    n10["prompt"] = prompt
    n10["duration"] = base_duration
    n10["width"] = 1344
    n10["height"] = 768
    n10["aspect_ratio"] = "16:9"
    n10["seed"] = seed_base + suffix
    n10["voice_mode"] = "none"
    n10["performance_preset"] = "质量优先二采样"
    n10["sampling_method"] = "standard"
    n10["community_lora_profile"] = "combat"
    n10["postprocess_mode"] = "ai_upscale"
    n10["motion_smoothing"] = "off"

    for k in [k for k in list(n10) if k.startswith("first_image") or
              k.startswith("last_image") or k.startswith("reference_image")]:
        n10.pop(k, None)

    for nid in {"11", "12", "13", "25", "26", "27",
                "31", "32", "33", "34", "35", "36", "37", "38", "39"}:
        d.pop(nid, None)
    d["16"]["inputs"].pop("generated_voice_audio", None)

    d["18"]["inputs"]["noise_seed"] = seed_base + suffix
    d["24"]["inputs"]["filename_prefix"] = f"Longmen_{cid}"
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("/tmp/wf_report/longmen_cuts"))
    p.add_argument("--duration", type=int, default=4,
                   help="H3 minimum is 4s; each cut is trimmed in post to 0.8-1.5s")
    p.add_argument("--seed-base", type=int, default=8850)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    order = []
    for cut in CUTS:
        cid, suggested, _action, _camera, _s = cut
        api = build_one(cut, args.duration, args.seed_base)
        (args.out / f"{cid}.json").write_text(
            json.dumps(api, ensure_ascii=False, indent=2))
        order.append((cid, suggested))
        print(f"wrote {cid}.json  target={suggested}s  seed={args.seed_base + cut[4]}")

    # Hard-cut concat. Each source is trimmed to its intended length, then
    # concatenated WITHOUT transitions (dissolves expose AI frame drift).
    lines = ["#!/bin/bash", "# Hard-cut concat for Longmen Fengshadu shot 05.",
             "# Each H3 clip is >=4s; we trim it to a 0.8-1.5s window (the",
             "# single instant it draws) so cuts land at the fast rhythm.",
             "set -e", "cd \"$(dirname \"$0\")\"", ""]
    trim = {cid: secs for cid, secs in order}
    for cid, secs in order:
        # Skip the first 0.5s: diffusion opening frames are the least stable.
        # Adjust per cut by eye in the editor if a better instant sits later.
        lines.append(
            f"ffmpeg -y -ss 0.5 -i {cid}.mp4 -t {trim[cid]} -an -c:v libx264 -crf 16 "
            f"-preset medium -pix_fmt yuv420p -r 24 {cid}_cut.mp4")
    lines.append("")
    lines.append("cat > list.txt <<'LIST'")
    for cid, _secs in order:
        lines.append(f"file '{cid}_cut.mp4'")
    lines.append("LIST")
    lines.append("ffmpeg -y -f concat -safe 0 -i list.txt -c copy fengshadu_05_hardcut.mp4")
    lines.append("echo 'built fengshadu_05_hardcut.mp4'")
    (args.out / "concat.sh").write_text("\n".join(lines) + "\n")
    print("wrote concat.sh")

    (args.out / "README.txt").write_text(
        "Submit each *.json to ComfyUI /prompt in order (or all at once).\n"
        "Collect each Longmen_05X.mp4 into this directory, then run concat.sh.\n"
        "Cuts are hard; do NOT add dissolves or fades.\n"
        "Line up the cut rhythm to the drums/xun of the guqin track in your editor.\n")


if __name__ == "__main__":
    main()
