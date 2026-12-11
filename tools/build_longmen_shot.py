#!/usr/bin/env python3
"""Build a clean T2VA single-shot API for the Longmen Inn wuxia validation clip.

Starts from templates/u11_api.json (an FL2VA example graph), then:
  * switches node 10 to T2VA with the cinematic wuxia prompt
  * removes every media link + the now-orphan LoadImage/LoadAudio nodes
    (ComfyUI executes upstream loaders even when T2VA ignores the inputs,
     and the placeholder files do not exist on the render server)
  * sets combat LoRA profile + quality_two_stage preset
"""
import json
from pathlib import Path

ROOT = Path("/Users/daweibamao/AI-Project/ComfyUI-MiniMaxH3-Director-Plus")
SRC = ROOT / "templates" / "u11_api.json"
OUT = Path("/tmp/wf_report/u11_longmen_api.json")

# Shot 05f — the "suspended clash" highlight frame. One instant, one action.
PROMPT = """1990s Hong Kong wuxia cinema, Shaw Brothers grain, Kodak 2383 film LUT,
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
builds and effect colours never swap; no extra figures.

One single suspended instant: a ribbon of sand-gold blade light meets a
pale cold sword glare in the amber light shaft, the two forces hang still
for one beat, dust motes and sand grains drift frozen in the light. No
grappling, no repeated strikes, no punches or kicks, no one is moving.

Low-angle medium shot, camera holds completely static, slow motion on the
drifting sand grains, a single very slow dolly-in on the suspended light.

Warm ochre key light from one side, rim light outlining the hat brim and
shoulders, shadow detail kept in the timber, sand-gold only where the
blades meet.

The wine banner splits and drops, a clay jar tips, dust and wood splinters
hang mid-air along the blade path. Materials, direction, spread and residue
all clear; no random explosions.

Low desert wind, a creaking door, one distant metallic blade ring, the soft
crack of splitting wood, a single low xun flute note, no dialogue, no score.

No face swap, no costume or weapon swap, no extra limbs, no grappling, no
teleporting, no causeless explosions, no flicker or frame jumps. Stable
fluid motion, consistent faces, unified lighting, clean stereo, no
electrical crackle."""

d = json.loads(SRC.read_text())
n10 = d["10"]["inputs"]

# --- core T2VA settings ---
n10["mode"] = "T2VA"
n10["prompt"] = PROMPT
n10["duration"] = 8
n10["width"] = 1344
n10["height"] = 768
n10["aspect_ratio"] = "16:9"
n10["seed"] = 8856
n10["voice_mode"] = "none"
n10["performance_preset"] = "质量优先二采样"
n10["sampling_method"] = "standard"
n10["community_lora_profile"] = "combat"
n10["postprocess_mode"] = "ai_upscale"
n10["motion_smoothing"] = "off"

# --- strip every media reference from node 10 ---
MEDIA_KEYS = [k for k in list(n10) if k.startswith("first_image") or
              k.startswith("last_image") or k.startswith("reference_image")]
for k in MEDIA_KEYS:
    n10.pop(k, None)

# --- drop orphan LoadImage / LoadAudio nodes + Fish voice bridge ---
# 27 (FishVoiceBridge) depends on LoadAudio 13; Guide 16 has an optional
# generated_voice_audio link to 27 -> remove that link too.
ORPHANS = {"11", "12", "13", "25", "26", "27",
           "31", "32", "33", "34", "35", "36", "37", "38", "39"}
for nid in ORPHANS:
    d.pop(nid, None)
d["16"]["inputs"].pop("generated_voice_audio", None)

# --- output naming ---
d["24"]["inputs"]["filename_prefix"] = "Longmen_Fengshadu"
d["18"]["inputs"]["noise_seed"] = 8856

OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2))
print("wrote", OUT)
print("nodes:", len(d))
print("node10 media keys remaining:", [k for k in n10 if "image" in k or k.startswith("voice_reference")])
print("mode/preset/profile/duration/seed:",
      n10["mode"], n10["performance_preset"],
      n10["community_lora_profile"], n10["duration"], n10["seed"])
