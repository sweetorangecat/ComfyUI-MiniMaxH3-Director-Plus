#!/usr/bin/env python3
"""5s 短探针：验证 R3 修复（双 PurgeVRAM + 音频非分块 + output1 路由）全链路出片。

与 fast_768p 同权重/同画布/同参考/同解码接法，仅 length=124（5s）、1 窗口。
约 15 分钟跑完采样+解码+出片，用来在投入 2.5h 全片前排掉接线/维度错误。
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


plan_tool = load("probe_plan", "v9_longfilm_r2v_plan.py")
wf_tool = load("probe_wf", "v9_longfilm_build_workflow.py")
prof = load("probe_prof", "v9_longfilm_lowvram_profiles.py")

# 最小 5s 故事：124 帧（17*7+5），2 卡 4 拍，帧范围都在 0-124 内
story = {
    "schema_version": "probe-5s",
    "title_zh": "5s 接线探针", "title_en": "5s wiring probe",
    "mode": "REF2VA", "voice_mode": "reference", "fps": 24,
    "total_frames": 124,
    "global_setting": ("Rain-lashed mountain gate at night, two paper lanterns, "
                       "wet stone stairway. Fighter A on frame left with a nicked dao, "
                       "fighter B on frame right. Cinematic wuxia, cold teal grade."),
    "overall_soundscape": "Heavy rain on stone, distant thunder, steel ring, cloth rustle.",
    "non_diegetic_music": "Low sustained erhu drone, sparse percussion.",
    "cards": [
        {"id": "P1", "start_frame": 0, "end_frame": 62,
         "opening_state": "A mid-cut", "ending_state": "B blocks",
         "camera": "medium close, slight handheld",
         "soundscape": "rain and steel scrape",
         "beats": [
             {"start_frame": 0, "end_frame": 34,
              "action": "A's nicked dao sweeps horizontally at B's ribs; B slams his left forearm into the blade path, edge scraping the bracer, rain beads and one spark off the steel."},
             {"start_frame": 34, "end_frame": 62,
              "action": "B drives his left shoulder into A's chest; A folds back half a step, boot skidding on the wet stone, lantern light swinging."},
         ]},
        {"id": "P2", "start_frame": 62, "end_frame": 124,
         "opening_state": "B owns close range", "ending_state": "A recovers guard",
         "camera": "tight close, push in",
         "soundscape": "breath and rain",
         "beats": [
             {"start_frame": 62, "end_frame": 96,
              "action": "B presses forward inside one forearm's reach, short elbow toward A's jaw; A ducks under it, water flicking off his sleeve."},
             {"start_frame": 96, "end_frame": 124,
              "action": "A resets his guard, nicked dao raised between them, both men breathing hard, rain sheeting off the lanterns behind."},
         ]},
    ],
}

story_path = ROOT / "output" / "v9_probe5s_story.json"
story_path.parent.mkdir(parents=True, exist_ok=True)
story_path.write_text(json.dumps(story, ensure_ascii=False, indent=2), encoding="utf-8")

plan = plan_tool.build_plan(story_path, len(prof.REF_IMAGES), len(prof.REF_AUDIOS),
                            context_length=362, overlap=39)
assert plan["length"] == 124, plan["length"]
assert len(plan["windows"]) == 1, plan["windows"]

wf, prompts = wf_tool.build_workflow(
    plan, story, prof.REF_IMAGES, prof.REF_AUDIOS,
    steps=8, seed=12061, prefix="FYJ9LF61_PROBE5S",
    width=1344, height=768, tiled_decode=True,
    unet=prof.UNET_FAST8, clip_model=wf_tool.CLIP)

problems = wf_tool.validate_workflow(wf, plan, prompts, prof.REF_IMAGES, prof.REF_AUDIOS)
assert not problems, problems

out = ROOT / "output" / "v9_probe5s_workflow.json"
out.write_text(json.dumps(wf, ensure_ascii=False, indent=2), encoding="utf-8")
print("PROBE_BUILD PASS nodes=%d windows=%d length=%d unet=%s" %
      (len(wf), len(plan["windows"]), plan["length"], wf["1"]["inputs"]["unet_name"]))
print("  video decode:", wf["305"]["class_type"], "audio decode:", wf["306"]["class_type"])
print("  purge309 anything:", wf["309"]["inputs"]["anything"],
      "purge310 anything:", wf["310"]["inputs"]["anything"])
print("  OUT", out)