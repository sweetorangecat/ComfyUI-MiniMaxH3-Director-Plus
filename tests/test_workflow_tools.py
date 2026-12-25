import json
import copy
import re
from argparse import Namespace
from pathlib import Path

import pytest

from tools.build_u11_workflow import (
    build_workflow,
    _disable_legacy_acceleration_switches,
    _prune_legacy_bypass_nodes,
    _upgrade_subgraphs,
    upgrade_additional_lora_chain,
)
from tools.validate_workflow import WorkflowError, validate_workflow


def test_existing_additional_lora_precedes_both_acceleration_models():
    path = next(Path("examples").glob("U11-*.json"))
    workflow = json.loads(path.read_text(encoding="utf-8"))
    nodes = workflow["nodes"]
    lora = next(n for n in nodes if n["id"] == 2678)
    acceleration = next(n for n in nodes if n["type"] == "MiniMaxH3AccelerationRouter")
    model_router = next(n for n in nodes if n["type"] == "MiniMaxH3ModelRouter")
    model_inputs = {(link[3], link[4]): (link[1], link[2]) for link in workflow["links"] if link[5] == "MODEL"}
    assert model_inputs[(lora["id"], 0)] == (model_router["id"], 0)
    assert model_inputs[(acceleration["id"], 0)] == (lora["id"], 0)
    settings = next(n for n in nodes if n["id"] == 1512)
    slots = {item["name"]: index for index, item in enumerate(settings["inputs"])}
    assert model_inputs[(1512, slots["model"])] == (acceleration["id"], 0)
    assert model_inputs[(1512, slots["second_model"])] == (acceleration["id"], 3)


def test_additional_lora_upgrade_preserves_user_settings_and_is_idempotent():
    workflow = json.loads(next(Path("examples").glob("U11-*.json")).read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in workflow["nodes"]}
    lora = nodes[2678]
    acceleration = next(n for n in nodes.values() if n["type"] == "MiniMaxH3AccelerationRouter")
    router = next(n for n in nodes.values() if n["type"] == "MiniMaxH3ModelRouter")
    # Recreate the old optional-loader position independently of the example.
    for link in workflow["links"]:
        if link[5] != "MODEL":
            continue
        if link[3:5] == [2678, 0]:
            link[1:3] = [acceleration["id"], 0]
        elif link[3:5] == [acceleration["id"], 0]:
            link[1:3] = [router["id"], 0]
        elif link[3:5] == [1512, 14]:
            link[1:3] = [2678, 0]
    lora["properties"]["stack_data"] = [{"on": True, "lora": "user-choice.safetensors", "str": 0.35}]
    snapshots = {key: copy.deepcopy(lora[key]) for key in ("id", "type", "title", "properties", "widgets_values")}
    director = copy.deepcopy(nodes[2693])
    clip_links = [copy.deepcopy(link) for link in workflow["links"] if link[5] == "CLIP"]

    assert upgrade_additional_lora_chain(workflow)
    assert all(lora[key] == value for key, value in snapshots.items())
    assert nodes[2693] == director
    assert [link for link in workflow["links"] if link[5] == "CLIP"] == clip_links
    upgraded = copy.deepcopy(workflow)
    assert upgrade_additional_lora_chain(workflow) is False
    assert workflow == upgraded
    for link in workflow["links"]:
        assert nodes[link[3]]["inputs"][link[4]]["link"] == link[0]
        assert link[0] in nodes[link[1]]["outputs"][link[2]]["links"]


def test_upgrading_legacy_samplers_connects_the_conditioning_video_vae():
    path = next(Path('examples').glob('U11-*.json'))
    workflow = json.loads(path.read_text(encoding='utf-8'))
    graph = next(g for g in workflow['definitions']['subgraphs']
                 if any(n.get('id') == 2584 for n in g['nodes']))
    removed = set()
    for node in graph['nodes']:
        if node.get('type') == 'MiniMaxH3TwoStageSampler':
            node['type'] = 'SamplerCustomAdvanced'
            removed.update(i['link'] for i in node['inputs'] if i['name'] == 'video_vae')
            node['inputs'] = [i for i in node['inputs'] if i['name'] != 'video_vae']
    graph['links'] = [link for link in graph['links'] if link['id'] not in removed]
    _upgrade_subgraphs(workflow)
    for node_id in (2591, 2668):
        node = next(n for n in graph['nodes'] if n['id'] == node_id)
        vae = next(i for i in node['inputs'] if i['name'] == 'video_vae')
        link = next(link for link in graph['links'] if link['id'] == vae['link'])
        assert (link['origin_id'], link['target_id'], link['target_slot']) == (2584, node_id, 7)


def test_checked_in_u11_example_preserves_native_seed_control_widget_alignment():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "U11-MiniMaxH3-导演台Plus-中文增强版-AutoDL混合底模版-清晰度增强版.json"
    )
    workflow = json.loads(path.read_text(encoding="utf-8"))
    director = next(node for node in workflow["nodes"] if node.get("id") == 2693)
    values = director["widgets_values"]
    named = director["widgets_values_named"]

    assert values[9] == named["seed"] == 0
    assert values[10] == named["control_after_generate"] == "fixed"
    assert values[11:14] == [
        named["voice_mode"],
        named["fish_model_path"],
        named["ref_image_size"],
    ] == ["h3_reference", "s2-pro-w4a16 (auto download)", "match"]
    assert len(values) == 45
    assert values[41] == named["face_refine_mode"] == "off"
    assert values[42:] == [
        named["sampling_method"],
        named["community_lora_profile"],
        named["vosr2_profile"],
    ] == ["standard", "off", "legacy"]
    assert values[38:41] == ["off", "auto", "auto"]
    assert named["motion_smoothing"] == values[38]
    assert named["audio_loudness"] == values[39]
    assert named["voice_gender"] == values[40]


def test_validator_rejects_overlapping_visible_nodes():
    workflow = {
        "nodes": [
            {"id": 1, "type": "A", "pos": [0, 0], "size": [200, 100], "mode": 0},
            {"id": 2, "type": "B", "pos": [100, 50], "size": [200, 100], "mode": 0},
        ],
        "links": [],
        "groups": [],
    }
    with pytest.raises(WorkflowError, match="重叠"):
        validate_workflow(workflow)


def test_legacy_acceleration_switches_do_not_control_dead_subgraph_nodes():
    subgraph = {
        "nodes": [
            {"id": 1, "type": "EasyCache", "inputs": [{"name": "model", "link": None}]},
            {"id": 2, "type": "DaSiWa_NodeStatusSwitch", "inputs": [
                {"name": "enabled", "link": None},
                {"name": "target_01", "link": 11},
            ]},
        ],
        "links": [{"id": 11, "origin_id": 1, "origin_slot": 0, "target_id": 2, "target_slot": 1, "type": "*"}],
    }

    _disable_legacy_acceleration_switches(subgraph)

    switch = next(node for node in subgraph["nodes"] if node["id"] == 2)
    assert switch["inputs"][1]["link"] is None
    assert subgraph["links"] == []


def test_legacy_bypass_nodes_are_collapsed_to_native_model_image_and_fps_sources():
    subgraph = {
        "outputs": [
            {"name": "IMAGE", "type": "IMAGE", "linkIds": [17]},
            {"name": "FLOAT", "type": "FLOAT", "linkIds": [21]},
        ],
        "nodes": [
            {"id": 1, "type": "UNETLoader", "inputs": [], "outputs": []},
            {"id": 2, "type": "EasyCache", "inputs": [], "outputs": []},
            {"id": 3, "type": "MiniMaxH3MemoryEfficientSageAttentionPatch", "inputs": [], "outputs": []},
            {"id": 4, "type": "PathchSageAttentionKJ", "inputs": [], "outputs": []},
            {"id": 5, "type": "ModelPatchTorchSettings", "inputs": [], "outputs": []},
            {"id": 10, "type": "ComfySwitchNode", "inputs": [], "outputs": []},
            {"id": 11, "type": "FrameInterpolationModelLoader", "inputs": [], "outputs": []},
            {"id": 12, "type": "FrameInterpolate", "inputs": [], "outputs": []},
            {"id": 13, "type": "DaSiWa_TorchResize", "inputs": [], "outputs": []},
            {"id": 14, "type": "ImageUpscaleWithModel", "inputs": [], "outputs": []},
            {"id": 15, "type": "DaSiWa_RTX_UpscalerRefiner", "inputs": [], "outputs": []},
            {"id": 16, "type": "DaSiWa_Watermark", "inputs": [], "outputs": []},
            {"id": 20, "type": "PrimitiveFloat", "inputs": [], "outputs": []},
            {"id": 21, "type": "ComfyMathExpression", "inputs": [], "outputs": []},
            {"id": 30, "type": "DaSiWa_NodeStatusSwitch", "inputs": [], "outputs": []},
        ],
        "links": [
            [1, 1, 0, 2, 0, "MODEL"],
            [2, 2, 0, 3, 0, "MODEL"],
            [3, 3, 0, 4, 0, "MODEL"],
            [4, 4, 0, 5, 0, "MODEL"],
            [10, 10, 0, 12, 1, "IMAGE"],
            [11, 11, 0, 12, 0, "MODEL"],
            [12, 12, 0, 13, 0, "IMAGE"],
            [13, 13, 0, 14, 1, "IMAGE"],
            [14, 14, 0, 15, 0, "IMAGE"],
            [15, 15, 0, 16, 0, "IMAGE"],
            [17, 16, 0, -20, 0, "IMAGE"],
            [20, 20, 0, 21, 0, "FLOAT"],
            [21, 21, 0, -20, 1, "FLOAT"],
        ],
    }

    _prune_legacy_bypass_nodes(subgraph)

    remaining_types = {node["type"] for node in subgraph["nodes"]}
    assert remaining_types == {"UNETLoader", "ModelPatchTorchSettings", "ComfySwitchNode", "PrimitiveFloat"}
    links = [list(link) for link in subgraph["links"]]
    assert [4, 1, 0, 5, 0, "MODEL"] in links
    assert [17, 10, 0, -20, 0, "IMAGE"] in links
    assert [21, 20, 0, -20, 1, "FLOAT"] in links


def test_validator_rejects_read_only_subgraph_display_name():
    workflow = {
        "nodes": [],
        "links": [],
        "groups": [],
        "definitions": {
            "subgraphs": [
                {
                    "id": "settings-subgraph",
                    "inputs": [
                        {
                            "id": "generated-audio",
                            "name": "generated_voice_audio",
                            "type": "AUDIO",
                            "linkIds": [],
                            "displayName": "Fish generated dialogue",
                        }
                    ],
                    "outputs": [],
                    "nodes": [],
                    "links": [],
                }
            ]
        },
    }

    with pytest.raises(WorkflowError, match="displayName"):
        validate_workflow(workflow)


def test_built_workflow_has_three_primary_sections():
    source = {
        "last_node_id": 10,
        "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    titles = {node.get("title") for node in built["nodes"]}
    assert {"快速设置 / API 入参", "导演与素材区", "预览与输出"} <= titles
    assert built["extra"]["u11_director_plus"]["version"] == "1.3"


def test_built_workflow_has_single_director_output_and_frame_export_toggles():
    source = {
        "last_node_id": 10, "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ], "links": [], "groups": [], "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    assert sum(node["type"] == "MiniMaxH3DirectorPlus" for node in built["nodes"]) == 1
    outputs = [node for node in built["nodes"] if node["type"] == "MiniMaxH3StreamingVideoCombine"]
    assert len(outputs) == 1
    output = outputs[0]
    values = output["widgets_values"]
    assert len(values) >= 16
    assert values[14] is False  # save_first_frame
    assert values[15] is False  # save_last_frame


def test_built_workflow_uses_three_column_bounds_without_overlap_and_no_reference_branding():
    source = {
        "last_node_id": 10, "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 1480, "type": "Label (rgthree)", "title": "旧参考标签", "pos": [0, 0], "size": [300, 35], "mode": 0, "inputs": [], "outputs": []},
        ], "links": [], "groups": [], "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    groups = {group["id"]: group for group in built["groups"]}
    assert {"u11-header", "u11-settings", "u11-director", "u11-output", "u11-assets"} <= groups.keys()
    assert groups["u11-settings"]["bounding"][0] < groups["u11-director"]["bounding"][0]
    assert groups["u11-director"]["bounding"][0] < groups["u11-output"]["bounding"][0]
    serialized = json.dumps(built, ensure_ascii=False)
    assert "U19" not in serialized
    assert "MiniMax H3 导演台 · 中文界面" in serialized
    validate_workflow(built)


def test_director_and_output_groups_contain_nodes_with_horizontal_gutter():
    source = {
        "last_node_id": 10, "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ], "links": [], "groups": [], "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    groups = {group["id"]: group for group in built["groups"]}

    def bounds(node):
        x, y = node["pos"]
        width, height = node["size"]
        return x, y, x + width, y + height

    director = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3DirectorPlus")
    output = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3StreamingVideoCombine")
    for node, group_id in ((director, "u11-director"), (output, "u11-output")):
        left, top, right, bottom = bounds(node)
        group_left, group_top, group_width, group_height = groups[group_id]["bounding"]
        group_right = group_left + group_width
        group_bottom = group_top + group_height
        assert group_left + 24 <= left
        assert right <= group_right - 24
        assert group_top + 24 <= top
        assert bottom <= group_bottom - 24

    assert groups["u11-output"]["bounding"][0] - (
        groups["u11-director"]["bounding"][0] + groups["u11-director"]["bounding"][2]
    ) >= 40


def test_built_workflow_hides_duplicate_markdown_notes_with_comfyui_hidden_mode():
    source = {
        "last_node_id": 1777, "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 1777, "type": "MarkdownNote", "title": "旧说明", "pos": [0, 0], "size": [300, 100], "mode": 0, "inputs": [], "outputs": [], "widgets_values": ["old"]},
        ],
        "links": [], "groups": [], "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    duplicate = next(node for node in built["nodes"] if node["id"] == 1777)
    assert duplicate["mode"] == 4


def test_built_workflow_describes_only_the_trained_two_stage_route():
    source = {
        "last_node_id": 10,
        "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }

    built = build_workflow(source)
    notes = "\n".join(
        str(node.get("widgets_values", [""])[0])
        for node in built["nodes"]
        if node.get("type") == "MarkdownNote"
    )
    assert "智能画质（自动适配）" in notes
    assert "1080p FHD / 2K QHD / 4K UHD" in notes
    assert "docs/U11清晰度增强版交付说明.md" in notes
    assert "LTX 二段超分" not in notes


def test_visual_workflow_embeds_media_uploads_in_director():
    source = {
        "last_node_id": 10,
        "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    director = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3DirectorPlus")
    input_names = {item["name"] for item in director["inputs"]}
    assert "first_image_file" in input_names
    assert "voice_reference_audio_file" in input_names
    assert "voice_reference_audio_2_file" in input_names
    assert "voice_reference_audio_3_file" in input_names
    assert "reference_image_9_file" in input_names
    assert not any(node["type"] in {"LoadImage", "LoadAudio"} for node in built["nodes"])


def test_built_workflow_routes_fish_dialogue_to_output_override():
    source = {
        "last_node_id": 10,
        "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    fish = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3FishVoiceBridge")
    output = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3StreamingVideoCombine")
    override_slot = next(index for index, item in enumerate(output["inputs"]) if item["name"] == "audio_override")

    assert any(link[1:6] == [fish["id"], 0, output["id"], override_slot, "AUDIO"] for link in built["links"])


def test_built_workflow_keeps_duration_and_resolution_widgets():
    source = {
        "last_node_id": 10,
        "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    director = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3DirectorPlus")
    input_names = {item["name"] for item in director["inputs"]}
    assert {"width", "height"} <= input_names
    assert director["widgets_values"][:5] == ["FL2VA", "", 5, 1344, 768]
    assert director["widgets_values"][14:17] == ["智能画质（自动适配）", "video_sr", "HIGH"]
    assert director["widgets_values"][38:] == ["off", "auto", "auto", "off", "standard", "off", "legacy"]


def test_built_settings_removes_legacy_resolution_calculator():
    source = {
        "last_node_id": 10,
        "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "settings-subgraph", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": [{
            "id": "settings-subgraph",
            "inputs": [],
            "outputs": [],
            "nodes": [{"id": 2531, "type": "DaSiWa_ResolutionScaleCalculator", "inputs": [], "outputs": []}],
            "links": [],
        }]},
    }

    built = build_workflow(source)
    subgraph = built["definitions"]["subgraphs"][0]

    assert not any(node["type"] == "DaSiWa_ResolutionScaleCalculator" for node in subgraph["nodes"])


def test_api_template_has_clean_output_prefix_and_all_reference_slots():
    from tools.build_u11_workflow import build_api_template

    prompt = build_api_template()
    controller = prompt["10"]["inputs"]
    titles = {node.get("_meta", {}).get("title") for node in prompt.values()}
    assert all(f"API 参考图{index}" in titles for index in range(1, 10))
    assert all(f"API 音色参考音频{index}" in titles for index in range(1, 4))
    assert prompt["24"]["inputs"]["filename_prefix"] == "DirectorPlus"
    assert "reference_image_9" in controller
    assert controller["motion_smoothing"] == "off"
    assert controller["audio_loudness"] == "auto"
    assert controller["voice_gender"] == "auto"


def test_generated_director_appends_safe_output_defaults_without_shifting_timeline():
    source = {
        "last_node_id": 3,
        "last_link_id": 0,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }

    director = next(
        node for node in build_workflow(source)["nodes"]
        if node["type"] == "MiniMaxH3DirectorPlus"
    )

    assert director["widgets_values"][18] == '{"version":1,"items":[]}'
    assert director["widgets_values"][38:] == ["off", "auto", "auto", "off", "standard", "off", "legacy"]


def test_api_template_scopes_low_vram_policy_around_sampling():
    from tools.build_u11_workflow import build_api_template

    sampler = build_api_template()["21"]

    assert sampler["class_type"] == "MiniMaxH3TwoStageSampler"
    assert sampler["inputs"]["guide"] == ["10", 0]
    assert sampler["inputs"]["second_model"] == ["15", 3]
    assert sampler["inputs"]["video_vae"] == ["4", 0]


def test_api_template_wires_matched_scheduler_and_second_model_automatically():
    from tools.build_u11_workflow import build_api_template

    prompt = build_api_template()
    scheduler = prompt["20"]
    sampler = prompt["21"]

    assert scheduler["class_type"] == "MiniMaxH3SchedulerRouter"
    assert scheduler["inputs"] == {
        "model": ["15", 0],
        "steps": ["28", 0],
        "guide": ["10", 0],
    }
    assert sampler["inputs"]["sigmas"] == ["20", 0]
    assert sampler["inputs"]["second_model"] == ["15", 3]


def test_subgraph_upgrade_replaces_scheduler_and_wires_second_model():
    subgraph = {
        "id": "settings",
        "inputs": [
            {"id": "guide", "name": "guide", "type": "MINIMAX_H3_DIRECTOR_PLUS_GUIDE", "linkIds": [11]},
            {"id": "model", "name": "model", "type": "MODEL", "linkIds": [12]},
            {"id": "steps", "name": "steps", "type": "INT", "linkIds": [13]},
        ],
        "outputs": [],
        "nodes": [
            {
                "id": 100,
                "type": "BasicScheduler",
                "inputs": [
                    {"name": "model", "type": "MODEL", "link": 12},
                    {"name": "scheduler", "type": "COMBO", "link": None},
                    {"name": "steps", "type": "INT", "link": 13},
                ],
                "outputs": [{"name": "SIGMAS", "type": "SIGMAS", "links": [14]}],
            },
            {
                "id": 101,
                "type": "SamplerCustomAdvanced",
                "inputs": [
                    {"name": "noise", "type": "NOISE", "link": None},
                    {"name": "guider", "type": "GUIDER", "link": None},
                    {"name": "sampler", "type": "SAMPLER", "link": None},
                    {"name": "sigmas", "type": "SIGMAS", "link": 14},
                    {"name": "latent_image", "type": "LATENT", "link": None},
                ],
                "outputs": [],
            },
        ],
        "links": [
            {"id": 12, "origin_id": -10, "origin_slot": 1, "target_id": 100, "target_slot": 0, "type": "MODEL"},
            {"id": 13, "origin_id": -10, "origin_slot": 2, "target_id": 100, "target_slot": 2, "type": "INT"},
            {"id": 14, "origin_id": 100, "origin_slot": 0, "target_id": 101, "target_slot": 3, "type": "SIGMAS"},
        ],
    }
    workflow = {"definitions": {"subgraphs": [subgraph]}}

    _upgrade_subgraphs(workflow)

    scheduler = next(node for node in subgraph["nodes"] if node["id"] == 100)
    sampler = next(node for node in subgraph["nodes"] if node["id"] == 101)
    second_slot = next(index for index, item in enumerate(subgraph["inputs"]) if item["name"] == "second_model")
    links = [
        (link["origin_id"], link["origin_slot"], link["target_id"], link["target_slot"], link["type"])
        for link in subgraph["links"]
    ]

    assert scheduler["type"] == "MiniMaxH3SchedulerRouter"
    assert [item["name"] for item in scheduler["inputs"]] == ["model", "steps", "guide"]
    assert sampler["type"] == "MiniMaxH3TwoStageSampler"
    assert [item["name"] for item in sampler["inputs"]][-2:] == ["guide", "second_model"]
    assert (-10, second_slot, 101, 6, "MODEL") in links
    assert (-10, 0, 100, 2, "MINIMAX_H3_DIRECTOR_PLUS_GUIDE") in links
    assert not any(item["name"] == "video_vae" for item in sampler["inputs"])


def test_builder_routes_color_guard_through_streaming_output():
    source = {
        "last_node_id": 3,
        "last_link_id": 21,
        "nodes": [
            {
                "id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0],
                "size": [300, 300], "mode": 0, "inputs": [],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [21]}],
            },
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {
                "id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0],
                "size": [300, 300], "mode": 0,
                "inputs": [{"name": "images", "type": "IMAGE", "link": 21}], "outputs": [],
            },
        ],
        "links": [[21, 1, 0, 3, 0, "IMAGE"]],
        "groups": [],
        "definitions": {"subgraphs": []},
    }

    built = build_workflow(source)
    director = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3DirectorPlus")
    guard = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3ColorGuard")
    output = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3StreamingVideoCombine")

    assert any(link[1:5] == [guard["id"], 0, output["id"], 0] for link in built["links"])
    assert any(link[1:5] == [director["id"], 0, output["id"], 1] for link in built["links"])


def test_builder_preserves_audio_and_frame_rate_slots_when_upgrading_output():
    source = {
        "last_node_id": 3,
        "last_link_id": 12,
        "nodes": [
            {
                "id": 1,
                "type": "Settings",
                "title": "Settings",
                "pos": [0, 0],
                "size": [300, 300],
                "mode": 0,
                "inputs": [],
                "outputs": [
                    {"name": "CLIP", "type": "CLIP", "links": []},
                    {"name": "IMAGE", "type": "IMAGE", "links": [10]},
                    {"name": "FLOAT", "type": "FLOAT", "links": [11]},
                    {"name": "AUDIO", "type": "AUDIO", "links": [12]},
                ],
            },
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {
                "id": 3,
                "type": "DaSiWa_EnhancedVideoCombine",
                "title": "",
                "pos": [1250, 0],
                "size": [300, 300],
                "mode": 0,
                "inputs": [
                    {"name": "images", "type": "IMAGE", "link": 10},
                    {"name": "audio", "type": "AUDIO", "link": 12},
                    {"name": "frame_rate", "type": "FLOAT", "link": 11},
                ],
                "outputs": [],
            },
        ],
        "links": [
            [10, 1, 1, 3, 0, "IMAGE"],
            [11, 1, 2, 3, 2, "FLOAT"],
            [12, 1, 3, 3, 1, "AUDIO"],
        ],
        "groups": [],
        "definitions": {"subgraphs": []},
    }

    built = build_workflow(source)
    output = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3StreamingVideoCombine")
    slots = {item["name"]: index for index, item in enumerate(output["inputs"])}

    assert slots["audio"] > slots["frame_rate"]
    assert any(link[1:5] == [1, 3, output["id"], slots["audio"]] and link[5] == "AUDIO" for link in built["links"])
    assert any(link[1:5] == [1, 2, output["id"], slots["frame_rate"]] and link[5] == "FLOAT" for link in built["links"])


def test_builder_removes_old_resolution_links_and_model_directory_prefixes():
    source = {
        "last_node_id": 10,
        "last_link_id": 22,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": [
                {"name": f"out{index}", "type": "INT" if index in {4, 5} else "ANY", "links": []}
                for index in range(8)
            ], "widgets_values": ["minimax/minimax_h3_fl2va_pruned_int8_convrot.safetensors"]},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [[21, 1, 4, 2, 0, "INT"], [22, 1, 5, 2, 1, "INT"]],
        "groups": [],
        "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    director = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3DirectorPlus")
    assert director["inputs"][0]["link"] is None
    assert director["inputs"][1]["link"] is None
    serialized = str(built)
    assert "minimax/minimax_h3" not in serialized
    assert "MiniMaxH3/" not in serialized


def test_builder_preserves_hybrid_base_model_directory_prefix():
    source = {
        "last_node_id": 10,
        "last_link_id": 22,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": [
                {"name": f"out{index}", "type": "INT" if index in {4, 5} else "ANY", "links": []}
                for index in range(8)
            ], "widgets_values": ["minimax/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"]},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [[21, 1, 4, 2, 0, "INT"], [22, 1, 5, 2, 1, "INT"]],
        "groups": [],
        "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    assert "minimax/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors" in str(built)


def test_builder_connects_fish_bridge_through_settings_to_all_guides():
    subgraph = {
        "id": "settings-subgraph",
        "inputs": [{"id": "guide-input", "name": "guide", "type": "MINIMAX_H3_DIRECTOR_GUIDE", "linkIds": [31]}],
        "outputs": [],
        "nodes": [
            {
                "id": 100,
                "type": "MiniMaxH3DirectorGuide",
                "inputs": [
                    {"name": "clip", "type": "CLIP", "link": None},
                    {"name": "vae", "type": "VAE", "link": None},
                    {"name": "guide", "type": "MINIMAX_H3_DIRECTOR_GUIDE", "link": 31},
                    {"name": "audio_vae", "type": "VAE", "link": None},
                ],
                "outputs": [],
            },
            {
                "id": 101,
                "type": "MiniMaxH3DirectorGuide",
                "inputs": [
                    {"name": "clip", "type": "CLIP", "link": None},
                    {"name": "vae", "type": "VAE", "link": None},
                    {"name": "guide", "type": "MINIMAX_H3_DIRECTOR_GUIDE", "link": None},
                    {"name": "audio_vae", "type": "VAE", "link": None},
                ],
                "outputs": [],
            },
        ],
        "links": [{"id": 31, "origin_id": -10, "origin_slot": 0, "target_id": 100, "target_slot": 2, "type": "MINIMAX_H3_DIRECTOR_GUIDE"}],
    }
    source = {
        "last_node_id": 101,
        "last_link_id": 31,
        "nodes": [
            {"id": 1, "type": "settings-subgraph", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [{"name": "guide", "type": "MINIMAX_H3_DIRECTOR_GUIDE", "link": None}], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": [subgraph]},
    }

    built = build_workflow(source)
    director = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3DirectorPlus")
    bridge = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3FishVoiceBridge")
    settings = next(node for node in built["nodes"] if node.get("title") == "Settings")
    generated_slot = next(index for index, item in enumerate(settings["inputs"]) if item["name"] == "generated_voice_audio")

    assert any(link[1:5] == [director["id"], 5, bridge["id"], 1] for link in built["links"])
    assert any(link[1:5] == [bridge["id"], 0, settings["id"], generated_slot] for link in built["links"])

    upgraded = built["definitions"]["subgraphs"][0]
    exposed_slot = next(index for index, item in enumerate(upgraded["inputs"]) if item["name"] == "generated_voice_audio")
    targets = {(link["target_id"], link["target_slot"]) for link in upgraded["links"] if link["origin_id"] == -10 and link["origin_slot"] == exposed_slot}
    assert targets == {(100, 4), (101, 4)}
    upgraded_guides = [node for node in upgraded["nodes"] if node["type"] == "MiniMaxH3DirectorPlusGuide"]
    assert all(node["inputs"][4]["link"] is not None for node in upgraded_guides)


def test_workflow_removes_manual_postprocessing_switches_and_keeps_automatic_acceleration():
    source = {
        "last_node_id": 10,
        "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [{"name": "enabled_2", "type": "BOOLEAN", "link": None}], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }

    built = build_workflow(source)
    performance = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3PerformancePreset")
    acceleration = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3AccelerationRouter")
    settings = next(node for node in built["nodes"] if node.get("title") == "Settings")
    input_names = {item["name"] for item in settings["inputs"]}
    assert {"enabled", "enabled_1", "enabled_2"}.isdisjoint(input_names)
    assert any(link[1:5] == [acceleration["id"], 2, performance["id"], 1] for link in built["links"])
    acceleration_note = next(node for node in built["nodes"] if node.get("title") == "加速与后处理说明")
    assert "智能画质（自动适配）" in acceleration_note["widgets_values"][0]


def test_built_settings_uses_h3_sampler_router_for_fast_mode():
    source = {
        "last_node_id": 10,
        "last_link_id": 20,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [], "groups": [], "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    # Minimal source has no embedded Settings subgraph; API template still uses
    # the backend-aware sampler router.
    from tools.build_u11_workflow import build_api_template
    assert build_api_template()["19"]["class_type"] == "MiniMaxH3SamplerRouter"


def test_api_template_streams_final_target_into_output_node():
    from tools.build_u11_workflow import build_api_template

    output = build_api_template()["24"]

    assert output["class_type"] == "MiniMaxH3StreamingVideoCombine"
    assert output["inputs"]["images"] == ["29", 0]
    assert output["inputs"]["guide"] == ["10", 0]
    assert output["inputs"]["quality"] == 20


def test_builder_keeps_visible_stream_output_quality_at_20_for_other_routes():
    source = {
        "last_node_id": 3,
        "last_link_id": 0,
        "nodes": [
            {"id": 1, "type": "Settings", "title": "Settings", "pos": [0, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {
                "id": 3,
                "type": "DaSiWa_EnhancedVideoCombine",
                "title": "",
                "pos": [1250, 0],
                "size": [300, 300],
                "mode": 0,
                "inputs": [],
                "outputs": [],
                "widgets_values": [24.0, "Auto", "Auto", "Auto", 20],
            },
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }

    built = build_workflow(source)
    output = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3StreamingVideoCombine")

    assert output["widgets_values"][1:5] == ["H.264", "MP4", "Auto", 20]


def test_api_template_uses_safe_video_vae_decode():
    from tools.build_u11_workflow import build_api_template

    assert build_api_template()["22"]["class_type"] == "MiniMaxH3SafeVAEDecode"


def test_builder_replaces_video_vae_decode_with_safe_decoder():
    source = {
        "last_node_id": 3,
        "last_link_id": 0,
        "nodes": [
            {"id": 1, "type": "VAEDecode", "title": "视频解码", "pos": [0, 0], "size": [230, 60], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": []},
    }
    built = build_workflow(source)
    decoder = next(node for node in built["nodes"] if node["id"] == 1)
    assert decoder["type"] == "MiniMaxH3SafeVAEDecode"


def test_builder_makes_director_the_only_resolution_and_seed_control_surface():
    subgraph_inputs = [
        {"id": "fps", "name": "value_3", "type": "FLOAT", "linkIds": [101]},
        {"id": "resolution", "name": "resolution_preset", "type": "COMBO", "linkIds": [102]},
        {"id": "aspect", "name": "aspect_preset_when_not_image", "type": "COMBO", "linkIds": [103]},
        {"id": "swap", "name": "swap_aspect_when_not_image", "type": "BOOLEAN", "linkIds": [104]},
        {"id": "seed", "name": "noise_seed", "type": "INT", "linkIds": [105]},
        {"id": "guide", "name": "guide", "type": "MINIMAX_H3_DIRECTOR_GUIDE", "linkIds": [106]},
    ]
    subgraph = {
        "id": "settings-subgraph",
        "inputs": subgraph_inputs,
        "outputs": [],
        "nodes": [
            {
                "id": 100,
                "type": "RandomNoise",
                "inputs": [{"name": "noise_seed", "type": "INT", "link": 105}],
                "outputs": [{"name": "NOISE", "type": "NOISE", "links": None}],
                "widgets_values": [1, "randomize"],
            }
        ],
        "links": [
            {"id": 101, "origin_id": -10, "origin_slot": 0, "target_id": 100, "target_slot": 0, "type": "FLOAT"},
            {"id": 102, "origin_id": -10, "origin_slot": 1, "target_id": 100, "target_slot": 0, "type": "COMBO"},
            {"id": 103, "origin_id": -10, "origin_slot": 2, "target_id": 100, "target_slot": 0, "type": "COMBO"},
            {"id": 104, "origin_id": -10, "origin_slot": 3, "target_id": 100, "target_slot": 0, "type": "BOOLEAN"},
            {"id": 105, "origin_id": -10, "origin_slot": 4, "target_id": 100, "target_slot": 0, "type": "INT"},
        ],
    }
    settings_inputs = [
        {"name": item["name"], "type": item["type"], "link": None}
        for item in subgraph_inputs
        if item["name"] != "noise_seed"
    ]
    source = {
        "last_node_id": 100,
        "last_link_id": 106,
        "nodes": [
            {
                "id": 1,
                "type": "settings-subgraph",
                "title": "Settings",
                "pos": [0, 0],
                "size": [300, 300],
                "mode": 0,
                "inputs": settings_inputs,
                "outputs": [],
                "widgets_values": [24, "0.65 MP - Balanced", "3:4 - Photo", False, 99, "guide-value"],
            },
            {"id": 2, "type": "MiniMaxH3Director", "title": "", "pos": [400, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1250, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
        ],
        "links": [],
        "groups": [],
        "definitions": {"subgraphs": [subgraph]},
    }

    built = build_workflow(source)
    director = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3DirectorPlus")
    settings = next(node for node in built["nodes"] if node.get("title") == "Settings")
    upgraded = built["definitions"]["subgraphs"][0]
    removed = {"resolution_preset", "aspect_preset_when_not_image", "swap_aspect_when_not_image"}

    assert removed.isdisjoint(item["name"] for item in settings["inputs"])
    assert removed.isdisjoint(item["name"] for item in upgraded["inputs"])
    assert [item["name"] for item in upgraded["inputs"]][:3] == ["value_3", "noise_seed", "guide"]
    assert settings["widgets_values"] == [24, 99, "guide-value"]

    seed_output = next(index for index, item in enumerate(director["outputs"]) if item["name"] == "噪音种子")
    noise_input = next(index for index, item in enumerate(settings["inputs"]) if item["name"] == "noise_seed")
    assert any(link[1:5] == [director["id"], seed_output, settings["id"], noise_input] for link in built["links"])


def test_builder_forces_mp4_h264_output_for_u11():
    source = {
        "last_node_id": 3,
        "last_link_id": 0,
        "nodes": [
            {"id": 1, "type": "MiniMaxH3DirectorPlus", "title": "", "pos": [0, 0], "size": [800, 500], "mode": 0, "inputs": [], "outputs": []},
            {"id": 2, "type": "Settings", "title": "Settings", "pos": [0, 600], "size": [300, 300], "mode": 0, "inputs": [], "outputs": []},
            {"id": 3, "type": "DaSiWa_EnhancedVideoCombine", "title": "", "pos": [1000, 0], "size": [300, 300], "mode": 0, "inputs": [], "outputs": [], "widgets_values": [24, "Auto", "Auto", "Auto", 20, "Standard", False, True, "video/%date:hhmmss%", True, False, False, False, "Auto", "192k", False, False, ""]},
        ],
        "links": [], "groups": [], "definitions": {"subgraphs": []},
    }

    built = build_workflow(source)
    output = next(node for node in built["nodes"] if node["type"] == "MiniMaxH3StreamingVideoCombine")
    assert output["widgets_values"][1:3] == ["H.264", "MP4"]


def _v8_ledger_module():
    from tools import v8_build_ledger
    return v8_build_ledger


def _v8_first_shot():
    ledger = _v8_ledger_module()
    shots = json.loads(ledger.SHOTS.read_text(encoding="utf-8"))["shots"]
    args = Namespace(seed_base=11000, prefix="TEST")
    return ledger, shots[0], ledger.build_one(shots[0], args), args, shots


def test_v8_ledger_contract_accepts_real_shots():
    ledger, _, _, args, shots = _v8_first_shot()
    seen = {}
    problems = []
    for shot in shots:
        problems.extend(ledger.validate_shot_contract(shot, ledger.build_one(shot, args), seen))
    assert problems == []
    assert len(seen) == len(shots)


def test_v8_ledger_contract_catches_picture_number_mismatch():
    ledger, shot, graph, _, _ = _v8_first_shot()
    broken = dict(shot)
    broken["h3_prompt"] = shot["h3_prompt"].replace("<Picture 1>", "<Picture 7>")
    problems = ledger.validate_shot_contract(broken, graph, {})
    assert any("提示词 <Picture N> 编号" in item for item in problems)


def test_v8_ledger_contract_catches_endpoint_residue_and_duplicate_seed():
    ledger, shot, graph, _, _ = _v8_first_shot()
    graph["10"]["inputs"]["first_image"] = ["11", 0]
    seed = graph["10"]["inputs"]["seed"]
    problems = ledger.validate_shot_contract(shot, graph, {seed: "99"})
    assert any("首尾帧端点" in item for item in problems)
    assert any("重复" in item for item in problems)


def test_v8_ledger_contract_catches_disconnected_reference_slot():
    ledger, shot, graph, _, _ = _v8_first_shot()
    graph[ledger.REF_NODES[1]]["inputs"]["image"] = "wrong.jpg"
    problems = ledger.validate_shot_contract(shot, graph, {})
    assert any("未指向" in item for item in problems)


def _v8_2_module():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "tools" / "v8_2_build_ref2va.py"
    spec = importlib.util.spec_from_file_location("v8_2_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v8_2_camera_and_action_tables_cover_every_shot_without_static_fallback():
    module = _v8_2_module()
    shots = json.loads(module.SRC.read_text(encoding="utf-8"))["shots"]
    ids = {shot["id"] for shot in shots}
    assert len(shots) == 30
    assert set(module.CAM) == ids
    assert set(module.CORE_OVERRIDE) == ids
    # 逐镜运镜不得退回 V8 的 "The camera holds a static shot." fallback
    assert len(set(module.CAM.values())) == len(shots)
    for sid, line in module.CAM.items():
        assert line.startswith("The camera "), sid
        assert "static shot" not in line.lower(), sid
        assert "amplitude" in line or "jolts" in line or "sways" in line, sid


def test_v8_2_prompts_embed_unique_per_shot_camera_and_action():
    module = _v8_2_module()
    shots = json.loads(module.SRC.read_text(encoding="utf-8"))["shots"]
    for shot in shots:
        prompt = module.build_prompt(shot)
        dd = prompt.split("detailed_description:")[-1]
        assert module.CAM[shot["id"]] in dd, shot["id"]
        assert module.CORE_OVERRIDE[shot["id"]].rstrip(". ") in dd, shot["id"]
        assert "static shot" not in dd.lower(), shot["id"]


def test_v8_legacy_compiler_warns_instead_of_silently_falling_back_to_static():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "tools" / "v8_build_ref2va.py"
    spec = importlib.util.spec_from_file_location("v8_legacy_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shots = json.loads(module.OUT.read_text(encoding="utf-8"))["shots"]
    with pytest.warns(RuntimeWarning, match="运镜回落静态"):
        prompt = module.build_prompt(shots[0], module.pics_for(shots[0]))
    # 告警只做诊断，不改变生成行为，V8 基线仍可复现
    assert "The camera holds a static shot." in prompt


# ---------------------------------------------------------------- V9 第2集
def _v9_ep2_shots():
    return json.loads((Path("templates") / "fengyunjue_v9_ep2_40s_shots.json").read_text(
        encoding="utf-8"))


def test_v9_ep2_shots_contract_and_mechanism_mix():
    data = _v9_ep2_shots()
    shots = data["shots"]
    assert data["check_passed"] and data["shot_count"] == 30
    assert abs(sum(s["dur"] for s in shots) - 40.0) < 1e-6
    assert sum(1 for s in shots if s["h3_mode"] == "ref2va") == 18
    assert sum(1 for s in shots if s["h3_mode"] == "t2va") == 12
    assert len({s["flow"]["seed"] for s in shots}) == 30
    # 39 镜已由 FYJ9F 同 seed A/B/C 探针收敛为 B 版几何约束（不再复用贴胸姿态法）
    s39 = next(s for s in shots if s["id"] == "39")
    assert "forearm's reach" in s39["action"] and "tight close shot" in s39["action"]
    assert "never rising above his own shoulder" not in s39["action"]
    for s in shots:
        refs = s["flow"]["reference_images"]
        used = {int(m) for m in re.findall(r"<Picture\s+(\d+)>", s["h3_prompt"])}
        assert used == set(range(1, len(refs) + 1)), s["id"]
        assert s["flow"]["seed"] == 12000 + int(s["id"])
        dd = _v9_dd(s)
        for banned in ("large amplitude", "handheld", "negative:", "cinematic",
                       "lantern bokeh", "paper lantern"):
            assert banned not in dd.lower(), (s["id"], banned)
        assert re.search(r"one single|once|one clean movement|one slow breath|in the first "
                         r"moment|in the first half|at the same moment|stands still|sits "
                         r"motionless|one compact|one short single-handed|"
                         r"one short forward jab|holds still", s["action"], re.I), \
            s["id"]


def _v9_dd(shot):
    p = shot["h3_prompt"]
    return p.split("detailed_description:")[-1].split("overall_soundscape:")[0] \
        if "detailed_description:" in p else p.split("integrated_multimodal_description:")[-1]


def test_v9_ep2_t2va_empty_shots_declare_no_person():
    data = _v9_ep2_shots()
    for s in data["shots"]:
        if s["h3_mode"] == "t2va" and s["id"] not in {"31", "44", "59"}:
            assert "no person, no face and no figure" in s["action"], s["id"]
        if s["h3_mode"] == "ref2va":
            assert re.search(r"turn or spin|neither turning|neither of them turns",
                             s["action"]), s["id"]


def test_v9_ep2_titles_config_aligns_with_script():
    cfg = json.loads((Path("templates") / "fengyunjue_v9_ep2_titles_config.json").read_text(
        encoding="utf-8"))
    script = json.loads((Path("templates") / "fengyunjue_v9_120s_script.json").read_text(
        encoding="utf-8"))
    shots = {s["id"]: s for s in script["shots"] if s["episode"] == 2}
    assert len(cfg["subtitles"]) == 30 and len(cfg["cards"]) == 3
    for sub in cfg["subtitles"]:
        s = shots[sub["id"]]
        assert sub["text"] == s["subtitle"]
        assert abs(sub["t0"] - (s["t_in"] - 40.0)) < 1e-6
    assert "第八个人，是你" not in [c["text"] for c in cfg["cards"]]
    end = next(c for c in cfg["cards"] if c["role"] == "ending_hook")
    assert end["id"] == "60" and "不在八人之中" in end["text"]
    assert "下一秒，红幕就要掀开" in end["text"]  # V9.1 集尾钩子升级
    rel = json.loads((Path("templates") / "fengyunjue_v9_1_release.json").read_text(
        encoding="utf-8"))
    assert {c["text"] for c in cfg["cards"]} == {
        c["text"] for c in rel["cards"] if c["id"] in shots}
    assert len(cfg["suspense"]) == 4
    assert {x["text"] for x in cfg["suspense"]} == {
        x["text"] for x in rel["suspense"] if x["id"] in shots}
    assert not ({c["id"] for c in cfg["cards"]} &
                {x["id"] for x in cfg["suspense"]})  # 同区不并存


def test_v9_ep2_ledger_contract_covers_both_modes():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "tools" / "v9_build_ledger.py"
    spec = importlib.util.spec_from_file_location("v9_ledger_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    data = _v9_ep2_shots()
    seen = {}
    for s in data["shots"]:
        graph = m.build_one(s)
        assert not m.validate_shot_contract(s, graph, seen), s["id"]
        n10 = graph["10"]["inputs"]
        assert n10["seed"] == graph["18"]["inputs"]["noise_seed"]
        if s["h3_mode"] == "t2va":
            assert n10["mode"] == "T2VA" and "31" not in graph
        else:
            assert n10["mode"] == "REF2VA" and "31" in graph


# ---------------------------------------------------------------- V9 第3集
def _v9_ep3_shots():
    return json.loads((Path("templates") / "fengyunjue_v9_ep3_40s_shots.json").read_text(
        encoding="utf-8"))


def test_v9_ep3_shots_contract_and_mechanism_mix():
    data = _v9_ep3_shots()
    shots = data["shots"]
    assert data["check_passed"] and data["shot_count"] == 30
    assert abs(sum(s["dur"] for s in shots) - 40.0) < 1e-6
    assert sum(1 for s in shots if s["h3_mode"] == "ref2va") == 19
    assert sum(1 for s in shots if s["h3_mode"] == "t2va") == 11
    assert len({s["flow"]["seed"] for s in shots}) == 30
    ep2 = {s["flow"]["seed"] for s in _v9_ep2_shots()["shots"]}
    assert not ({s["flow"]["seed"] for s in shots} & ep2)  # 与第2集 seed 不撞
    for s in shots:
        refs = s["flow"]["reference_images"]
        used = {int(m) for m in re.findall(r"<Picture\s+(\d+)>", s["h3_prompt"])}
        assert used == set(range(1, len(refs) + 1)), s["id"]
        assert s["flow"]["seed"] == 12000 + int(s["id"])
        dd = _v9_dd(s)
        for banned in ("large amplitude", "handheld", "negative:", "cinematic",
                       "lantern bokeh", "paper lantern"):
            assert banned not in dd.lower(), (s["id"], banned)
        assert re.search(r"one single|once|one clean movement|one slow breath|in the first "
                         r"moment|in the first half|at the same moment|stands still|sits "
                         r"motionless|one compact|one short single-handed|"
                         r"one short forward jab|holds still", s["action"], re.I), \
            s["id"]


def test_v9_ep3_t2va_empty_shots_declare_no_person():
    for s in _v9_ep3_shots()["shots"]:
        if s["h3_mode"] == "t2va" and s["id"] not in {"84", "85"}:
            assert "no person, no face and no figure" in s["action"], s["id"]
        if s["h3_mode"] == "t2va" and s["id"] in {"84", "85"}:
            assert "no close face and no front-facing portrait" in s["action"], s["id"]
        if s["h3_mode"] == "ref2va":
            assert re.search(r"turn or spin|neither turning|neither of them turns",
                             s["action"]), s["id"]
    # 63 不得复用 39 已复发的贴胸姿态法，改用几何约束
    s63 = next(s for s in _v9_ep3_shots()["shots"] if s["id"] == "63")
    assert "forearm's reach" in s63["action"] and "tight close shot" in s63["action"]


def test_v9_ep3_titles_config_aligns_with_script():
    cfg = json.loads((Path("templates") / "fengyunjue_v9_ep3_titles_config.json").read_text(
        encoding="utf-8"))
    script = json.loads((Path("templates") / "fengyunjue_v9_120s_script.json").read_text(
        encoding="utf-8"))
    shots = {s["id"]: s for s in script["shots"] if s["episode"] == 3}
    assert len(cfg["subtitles"]) == 30 and len(cfg["cards"]) == 2
    assert len(cfg["nameplates"]) == 5 and len(cfg["suspense"]) == 4
    for sub in cfg["subtitles"]:
        s = shots[sub["id"]]
        assert sub["text"] == s["subtitle"]
        assert abs(sub["t0"] - (s["t_in"] - 80.0)) < 1e-6
    hook = next(c for c in cfg["cards"] if c["role"] == "episode_hook")
    end = next(c for c in cfg["cards"] if c["role"] == "ending_hook")
    assert hook["id"] == "61" and hook["text"] == "不是来赴约的" and hook["t0"] == 0.0
    assert end["id"] == "90" and end["text"] == "第九个人，是你\n这张帖，是你发的"
    assert "第八个人，是你" not in [c["text"] for c in cfg["cards"]]
    rel = json.loads((Path("templates") / "fengyunjue_v9_1_release.json").read_text(
        encoding="utf-8"))
    assert {c["text"] for c in cfg["cards"]} == {
        c["text"] for c in rel["cards"] if c["id"] in shots}
    assert {x["text"] for x in cfg["suspense"]} == {
        x["text"] for x in rel["suspense"] if x["id"] in shots}
    assert not ({c["id"] for c in cfg["cards"]} & {x["id"] for x in cfg["suspense"]})
    # V9.3 已裁定 86/88 字幕 ↔ 画面对调：diagnosis 升级为 resolved，文本取权威源
    assert "diagnosis" not in cfg
    align = {d["id"]: d for d in cfg["resolved"]}
    assert set(align) == {"86", "88"}
    assert rel["suspense_fix"]["version"].startswith("V9.3")
    for sid, d in align.items():
        a = rel["suspense_fix"]["alignment"][sid]
        assert d["suspense_text"] == a["text"] == next(
            x["text"] for x in cfg["suspense"] if x["id"] == sid)
        assert d["shot_beat"] == a["shot_beat"] and d["status"] == "V9.3 已裁定"
        assert d["suspense_text"] != a["old_text"]


def test_v9_ep3_ledger_contract_covers_both_modes():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "tools" / "v9_build_ledger.py"
    spec = importlib.util.spec_from_file_location("v9_ledger_ep3_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    data = _v9_ep3_shots()
    seen = {}
    for s in data["shots"]:
        graph = m.build_one(s, "FYJ9E3")
        assert not m.validate_shot_contract(s, graph, seen, "FYJ9E3"), s["id"]
        n10 = graph["10"]["inputs"]
        assert n10["seed"] == graph["18"]["inputs"]["noise_seed"]
        assert graph["24"]["inputs"]["filename_prefix"] == "FYJ9E3_" + s["id"]
        if s["h3_mode"] == "t2va":
            assert n10["mode"] == "T2VA" and "31" not in graph
        else:
            assert n10["mode"] == "REF2VA" and "31" in graph
    # 默认参数仍复现第2集（参数化不得破坏旧基线）
    assert m.build_one(data["shots"][0])["24"]["inputs"]["filename_prefix"] == \
        "FYJ9E2_" + data["shots"][0]["id"]


def test_v9_fix39_probe_single_variable():
    """39 镜同 seed A/B/C 机制对照：A/B 只差 CORE 一行，C 换 T2VA 机制。"""
    import importlib.util
    probe = Path("output") / "v9_fix39_probe"
    if not (probe / "manifest.json").exists():
        return  # 探针账本属本地产物，未生成时跳过
    manifest = json.loads((probe / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["check_passed"] and manifest["seed"] == 12039
    graphs = {t: json.loads((probe / f"{t}.json").read_text(encoding="utf-8"))
              for t in ("A", "B", "C")}
    for t, g in graphs.items():
        assert g["10"]["inputs"]["seed"] == 12039
        assert g["18"]["inputs"]["noise_seed"] == 12039
    assert graphs["A"]["24"]["inputs"]["filename_prefix"] == "FYJ9F_A39"
    assert graphs["C"]["24"]["inputs"]["filename_prefix"] == "FYJ9F_C39"
    assert graphs["A"]["10"]["inputs"]["mode"] == "REF2VA"
    assert graphs["B"]["10"]["inputs"]["mode"] == "REF2VA"
    assert graphs["C"]["10"]["inputs"]["mode"] == "T2VA"
    assert graphs["A"]["31"]["inputs"]["image"] == "linghuchong_v4.jpg"
    assert graphs["B"]["31"]["inputs"]["image"] == "linghuchong_v4.jpg"
    assert "31" not in graphs["C"]
    a, b = graphs["A"]["10"]["inputs"]["prompt"], graphs["B"]["10"]["inputs"]["prompt"]
    # 逐字最小替换：除 CORE 一句外其余完全一致
    diff = [x for x, y in zip(a.split("[Shot 1] ")[1].split(". "),
                              b.split("[Shot 1] ")[1].split(". ")) if x != y]
    assert len(diff) == 1, diff
    assert "forearm's reach" in b and "tight close shot" in b
    assert "large amplitude" not in b.lower() and "handheld" not in b.lower()


def test_v9_ep1_titles_config_aligns_with_v91():
    # EP1 权威配置为并行 V9.2 已渲染验证的成果，本轮不重复造基线
    cfg = json.loads((Path("templates") / "fengyunjue_v9_2_ep1_titles_config.json").read_text(
        encoding="utf-8"))
    script = json.loads((Path("templates") / "fengyunjue_v9_120s_script.json").read_text(
        encoding="utf-8"))
    shots = {s["id"]: s for s in script["shots"] if s["episode"] == 1}
    rel = json.loads((Path("templates") / "fengyunjue_v9_1_release.json").read_text(
        encoding="utf-8"))
    assert len(cfg["subtitles"]) == 30 and len(cfg["cards"]) == 4
    assert len(cfg["nameplates"]) == 8 and len(cfg["suspense"]) == 4
    assert cfg["source_video"].endswith("FYJ86_final_40s.mp4")  # 画面层复用无字版
    for sub in cfg["subtitles"]:
        s = shots[sub["id"]]
        assert sub["text"] == s["subtitle"]
        assert abs(sub["t0"] - s["t_in"]) < 1e-6
    end = next(c for c in cfg["cards"] if c["role"] == "ending_hook")
    assert end["id"] == "30"
    assert end["text"] == "谁有资格让这八个人同时动身？\n下一秒，帖就到了"
    assert "第八个人，是你" not in [c["text"] for c in cfg["cards"]]
    hook = next(c for c in cfg["cards"] if c["role"] == "hook")
    assert hook["text"] == "这江湖，有八个人惹不起"
    assert {x["id"] for x in cfg["suspense"]} == {"05", "10", "22", "28"}
    # V9.2 前 3 组 cards 无 id，按文本映射补齐后校验同镜不并存
    rel_texts = {c["text"]: c["id"] for c in rel["cards"]}
    rel_texts.update({x["text"]: x["id"] for x in rel["hooks"]["open"]})
    card_ids = {c.get("id") or rel_texts[c["text"]] for c in cfg["cards"]}
    assert not (card_ids & {x["id"] for x in cfg["suspense"]})
    assert {c["text"] for c in cfg["cards"] if c["text"] !=
            "这江湖，有八个人惹不起"} == {
        c["text"] for c in rel["cards"] if c["id"] in shots}
    # 04 镜是唯一对白台词，须标 line（V9.2 已按此渲染验证）
    assert next(s for s in cfg["subtitles"] if s["id"] == "04")["kind"] == "line"


def test_v9_titles_audit_passes_for_all_three_episodes():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "tools" / "v9_titles_audit.py"
    spec = importlib.util.spec_from_file_location("v9_titles_audit_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.main() == 0
    doc = json.loads((Path("docs") / "assets" / "风云决-V9-三集字卡层一致性总检.json")
                     .read_text(encoding="utf-8"))
    assert doc["check_passed"] and not doc["problems"]
    assert doc["counts"] == {"subtitles": 90, "cards": 9, "nameplates": 23,
                             "suspense": 12, "shots": 90}
    assert not doc["known_issues"]  # V9.3 86/88 错位已裁定
    assert {d["id"] for d in doc["resolved_issues"]} == {"86", "88"}
    assert doc["per_episode"]["3"]["resolved"] == 2


def test_v9_titles_renderer_supports_suspense_layer():
    # 三集统一执行器采用并行 V9.2 已渲染验证的 tools/v9_2_titles.py
    src = (Path("tools") / "v9_2_titles.py").read_text(encoding="utf-8")
    assert "for s in c.get('suspense', [])" in src
    assert "y=h*0.42" in src  # V9.2 已验证字位，比 card 小一档
    assert "V92_CFG" in src   # 配置路径参数化，可切三集
    assert (Path("tools") / "v8_6_remote" / "titles.py").exists()  # 未删旧执行器
    assert not (Path("tools") / "v9_titles_renderer.py").exists()  # 不造重复执行器


def test_v9_ep3_probe_review_and_conclusion():
    """第3集 5 镜探针的复核脚本、结论档与 V9.3 裁定证据闭环。"""
    src = (Path("tools") / "v9_ep3_probe_review.py").read_text(encoding="utf-8")
    assert "IDS = ['61', '63', '85', '88', '90']" in src
    assert "v9e3frames" in src and "mechanism_coverage" in src
    doc = json.loads((Path("docs") / "assets" /
                      "风云决-V9-第三集五镜探针结论.json").read_text(encoding="utf-8"))
    assert doc["prefix"] == "FYJ9E3" and doc["probe_ids"] == ["61", "63", "85", "88", "90"]
    assert set(doc["observations"]) == {"61", "63", "85", "88", "90"}
    assert len(doc["conclusion"]) > 100
    assert doc["v93_suspense_ruling_verification"]["status"].startswith("画面证据支持")
    m = doc["metrics"]
    assert set(m) == {"61", "63", "85", "88", "90"}
    # 63 与 39 B 版同形态：前半动、后半静；90 全程最静
    assert m["63"]["first_half"] > m["63"]["second_half"] * 1.5
    assert m["90"]["mean"] == min(x["mean"] for x in m.values())
    assert m["88"]["half_sec"][0] > 15  # 一次性落剑
    assert (Path("docs") / "assets" /
            "风云决-V9-第三集五镜探针-4帧接触表.jpg").exists()
    assert (Path("docs") / "assets" /
            "风云决-V9-第三集五镜探针-逐镜放大核图.jpg").exists()


def test_v9_120s_cuts_timeline_is_balanced():
    cuts = json.loads((Path("templates") / "fengyunjue_v9_120s_cuts.json").read_text(
        encoding="utf-8"))
    assert len(cuts) == 90 and abs(sum(c["dur"] for c in cuts) - 120.0) < 1e-6
    for ep, (a, b) in enumerate([(0, 30), (30, 60), (60, 90)], 1):
        seg = cuts[a:b]
        assert len(seg) == 30 and abs(sum(c["dur"] for c in seg) - 40.0) < 1e-6
        assert seg[0]["id"] == "%02d" % ((ep - 1) * 30 + 1)
        assert seg[-1]["id"] == "%02d" % (ep * 30)


def test_v9_ep2_assemble_script_uses_validated_pipeline():
    src = (Path("tools") / "v9_assemble_ep2.sh").read_text(encoding="utf-8")
    assert "scale=1344:768,fps=24,format=yuv420p" in src
    assert "eq=brightness=-0.06:contrast=0.95:saturation=1.08" in src
    assert "-video_track_timescale" in src and "24000" in src
    assert "apad=pad_dur=1.2" in src and "-t 40.0" in src
    assert "V92_CFG" in src and "titles.py" in src
    assert "_00002_" in src  # 取本轮全量版，避开 5 镜探针 _00001_
    assert "test \"$(wc -l < \"$W/concat.txt\")\" -eq 30" in src
    assert (Path("tools") / "v9_2_titles.py").exists()


def test_v9_ep2_release_verifier_static_contract():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "tools" / "v9_ep2_release_verify.py"
    spec = importlib.util.spec_from_file_location("v9_ep2_verify_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.IDS == ["%02d" % i for i in range(31, 61)]
    cuts = {c["id"]: c["dur"] for c in json.loads(
        (Path("templates") / "fengyunjue_v9_120s_cuts.json").read_text(encoding="utf-8"))
        if 31 <= int(c["id"]) <= 60}
    cfg = json.loads((Path("templates") /
                      "fengyunjue_v9_ep2_titles_config.json").read_text(encoding="utf-8"))
    assert abs(sum(cuts.values()) - 40.0) < 1e-6
    t0, acc = {}, 0.0
    for sid in m.IDS:
        t0[sid] = acc
        acc += cuts[sid]
    for kind in ("subtitles", "nameplates", "suspense"):
        for x in cfg[kind]:
            assert abs(x["t0"] - t0[x["id"]]) < 1e-6
            assert abs(x["t1"] - (t0[x["id"]] + cuts[x["id"]])) < 1e-6


def test_v9_ep2_release_verification_passed():
    doc = json.loads((Path("docs") / "assets" /
                      "风云决-V9-第二集40s成片验证.json").read_text(encoding="utf-8"))
    assert doc["check_passed"] and not doc["problems"]
    assert doc["cuts_total"] == 40.0 and len(doc["seg_sources"]) == 30
    assert len(set(doc["seg_sources"].values())) == 30
    assert abs(float(doc["ffprobe"]["duration"]) - 40.0) < 0.15
    assert doc["ffprobe"]["size"] > 1_000_000
    assert doc["titles_counts"] == {"subtitles": 30, "cards": 3,
                                    "nameplates": 10, "suspense": 4}
    src = (Path("tools") / "v9_assemble_ep2.sh").read_text(encoding="utf-8")
    assert "segs_src" in src  # 事故后改读守护备份目录
    for p in ("风云决-V9-第二集40s成片-时间线.jpg",
              "风云决-V9-第二集40s成片-2fps接触表.jpg",
              "风云决-V9-第二集成片-39镜AB版落地对照.jpg"):
        assert (Path("docs") / "assets" / p).exists()


def test_v9_ep3_assemble_script_uses_validated_pipeline():
    src = (Path("tools") / "v9_assemble_ep3.sh").read_text(encoding="utf-8")
    assert "scale=1344:768,fps=24,format=yuv420p" in src
    assert "eq=brightness=-0.06:contrast=0.95:saturation=1.08" in src
    assert "-video_track_timescale" in src and "24000" in src
    assert "apad=pad_dur=1.2" in src and "-t 40.0" in src
    assert "V92_CFG" in src and "titles.py" in src
    assert "FYJ9E3" in src and "61 <= int(c['id']) <= 90" in src
    assert "/root/fyj_v9e3_full" in src  # 与 5 镜探针目录隔离
    assert "segs_src" in src
    assert "test \"$(wc -l < \"$W/concat.txt\")\" -eq 30" in src


def test_v9_ep3_release_verifier_static_contract():
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "tools" / "v9_ep3_release_verify.py"
    spec = importlib.util.spec_from_file_location("v9_ep3_verify_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.IDS == ["%02d" % i for i in range(61, 91)]
    assert m.PROBE_IDS == ["61", "63", "85", "88", "90"]
    cuts = {c["id"]: c["dur"] for c in json.loads(
        (Path("templates") / "fengyunjue_v9_120s_cuts.json").read_text(encoding="utf-8"))
        if 61 <= int(c["id"]) <= 90}
    cfg = json.loads((Path("templates") /
                      "fengyunjue_v9_ep3_titles_config.json").read_text(encoding="utf-8"))
    assert abs(sum(cuts.values()) - 40.0) < 1e-6
    t0, acc = {}, 0.0
    for sid in m.IDS:
        t0[sid] = acc
        acc += cuts[sid]
    for kind in ("subtitles", "nameplates", "suspense"):
        for x in cfg[kind]:
            assert abs(x["t0"] - t0[x["id"]]) < 1e-6
            assert abs(x["t1"] - (t0[x["id"]] + cuts[x["id"]])) < 1e-6
    assert [len(cfg[k]) for k in ("subtitles", "cards", "nameplates", "suspense")] == \
        [30, 2, 5, 4]


def test_v9_release_verifiers_preserve_passed_evidence():
    """默认模式不得覆盖已交付的 PASS 证据；并兼容 ffprobe 原始嵌套 JSON。"""
    import subprocess
    import sys
    root = Path(__file__).resolve().parent.parent
    pairs = (
        ("v9_ep2_release_verify.py", "风云决-V9-第二集40s成片验证.json"),
        ("v9_ep3_release_verify.py", "风云决-V9-第三集40s成片验证.json"),
    )
    for tool, evidence in pairs:
        src = (root / "tools" / tool).read_text(encoding="utf-8")
        assert "only_missing_evidence" in src
        assert "prior.get('check_passed')" in src
        assert "保留既有 PASS 证据" in src
        assert "probe['format']" in src
        assert "{'duration': float(dur), 'size': int(probe['size'])}" in src
        p = root / "docs" / "assets" / evidence
        before = p.read_bytes()
        r = subprocess.run([sys.executable, str(root / "tools" / tool)],
                           cwd=str(root), capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "保留既有 PASS 证据" in r.stdout
        assert p.read_bytes() == before  # 证据逐字节未被触碰


def test_v9_ep3_titles_v93_alignment_and_number_rule():
    cfg = json.loads((Path("templates") /
                      "fengyunjue_v9_ep3_titles_config.json").read_text(encoding="utf-8"))
    sus = {x["id"]: x["text"] for x in cfg["suspense"]}
    resolved = {d["id"]: d for d in cfg["resolved"]}
    assert set(resolved) == {"86", "88"}
    assert sus["86"] == "灯影定了，帖还在" == resolved["86"]["suspense_text"]
    assert sus["88"] == "剑落在石台上，没人拾" == resolved["88"]["suspense_text"]
    cards = {c["role"]: c for c in cfg["cards"]}
    assert cards["episode_hook"]["text"] == "不是来赴约的"
    end = cards["ending_hook"]["text"]
    assert "第九个人，是你" in end and "这张帖，是你发的" in end
    assert "第八个人，是你" not in end


def test_v9_ep3_release_verification_passed():
    doc = json.loads((Path("docs") / "assets" /
                      "风云决-V9-第三集40s成片验证.json").read_text(encoding="utf-8"))
    assert doc["check_passed"] and not doc["problems"]
    assert doc["cuts_total"] == 40.0 and len(doc["seg_sources"]) == 30
    assert len(set(doc["seg_sources"].values())) == 30
    assert abs(float(doc["ffprobe"]["duration"]) - 40.0) < 0.15
    assert doc["ffprobe"]["size"] > 1_000_000
    assert doc["titles_counts"] == {"subtitles": 30, "cards": 2,
                                    "nameplates": 5, "suspense": 4}
    assert set(doc["v93_alignment"]) == {"86", "88"}
    assert "第九个人，是你" in doc["ending_card"]
    assert doc["probe_ids"] == ["61", "63", "85", "88", "90"]
    for p in ("风云决-V9-第三集40s成片-时间线.jpg",
              "风云决-V9-第三集40s成片-2fps接触表.jpg",
              "风云决-V9-第三集40s成片-关键镜放大核图.jpg",
              "风云决-V9-第三集40s成片-预览640.mp4"):
        assert (Path("docs") / "assets" / p).exists()


def test_v9_longfilm_r2v_plan_contract():
    """61s 档位主链路化：R2V + ContextWindows 执行计划的静态与运行时契约。"""
    import importlib.util
    import subprocess
    import sys
    root = Path(__file__).resolve().parent.parent
    tool = root / "tools" / "v9_longfilm_r2v_plan.py"
    spec = importlib.util.spec_from_file_location("v9_longfilm_r2v_plan_under_test", tool)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    # 17k+5 网格：现有 1464 可见帧不合法，新链路须取 1467
    assert not m.is_h3_frame_grid(1464)
    assert m.nearest_h3_length(1464) == 1467
    assert m.is_h3_frame_grid(1467) and m.is_h3_frame_grid(362) and m.is_h3_frame_grid(39)

    plan_path = (root / "docs" / "assets" /
                 "风云决-V9-61s主链路化-R2V执行计划.json")
    assert plan_path.exists()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert not m.validate_plan(plan)
    # 权威计划可由故事模板现场重建（不依赖被 gitignore 的 output/）
    rebuilt = m.build_plan(root / "templates" / "u61_longfilm_apex.json", 3, 1)
    assert not m.validate_plan(rebuilt)
    assert rebuilt["length"] == plan["length"]
    assert [w["start"] for w in rebuilt["windows"]] == \
        [w["start"] for w in plan["windows"]]
    assert plan["length"] == 1467 and len(plan["windows"]) == 5
    assert len(plan["intervals"]) == len(plan["windows"])
    assert [w["start"] for w in plan["windows"]] == [0, 323, 646, 969, 1292]
    assert plan["context_windows_node"] == "MiniMaxH3ContextWindows"
    assert plan["split_conds_to_windows"] is True
    assert plan["conditioning_combine"] == "ConditioningCombine"
    # 每个区间都必须接同一套参考（官方 #17425 的硬约束）
    assert all(len(i["ref_images"]) == 3 and len(i["ref_audios"]) == 1
               for i in plan["intervals"])
    assert plan["audio_two_pass"]["pass2"]["relation"] == "reference"
    assert plan["resolution_1080p"]["postprocess"] == "Minimax H3 Latent Upscaler (3D)"

    # 坏计划必须被拒绝
    broken = json.loads(json.dumps(plan))
    broken["intervals"][2]["ref_images"] = []
    assert m.validate_plan(broken)
    broken = json.loads(json.dumps(plan))
    broken["length"] = 1464
    assert m.validate_plan(broken)

    r = subprocess.run([sys.executable, str(tool), "--check", str(plan_path)],
                       cwd=str(root), capture_output=True, text=True)
    assert r.returncode == 0 and "PASS" in r.stdout
    doc = (root / "docs" / "风云决-V9-61s长片档位主链路化优化方案.md").read_text(encoding="utf-8")
    for key in ("MiniMaxH3ContextWindows", "TimelineDirector", "PrefixStream",
                "split_conds_to_windows", "0.44.0", "0.48.0", "1467"):
        assert key in doc


def test_v9_longfilm_workflow_contract():
    """61s 主链路化：可 /prompt 提交的 API 工作流 + 区间提示词契约。"""
    import importlib.util
    import subprocess
    import sys
    root = Path(__file__).resolve().parent.parent
    tool = root / "tools" / "v9_longfilm_build_workflow.py"
    spec = importlib.util.spec_from_file_location("v9_longfilm_build_workflow_under_test", tool)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    wf_path = root / "docs" / "assets" / "风云决-V9-61s主链路化-R2V工作流.json"
    pr_path = root / "docs" / "assets" / "风云决-V9-61s主链路化-区间提示词.json"
    plan_path = root / "docs" / "assets" / "风云决-V9-61s主链路化-R2V执行计划.json"
    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    prompts = json.loads(pr_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    assert len(wf) == 31 and len(prompts["intervals"]) == len(plan["windows"]) == 5
    assert not m.validate_workflow(wf, plan, prompts["intervals"],
                                   prompts["ref_images"], prompts["ref_audios"])

    # 解码前内存卸载 + 音频路由契约（R1 OOM / R2 音频 IndexError 教训）：
    # 309 透传 304 output 0 给视频；310 透传 304 output 1（含音频缩放）给音频；音频非分块。
    assert wf["309"]["class_type"] == "LayerUtility: PurgeVRAM V2"
    assert wf["309"]["inputs"]["anything"] == ["304", 0]
    assert wf["309"]["inputs"]["purge_cache"] is True
    assert wf["309"]["inputs"]["purge_models"] is True
    assert wf["310"]["class_type"] == "LayerUtility: PurgeVRAM V2"
    assert wf["310"]["inputs"]["anything"] == ["304", 1]
    assert wf["305"]["inputs"]["samples"] == ["309", 0]
    assert wf["306"]["inputs"]["samples"] == ["310", 0]
    assert wf["306"]["class_type"] == "VAEDecodeAudio"

    # ContextWindows 契约
    cw = wf["4"]["inputs"]
    assert cw["context_length"] == 362 and cw["context_overlap"] == 39
    assert cw["split_conds_to_windows"] is True and cw["fuse_method"] == "pyramid"
    assert cw["sequential_steps"] == 0 and cw["carry_frames"] == 5

    # 官方硬约束：每区间同一套参考，且输入名是 autogrow 展开名（带点号、0-based）
    r2v = [v for v in wf.values() if v["class_type"] == "MiniMaxH3ReferenceToVideo"]
    assert len(r2v) == 5
    assert len([v for v in wf.values() if v["class_type"] == "ConditioningCombine"]) == 4
    for n in r2v:
        i = n["inputs"]
        assert i["length"] == 1467 and i["width"] == 1344 and i["height"] == 768
        assert [k for k in i if k.startswith("ref_images.ref_image_")] == [
            "ref_images.ref_image_0", "ref_images.ref_image_1", "ref_images.ref_image_2"]
        assert [k for k in i if k.startswith("ref_audios.ref_audio_")] == [
            "ref_audios.ref_audio_0"]
        assert "<Picture 1>" in i["prompt"] and "OVERLAP" in i["prompt"]
        assert "ref_image_1" not in i            # 不得误用 1-based 简名
    # 低显存 patch 链在 ContextWindows 之前
    assert wf["2"]["class_type"] == "MiniMaxLowVRAMAttention"
    assert wf["3"]["class_type"] == "MiniMaxChunkFeedForward"
    assert cw["model"] == ["3", 0]
    # 采样 latent 取首个 R2V 的 LATENT 输出
    assert wf["304"]["inputs"]["latent_image"] == ["100", 1]
    assert wf["307"]["inputs"]["fps"] == 24.0

    # 区间提示词：帧序连续、无碎片、长度受控
    for it, w in zip(prompts["intervals"], plan["windows"]):
        assert it["window_start"] == w["start"] and it["window_end"] == w["end"]
        assert it["beat_count"] >= 3 and it["beat_count"] <= m.MAX_BEATS_PER_INTERVAL
        assert 3000 <= len(it["prompt"]) <= 6000
        assert it["overlap_frames"] == 39
        frames = [tuple(int(x) for x in b.split("-")) for b in it["beat_frames"]]
        assert frames == sorted(frames)
        assert all(b - a >= 17 for a, b in frames)

    # 坏工作流必须被拒绝
    broken = json.loads(json.dumps(wf))
    del broken["102"]["inputs"]["ref_images.ref_image_1"]
    assert m.validate_workflow(broken, plan, prompts["intervals"],
                               prompts["ref_images"], prompts["ref_audios"])

    # 低显存降档回归：context_length=124 -> 17 窗口，节点 ID 分区不得撞车
    spec2 = importlib.util.spec_from_file_location(
        "v9_longfilm_r2v_plan_for_downscale",
        root / "tools" / "v9_longfilm_r2v_plan.py")
    pm = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(pm)
    low = json.loads(json.dumps(plan))
    low["context_length"] = 124
    low["windows"] = pm.context_windows(low["length"], 124, 39)
    low["intervals"] = [dict(plan["intervals"][0], index=i)
                        for i in range(len(low["windows"]))]
    story = json.loads((root / "templates" / "u61_longfilm_apex.json").read_text(encoding="utf-8"))
    low_wf, low_prompts = m.build_workflow(low, story, prompts["ref_images"],
                                          prompts["ref_audios"])
    assert not m.validate_workflow(low_wf, low, low_prompts,
                                   prompts["ref_images"], prompts["ref_audios"])
    assert len([v for v in low_wf.values()
                if v["class_type"] == "MiniMaxH3ReferenceToVideo"]) == 17
    assert len(low_wf) == len(set(low_wf)) == 31 + 12 + 12

    r = subprocess.run([sys.executable, str(tool), "--check", str(wf_path)],
                       cwd=str(root), capture_output=True, text=True)
    assert r.returncode == 0 and "PASS" in r.stdout
    doc = (root / "docs" / "风云决-V9-61s主链路化-工作流装配与提示词方案.md").read_text(encoding="utf-8")
    for key in ("ref_images.ref_image_0", "split_conds_to_windows", "window_prompt_plan",
                "不承诺一次成片", "MiniMaxLowVRAMAttention", "1467", "0.48.2"):
        assert key in doc


def test_v9_longfilm_reference_binding_contract():
    """61s 必须像原 REF2VA 主链路一样接参考图与参考音色（逐窗口同一套）。"""
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    tool = root / "tools" / "v9_longfilm_build_workflow.py"
    spec = importlib.util.spec_from_file_location("v9_longfilm_binding_under_test", tool)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    wf = json.loads((root / "docs" / "assets" /
                     "风云决-V9-61s主链路化-R2V工作流.json").read_text(encoding="utf-8"))
    doc = json.loads((root / "docs" / "assets" /
                      "风云决-V9-61s主链路化-区间提示词.json").read_text(encoding="utf-8"))
    imgs, auds = doc["ref_images"], doc["ref_audios"]
    assert len(imgs) == 3 and len(auds) == 1
    pics = ["<Picture %d>" % i for i in range(1, 4)]
    line = m.reference_binding_line(pics, ["<Audio 1>"])
    assert "<Audio 1>" in line and "voice/timbre/rhythm baseline" in line
    assert "fish_lock" in m.VOICE_BINDING_NOTE and "两遍法" in m.VOICE_BINDING_NOTE
    assert doc["voice_binding_note"] == m.VOICE_BINDING_NOTE

    r2v = [v for v in wf.values() if v["class_type"] == "MiniMaxH3ReferenceToVideo"]
    assert len(r2v) == 5
    loaders = {k: v for k, v in wf.items()
               if v["class_type"] in ("LoadImage", "LoadAudio")}
    for n in r2v:
        ins = n["inputs"]
        assert line in ins["prompt"]
        assert all(tag in ins["prompt"] for tag in pics + ["<Audio 1>"])
        assert [k for k in ins if k.startswith("ref_images.ref_image_")] == [
            "ref_images.ref_image_%d" % j for j in range(3)]
        assert [k for k in ins if k.startswith("ref_audios.ref_audio_")] == [
            "ref_audios.ref_audio_0"]
        for j, name in enumerate(imgs):
            key = "ref_images.ref_image_%d" % j
            assert loaders[ins[key][0]]["inputs"]["image"] == name
        assert loaders[ins["ref_audios.ref_audio_0"][0]]["inputs"]["audio"] == auds[0]
        assert ins["audio_vae"] and ins["vae"]

    # 坏工作流：标签缺失 / 错素材 / 混画布 / 误用 1-based 简名 都必须被拒绝
    plan = json.loads((root / "docs" / "assets" /
                       "风云决-V9-61s主链路化-R2V执行计划.json").read_text(encoding="utf-8"))
    for mutate in (
        lambda w: w["100"]["inputs"].update(prompt=w["100"]["inputs"]["prompt"].replace("<Audio 1>", "")),
        lambda w: w["10"]["inputs"].update(image="wrong_portrait.jpg"),
        lambda w: w["101"]["inputs"].update(width=832),
        lambda w: w["102"]["inputs"].update(**{"ref_image_1": ["10", 0]}),
    ):
        broken = json.loads(json.dumps(wf))
        mutate(broken)
        assert m.validate_workflow(broken, plan, doc["intervals"], imgs, auds)


def test_v9_longfilm_lowvram_profiles_and_fallback():
    """8GB 降档不降参考，且保住主链路 5s 1080p 低显存二采口径。"""
    import importlib.util
    root = Path(__file__).resolve().parent.parent

    def load(name, rel):
        spec = importlib.util.spec_from_file_location(name, root / "tools" / rel)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    prof = load("v9_longfilm_profiles_under_test", "v9_longfilm_lowvram_profiles.py")
    wft = load("v9_longfilm_wf_for_profiles", "v9_longfilm_build_workflow.py")
    matrix = json.loads(prof.MATRIX.read_text(encoding="utf-8"))
    assert len(matrix["profiles"]) == 4
    assert matrix["main_chain_fallback"]["preset"] == "低显存二采"
    assert matrix["main_chain_fallback"]["resolution_preset"] == "1080p FHD"
    assert matrix["main_chain_fallback"]["duration"] == 5
    assert matrix["main_chain_fallback"]["postprocess_mode"] == "ai_upscale"
    assert matrix["hardware_truth"]["declared_limit"]

    for p in matrix["profiles"]:
        assert not any(r["id"] == p["id"] and r["problems"]
                       for r in matrix["check_results"])
        if not p["id"].startswith("8gb_"):
            continue
        art = {k: root / v for k, v in p["artifacts"].items()}
        wf = json.loads(art["workflow"].read_text(encoding="utf-8"))
        pr = json.loads(art["prompts"].read_text(encoding="utf-8"))
        plan = json.loads(art["plan"].read_text(encoding="utf-8"))
        assert p["canvas"][0] % 32 == 0 and p["canvas"][1] % 32 == 0
        assert p["tiled_decode"] is True
        assert wf["1"]["inputs"]["unet_name"] == p["unet"]
        assert wf["5"]["inputs"]["clip_name"] == p["clip"]
        assert wf["305"]["class_type"] == "VAEDecodeTiled"
        assert wf["306"]["class_type"] == "VAEDecodeAudio"
        assert not wft.validate_workflow(wf, plan, pr["intervals"],
                                        pr["ref_images"], pr["ref_audios"])
        assert pr["ref_images"] == prof.REF_IMAGES
        assert pr["ref_audios"] == prof.REF_AUDIOS
        r2v = [v for v in wf.values()
               if v["class_type"] == "MiniMaxH3ReferenceToVideo"]
        assert len(r2v) == len(plan["windows"])
        for n in r2v:
            assert n["inputs"]["width"] == p["canvas"][0]
            assert len([k for k in n["inputs"]
                        if k.startswith("ref_audios.ref_audio_")]) == 1

    # 主链路兜底账本可重建且符合低显存二采口径
    reg = load("v9_lowvram_1080p_regression_under_test",
               "v9_lowvram_1080p_regression.py")
    ledger = reg.build()
    assert not reg.validate(ledger)
    assert ledger["10"]["inputs"]["performance_preset"] == "低显存二采"
    assert ledger["10"]["inputs"]["resolution_preset"] == "1080p FHD"
    assert ledger["10"]["inputs"]["duration"] == 5

    # 5s 1080p 回归的成片证据必须落盘且与矩阵口径一致
    ev = json.loads((root / "docs" / "assets" /
                     "风云决-V9-低显存二采5s1080p回归.json").read_text(encoding="utf-8"))
    assert ev["submission"]["status_str"] == "success"
    assert ev["submission"]["node_errors"] == {}
    assert ev["artifact"]["width"] == 1920 and ev["artifact"]["height"] == 1080
    assert ev["artifact"]["nb_frames"] == 124
    assert ev["execution"]["sampling_route"] == "trained_latent_fl"
    assert matrix["main_chain_fallback"]["regression"]["status"] == "success (0.48.2)"


def test_v9_longfilm_fast768_quality_conserving_contract():
    """快速档能力/画质口径与基线对齐，只换 8step 蒸馏步数与分块解码。"""
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    assets = root / "docs" / "assets"

    def load(name, rel):
        spec = importlib.util.spec_from_file_location(name, root / "tools" / rel)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    wft = load("v9_longfilm_wf_fast768", "v9_longfilm_build_workflow.py")
    base = json.loads((assets / "风云决-V9-61s主链路化-R2V工作流.json").read_text(encoding="utf-8"))
    fast = json.loads((assets / "风云决-V9-61s主链路化-fast_768p-工作流.json").read_text(encoding="utf-8"))
    base_pr = json.loads((assets / "风云决-V9-61s主链路化-区间提示词.json").read_text(encoding="utf-8"))
    fast_pr = json.loads((assets / "风云决-V9-61s主链路化-fast_768p-区间提示词.json").read_text(encoding="utf-8"))
    plan = json.loads((assets / "风云决-V9-61s主链路化-fast_768p-执行计划.json").read_text(encoding="utf-8"))
    assert not wft.validate_workflow(fast, plan, fast_pr["intervals"],
                                     fast_pr["ref_images"], fast_pr["ref_audios"])

    # 能力不降：参考素材与绑定行逐字一致，窗口数/区间提示词逐字一致
    assert fast_pr["ref_images"] == base_pr["ref_images"]
    assert fast_pr["ref_audios"] == base_pr["ref_audios"]
    assert fast_pr["intervals"] == base_pr["intervals"]
    assert fast_pr["voice_binding_note"] == base_pr["voice_binding_note"]
    for key in ("context_length", "context_overlap", "split_conds_to_windows",
                "fuse_method", "freenoise", "carry_frames"):
        assert fast["4"]["inputs"][key] == base["4"]["inputs"][key]
    assert fast["100"]["inputs"]["length"] == base["100"]["inputs"]["length"]

    # 画质不降：原生画布不缩水、文本编码器不降精度、UNET 仍是 int8_convrot
    assert (fast["100"]["inputs"]["width"], fast["100"]["inputs"]["height"]) == \
           (base["100"]["inputs"]["width"], base["100"]["inputs"]["height"]) == (1344, 768)
    assert fast["5"]["inputs"]["clip_name"] == base["5"]["inputs"]["clip_name"]
    assert fast["1"]["inputs"]["unet_name"].endswith("8step_pruned_int8_convrot.safetensors")
    assert "w4a8" not in fast["1"]["inputs"]["unet_name"]
    assert "int4" not in fast["5"]["inputs"]["clip_name"]

    # 提速口径：30→8 步，分块解码替代全量解码；顺序窗口采样是显存旋钮不是时间旋钮
    assert base["301"]["inputs"]["steps"] == 30
    assert fast["301"]["inputs"]["steps"] == 8
    assert base["305"]["class_type"] == "VAEDecode"
    assert fast["305"]["class_type"] == "VAEDecodeTiled"
    assert fast["306"]["class_type"] == "VAEDecodeAudio"
    assert base["306"]["class_type"] == "VAEDecodeAudio"
    assert fast["4"]["inputs"]["sequential_steps"] == 0


def test_v9_longfilm_probe5s_wiring_matches_fast768():
    """5s 探针必须与 fast_768p 同权重/同画布/同参考/同 R3 解码路由（真机已 PASS）。"""
    import subprocess
    import sys
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, str(root / "tools" / "v9_longfilm_probe5s.py")],
                       capture_output=True, text=True, cwd=str(root))
    assert r.returncode == 0, r.stdout + r.stderr
    wf = json.loads((root / "output" / "v9_probe5s_workflow.json").read_text(encoding="utf-8"))
    fast = json.loads((root / "docs" / "assets" /
                       "风云决-V9-61s主链路化-fast_768p-工作流.json").read_text(encoding="utf-8"))

    # 只缩长度：124 帧 / 1 窗口，其余口径与快速档一致
    assert wf["100"]["inputs"]["length"] == 124
    assert wf["1"]["inputs"]["unet_name"] == fast["1"]["inputs"]["unet_name"]
    assert wf["5"]["inputs"]["clip_name"] == fast["5"]["inputs"]["clip_name"]
    assert (wf["100"]["inputs"]["width"], wf["100"]["inputs"]["height"]) == (1344, 768)
    assert wf["301"]["inputs"]["steps"] == fast["301"]["inputs"]["steps"] == 8

    # R3 路由：双 PurgeVRAM 分别透传 output0/1，音频非分块
    assert wf["309"]["inputs"]["anything"] == ["304", 0]
    assert wf["310"]["inputs"]["anything"] == ["304", 1]
    assert wf["305"]["class_type"] == "VAEDecodeTiled"
    assert wf["305"]["inputs"]["samples"] == ["309", 0]
    assert wf["306"]["class_type"] == "VAEDecodeAudio"
    assert wf["306"]["inputs"]["samples"] == ["310", 0]

    # 参考契约不降：3 图 + 1 音频全套
    ins = wf["100"]["inputs"]
    assert [k for k in ins if k.startswith("ref_images.ref_image_")] == [
        "ref_images.ref_image_%d" % j for j in range(3)]
    assert "ref_audios.ref_audio_0" in ins
    assert "<Audio 1>" in ins["prompt"] and "<Picture 1>" in ins["prompt"]
