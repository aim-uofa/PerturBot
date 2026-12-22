"""Offline unit tests for the PerturBot V/C/R annotation rules and manifest builder."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from openpi.training.perturbot_annotation import CAPTION_PROMPT_PATH
from openpi.training.perturbot_annotation import WRIST_EDIT_PROMPT_PATH
from openpi.training.perturbot_annotation import assemble_perturbot_manifest
from openpi.training.perturbot_annotation import parse_caption_json
from openpi.training.perturbot_annotation import propose_auxiliary_window
from openpi.training.perturbot_annotation import timestamps_to_action_segments
from openpi.training.perturbot_annotation import validate_wrist_edit
from openpi.training.perturbot_data import read_episodes


def test_prompt_templates_exist_and_keep_core_rules():
    caption_prompt = CAPTION_PROMPT_PATH.read_text(encoding="utf-8")
    assert "Segment by Atomic Skill, V2" in caption_prompt
    assert "Caption V4" in caption_prompt
    assert '"action_zh"' in caption_prompt
    assert "strictly forbidden" in caption_prompt

    wrist_prompt = WRIST_EDIT_PROMPT_PATH.read_text(encoding="utf-8")
    assert "{distractor}" in wrist_prompt
    assert "{placement}" in wrist_prompt
    assert "off the gripper's grasp path" in wrist_prompt


def test_parse_caption_json_valid_and_fenced():
    raw = """```json
    [
      {"start": 0.00, "end": 1.50, "action_zh": "左手张开移动到蓝色杯子上方"},
      {"start": 1.50, "end": 3.00, "action_zh": "左手闭合抓起桌面左侧直立的蓝色杯子杯身"}
    ]
    ```"""
    segs, issues = parse_caption_json(raw, duration_s=3.00)
    assert len(segs) == 2
    assert issues == []


def test_validate_caption_catches_forbidden_terms_gaps_and_missing_state():
    raw = json.dumps(
        [
            {"start": 0.00, "end": 1.25, "action_zh": "The left gripper closes on the apple."},
            {"start": 1.80, "end": 3.00, "action_zh": "左手移动到盘子上方"},
        ]
    )
    _, issues = parse_caption_json(raw, duration_s=3.00)
    codes = {i.code for i in issues}
    assert "forbidden_hand_term" in codes
    assert "non_contiguous" in codes
    assert "missing_hand_state" in codes


def test_timestamps_to_action_segments_and_roundtrip_manifest(tmp_path: Path):
    raw_segs = [
        {"start": 0.00, "end": 1.60, "action_zh": "左手闭合抓起桌上的红色苹果", "brief": "Grasp the red apple."},
        {"start": 1.60, "end": 3.20, "action_zh": "左手保持闭合将红色苹果放入白色盘子", "brief": "Place apple on plate."},
    ]
    action_segs = timestamps_to_action_segments(raw_segs, fps=15, num_frames=48, horizon=16, reviewed=True)
    assert action_segs[0]["start"] == 0
    assert action_segs[0]["stop"] == 24
    assert action_segs[0]["eligible_windows"] == 9
    assert action_segs[1]["start"] == 24
    assert action_segs[1]["stop"] == 48

    # Create wrist edit PNGs for every eligible start in ep 0
    edit_dir = tmp_path / "edits" / "ep0"
    edit_dir.mkdir(parents=True)
    for seg in action_segs:
        seg["wrist"] = "left"
        seg["edit_dir"] = "edits/ep0"
        for frame in range(seg["start"], seg["stop"] - 16 + 1):
            Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(edit_dir / f"{frame:06d}.png")

    episodes = [
        {
            "episode_index": 0,
            "recording_id": "rec_000",
            "scene_id": "scene_a",
            "split": "train",
            "source": "demo",
            "segments": action_segs,
        },
        {
            "episode_index": 1,
            "recording_id": "rec_001",
            "scene_id": "scene_b",
            "split": "val",
            "source": "demo",
            "segments": [{"start": 0, "stop": 20, "reviewed": True, "brief": "Pick up the mug."}],
        },
    ]
    manifest = assemble_perturbot_manifest(
        "MingyuLiu/PerturBot",
        episodes,
        horizon=16,
        enable_v=True,
        enable_c=True,
        manifest_dir=tmp_path,
    )
    manifest_path = tmp_path / "windows.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Verify strict compatibility with the training loader's manifest parser.
    parsed = read_episodes(str(manifest_path), "MingyuLiu/PerturBot")
    assert set(parsed) == {0, 1}


def test_assemble_manifest_rejects_scene_leak_and_unreviewed():
    with pytest.raises(ValueError, match="spans multiple splits"):
        assemble_perturbot_manifest(
            "MingyuLiu/PerturBot",
            [
                {
                    "episode_index": 0,
                    "recording_id": "r0",
                    "scene_id": "shared_scene",
                    "split": "train",
                    "source": "demo",
                    "segments": [{"start": 0, "stop": 20, "reviewed": True, "brief": "Pick up."}],
                },
                {
                    "episode_index": 1,
                    "recording_id": "r1",
                    "scene_id": "shared_scene",
                    "split": "val",
                    "source": "demo",
                    "segments": [{"start": 0, "stop": 20, "reviewed": True, "brief": "Pick up."}],
                },
            ],
        )

    with pytest.raises(ValueError, match="Unreviewed"):
        assemble_perturbot_manifest(
            "MingyuLiu/PerturBot",
            [
                {
                    "episode_index": 0,
                    "recording_id": "r0",
                    "scene_id": "s0",
                    "split": "train",
                    "source": "random_motion",
                    "segments": [{"start": 0, "stop": 20, "reviewed": False, "brief": "Move left."}],
                }
            ],
        )


def test_validate_wrist_edit_qc():
    clean = np.full((64, 64, 3), 120, dtype=np.uint8)
    # Identical image -> rejected as no-op
    assert validate_wrist_edit(clean, clean.copy())["passed"] is False
    # Localized distractor patch (~6% of pixels) -> passes
    localized = clean.copy()
    localized[0:16, 0:16] = 220
    res = validate_wrist_edit(clean, localized)
    assert res["passed"] is True
    assert 0.05 <= res["changed_ratio"] <= 0.07
    # Whole-frame rewrite -> rejected
    rewritten = np.full((64, 64, 3), 240, dtype=np.uint8)
    assert validate_wrist_edit(clean, rewritten)["passed"] is False
    # Wrong resolution -> rejected
    assert validate_wrist_edit(clean, np.zeros((32, 32, 3), dtype=np.uint8))["passed"] is False


def test_propose_auxiliary_window_detects_multi_phase_motion():
    fps = 15
    t = np.linspace(0, 8.0, 8 * fps + 1)
    # Synthetic 4-phase zigzag in x/y/z exceeding random-motion span thresholds
    ee = np.zeros((len(t), 2, 3), dtype=np.float32)
    ee[:, 0, 0] = 0.12 * np.sin(2 * np.pi * t / 4.0)
    ee[:, 0, 1] = 0.10 * np.cos(2 * np.pi * t / 3.0)
    ee[:, 0, 2] = 0.08 * np.sin(2 * np.pi * t / 2.5)
    states = np.zeros((len(t), 14), dtype=np.float32)

    proposal = propose_auxiliary_window(ee, states, fps=fps, source="random_motion")
    assert proposal is not None
    assert 5.0 <= proposal["duration_s"] <= 10.0
    assert 3 <= len(proposal["bounds"]) - 1 <= 6
    assert proposal["bounds"][0] == 0
    assert proposal["bounds"][-1] == proposal["stop"] - proposal["start"]
