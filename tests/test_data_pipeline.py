"""Exercise conversion -> real LeRobot loading -> full normalization, using synthetic data only."""

import dataclasses
import json

from lerobot.common.datasets import lerobot_dataset
import numpy as np
from PIL import Image

from examples.piperx_real import convert_data
from openpi import transforms
from openpi.shared import normalize
from openpi.training import config
from openpi.training import data_loader
from scripts import compute_norm_stats


def test_lerobot_conversion_and_normalization(tmp_path, monkeypatch):
    data_home = tmp_path / "datasets"
    monkeypatch.setattr(lerobot_dataset, "HF_LEROBOT_HOME", data_home)
    monkeypatch.setattr(convert_data, "HF_LEROBOT_HOME", data_home)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # Normalization only uses data transforms; no tokenizer/model download in tests.
    monkeypatch.setattr(config.ModelTransformFactory, "__call__", lambda *_: transforms.Group())
    raw = tmp_path / "raw"
    entries = []
    for episode_index in range(2):
        episode = raw / f"episode_{episode_index}"
        episode.mkdir(parents=True)
        motion = []
        for index in range(4):
            motion.append(
                {
                    "frame_id": index,
                    "arm_left": {"joint_positions": [index + episode_index] * 6},
                    "arm_right": {"joint_positions": [index + episode_index + 1] * 6},
                    "gripper_left": {"range_mm": 10 + index},
                    "gripper_right": {"range_mm": 20 + index},
                }
            )
            for camera in convert_data.CAMERAS.values():
                directory = episode / camera
                directory.mkdir(exist_ok=True)
                Image.fromarray(np.full((16, 16, 3), index * 30, dtype=np.uint8)).save(directory / f"{index:05d}.jpg")
        (episode / "mixed_data.json").write_text(json.dumps({"motion": motion}))
        entries.append({"episode": episode.name, "prompt": "Pick up the object."})
    manifest = tmp_path / "episodes.json"
    manifest.write_text(json.dumps(entries))
    convert_data.main(manifest, raw, repo_id="local/synthetic", image_size=16, image_writer_threads=0)
    metadata = lerobot_dataset.LeRobotDatasetMetadata("local/synthetic")
    assert metadata.total_episodes == 2
    assert metadata.total_frames == 6
    compute_norm_stats.main(repo_id="local/synthetic", assets_base_dir=tmp_path / "assets", batch_size=4, num_workers=0)
    output = tmp_path / "assets" / "pi05_piperx" / "piperx"
    stats = normalize.load(output)
    assert stats["state"].mean.shape == (14,)
    assert stats["actions"].mean.shape == (14,)
    assert np.isfinite(stats["actions"].q01).all()
    assert json.loads((output / "norm_stats_info.json").read_text())["num_frames"] == 6

    # Four 30 Hz source frames contain one complete 15 Hz interval, from 0 to 2.
    convert_data.main(
        manifest, raw, repo_id="local/control", source_fps=30, fps=15, image_size=16, image_writer_threads=0
    )
    control = lerobot_dataset.LeRobotDataset("local/control")
    assert control.fps == 15
    assert len(control) == 2
    assert control[0]["state"][0].item() == 0
    assert control[0]["action"][0].item() == 2
    assert control[1]["action"][0].item() == 3


def test_reviewed_windows_with_real_lerobot(tmp_path, monkeypatch):
    monkeypatch.setattr(lerobot_dataset, "HF_LEROBOT_HOME", tmp_path)
    monkeypatch.setattr(convert_data, "HF_LEROBOT_HOME", tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(config.ModelTransformFactory, "__call__", lambda *_: transforms.Group())
    root = tmp_path / "raw"
    motion = []
    for camera in convert_data.CAMERAS.values():
        (root / camera).mkdir(parents=True)
    for i in range(18):
        motion.append(
            {
                "frame_id": i,
                "arm_left": {"joint_positions": [i] * 6},
                "arm_right": {"joint_positions": [1] * 6},
                "gripper_left": {"range_mm": 10},
                "gripper_right": {"range_mm": 20},
            }
        )
        for camera in convert_data.CAMERAS.values():
            Image.new("RGB", (16, 16)).save(root / camera / f"{i:05d}.jpg")
    (root / "mixed_data.json").write_text(json.dumps({"motion": motion}))
    source = tmp_path / "source.json"
    source.write_text(json.dumps([{"episode": "raw", "prompt": "unused"}]))
    convert_data.main(source, tmp_path, fps=15, image_size=16, image_writer_threads=0)
    manifest = tmp_path / "windows.json"
    Image.new("RGB", (16, 16), "red").save(tmp_path / "000001.png")
    episode = {
        "episode_index": 0,
        "recording_id": "take",
        "scene_id": "layout",
        "source": "demo",
        "split": "train",
        "segments": [
            {
                "start": 1,
                "stop": 17,
                "reviewed": True,
                "brief": "move",
                "detailed": "move left",
                "wrist": "left",
                "edit_dir": ".",
            }
        ],
    }
    manifest.write_text(json.dumps({"repo_id": "local/piperx", "episodes": [episode]}))
    recipe = config.get_config("pi05_piperx_paper")
    data = dataclasses.replace(recipe.data, perturbot_manifest=str(manifest), perturbot_rates=(1, 1, 0))
    cfg = data.create(tmp_path, recipe.model)
    dataset = data_loader.create_torch_dataset(cfg, 16, recipe.model)
    assert len(dataset) == 1
    sample = data_loader.transform_dataset(dataset, cfg, skip_norm_stats=True)[0]
    assert sample["prompt"] == "move left"
    np.testing.assert_array_equal(sample["image"]["left_wrist_0_rgb"][0, 0], [255, 0, 0])
    np.testing.assert_array_equal(sample["image"]["right_wrist_0_rgb"][0, 0], [0, 0, 0])
    np.testing.assert_array_equal(sample["actions"][:, 0], np.arange(1, 17))
