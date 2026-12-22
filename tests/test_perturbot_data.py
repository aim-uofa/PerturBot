"""Offline checks with an indexed, next-state PiperX dataset and reviewed-edit stand-ins."""

import dataclasses
import json
import sys
from types import ModuleType
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from openpi.models import tokenizer
from openpi.training import config
from openpi.training import perturbot_data as pb
from openpi.training import provenance


class Episodes:
    def __init__(self):
        self.episode_data_index = {"from": [0, 20, 40, 60], "to": [20, 40, 60, 80]}

    def __getitem__(self, i):
        episode, frame = divmod(i, 20)
        image = np.zeros((3, 4, 6), np.float32)
        return {
            "episode_index": episode,
            "frame_index": frame,
            "state": np.full(14, i, np.float32),
            "action": np.repeat(np.arange(i + 1, i + 17, dtype=np.float32)[:, None], 14, axis=1),
            "action_is_pad": np.arange(frame, frame + 16) >= 20,
            "image": image,
            "wrist_left_image": image,
            "wrist_right_image": image,
            "prompt": "incorrect original goal",
        }


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "windows.json"
    records = []
    for i, split in enumerate(("train", "train", "val", "eval")):
        seg = {"start": 1, "stop": 18, "brief": f"brief {i}", "reviewed": True}
        if split == "train":
            seg.update(detailed=f"detail {i}", wrist="right" if i else "left", edit_dir=str(i))
            (tmp_path / str(i)).mkdir()
            for frame in (1, 2, 3):
                Image.new("RGB", (6, 4), (frame, 1, 2)).save(tmp_path / str(i) / f"{frame:06d}.png")
        records.append(
            {
                "episode_index": i,
                "recording_id": f"r{i}",
                "scene_id": f"s{i}",
                "source": "failed_execution" if i == 1 else "demo",
                "split": split,
                "segments": [seg, {"start": 18, "stop": 20}],
            }
        )
    path.write_text(json.dumps({"repo_id": "local/piperx", "episodes": records}))
    return path


def windows(path, rates=(0, 0, 0), **kwargs):
    return pb.PerturBotDataset(Episodes(), "local/piperx", str(path), rates, 16, **kwargs)


def test_boundaries_replacement_and_reviewed_inputs(manifest):
    assert len(windows(manifest)) == 2
    for rho in (0, 1):
        dataset = windows(manifest, (1, 1, rho))
        assert len(dataset) == 2
        sample = dataset[1]
        frame = sample["frame_index"]
        assert frame in (1, 2)
        assert sample["prompt"] == f"detail {rho}"
        assert sample["episode_index"] == rho
        side, other = ("right", "left") if rho else ("left", "right")
        assert sample[f"wrist_{side}_image"][0, 0, 0] == frame
        raw = Episodes()[rho * 20 + frame]
        for key in ("state", "action", "image", f"wrist_{other}_image"):
            np.testing.assert_array_equal(sample[key], raw[key])
    assert windows(manifest)[1]["action"][-1, 0] == 18
    assert windows(manifest, (0, 0, 1))[0]["prompt"] == "brief 1"


def test_seeded_shared_probabilities(manifest):
    def draws():
        dataset = windows(manifest, (0.4, 0.6, 0.3), seed=41)
        for i in range(2000):
            sample = dataset[i % len(dataset)]
            aux = sample["episode_index"]
            side = "right" if aux else "left"
            yield aux, sample[f"wrist_{side}_image"].any(), sample["prompt"].startswith("detail")

    samples = np.array(list(draws()))
    np.testing.assert_array_equal(samples, list(draws()))
    assert samples[:, 0].mean() == pytest.approx(0.3, abs=0.04)
    for source in (0, 1):
        np.testing.assert_allclose(samples[samples[:, 0] == source, 1:].mean(0), [0.4, 0.6], atol=0.06)


def test_holdouts_and_stats(manifest):
    assert pb.split_episodes(pb.read_episodes(str(manifest), "local/piperx")) == ([0, 1], [2])
    val = windows(manifest, (1, 1, 1), episodes=[2])
    assert [s["prompt"] for s in val] == ["brief 2", "brief 2"]
    assert not val[0]["wrist_left_image"].any()
    for ids in ([0], [2, 3], [3]):
        with pytest.raises(ValueError, match="manifest split"):
            windows(manifest, episodes=ids)
    with pytest.raises(ValueError, match="Normalization"):
        windows(manifest, episodes=[2], for_stats=True)
    for rho, indices in ((0, [1, 2]), (0.2, [1, 2, 21, 22]), (1, [21, 22])):
        stats = windows(manifest, (1, 1, rho), for_stats=True)
        assert [s["state"][0] for s in stats] == indices


@pytest.mark.parametrize("field", ["scene_id", "recording_id"])
def test_reject_split_leakage(manifest, field):
    data = json.loads(manifest.read_text())
    data["episodes"][3][field] = data["episodes"][1][field]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=field):
        windows(manifest)


@pytest.mark.parametrize("rates", [None, (0, 0), (-0.1, 0, 0), (0, 2, 0), (0, 0, np.nan)])
def test_require_all_rates(manifest, rates):
    with pytest.raises(ValueError, match="perturbot_rates"):
        windows(manifest, rates)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"start": -1}, "segment"),
        ({"stop": 19}, "overlapping"),
        ({"stop": 21}, "segment"),
        ({"reviewed": False}, "Unreviewed"),
        ({"brief": ""}, "brief"),
        ({"detailed": None}, "detailed"),
        ({"wrist": "head"}, "wrist"),
        ({"edit_dir": "missing"}, "edit"),
    ],
)
def test_no_silent_fallback(manifest, change, error):
    data = json.loads(manifest.read_text())
    data["episodes"][1]["segments"][0].update(change)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        windows(manifest, (0.2, 0.2, 0.2))


def test_loader_and_norm_entry_point(manifest, monkeypatch, tmp_path):
    # No LeRobot installation, tokenizer download or GPU is needed for the synthetic integration test.
    try:
        import lerobot  # noqa: F401
    except ModuleNotFoundError:
        for name in ("lerobot", "lerobot.common", "lerobot.common.datasets", "lerobot.common.datasets.lerobot_dataset"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
    from openpi.training import data_loader
    from scripts import compute_norm_stats

    def open_dataset(repo_id, *, delta_timestamps, episodes):
        assert episodes is None
        assert delta_timestamps == {"action": [i / 15 for i in range(16)]}
        return Episodes()

    meta = SimpleNamespace(fps=30)
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDatasetMetadata", lambda _: meta, raising=False)
    monkeypatch.setattr(data_loader.lerobot_dataset, "LeRobotDataset", open_dataset, raising=False)

    def tokenize(prompt, state):
        assert state.shape == (14,)
        return np.array([int(prompt[-1])], np.int32), np.array([True])

    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", lambda _: SimpleNamespace(tokenize=tokenize))
    recipe = config.get_config("pi05_piperx_paper")
    for name in ("pi05_piperx", "pi05_piperx_absolute"):
        assert config.get_config(name).data.base_config.expected_fps is None
    with pytest.raises(ValueError, match="15 Hz"):
        data_loader.create_torch_dataset(recipe.data.create(tmp_path, recipe.model), 16, recipe.model)
    meta.fps = 15
    options = {"perturbot_manifest": str(manifest), "perturbot_rates": (0.4, 0.6, 0.3)}
    recipe = dataclasses.replace(
        recipe, data=dataclasses.replace(recipe.data, **options), assets_base_dir=str(tmp_path)
    )
    with pytest.raises(ValueError, match="provenance"):
        provenance.validate_norm_stats(recipe)
    compute_norm_stats.main(config_name=recipe.name, assets_base_dir=tmp_path, num_workers=0, **options)
    provenance.validate_norm_stats(recipe)
    data = recipe.data.create(recipe.assets_dirs, recipe.model)
    np.testing.assert_allclose(data.norm_stats["state"].mean, 11.5)
    np.testing.assert_allclose(data.norm_stats["actions"].mean[:12], 8.5)
    ids = data_loader.compute_train_val_episodes(data.repo_id, 0, perturbot_manifest=str(manifest))
    assert ids == ([0, 1], [2])
    recipe = dataclasses.replace(recipe, batch_size=2, num_workers=0)
    for i, split in enumerate(ids):
        loader = data_loader.create_data_loader(recipe, shuffle=i == 0, num_batches=1, episodes=split)
        [(obs, actions)] = list(loader)
        assert actions.shape == (2, 16, 32)
        assert obs.images["base_0_rgb"].shape == (2, 224, 224, 3)
        assert np.all((np.asarray(obs.tokenized_prompt) == 2) == (i == 1))
    with pytest.raises(ValueError, match="val_episodes_frac"):
        provenance.validate_norm_stats(dataclasses.replace(recipe, val_episodes_frac=0.1))
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="perturbot"):
        provenance.validate_norm_stats(recipe)
