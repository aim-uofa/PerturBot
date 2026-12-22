"""Reviewed PiperX windows for Eq. (2). The manifest, not LeRobot task text, supplies both labels."""

import dataclasses
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch


def validate_rates(manifest, rates):
    if manifest is None and rates is None:
        return
    if not manifest or rates is None or len(rates) != 3 or not all(0 <= p <= 1 for p in rates):
        raise ValueError("Supply perturbot_manifest and three explicit perturbot_rates (p_V, p_C, rho) in [0, 1].")


def read_episodes(manifest: str, repo_id: str) -> dict[int, dict]:
    data = json.loads(Path(manifest).read_text())
    if data.get("repo_id") != repo_id:
        raise ValueError("PerturBot manifest repo_id does not match the LeRobot dataset.")
    episodes = {}
    splits = {}
    for ep in data["episodes"]:
        index, split = ep["episode_index"], ep["split"]
        if type(index) is not int or index < 0 or index in episodes:
            raise ValueError(f"Invalid or duplicate episode_index: {index}")
        if split not in ("train", "val", "eval") or ep["source"] not in ("demo", "random_motion", "failed_execution"):
            raise ValueError(f"Invalid split or source in episode {index}")
        for field in ("recording_id", "scene_id"):
            value = ep[field]
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"Invalid {field} in episode {index}")
            if splits.setdefault((field, value), split) != split:
                raise ValueError(f"{field} {value!r} spans multiple splits.")
        episodes[index] = ep
    return episodes


def split_episodes(episodes: dict[int, dict]) -> tuple[list[int], list[int]]:
    train = sorted(i for i, ep in episodes.items() if ep["split"] == "train")
    val = sorted(i for i, ep in episodes.items() if ep["split"] == "val" and ep["source"] == "demo")
    return train, val


@dataclasses.dataclass(frozen=True)
class _Window:
    index: int
    episode: int
    frame: int
    segment: dict
    edit: Path | None


class PerturBotDataset:
    """Wrap an unfiltered LeRobot dataset with its usual H-step action query."""

    def __init__(
        self,
        dataset,
        repo_id: str,
        manifest: str,
        rates: tuple[float, float, float],
        horizon: int,
        *,
        episodes: list[int] | None = None,
        seed: int = 0,
        for_stats: bool = False,
    ):
        validate_rates(manifest, rates)
        records = read_episodes(manifest, repo_id)
        train, val = split_episodes(records)
        validating = episodes is not None and episodes == val and bool(val)
        if episodes is not None and not validating and episodes != train:
            raise ValueError("Use the exact manifest split, not a random episode holdout.")
        if validating and for_stats:
            raise ValueError("Normalization must use the training split.")
        self.dataset = dataset
        self.horizon = horizon
        self.seed = seed
        self.rng = None
        self.p_v, self.p_c, self.rho = (0, 0, 0) if validating else rates
        self.demo = []
        self.extra = []
        root = Path(manifest).resolve().parent
        bounds = dataset.episode_data_index
        for i in val if validating else train:
            ep = records[i]
            dest = self.demo if ep["source"] == "demo" else self.extra
            if dest is self.extra and not self.rho:
                continue
            if i >= len(bounds["from"]):
                raise ValueError(f"Unknown LeRobot episode {i}")
            offset, end = int(bounds["from"][i]), int(bounds["to"][i])
            previous = 0
            for seg in ep["segments"]:
                start, stop = seg["start"], seg["stop"]
                if type(start) is not int or type(stop) is not int or not previous <= start < stop <= end - offset:
                    raise ValueError(f"Invalid or overlapping segment in episode {i}: [{start}, {stop})")
                previous = stop
                if stop - start < horizon:
                    continue  # No complete action chunk; never pad or cross the boundary.
                if seg.get("reviewed") is not True:
                    raise ValueError(f"Unreviewed segment in episode {i}")
                for key in ("brief", "detailed") if self.p_c else ("brief",):
                    if not isinstance(seg.get(key), str) or not seg[key].strip():
                        raise ValueError(f"Missing {key} instruction in episode {i}")
                if self.p_v and (seg.get("wrist") not in ("left", "right") or not seg.get("edit_dir")):
                    raise ValueError(f"V requires reviewed wrist edits in episode {i}")
                for frame in range(start, stop - horizon + 1):
                    edit = None
                    if self.p_v:
                        edit = (root / seg["edit_dir"] / f"{frame:06d}.png").resolve()
                        if not edit.is_relative_to(root) or not edit.is_file():
                            raise ValueError(f"Missing or out-of-tree wrist edit: {edit}")
                    dest.append(_Window(offset + frame, i, frame, seg, edit))
        if not self.demo or (self.rho and not self.extra):
            raise ValueError("Need complete demo windows and, when rho > 0, complete auxiliary windows.")
        if for_stats:
            # Enumerate the active training populations exactly once, without stochastic replacements.
            self.demo = self.extra if self.rho == 1 else self.demo + self.extra
            self.p_v = self.p_c = self.rho = 0

    def __len__(self):
        return len(self.demo)

    def __getitem__(self, index):
        if self.rng is None:
            worker = torch.utils.data.get_worker_info()
            self.rng = random.Random(self.seed if worker is None else worker.seed)
        window = self.demo[index]
        if self.rng.random() < self.rho:
            window = self.rng.choice(self.extra)
        seg = window.segment
        sample = dict(self.dataset[window.index])
        if int(sample["episode_index"]) != window.episode or int(sample["frame_index"]) != window.frame:
            raise ValueError("LeRobot episode/frame alignment does not match the manifest.")
        actions = np.asarray(sample["action"])
        if (
            actions.shape != (self.horizon, 14)
            or not np.isfinite(actions).all()
            or np.any(np.asarray(sample.get("action_is_pad", False)))
        ):
            raise ValueError("Expected a complete, finite, unpadded PiperX action chunk.")
        sample["action"] = actions.copy()  # DeltaActions mutates its input in place.
        sample["prompt"] = seg["detailed" if self.rng.random() < self.p_c else "brief"]
        if self.rng.random() < self.p_v:
            key = f"wrist_{seg['wrist']}_image"
            shape = sample[key].shape
            hw = shape[:2] if shape[-1] == 3 else shape[1:]
            with Image.open(window.edit) as image:
                if image.mode != "RGB" or image.size != (hw[1], hw[0]):
                    raise ValueError(f"Expected a matching RGB wrist edit: {window.edit}")
                sample[key] = np.array(image)
        return sample
