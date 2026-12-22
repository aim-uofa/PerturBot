"""Check locally generated normalization provenance before creating a training run."""

import hashlib
import json
import logging
from pathlib import Path

from openpi.training import perturbot_data


def perturbot_info(config) -> dict | None:
    manifest = getattr(config.data, "perturbot_manifest", None)
    rates = getattr(config.data, "perturbot_rates", None)
    perturbot_data.validate_rates(manifest, rates)
    if manifest is None:
        return None
    if config.val_episodes_frac:
        raise ValueError("Use the PerturBot manifest split with val_episodes_frac=0.")
    return {"manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(), "rates": list(rates)}


def validate_norm_stats(config) -> None:
    perturbot = perturbot_info(config)
    if config.data.repo_id == "fake":
        return
    assets_dir = str(config.data.assets.assets_dir or config.assets_dirs)
    if "://" in assets_dir:
        if perturbot:
            raise ValueError("PerturBot requires local normalization stats with provenance.")
        return  # Remote upstream assets may not have this release's provenance sidecar.
    asset_id = config.data.assets.asset_id or config.data.repo_id
    if not asset_id:
        return
    info_path = Path(assets_dir) / asset_id / "norm_stats_info.json"
    if not info_path.exists():
        if perturbot:
            raise ValueError("Missing PerturBot normalization provenance. Recompute training statistics.")
        logging.warning("No normalization provenance sidecar found; verify dataset and action convention manually.")
        return
    info = json.loads(info_path.read_text())
    expected = {
        "repo_id": config.data.repo_id,
        "action_horizon": config.model.action_horizon,
        "extra_delta_transform": getattr(config.data, "extra_delta_transform", None),
        "val_episodes_frac": config.val_episodes_frac,
        "perturbot": perturbot,
    }
    if config.val_episodes_frac > 0:
        expected["seed"] = config.seed
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(
                f"Normalization provenance mismatch for {key}: stats={info.get(key)!r}, training={value!r}. "
                "Recompute statistics with the same dataset, action convention and split settings."
            )
    if info.get("max_frames") is not None:
        raise ValueError(
            "Limited-frame statistics are for smoke tests. Recompute without --max-frames before training."
        )
