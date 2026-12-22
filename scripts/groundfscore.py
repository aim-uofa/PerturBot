"""Offline GroundFscore, §3.3. See docs/groundfscore.md for the paired-input contract."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

FAMILIES = ("V", "L", "A")


def _harmonic(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score_family(base, null, causal, expert, edited_expert) -> dict:
    """Eqs. (3)-(4) for one family; one null and one causal edit per observation."""
    arrays = [np.asarray(a) for a in (base, null, causal, expert, edited_expert)]
    if any(a.dtype.kind not in "iuf" for a in arrays):
        raise ValueError("Expected real numeric action chunks.")
    shape = arrays[0].shape
    if len(shape) != 3 or not all(shape) or any(a.shape != shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected matching finite, nonempty [N, horizon, action_dim] chunks.")
    base, null, causal, expert, edited_expert = (a.astype(np.float64, copy=False).reshape(shape[0], -1) for a in arrays)
    reference = np.linalg.norm(expert, axis=1)
    denom = np.maximum(reference, 0.1 * np.median(reference))
    if np.any(denom == 0):
        raise ValueError("Zero median reference norm: the null response is undefined.")
    delta = edited_expert - expert
    magnitude = np.linalg.norm(delta, axis=1)
    keep = (magnitude > 0) & (magnitude >= 0.2 * np.median(magnitude))
    if not keep.any():
        raise ValueError("No nonzero causal edit survives the threshold.")
    response = np.linalg.norm(null - base, axis=1) / denom
    change = (causal - base)[keep]
    sensitivity = np.sum(change * delta[keep], axis=1) / magnitude[keep] ** 2
    # GF-Full is a separate diagnostic: penalize overshoot and orthogonal motion too.
    relative_error = np.linalg.norm(change - delta[keep], axis=1) / magnitude[keep]
    # Clip the expectations, not individual examples. Null responses use all observations.
    r = float(np.clip(response.mean(), 0, 1))
    s = float(np.clip(sensitivity.mean(), 0, 1))
    s_full = float(np.clip(1 - relative_error.mean(), 0, 1))
    return {
        "R": r,
        "S": s,
        "GF": _harmonic(1 - r, s),
        "S_full": s_full,
        "GF_full": _harmonic(1 - r, s_full),
        "n": len(reference),
        "causal_kept": int(keep.sum()),
    }


def score_predictions(data) -> dict:
    """Score a mapping of normalized chunks, including a NumPy NPZ opened without pickle."""
    required = {"base", "expert"} | {f"{key}_{field}" for key in FAMILIES for field in ("null", "causal", "expert")}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"Missing prediction arrays: {', '.join(sorted(missing))}")
    base, expert = data["base"], data["expert"]
    results = {
        key: score_family(base, data[f"{key}_null"], data[f"{key}_causal"], expert, data[f"{key}_expert"])
        for key in FAMILIES
    }
    for metric in ("GF", "GF_full"):
        results[f"mean_{metric}"] = float(np.mean([results[key][metric] for key in FAMILIES]))
    if "seed" in data:
        results["seed"] = int(np.asarray(data["seed"]).item())
    if "synthetic" in data:
        results["synthetic"] = bool(np.asarray(data["synthetic"]).item())
    return results


def demo_predictions() -> dict:
    """Two synthetic observations: ideal, orthogonal error, and no response."""
    expert = np.array([[[1.0, 0.0]], [[1.0, 0.0]]])
    target = np.array([[[0.0, 1.0]], [[0.0, 1.0]]])
    base = np.zeros_like(expert)
    data = {"base": base, "expert": expert, "synthetic": True}
    for key in FAMILIES:
        data[f"{key}_expert"] = expert + target
        data[f"{key}_null"] = base
        data[f"{key}_causal"] = target
    error = np.array([[[0.5, 0.0]], [[0.0, 0.0]]])
    data["L_null"] = error
    data["L_causal"] = target + error
    data["A_causal"] = base
    return data


def collect_predictions(policy, cases, *, seed: int = 0) -> dict:
    """PiperX paper recipe: share one flow noise draw across all seven passes per case."""
    rng = np.random.default_rng(seed)
    chunks = defaultdict(list)
    for case in cases:
        noise = rng.standard_normal((16, 32), dtype=np.float32)

        def predict(observation, noise=noise):
            output = policy.infer_normalized(observation, noise=noise)
            if output.shape != (16, 32):
                raise ValueError("Expected paper-config normalized output of shape (16, 32).")
            return output[:, :14].copy()

        chunks["base"].append(predict(case["base"]))
        chunks["expert"].append(case["expert"])
        for key in FAMILIES:
            edit = case[key]
            chunks[f"{key}_null"].append(predict(edit["null"]))
            chunks[f"{key}_causal"].append(predict(edit["causal"]))
            chunks[f"{key}_expert"].append(edit["expert"])
    if not chunks:
        raise ValueError("Empty probe set.")
    return {**{key: np.stack(rows) for key, rows in chunks.items()}, "seed": seed}


def evaluate(policy, cases, *, seed: int = 0) -> dict:
    return score_predictions(collect_predictions(policy, cases, seed=seed))


def load_cases(manifest: Path):
    from openpi.policies.piperx_inference import load_observation

    def observation(entry):
        return load_observation(manifest.parent / entry["file"], entry["prompt"])

    def expert(entry):
        return np.load(manifest.parent / entry["expert"], allow_pickle=False)

    for row in json.loads(manifest.read_text()):
        case = {"base": observation(row["base"]), "expert": expert(row)}
        for key in FAMILIES:
            edit = row[key]
            case[key] = {
                "null": observation(edit["null"]),
                "causal": observation(edit["causal"]),
                "expert": expert(edit),
            }
        yield case


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Run the hand-checkable synthetic example.")
    source.add_argument("--predictions", type=Path, help="Score normalized predictions and expert chunks from NPZ.")
    source.add_argument("--checkpoint", help="Run paired inference with a pi05_piperx_paper checkpoint.")
    parser.add_argument("--manifest", type=Path, help="Paired inputs for --checkpoint.")
    parser.add_argument("--seed", type=int, help="Flow noise seed for --checkpoint (default: 0).")
    parser.add_argument("--save-predictions", type=Path, help="Write a new NPZ from --checkpoint or --demo.")
    args = parser.parse_args(argv)
    if args.checkpoint is None and (args.manifest is not None or args.seed is not None):
        parser.error("--manifest and --seed are only used with --checkpoint")
    if args.checkpoint is not None and args.manifest is None:
        parser.error("--checkpoint requires --manifest")
    if args.save_predictions is not None:
        if args.predictions is not None or args.save_predictions.suffix != ".npz":
            parser.error("--save-predictions requires a .npz path and --checkpoint or --demo")
        if args.save_predictions.exists():
            parser.error(f"Refusing to overwrite {args.save_predictions}")

    if args.predictions is not None:
        with np.load(args.predictions, allow_pickle=False) as data:
            result = score_predictions(data)
    else:
        if args.demo:
            data = demo_predictions()
        else:
            from openpi.policies.piperx_inference import load_policy

            policy = load_policy(args.checkpoint, config_name="pi05_piperx_paper", num_steps=10)
            data = collect_predictions(policy, load_cases(args.manifest), seed=args.seed or 0)
        result = score_predictions(data)
        if args.save_predictions is not None:
            with args.save_predictions.open("xb") as stream:
                np.savez_compressed(stream, **data)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
