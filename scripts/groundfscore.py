"""Offline GroundFscore, §3.3. See docs/groundfscore.md for the paired-input contract."""

import argparse
import json
from pathlib import Path

import numpy as np

FAMILIES = ("V", "L", "A")


def score_family(base, null, causal, expert, edited_expert) -> dict:
    """Eqs. (3)-(4) for one family; one null and one causal edit per observation."""
    arrays = [np.asarray(a, dtype=np.float64) for a in (base, null, causal, expert, edited_expert)]
    shape = arrays[0].shape
    if len(shape) != 3 or not all(shape) or any(a.shape != shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Expected matching finite, nonempty [N, horizon, action_dim] chunks.")
    base, null, causal, expert, edited_expert = (a.reshape(shape[0], -1) for a in arrays)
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
    sensitivity = np.sum((causal - base)[keep] * delta[keep], axis=1) / magnitude[keep] ** 2
    # Clip the expectations, not individual examples. Null responses use all observations.
    r = float(np.clip(response.mean(), 0, 1))
    s = float(np.clip(sensitivity.mean(), 0, 1))
    precision = 1 - r
    gf = 2 * s * precision / (s + precision) if s + precision else 0.0
    return {"R": r, "S": s, "GF": gf, "n": len(reference), "causal_kept": int(keep.sum())}


def evaluate(policy, cases, *, seed: int = 0) -> dict:
    """PiperX paper recipe: share one flow noise draw across all seven passes per case."""
    rng = np.random.default_rng(seed)
    pairs = {key: [] for key in FAMILIES}
    for case in cases:
        noise = rng.standard_normal((16, 32), dtype=np.float32)

        def predict(observation, noise=noise):
            output = policy.infer_normalized(observation, noise=noise)
            if output.shape != (16, 32):
                raise ValueError("Expected paper-config normalized output of shape (16, 32).")
            return output[:, :14]

        base = predict(case["base"])
        for key in FAMILIES:
            edit = case[key]
            pairs[key].append((base, predict(edit["null"]), predict(edit["causal"]), case["expert"], edit["expert"]))
    if not pairs["V"]:
        raise ValueError("Empty probe set.")
    results = {key: score_family(*zip(*rows, strict=True)) for key, rows in pairs.items()}
    return {**results, "mean_GF": float(np.mean([v["GF"] for v in results.values()])), "seed": seed}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from openpi.policies.piperx_inference import load_policy

    policy = load_policy(args.checkpoint, config_name="pi05_piperx_paper", num_steps=10)
    print(json.dumps(evaluate(policy, load_cases(args.manifest), seed=args.seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
