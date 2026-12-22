# GroundFscore on held-out paired inputs

This implements [§3.3, Eqs. (3)–(4)](https://arxiv.org/abs/2610.04616v1)
for the JAX `pi05_piperx_paper` recipe. It is an offline diagnostic, not a
rollout success rate. No original probes or scores ship with this code.

```bash
uv run --frozen scripts/groundfscore.py \
  --checkpoint checkpoints/pi05_piperx_paper/mix/15000 \
  --manifest probes/cases.json --seed 42
```

Supply a JSON array. Each entry represents one held-out observation, with one
null and one causal edit per family. Paths are relative to the manifest:

```json
[
  {
    "base": {"file": "scene.npz", "prompt": "Lift the mug."},
    "expert": "original.npy",
    "V": {
      "null": {"file": "decoy.npz", "prompt": "Lift the mug."},
      "causal": {"file": "moved.npz", "prompt": "Lift the mug."},
      "expert": "moved.npy"
    },
    "L": {
      "null": {"file": "scene.npz", "prompt": "Raise the mug."},
      "causal": {"file": "scene.npz", "prompt": "Push the mug."},
      "expert": "push.npy"
    },
    "A": {
      "null": {"file": "equivalent.npz", "prompt": "Lift the mug."},
      "causal": {"file": "changed.npz", "prompt": "Lift the mug."},
      "expert": "changed.npy"
    }
  }
]
```

Use [synchronized observation NPZs](inference.md) with `image`, `wrist_left_image`,
`wrist_right_image`, `state`. Every expert NPY must be a **normalized** `(16,14)`
action chunk, not a delta between recordings. Use the checkpoint's action
convention and statistics: subtract the corresponding observation's joint
positions from each target, leave grippers absolute, then apply the same
quantile transform as training. Do not include the model's 18 padding dimensions.
For a causal edit use a matched alternative expert recording; never use the
model's own outputs as references. Verify that null edits preserve the correct
action, causal edits change it, and recording/scene IDs and visual decoys do
not overlap training. The evaluator cannot establish those facts from tensors.

The paper uses 100 held-out observations. Smaller sets are accepted for tests;
report the actual count and seed. A shared `(16,32)` noise draw per observation
is used for the original and all six edits. The score flattens complete chunks
over time and physical coordinates, before output unnormalization. Within each
family we floor reference norms at 0.1 times their median and discard causal
changes strictly below 0.2 times their median or exactly zero. Null responses
still use all cases. Clip the **means** of response and signed projection to
`[0,1]`, then take the harmonic mean of `1-R` and `S` (zero if both are zero).
We report per-family counts and the unweighted mean of the three scores.
Undefined reference denominators or an empty causal set raise errors.

`python -m pytest -q tests/test_groundfscore.py` checks the equations and noise
sharing using synthetic inputs. Keep the probe ordering fixed across runs.
