# GroundFscore on held-out paired inputs

GroundFscore measures whether a policy stays stable under irrelevant edits
and responds in the right direction to relevant edits. The [evaluator](../scripts/groundfscore.py)
implements [§3.3, Eqs. (3)–(4)](https://arxiv.org/abs/2610.04616v1).
It reports vision (`V`), language (`L`) and motor context (`A`) separately.
This is not a rollout success rate. The original held-out pairs, checkpoint
predictions and fine-tuned weights are not included.

## Try it with NumPy only

From the repository root, with Python 3.11+ and NumPy:

```bash
python scripts/groundfscore.py --demo --save-predictions example.npz
python scripts/groundfscore.py --predictions example.npz
```

Both commands print the same JSON. The example is **synthetic**, not a paper
result. For each of two observations the base prediction is `(0, 0)`, the
expert action is `(1, 0)` and the edited expert action is `(1, 1)`.

| Family | Predicted behavior | R | S | GF | GF-Full |
| --- | --- | ---: | ---: | ---: | ---: |
| V | No null response, exact causal change | 0 | 1 | 1 | 1 |
| L | As above, but add `(0.5, 0)` to both edited predictions on the first observation | 1/4 | 1 | 6/7 | 3/4 |
| A | Ignore both edits | 0 | 0 | 0 | 0 |

The unweighted means are `mean_GF = 13/21` and `mean_GF_full = 7/12`.
In L, the extra motion is orthogonal to the required change. It does not
reduce the directional sensitivity, but it does reduce the full-error score.

## Calculation

Flatten each normalized action chunk across **all** time steps and physical
coordinates. For each observation let $d_0$ and $d_1$ be the null and causal
predictions minus the same base prediction. Let $a$ be the original expert
chunk and $t$ the edited expert chunk minus $a$. Use the following quantities
within each family:

$$
R = \mathrm{clip}_{[0,1]}\left(\mathrm{mean}_{i}
\frac{\|d_{0,i}\|_2}{\max(\|a_i\|_2, 0.1\,\mathrm{median}_j\|a_j\|_2)}\right)
$$

$$
S = \mathrm{clip}_{[0,1]}\left(\mathrm{mean}_{i\in K}
\frac{\langle d_{1,i},t_i\rangle}{\|t_i\|_2^2}\right),\qquad
GF = \frac{2(1-R)S}{(1-R)+S}.
$$

Compute the median target norm over **all** observations. The set $K$ contains
indices of nonzero targets whose norms are **at least** 0.2 times that median.
Only the causal term uses this subset. Clip **after** averaging, retaining
negative projections in the mean. The harmonic mean is zero if both inputs
are zero. Undefined null denominators or an empty causal set raise errors.
`n` and `causal_kept` report the two sample counts.

**GF-Full** is a separate robustness check, not a replacement for Eq. (4).
It keeps the same null term and filtering but penalizes overshoot and
orthogonal error. Substitute the following `S_full` for `S` to get `GF_full`:

$$
S_{\mathrm{full}} = \mathrm{clip}_{[0,1]}\left(1-\mathrm{mean}_{i\in K}
\frac{\|d_{1,i}-t_i\|_2}{\|t_i\|_2}\right).
$$

## Score your own predictions

For one family, call `score_family(base, null, causal, expert, edited_expert)`
from `scripts.groundfscore`. For all three, use `score_predictions(data)`
with a dictionary or run `--predictions pairs.npz`. The 11 required arrays
must be finite, real, aligned by observation and have the same shape
`[N, horizon, action_dim]`. Use **chunks**, not precomputed differences.

| NPZ keys | Contents |
| --- | --- |
| `base`, `expert` | Original policy prediction and original expert recording |
| `V_null`, `L_null`, `A_null` | Policy predictions under action-preserving edits |
| `V_causal`, `L_causal`, `A_causal` | Policy predictions under action-changing edits |
| `V_expert`, `L_expert`, `A_expert` | Corresponding causal expert recordings from the same initial state |

Export with `np.savez_compressed("pairs.npz", **data)`. `seed` and `synthetic`
are optional scalar metadata. Never include padding, robot-space commands or
object arrays. A cache must come from paired passes with shared sampling noise;
this cannot be verified from predictions alone. Demonstrations alone are
insufficient because they contain no policy responses.

## Run paired checkpoint inference

Use the [full environment](../README.md#quick-start) for the JAX
`pi05_piperx_paper` recipe. `--save-predictions` is optional. It writes a
new file with normalized predictions, expert chunks and the seed, without
images or prompts. Treat the expert data as part of your held-out set.

```bash
uv run --frozen scripts/groundfscore.py \
  --checkpoint checkpoints/pi05_piperx_paper/mix/15000 \
  --manifest probes/cases.json --seed 42 --save-predictions pairs.npz
python scripts/groundfscore.py --predictions pairs.npz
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
positions from each target (first 12 dimensions), leave the two grippers
absolute, then apply the training quantile transform
`2 * (x - q01) / (q99 - q01 + 1e-6) - 1` using the checkpoint's action statistics.
Do not include the model's 18 padding dimensions.
For a causal edit use a matched alternative expert recording; never use the
model's own outputs as references. Verify that null edits preserve the correct
action, causal edits change it, and recording/scene IDs and visual decoys do
not overlap training. The evaluator cannot establish those facts from tensors.

The paper uses 100 held-out observations. Report the actual count and seed.
Keep the probe ordering fixed across runs. A shared `(16,32)` noise draw per
observation is used for the original and all six edits. The evaluator keeps
only the first 14 coordinates before output unnormalization.

Run `python -m pytest -q tests/test_groundfscore.py` in the full environment.
With just NumPy and pytest, add `-k 'not model_space'` to skip the JAX integration test.
