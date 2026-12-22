# PerturBot V/C/R input contract

This is an opt-in implementation of §3.2 and Appendices B–E for the
[PiperX JAX recipe](paper_training.md). For downloading the public 15 Hz
PiperX dataset ([`MingyuLiu/PerturBot`](https://huggingface.co/datasets/MingyuLiu/PerturBot))
and generating/verifying C captions, V wrist edits, and R manifests from
scratch, see the [Annotation Pipeline guide](annotation_pipeline.md). Supply **one** [LeRobot v2.1 repo](training.md) containing
the original synchronized observations and next-state actions, plus a separate
JSON sidecar. `pi05_piperx_paper` checks for **15 Hz** metadata even without
the sidecar. Prepare actual control-aligned data; changing the FPS field alone
is not resampling. The two legacy recipes have no new FPS restriction.

## Before loading

Split by original recording **and** scene group before segmentation or editing.
Use stable IDs for all derivatives. Keep evaluation layouts and probe decoys
out of training. Screen out unusable footage; annotate each retained atomic
behavior from the full timestamped recording. Example sidecar `windows.json`
(illustrative records, not enough windows for a training batch):

```json
{
  "repo_id": "local/mix",
  "episodes": [
    {
      "episode_index": 0, "recording_id": "take01", "scene_id": "layoutA",
      "split": "train", "source": "demo",
      "segments": [
        {"start": 4, "stop": 22, "reviewed": true,
         "brief": "Pick up the mug.",
         "detailed": "The left hand closes around the body of the upright blue mug left of the tray.",
         "wrist": "left", "edit_dir": "edits/take01"}
      ]
    },
    {
      "episode_index": 1, "recording_id": "take02", "scene_id": "layoutB",
      "split": "train", "source": "failed_execution",
      "segments": [
        {"start": 0, "stop": 16, "reviewed": true,
         "brief": "Move left and open the hand.",
         "detailed": "The empty right hand moves left beside the bowl and opens.",
         "wrist": "right", "edit_dir": "edits/take02"}
      ]
    },
    {
      "episode_index": 2, "recording_id": "take03", "scene_id": "layoutC",
      "split": "val", "source": "demo",
      "segments": [{"start": 0, "stop": 17, "reviewed": true, "brief": "Lift the cup."}]
    }
  ]
}
```

- Use unique zero-based LeRobot `episode_index` values, splits `train`, `val`
  or `eval`, and sources `demo`, `random_motion` or `failed_execution`.
  Unlisted episodes and `eval` are never sampled. A recording or scene ID
  appearing in multiple splits is an error. Never train on this combined repo
  without the sidecar: the ordinary loader does not know these exclusions.
- `start` and `stop` bound **action rows** `[start, stop)` in the converted
  episode, not raw camera indices or seconds. Include a row only if its whole
  transition, including the next-state target, belongs to the skill. Use sorted,
  nonoverlapping spans. Gaps are allowed. For horizon H, starts run through
  `stop - H` inclusive; spans shorter than H contribute nothing. No padding.
- `reviewed: true` attests to synchronization, valid recorded actions, labels
  and any edits. Both sources need a local `brief`, never the failed task's
  original goal. With C enabled, also supply `detailed`: same behavior, visible
  hand/opening state, operation, distinguishing attributes, position, initial
  state and grasp point as applicable. Check token truncation including state.
- With V enabled, supply `wrist` (`left` or `right`) and an `edit_dir` beneath
  the JSON directory. Provide a matching-size RGB PNG for **every eligible
  start** on both training sources, named by episode-local frame index. At H=16,
  the example needs `edits/take01/000004.png` through `000006.png` and
  `edits/take02/000000.png`. Use real reviewed edits of that exact wrist frame:
  vary distractors independently of the instruction, off the grasp path, keeping
  the target, spatial relations, contact evidence and collision constraints
  intact. Missing coverage is an error, not a fallback to clean frames.

## Run

From the repo root, in Bash, set `P_V`, `P_C`, `RHO` to your validation-selected
probabilities in `[0,1]`. Appendix F reports relative levels, not the three
absolute rates. For a segmented demo-only baseline set `P_V=0 P_C=0 RHO=0`.
Use a distinct asset ID and experiment name per condition.

```bash
export HF_LEROBOT_HOME="$PWD/data/lerobot"
manifest="$PWD/data/windows.json"
rates=("${P_V:?set P_V}" "${P_C:?set P_C}" "${RHO:?set RHO}")
JAX_PLATFORMS=cpu uv run --frozen scripts/compute_norm_stats.py \
  --config-name pi05_piperx_paper --repo-id local/mix --asset-id mix \
  --perturbot-manifest "$manifest" --perturbot-rates "${rates[@]}"
CONFIG_NAME=pi05_piperx_paper bash scripts/train_8gpu.sh \
  --exp-name mix --data.repo-id local/mix --data.assets.asset-id mix \
  --data.perturbot-manifest "$manifest" --data.perturbot-rates "${rates[@]}"
```

Leave `--val-episodes-frac` at zero. `scripts/train.py` uses the manifest
split and enables periodic validation if there are `val` demonstrations.
Validation uses only clean, brief-caption demos. Provide at least one full
batch of eligible validation windows if enabling it. Validation MSE is not
[GroundFscore](groundfscore.md).

## Sampling and limits

The shuffled demo windows define epoch length. Each slot independently switches
to a uniformly sampled auxiliary window with probability `rho`; the fraction is
in expectation, not a per-batch quota. V and C are independent draws with the
same rates on either source. R alone uses the brief local label. No extra
optimizer steps or recovery labels are added. Use at least one full batch of demo
windows. Keep seed and worker count fixed; iterator position is not checkpointed.

Uniform weighting of eligible starts and the normalization rule are implementation
choices. Statistics visit each active training window once (demos if `rho < 1`,
auxiliary if `rho > 0`), without edits, caption sampling or mixture reweighting.
Local provenance must match the manifest SHA-256 and rates. This does not hash
the repo or PNGs, verify human judgments or detect misidentified scenes. Freeze
these inputs for the run. The loader does not generate images or captions.
