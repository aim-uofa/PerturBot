# PerturBot Data & Annotation Pipeline (V / C / R)

This guide documents the end-to-end data preparation and annotation workflow from
[PerturBot (arXiv:2610.04616)](https://arxiv.org/abs/2610.04616) — covering
**Appendix B** (training data and auxiliary trajectories), **Appendix D**
(wrist-view perturbation, **V**), and **Appendix E / E.1** (atomic-skill
segmentation and detailed-caption annotation, **C**).

## 1. Public 15 Hz Dataset (`MingyuLiu/PerturBot`)

A reconstructed, sanitized 15 Hz LeRobot v2.1 release of the real-robot AgileX
PiPER X dataset matching Table 8's counts is hosted on Hugging Face at
[`MingyuLiu/PerturBot`](https://huggingface.co/datasets/MingyuLiu/PerturBot):

| Episodes | Source | Count | Notes |
| --- | --- | ---: | --- |
| `0–999` | `demo` (General PnP) | 1,000 | Ordered by deterministic `demo_rank` (`1–1000`) for nested `1/4×` (125), `1/2×` (250), `1×` (500), and `2×` (1,000) budgets; includes brief English instructions. |
| `1000–1199` | `random_motion` (R1) | 200 | 5–10 s active clips at 15 Hz with 3–6 kinematic motion phases (`bounds`). |
| `1200–1399` | `failed_execution` (R2 candidate) | 200 | 5–10 s contact-interaction candidate clips at 15 Hz with 3–6 kinematic phases (`bounds`). |

**Scope and provenance:** All recordings are 15 Hz control-aligned (`640×360`
H.264 MP4 across `image`, `wrist_left_image`, `wrist_right_image`; 14-DoF
dual-arm `state` and next-state `action`), deduplicated, and isolated from held-out
evaluation layouts. Auxiliary clips ship with `reviewed: false` in
`meta/windows_template.json` — they do **not** bundle pre-reviewed detailed
captions, local R1/R2 brief relabels, or GPT-Image-2.5 wrist edits. Follow Steps
2–5 below to run the exact paper annotation scheme and produce a reviewed
`windows.json` for `pi05_piperx_paper`.

Download into `$HF_LEROBOT_HOME`:

```bash
export HF_LEROBOT_HOME="$PWD/data/lerobot"
hf download MingyuLiu/PerturBot --repo-type dataset \
  --local-dir "$HF_LEROBOT_HOME/MingyuLiu/PerturBot"
```

## 2. Detailed-Caption & Atomic-Skill Annotation (C — Appendix E / E.1)

The exact Appendix E.1 prompt lives in [`prompts/caption_v4_en.txt`](../prompts/caption_v4_en.txt).
It enforces two rule sets:

- **Segment by Atomic Skill (V2):** split each recording into contiguous
  atomic-skill segments (e.g., *grasp → lift → move to → put down*) with
  two-decimal timestamps in original video seconds; merge only inseparable skills
  occurring within 1 s; remove stationary pauses.
- **Unambiguous Description (Caption V4):** follow
  `[acting hand] + [hand open/closed state] + [verb] + [position] + [state] + [attributes] + [object] + [grasp point]`.
  - Use only `left hand`, `right hand`, or `both hands` (**never** `gripper`,
    `clamp`, `robotic arm`, `robotic hand`, or `claw`).
  - Always state whether the hand `opens`, `closes`, `stays closed`, or `stays open`.
  - Describe only visually grounded features; distinguish duplicates by counting
    from an edge; label failed operations as `"attempts to XX and fails"`.

Run offline VLM annotation with any OpenAI-compatible multimodal endpoint:

```bash
export OPENAI_API_KEY="your-api-key"
# Optional for self-hosted or compatible endpoints:
# export OPENAI_BASE_URL="https://api.openai.com/v1"

uv run --frozen scripts/annotate_captions.py \
  --dataset-dir "$HF_LEROBOT_HOME/MingyuLiu/PerturBot" \
  --output-dir data/annotations/captions \
  --model gpt-4o \
  --sample-fps 2.0
```

Validate all generated JSON files offline against the Appendix E.1 rules:

```bash
uv run --frozen scripts/annotate_captions.py \
  --validate-only data/annotations/captions
```

Each output file `episode_XXXXXX.json` stores both `raw_segments` (in seconds)
and `segments` mapped to 15 Hz action rows `[start, stop)`, initialized with
`reviewed: false`.

## 3. Auxiliary Trajectory Screening & Relabeling (R — Appendix B.2–B.3)

The 400 auxiliary clips (`1000–1399`) satisfy the kinematic screening criteria
implemented in `openpi.training.perturbot_annotation.propose_auxiliary_window`
(5–10 s duration at 15 Hz, active-motion ratio ≥ 0.72, idle run ≤ 1 s, 3–6
piecewise-linear motion phases).

Before marking any auxiliary segment `reviewed: true`:

1. **Inspect frames and action logs** for synchronization and valid recorded
   actions; discard unusable segments rather than keeping noisy supervision.
2. **Write an accurate local `brief` instruction** describing the actual motion
   in `[start, stop)` (e.g., *"Move the empty right hand left and open it"*).
   Never copy the original failed task goal.
3. **Keep `detailed` aligned with the same local behavior** (via Step 2).
4. **Never overwrite measured states or recorded actions**, and never include
   action chunks crossing segment boundaries (`stop - start < 16` segments are
   skipped automatically by `PerturBotDataset`).

## 4. Wrist-View Perturbation (V — Appendix D)

The prompt template in [`prompts/wrist_perturbation.txt`](../prompts/wrist_perturbation.txt)
inserts one task-independent distractor object off the grasp path while keeping
the target, spatial relations, contact evidence, and collision constraints
intact. The paper uses `gpt-image-2.5-flare`; any OpenAI-compatible `/images/edits`
endpoint works with `--model` and `--base-url`.

First set `"wrist": "left"` or `"right"` and `"edit_dir": "edits/ep_XXXXXX"` on
each training segment in your manifest, then generate PNGs for every eligible
start frame `[start, stop - 16]`:

```bash
uv run --frozen scripts/generate_wrist_edits.py \
  --manifest data/annotations/windows_draft.json \
  --dataset-dir "$HF_LEROBOT_HOME/MingyuLiu/PerturBot" \
  --model gpt-image-2.5-flare
```

Automated pixel/shape QC is logged to `wrist_edit_qc.jsonl`. Manually inspect
flagged edits and reject or regenerate any frame that moves/occludes the target,
alters contact evidence, or implies a new collision. Verify 100% PNG coverage
and exact RGB dimensions before training:

```bash
uv run --frozen scripts/generate_wrist_edits.py \
  --manifest data/annotations/windows_draft.json \
  --dataset-dir "$HF_LEROBOT_HOME/MingyuLiu/PerturBot" \
  --verify-only
```

## 5. Human Review, Manifest Assembly & Training

After verifying segments against frames and action logs, set `"reviewed": true`
on verified segments and assemble the final `windows.json` (supporting Table 4 /
Table 8 nested demo budgets `--demo-budget 125|250|500|1000`):

```bash
uv run --frozen scripts/build_perturbot_manifest.py \
  --template "$HF_LEROBOT_HOME/MingyuLiu/PerturBot/meta/windows_template.json" \
  --clips-meta "$HF_LEROBOT_HOME/MingyuLiu/PerturBot/meta/perturbot_clips.jsonl" \
  --captions-dir data/annotations/captions \
  --demo-budget 500 \
  --include-auxiliary \
  --enable-c \
  --enable-v \
  --output data/annotations/windows.json
```

Then run normalization and 8-GPU training with `pi05_piperx_paper` as documented
in [`docs/perturbot_data.md`](perturbot_data.md#run):

```bash
manifest="$PWD/data/annotations/windows.json"
rates=("${P_V:?set P_V}" "${P_C:?set P_C}" "${RHO:?set RHO}")
JAX_PLATFORMS=cpu uv run --frozen scripts/compute_norm_stats.py \
  --config-name pi05_piperx_paper --repo-id MingyuLiu/PerturBot --asset-id perturbot_vcr \
  --perturbot-manifest "$manifest" --perturbot-rates "${rates[@]}"
CONFIG_NAME=pi05_piperx_paper bash scripts/train_8gpu.sh \
  --exp-name perturbot_vcr --data.repo-id MingyuLiu/PerturBot \
  --data.assets.asset-id perturbot_vcr \
  --data.perturbot-manifest "$manifest" --data.perturbot-rates "${rates[@]}"
```
