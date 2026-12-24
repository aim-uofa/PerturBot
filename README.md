<div align="center">

<h2><img src="docs/assets/perturbot-logo.svg" width="35" alt="PerturBot logo"> PerturBot: Breaking Shortcut Priors in<br>Vision-Language-Action Models with Perturbative Training</h2>

<p>
  <a href="https://mingyulau.github.io/"><b>Mingyu Liu</b></a><sup>1,2,*</sup> · <a href="https://chonghaosima.github.io/"><b>Chonghao Sima</b></a><sup>3,*</sup> · <a href="https://scholar.google.com/citations?user=VoRlYR8AAAAJ&amp;hl=en"><b>Tianjian Feng</b></a><sup>1</sup> · <a href="https://hq-king.github.io/"><b>Hanqing Wang</b></a><sup>4</sup><br>
  <a href="https://scholar.google.com/citations?user=kwDXTpAAAAAJ&amp;hl=en"><b>Cong Chen</b></a><sup>1</sup> · <a href="https://stan-haochen.github.io/"><b>Hao Chen</b></a><sup>1,†</sup> · <a href="https://cshen.github.io/"><b>Chunhua Shen</b></a><sup>1,†</sup>
</p>

<p>
  <sup>1</sup> Zhejiang University &nbsp; <sup>2</sup> Shanghai Innovation Institute<br>
  <sup>3</sup> University of Hong Kong &nbsp; <sup>4</sup> HKUST(GZ)<br>
  <sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding authors
</p>

<p><a href="https://arxiv.org/pdf/2610.04616">📄 Paper</a> &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2610.04616">arXiv</a> &nbsp;·&nbsp; <a href="#trajectory-gallery">Trajectory gallery</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/MingyuLiu/PerturBot">🤗 Dataset</a> &nbsp;·&nbsp; <a href="docs/annotation_pipeline.md">🏷️ Annotation Pipeline</a> &nbsp;·&nbsp; <a href="#quick-start">🚀 Quick start</a> &nbsp;·&nbsp; <a href="#citation">Citation</a></p>

</div>

## Overview

A robot can succeed on familiar tasks while ignoring the evidence that should guide its actions: a salient object distracts it from the target, a familiar noun overrides a changed verb, or an empty grasp is followed by a lift. **PerturBot** addresses these *modality shortcuts* by changing what the policy learns from, rather than adding inference-time machinery.

The paper combines three data interventions with an evidence-use diagnostic:

- **V — Wrist-view perturbation:** vary irrelevant visual cues while preserving the task and valid action supervision.
- **C — Caption enrichment:** make the requested object, operation, and relevant state explicit in instructions consistent with the recorded actions.
- **R — Trajectory expansion:** add screened random-motion and failed-execution segments, relabeled with the behavior they actually contain.
- **[GroundFscore](docs/groundfscore.md):** use paired input edits to distinguish stability to irrelevant changes from responsiveness to task-relevant evidence, complementing task success rate.

<p align="center">
  <a href="docs/assets/overview.svg"><img src="docs/assets/overview.svg" width="100%" alt="PerturBot overview: salience capture, noun lock-in, and motor inertia, with wrist-view perturbation, caption enrichment, and trajectory expansion."></a>
</p>

The paper evaluates the approach on real-robot General Pick and Place and RoboTwin 2.0. The main figure illustrates the shortcut behaviors and the three training interventions; inference remains unchanged.

> **Scope:** the original [openpi](https://github.com/Physical-Intelligence/openpi)-based release provided the PiperX backbone and tools. This repository adds the [Table 9 JAX recipe](docs/paper_training.md), the [V/C/R annotation pipeline & prompts](docs/annotation_pipeline.md), [V/C/R sampling of reviewed data](docs/perturbot_data.md), and an [offline GroundFscore evaluator](docs/groundfscore.md) reconstructed from [arXiv v1](https://arxiv.org/abs/2610.04616v1). A reconstructed, sanitized 15 Hz LeRobot v2.1 PiperX dataset (1,000 General PnP demos + 200 random-motion + 200 failed-execution candidate clips) is published at [`MingyuLiu/PerturBot`](https://huggingface.co/datasets/MingyuLiu/PerturBot). Generated wrist edits, reviewed detailed captions, absolute sampling rates, expert pairs, RoboTwin rollouts, and paper fine-tuned weights are not bundled; use the [annotation pipeline](docs/annotation_pipeline.md) to generate and verify C/V/R inputs before training.

## Trajectory gallery

### One instruction, three subtasks

“place the sausage into the plate.” The original instruction leaves out the handoff. Watch the wrist views at **6 seconds**: both grippers hold the sausage before the left one opens.

<a href="https://huggingface.co/datasets/MingyuLiu/PerturBot/blob/main/annotations/handoff.mp4"><img src="docs/assets/trajectories/handoff.gif" width="100%" alt="Episode 15. The left gripper picks up the sausage, passes it to the right gripper, and the right gripper places it on the orange plate. Both wrist views show the measured gripper openings."></a>

[Play at 15 Hz](https://huggingface.co/datasets/MingyuLiu/PerturBot/blob/main/annotations/handoff.mp4) · [Caption timestamps](https://huggingface.co/datasets/MingyuLiu/PerturBot/blob/main/annotations/handoff.json) · [Browse 100 original instructions](docs/original_instructions.md) · [Download JSONL](https://huggingface.co/datasets/MingyuLiu/PerturBot/resolve/main/annotations/original_100.jsonl)

The dense captions above illustrate what is visible in episode 15. They are not model outputs or reviewed training labels. The 100 examples are a subset of the [1,000 original demonstrations](https://huggingface.co/datasets/MingyuLiu/PerturBot), with all three camera views linked per episode.

### Random motion and failed-execution candidates

| Random motion · R1 | Failed-execution candidates · R2 |
| :--- | :--- |
| [![Two grippers move over a table scattered with small red objects.](docs/assets/trajectories/1096.gif)](https://huggingface.co/datasets/MingyuLiu/PerturBot/blob/main/videos/chunk-001/image/episode_001096.mp4) | [![The left gripper closes near a blue clip and rises without it.](docs/assets/trajectories/1286.gif)](https://huggingface.co/datasets/MingyuLiu/PerturBot/blob/main/videos/chunk-001/image/episode_001286.mp4) |
| **1096** · Both arms sweep over the table. | **1286** · The blue clip stays on the table as the left gripper lifts. |
| [![Right arm moving among colorful objects.](docs/assets/trajectories/1073.gif)](https://huggingface.co/datasets/MingyuLiu/PerturBot/blob/main/videos/chunk-001/image/episode_001073.mp4) | [![The left gripper nudges a small box beside a blue container.](docs/assets/trajectories/1344.gif)](https://huggingface.co/datasets/MingyuLiu/PerturBot/blob/main/videos/chunk-001/image/episode_001344.mp4) |
| **1073** · The right arm reaches in, lifts and returns. | **1344** · The box turns and slides instead of lifting. |

Select a preview to play the source video. These clips are sampled from the two auxiliary pools. The original task goal is not a label for what the robot actually did. [Screening and relabeling guide →](docs/annotation_pipeline.md#3-auxiliary-trajectory-screening--relabeling-r--appendix-b2b3)

## Try GroundFscore on CPU

With Python 3.11+ and NumPy, run the [worked example](docs/groundfscore.md#try-it-with-numpy-only) from the repository root. No checkpoint, JAX or robot is needed.

```bash
python scripts/groundfscore.py --demo
```

The example uses synthetic inputs. To evaluate a policy, [score cached predictions](docs/groundfscore.md#score-your-own-predictions) or [run paired inference](docs/groundfscore.md#run-paired-checkpoint-inference). The evaluator reports the original directional GroundFscore and the separate GF-Full error check for vision, language and motor context.

## Quick start

**Environment:** Linux x86-64, Python 3.11, [uv](https://docs.astral.sh/uv/), and a CUDA 12-compatible driver. Training uses one machine with **8 GPUs**; A100/H100 80 GB-class hardware is recommended.

### 1. Install

```bash
git clone https://github.com/aim-uofa/PerturBot.git
cd PerturBot
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
export HF_LEROBOT_HOME="$PWD/data/lerobot"
```

### 2. Prepare data and train

For paper-oriented runs, download [`MingyuLiu/PerturBot`](https://huggingface.co/datasets/MingyuLiu/PerturBot), run the [V/C/R annotation pipeline](docs/annotation_pipeline.md) to generate and review captions/edits, and train **`pi05_piperx_paper`** ([15 Hz data preparation](docs/paper_training.md)) with a [split manifest and three probabilities](docs/perturbot_data.md). The config alone does not enable V/C/R. Evaluate separately on [held-out pairs](docs/groundfscore.md). Do not feed mixed training and held-out data to the ordinary loader.

The commands below are the **legacy backbone quick start** (`pi05_piperx`, horizon 10, no direct state token), retained for existing checkpoints.

Prepare an episode manifest using the [data format](docs/training.md#2-data-contract). Skip conversion if you already have a compatible LeRobot v2.1 dataset at `local/piperx`.

```bash
uv run examples/piperx_real/convert_data.py \
  --manifest /path/to/episodes.json --raw-root /path/to/raw_data \
  --repo-id local/piperx
JAX_PLATFORMS=cpu uv run scripts/compute_norm_stats.py \
  --config-name pi05_piperx --repo-id local/piperx
bash scripts/train_8gpu.sh --exp-name piperx_run --data.repo-id local/piperx
```

The launcher runs one JAX process across eight GPUs, not `torchrun`. It loads the public π₀.₅ base weights and saves checkpoints under `checkpoints/pi05_piperx/piperx_run/`.

### 3. Run inference

```bash
CUDA_VISIBLE_DEVICES=0 uv run examples/piperx_real/infer.py \
  --checkpoint checkpoints/pi05_piperx/piperx_run/15000 \
  --dummy --prompt 'Place the object on the plate.'
```

`--dummy` checks the API only and does not operate a robot. For real observations, replace it with `--observation observation.npz`; use the checkpoint's matching normalization statistics and action convention, and follow the [input and safety contract](docs/inference.md).

**More:** [Training / resume](docs/training.md) · [Inference / WebSocket](docs/inference.md) · [Checkpoint selection](docs/checkpoints.md) · [Tests and limitations](docs/validation.md)

## Citation

```bibtex
@misc{liu2026perturbot,
  title={PerturBot: Breaking Shortcut Priors in Vision-Language-Action Models with Perturbative Training},
  author={Mingyu Liu and Chonghao Sima and Tianjian Feng and Hanqing Wang and Cong Chen and Hao Chen and Chunhua Shen},
  year={2026},
  eprint={2610.04616},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2610.04616}
}
```

## Acknowledgments and license

Built on [Physical Intelligence's openpi](https://github.com/Physical-Intelligence/openpi). We retain the upstream [Apache 2.0 license](LICENSE), [Gemma terms](LICENSE_GEMMA.txt), and [NOTICE](NOTICE). This is not an official Physical Intelligence release; data and model weights require their own permissions.
