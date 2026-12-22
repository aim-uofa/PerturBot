# PiperX π₀.₅: Appendix C training recipe (JAX)

Use `pi05_piperx_paper` for a **new** Table 9 run. The launcher still defaults to
`pi05_piperx`. Keep that config or `pi05_piperx_absolute` for the corresponding
legacy checkpoints; matching parameter shapes do not imply matching inputs or actions.

| Setting | Original `pi05_piperx` | `pi05_piperx_paper` |
| --- | --- | --- |
| Chunk length | 10 | 16 |
| Direct state input | None | Discrete tokens for the 14 normalized state values |
| Noise draws per training example | 1 | 4 |
| AdamW (β₁, β₂, ε), weight decay | (0.9, 0.95, 1e-8), 1e-10 | (0.9, 0.999, 1e-8), 0 |
| Learning rate | 1,000-step warmup to 5e-5, then flat | Constant 2e-5 from update 1 |

Both use full fine-tuning, global gradient norm clipping at 1.0, BF16 mixed precision,
three 224×224 RGB views, a global batch of 256 (32 examples per device on eight
GPUs, no accumulation), and 10 Euler steps by default. Gemma and the SigLIP
transformer use BF16 computations; this does not cast all parameters, optimizer
state or reductions to BF16.

`Pi0.embed_suffix` only projects continuous state for π₀. The original PiperX π₀.₅
config also disabled `TokenizePrompt`'s state input, so the network had no direct
proprioceptive input even though the delta-action transforms used state. The new
config enables state tokenization before padding, in both training and inference.
Check prompt truncation warnings: the prompt including state must fit 200 tokens.

`Pi0.compute_loss` draws four independent Gaussian noise chunks and four independent
times per observation using the existing time distribution. It preprocesses each
observation once, shares a differentiable prefix KV cache and vectorizes independent
action-expert passes. It averages squared velocity errors over draws and action
dimensions, returning `[batch, horizon]` for one optimizer update per batch.
`--model.num-noise-samples 1` selects the original joint forward path. Sampling
still integrates **one** initial noise chunk; explicit noise for one example is
`(16, 32)` before the policy removes padding to return `(16, 14)`.

## Run

Follow the [environment and data contract](training.md). Appendix C specifies
**15 Hz control**, whereas Appendix A describes 30 FPS cameras. Prepare a dataset
aligned to the 15 Hz control timeline, with next-control-step targets. The loader
selects consecutive actions at the dataset FPS: 16 steps at 30 Hz cover only about
0.53 seconds. Changing the FPS metadata alone does not resample observations or
rebuild next-state targets.

For uniformly spaced, synchronized **30 Hz state and RGB** data whose first
frame is aligned to a control tick, run the [converter](training.md#raw-episode-conversion)
with `--source-fps 30 --fps 15`. It selects source frames 0, 2, 4, … and pairs
state 0 with target 2, state 2 with target 4, etc. For already aligned 15 Hz
recordings use `--fps 15`. Neither mode infers timestamps or aligns asynchronous
streams. Next-state targets are the published backbone convention, not a
substitute for different recorded commands. Use original synchronized actions
if that is what the dataset provides.

Below is a demo-only run. For V/C/R use the [manifest commands](perturbot_data.md#run)
instead, including during normalization.

```bash
export HF_LEROBOT_HOME="$PWD/data/lerobot"
JAX_PLATFORMS=cpu uv run --frozen scripts/compute_norm_stats.py \
  --config-name pi05_piperx_paper --repo-id local/piperx
CONFIG_NAME=pi05_piperx_paper bash scripts/train_8gpu.sh \
  --exp-name table9 --data.repo-id local/piperx
CUDA_VISIBLE_DEVICES=0 uv run --frozen examples/piperx_real/infer.py \
  --config pi05_piperx_paper --num-steps 10 \
  --checkpoint checkpoints/pi05_piperx_paper/table9/15000 --dummy
```

Recompute normalization for this horizon and the same dataset/split; do not copy
legacy assets. The dummy inference command checks the API only. Use the same
recipe and update budget across experimental conditions. The inherited 15,000
updates, EMA 0.999, base checkpoint, joint deltas with absolute grippers and
32-dimensional padded loss are release choices, not specified by Table 9.
Check `run_info.json` for the resolved settings, including CLI overrides.

## Verification and limits

`JAX_PLATFORMS=cpu uv run --frozen python -m pytest -q tests/test_paper_training.py`
checks the full parameter filter abstractly and runs a reduced-width JAX model
without downloading weights. Tests compare cached multi-draw loss with uncached
joint attention, check gradients through the cache and verify the Euler step
count. These checks do not establish memory fit or the reported four-day runtime
on eight 80 GB A100s, nor reproduce any real-robot success rates. The multi-draw
implementation is for `scripts/train.py`, not the separate PyTorch trainer.
