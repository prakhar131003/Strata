# SoloSpec LoRA training runbook (Qwen4-35B-A3B GSQ-RCO IQ3_XXS)

Resumable on-policy SoloSpec training on this machine (RTX 3050 6 GB, 32 GB RAM).
The machine may be shut down between sessions — training is checkpointed every
5 steps and resumes exactly (adapter + optimizer + slot token lists + carry).

## Launch / resume

```bash
cd ~/Desktop/Strata-src/solospec-test
# fresh run
./run_solo_train.sh --prompts ../predictor-exp/requests_train.jsonl \
  --output-dir runs/solo-r128 --rank 128 --slots 2 --block-len 16 \
  --total-steps 300 --lr 5e-5 --max-prompt-len 640 --max-new-tokens 384 --save-every 5
# resume after a shutdown (use the newest step_N with a trainer_state.pt)
./run_solo_train.sh --prompts ../predictor-exp/requests_train.jsonl \
  --output-dir runs/solo-r128 --rank 128 --slots 2 --block-len 16 \
  --total-steps 300 --lr 5e-5 --max-prompt-len 640 --max-new-tokens 384 --save-every 5 \
  --resume runs/solo-r128/step_<N>
```

`run_solo_train.sh` bind-mounts locally extracted Python 3.14 headers (from the Fedora
`python3-devel`/`python3-libs` RPMs in `rpm/x64/`) inside a user namespace — Triton's
driver compile needs `Python.h`, which isn't installed system-wide. No sudo involved.

Graceful stop: `kill -TERM <trainer_pid>` — the trainer saves a checkpoint at the next
step boundary and exits. Hard power-off loses at most `save_every` (5) steps.

## Current run configuration

- Base: local GSQ-RCO IQ3_XXS GGUF shards (`~/Downloads/...0000{1,2}...gguf`), packed,
  `offload_layers=40` (all layers streamed from RAM; measured peak VRAM ~3.7 GB at rank 16)
- LoRA: rank 128, alpha 256, targets `q/k/v/o_proj` + GDN `in_proj_qkv/in_proj_z/out_proj`
  → **114.0M trainable params**, fp32 master weights, AdamW8bit
- Online on-policy loop (adapted from NVIDIA SoloSpec trainer, MIT): draft block 16
  (bidirectional in-block) → verify causal with adapter off → EL (2.7) + CE (0.3, decay 0.043)
  loss on accepted prefix + first disagreement → commit + prediction carry (top-8)
- 2 live slots, prompts ≤640 tokens, rollouts ≤384 new tokens, cosine LR 5e-5 over 300 steps
- Draft inputs use hard carry tokens (top-1) instead of soft expected embeddings: the packed
  GGUF offload wrapper only handles the `input_ids` device path (verified empirically;
  `disable_adapter()` toggle and bidirectional-mask handling verified in `introspect.py`)

## Progress / health

- Console log: `runs-train-r128.log` (in this directory when launched with redirect)
- Metrics: `runs/solo-r128/metrics.jsonl` — one JSON per step:
  `el`, `ce`, `accept_len` (committed tokens/block, ≥1.0 = pending only),
  `lr`, `s_per_step`, plus printed peak VRAM in the console log
- Checkpoints: `runs/solo-r128/step_N/` (adapter + `trainer_state.pt`); only the newest
  checkpoint keeps `trainer_state.pt` (older adapter dirs remain for rollback of weights only)

**Decision gate:** if `accept_len` reaches ~4+ on held-out-style prompts after a few hundred
steps, integrating the adapter into Strata (draft mode in the CUDA engine, replacing/augmenting
the blk.40 MTP drafter) is worth doing. At ≤3 it would not beat the existing MTP
(~2.5–3 tokens/window) — stop and keep the bias predictor instead.

## Verified smoke results (rank 16, before the real run)

- Load GSQ GGUF in Unsloth: OK, ~40 s. `disable_adapter` toggle exact (0.0 diff).
- Bidirectional draft mask honored by packed attention (future-token effect 11.2 vs 0.0 causal).
- Plain training step: 3.0 s steady-state per 256-token step, peak 3.66 GB VRAM, loss decreasing.
- SoloSpec smoke (rank 16, block 8): CE 9.4 → 5.7 over 3 steps; resume from checkpoint verified.
