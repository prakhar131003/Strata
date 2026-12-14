# Learned bias enhancer for RouterLookahead expert prediction

Experiment (Dec 2026, RTX 3050 Laptop 6 GB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, mmap/nodup mode):
train a small predictor on top of Strata's stock `RouterLookahead` (which applies layer
`l+d`'s router to layer `l`'s MoE input) to improve next-expert prediction up to 4 layers ahead,
under a **256k-parameter** budget.

## What works

`logits = scale[d] * stale_logits + bias[target_layer, expert]` — 10,244 learned parameters
(`predictor_bias.bin`, exported by `export_bias.py`). Integrated into the engine's
`RouterLookahead::run()` in `engine/src/core/expert_source.cpp`: when `STRATA_PREDICTOR_BIAS`
points at the file, predicted logits get `scale` (per horizon) and the per-target-layer bias
applied before the top-k cut. No file / env unset = stock behavior, byte-identical code path
otherwise. Prediction only ever warms pages (exactness invariant preserved).

Held-out accuracy (test session: 40 prompts, 9,341 rows, never trained on;
per-token recall of the true top-8 routed experts):

| ahead | stock @8/@16/@32 | enhanced @8/@16/@32 |
|---|---|---|
| 1 | 59.2 / 75.6 / 85.8% | 60.5 / 78.0 / 89.2% |
| 2 | 48.8 / 64.8 / 77.1% | 54.6 / 72.2 / 84.7% |
| 3 | 46.1 / 62.1 / 75.4% | 52.9 / 70.6 / 83.3% |
| 4 | 45.3 / 61.1 / 74.6% | 51.7 / 69.2 / 82.3% |

Cluster-bootstrap (blocks of 50 steps) 95% CI for the gain at @16: d1 +2.4 [2.0, 2.7],
d2 +7.4 [7.0, 7.8], d3 +8.5 [8.1, 8.8], d4 +8.1 [7.8, 8.4] points — significant at every horizon
(`significance.py`, `measure_accuracy.py`).

End-to-end (same build, mmap mode, greedy): decode +1.2% on long prompts (33.4 -> 33.8 tok/s,
within per-prompt noise), +0.4% on short prompts. Cold-cache first request: 13% fewer MB read
from storage and 25% fewer major faults, but no measurable decode gain (NVMe + overlap hide it;
the decode gate was closed in warm-cache runs, limiting depth to 1).

## What didn't work

Larger corrections from the hidden state (shared MLP trunk + FiLM, basis-head mixtures,
trajectory/co-occurrence embeddings, current-layer-logit features; 19k-250k params) all
*underperformed* the stock predictor on held-out prompts: they memorize prompt-specific routing
patterns. Effective sample size is prompts (~120), not tokens. List-space union with the stock
list was also dominated at equal byte budget. Details: `train_full.log`, `train_basis.log`.

## Reproduce

Paths below are from the experiment machine; adjust as needed.

1. Build the engine with the capture hook + bias hook (this branch):
   `cmake -S engine -B engine/build-capture -G Ninja -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -I<cuBLAS include>" -DCUDAToolkit_ROOT=<toolkit+cublas overlay> ...` (target `strata`).
2. Capture training data: run the terminal frontend (`serve.server`) against the built binary
   with `STRATA_CAPTURE_XF=<file>` and `STRATA_PREDICTOR_BIAS` unset; send prompts
   (`make_prompts.py` builds them from local code/docs corpora; `gen_capture.py` sends them).
   The hook in `expert_pool_dispatch_multi` appends bf16 `x_f` rows + routed ids per window.
3. `dataset.py capture.xf <tag>` -> `<tag>_X.npy / _ids.npy / _steps.npy` (gitignored, ~160 KB/token row).
4. `extract_routers.py` -> `routers.npy` (40x256x2048 f16, from the prepared trunk GGUF).
5. `train_eval.py --train <tag> --test <tag2> --variant biasonly --epochs 8 --lr 0.01 --out best_bias.pt`
6. `export_bias.py best_bias.pt predictor_bias.bin`; run engine with `STRATA_PREDICTOR_BIAS=<path>`
   (mmap/file-tier mode; lookahead inactive in arena mode).
7. Verify accuracy: `measure_accuracy.py`, `significance.py`. Speed A/B: `bench_ab.py`,
   short-context `bench_quick.py`, cold-cache `bench_cold.py` (26 GiB flood file evicts page cache).

## Files

- Engine: `engine/src/core/expert_source.cpp` (capture hook `STRATA_CAPTURE_XF`; bias load/apply
  `STRATA_PREDICTOR_BIAS`), `engine/include/strata/core/expert_source.hpp` (predictor members).
- `model.py` — predictors: `BiasOnly` (10,244), `TrajBias`, `SsrcBias`, `BasisHeads` (245,452),
  `Predictor` MLP (250,356). All under 256k learned params (routers are pre-existing engine weights).
- `predictor_bias.bin` — trained artifact for GSQ-RCO-IQ3_XXS (scales [0.89, 1.16, 1.36, 1.39]).
  Model/quant specific: retrain per GGUF revision.
- `bench_ab_results.json`, `bench_cold_results.json`, `*.log` — measurement records.
