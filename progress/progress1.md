# Progress: learned enhancer for Strata's RouterLookahead expert prediction

This document records an experiment built on top of stock Strata (fork:
`prakhar131003/Strata`, branch `predictor-bias-lookahead`, base commit `68d642db5`):
can a small trained predictor improve on Strata's built-in routing-aware expert prefetch,
by up to 4 layers ahead, within a **256,000-parameter** budget?

**TL;DR**

| | result |
|---|---|
| Winning method | `logits = scale[horizon] · stale_logits + bias[target_layer, expert]` — **10,244 params** |
| Prediction accuracy (held-out) | +2.4 pts @1 layer, **+7.4 to +8.5 pts @2–4 layers** (recall@16), cluster-bootstrap significant |
| Larger learned corrections (19k–250k params) | all underperformed stock on held-out prompts (overfit) |
| End-to-end speed (warm cache) | decode +1.2% mean (within per-prompt noise); short-context +0.4% |
| Cold-cache first request | storage reads −13%, major faults −25%, decode speed unchanged |
| Engine change | optional `STRATA_PREDICTOR_BIAS=<file>` hook in `RouterLookahead`; no-op when unset, outputs unchanged |

---

## 1. Starting point: stock Strata's prediction mechanism

Strata's `RouterLookahead` ("CS-T: routing-aware prefetch of the file tier",
`engine/include/strata/core/expert_source.hpp`, `engine/src/core/expert_source.cpp`) already
implements the core idea this experiment builds on:

> when the CPU pool starts layer `l`, a worker thread applies layer `l+1`'s router (BF16 host
> copy) to layer `l`'s MoE input — the residual stream changes little from one layer to the
> next — takes each token's top `k` experts (default 10), drops the ones the GPU/RAM tiers
> already hold, and asks the source to `warm` the rest.

Key properties of the stock mechanism:

- Input: layer `l`'s MoE input `x_f` (host floats, ≤8 tokens of a verify window, submitted
  from `expert_pool_dispatch_multi`).
- It computes `logits = R_{l+1} @ x_l` with the **true next-layer router** `R` (all layers'
  `ffn_gate_inp` copied to host RAM at startup), takes the top-k per token, unions across the
  window, filters GPU-resident experts (`host_res`), then `warm()`s the rest:
  `madvise(MADV_WILLNEED)` on the mmap slices, or whole-blob `pread` by I/O threads when the
  Linux io-prefetch path is on.
- Default depth is 1 (next layer only); depth 2 when io-prefetch/SSD experts are on;
  `STRATA_IO_PREFETCH_DEPTH` allows 1–4. If the decode gate closes, depth is forced to 1.
- It only ever warms bytes — the model's own router at the target layer stays authoritative,
  so predictions cannot change outputs (exactness invariant).

Residual weaknesses of the stock predictor (the opportunity):

1. It applies router `R_{l+d}` to a **stale activation** `x_l` and trusts the raw logits —
   no calibration for how the hidden state actually evolves over `d` layers, and no
   per-layer expert popularity prior.
2. At depth ≥2 the stale assumption degrades: `x_{l+d}` differs substantially from `x_l`.

Question: can a tiny trained model, on top of the stock logits, predict routing at
`l+1 … l+4` materially better — under 256k learned parameters total?

## 2. Environment

- GPU: NVIDIA RTX 3050 Laptop, 6 GB VRAM (sm_86). CPU: Intel i5-12450H. RAM: 32 GB. OS: Fedora 44, CUDA 13.3.
- Model: Qwen4-35B-A3B GSQ-RCO IQ3_XXS — 40 trunk layers (+1 MTP), `d_model=2048`, 256 experts/layer, top-8 routing.
- Serving mode for all measurements: mmap/file-tier ("nodup" equivalent,
  `--ram-keep-gib 24` → arena doesn't fit → engine logs
  `experts via mmap (...GGUF shards in place...)`). In arena mode there are no file pages to
  warm and this lookahead does not start; the predictor is therefore a file-tier feature.
- Engine built from this source tree (`-DSTRATA_GEOMETRY=q4_lite`, sm_86) at version 0.1.79,
  matching the installed engine's version. Build workarounds needed on this machine:
  `-allow-unsupported-compiler` (system GCC 16 vs nvcc 13.3), and a cuBLAS overlay
  (`CUDAToolkit_ROOT` pointing at a symlink tree merging the toolkit with the
  `nvidia-cublas-cu13` pip wheel, which ships the `libcublas`/`cublas_v2.h` the toolkit
  install lacked).

## 3. Training data: capture from the engine itself

Training on another framework's activations would mismatch Strata's numerics, so data is
captured from the engine's own decode path. A small hook was added to
`expert_pool_dispatch_multi` (`engine/src/core/expert_source.cpp`), gated by env var
`STRATA_CAPTURE_XF=<path>` (no-op when unset). It appends, per (window, layer): step id,
layer, token rows, top-8 routed ids, and the bf16-rounded `x_f` rows — exactly the activation
the CPU pool received and the router consumed.

```cpp
// STRATA_CAPTURE_XF=<path>: offline training-data capture (local experiment).
// Appends per (window, layer): step, layer, n_tok, k, bf16 x_f rows, int32 routed ids.
struct XfCapture { /* fopen once, header magic "XF01" (0x01304658 LE) + embd */
  void record(int64_t layer, const float* x, int64_t n_tok, const int32_t* ids, int64_t k);
};
inline void xf_capture_record(int64_t layer, const float* x, int64_t n_tok,
                              const int32_t* ids, int64_t k) { /* round-to-nearest bf16 per element */ }
// call site, right after the lookahead submit in expert_pool_dispatch_multi:
xf_capture_record(d.layers, x_f, n_tok, ids, k);
```

Prompts (`predictor-exp/make_prompts.py`): continuation tasks built from real code/docs chunks
in this repo plus terminal `quant_quality` prompts, split train/test **by source file**
(no file appears in both). Generation was greedy-free (temp 0.8, 192 tokens) through the
normal serve frontend, so captured rows are the exact decode-window activations (including
MTP draft rows, which are real forward rows with true routing).

| session | requests | generated tokens | captured rows |
|---|---|---|---|
| train | 120 | 22,955 | 27,361 |
| test (held out) | 40 | 7,680 | 9,341 |

A second, larger train capture (600 more requests) was started and paused at 83/600
requests (3.1 GB file retained locally, not used for the shipped bias model).

**Alignment check.** Recomputing `top8(R_l @ x_l)` from captured data reproduces the captured
routed ids at 99.9% (layers 0/5), 99.6% (layer 20), 98.4% (layer 39) on a smoke sample —
the capture is correctly aligned, and routers extracted from the GGUF
(`predictor-exp/extract_routers.py` → `routers.npy`, 40×256×2048) match the engine's.

## 4. Baselines

- **Stock basic predictor** (Strata today): `logits = R_{l+d} @ x_l`, top-k. Zero learned params.
- **Popularity prior**: per-target-layer expert frequencies (what the bias term below learns).

## 5. Predictor designs tried (all < 256k learned params)

All share the free signal: the true routers `R` (already loaded by the engine), giving stale
logits `s = R_target @ x_l` at zero learned-parameter cost. Training (shared harness
`predictor-exp/train_eval.py`): multi-label BCE against the true top-8 ids, AdamW +
OneCycle, batches grouped by a single `(layer, horizon)` pair (one router matmul per batch),
random `(l, d)` sampling, validation = tail steps of the train session, final scoring on the
held-out test session. Metrics: per-token recall@8/16/32 of the true top-8, averaged over
source layers, per horizon `d = 1..4`.

| design | params | idea | held-out result vs stock |
|---|---|---|---|
| Bias+scale only | **10,244** | `scale_d·s + bias[target]` | **wins at every horizon** (below) |
| + trajectory embedding | 18,696 | pooled embedding of ids routed at `l`, `l−1`, linear head | worse (overfits) |
| + current-logit features | 30,740 | correction from compressed `R_l@x_l`, per-horizon heads | worse |
| both corrections, bias frozen | 39,192 | above combined, two-stage | worse |
| Basis-heads MLP | 245,452 | shared 64-d features → mixture of 5 basis heads, FiLM/basis coefficients per (layer, horizon) | ≈ stock (best checkpoint ≈ epoch 0) |
| Full MLP trunk + FiLM | 250,356 | 2048→80 projection, 128-d trunk, residual correction to stale logits | worse |

Diagnosis: every correction that reads token-specific content from `x_l` memorizes
prompt-specific routing patterns. The effective sample size is ~120 prompts, not 27k rows;
corrections degrade validation/test while train loss falls. The generalizable signals are
structural — the stale logits themselves and the per-layer expert prior — which is why the
10k-parameter calibration below wins. List-space supplementation (union of stock top-k with
model top-k, and reciprocal-rank fusion) was also evaluated at equal byte budget
(`eval_union.py`): dominated by the bias-calibrated ranking at every budget/horizon, except a
+0.6 pt RRF blip at d=1/@32. The useful form of "supplementary to the router" is in logit
space, not list space.

## 6. Winning method: learned bias + horizon scale

```python
# predictor-exp/model.py
class BiasOnly(nn.Module):  # 10,244 params
    def __init__(self):
        self.bias_tl = nn.Parameter(torch.zeros(NL, NE))   # per-target-layer expert prior
        self.stale_scale = nn.Parameter(torch.ones(4))     # per-horizon stale-logit scale
    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        return self.stale_scale[horizon].unsqueeze(-1) * stale_logits + self.bias_tl[tl]
```

Training: BCE multi-label, AdamW lr 0.01 (OneCycle), batch 4096 grouped by `(l, d)`,
16 sampled `(l, d)` pairs per row per epoch, 8 epochs, grad-clip 1.0.
Learned scales: `[0.891, 1.158, 1.357, 1.392]` for `d = 1..4` (deeper predictions get
*sharpened* stale logits but rely more on the learned prior).

### Accuracy results (held-out test session, 9,341 rows)

Per-token recall of the true top-8 routed experts:

| ahead | stock @8/@16/@32 | enhanced @8/@16/@32 | gain @16 |
|---|---|---|---|
| 1 | 59.2 / 75.6 / 85.8% | 60.5 / 78.0 / 89.2% | **+2.4 pts** |
| 2 | 48.8 / 64.8 / 77.1% | 54.6 / 72.2 / 84.7% | **+7.4 pts** |
| 3 | 46.1 / 62.1 / 75.4% | 52.9 / 70.6 / 83.3% | **+8.5 pts** |
| 4 | 45.3 / 61.1 / 74.6% | 51.7 / 69.2 / 82.3% | **+8.1 pts** |

Statistical significance (`predictor-exp/significance.py`): paired per-row deltas with a
cluster bootstrap over 76 blocks of 50 consecutive decode steps (~one prompt each), 2,000
resamples. 95% CIs for the @16 gain: d1 +2.4 [+2.0, +2.7], d2 +7.4 [+7.0, +7.8],
d3 +8.5 [+8.1, +8.8], d4 +8.1 [+7.8, +8.4] points; p ≈ 0 at every horizon (no resample ≤ 0).
The gain is consistent across prompts, not driven by a few lucky ones.

## 7. Engine integration

`RouterLookahead` (`engine/src/core/expert_source.cpp`) optionally loads the artifact when
`STRATA_PREDICTOR_BIAS` is set. File format (`predictor-exp/export_bias.py` produces it from
the checkpoint): magic `PB01` (u32 LE), `n_layers` u32, `n_expert` u32, `scale[4]` f32,
`bias[n_layers][n_expert]` f32 — 41 KB total. Shape/magic mismatches are rejected with a
log line; unset env = stock behavior.

```cpp
// in RouterLookahead::start(), after routers_/n_embd_/n_expert_ are set:
//   load bias+scales if STRATA_PREDICTOR_BIAS is set (validates magic + shapes), set pred_on_
// in RouterLookahead::run(), right after the router logits for a target layer are computed:
if (pred_on_) {   // learned per-target-layer bias + per-horizon scale
    const float sc = pred_scale_[dj < 4 ? dj : 3];
    const float* brow = pred_bias_.data() + (size_t) layer * (size_t) n_expert_;
    for (int64_t t = 0; t < nt; ++t) {
        float* lt = logits.data() + (size_t) t * (size_t) n_expert_;
        for (int64_t e = 0; e < n_expert_; ++e) lt[e] = sc * lt[e] + brow[e];
    }
}
```

Startup log confirms activation (seen in testing):
`strata lookahead: predictor bias loaded (40 layers, scales 0.891 1.158 1.357 1.392)` followed by
the stock `routing-aware prefetch on (the next layer's router, file tier)`.
The enhancer only re-ranks the warm list; the true router at the target layer still decides
which experts compute, so outputs are unchanged by construction (verified: short-context
greedy outputs byte-identical with/without; long-context divergence is the engine's normal
run-to-run floating-point nondeterminism, present in both arms).

## 8. End-to-end speed results (and why accuracy ≠ speed here)

All A/Bs compare the *same patched build* with predictor off (stock basic predictor) vs on,
mmap mode, greedy decoding, alternating rounds to cancel drift (`predictor-exp/bench_ab.py`,
`bench_quick.py`, `bench_cold.py`; raw records in `bench_ab_results.json` /
`bench_cold_results.json`).

- **Short context** (4 prompts, short replies): decode 32.2 → 32.3 tok/s (+0.4%, noise).
- **Long context** (10 prompts ≈400 tok prompt, 256 tok replies, 2 rounds/arm):
  decode 33.4 → 33.8 tok/s (**+1.2%** mean; per-prompt −4.8%…+6.2%), prefill +0.8%.
  Engine-internal timers agree (+1.1%). The installed stock engine (0.1.77 component,
  single round, different build) measured 32.4 tok/s engine-side decode as a reference.
  Demand file-tier bytes fell ~3% with the predictor.

Why so small despite +8 pts of accuracy?

1. **Warm page cache:** in the warm benchmarks the engine log reports
   `page cache held 100% of the decode's reads`, ~20–100 MB read from storage vs
   22–60 GB touched from cache, 0 major faults. Hinting already-resident pages is a no-op;
   total bytes still stream through CPU compute either way.
2. **Decode gate closed:** with a warm cache the gate closes (`read ahead 0.0 MB, 0 used`),
   forcing depth 1 — only the smallest gain (+2.4 pts) is exercised; d3/d4 gains are idle.
3. **Fetch wait is bandwidth, not latency:** `decode waited ~600 ms` of an ~8 s request,
   spent copying bytes that must be read regardless of prediction.
4. **Prefill** does not use RouterLookahead at all (decode windows only).

**Cold-cache test** (bottleneck created deliberately, no sudo needed): stream a 26 GiB
unrelated file through the page cache to evict the model, delete-worthiness aside
(file kept for re-flooding between arms), gate forced off (`STRATA_IO_PF_GATE=0`),
depth 4 for both arms, measure the first request after eviction:

| first request | stock | enhanced |
|---|---|---|
| OS reads from storage | 10,756 MB | 9,370 MB (−13%) |
| major page faults | 268 | 200 (−25%) |
| fetch wait | 1,167 ms | 1,264 ms |
| decode | 29.2 tok/s | 28.8 tok/s |

The predictor demonstrably reduces storage traffic and faults when cold, but the request is
dominated by overlapped compute and the fast NVMe hides the latency that remains;
extra wrong-prefetch reads even add contention. Subsequent requests are warm again
(≤0.4 GB from storage).

## 9. Files changed

| file | change |
|---|---|
| `engine/include/strata/core/expert_source.hpp` | `RouterLookahead` predictor members (`pred_bias_`, `pred_scale_`, `pred_on_`) |
| `engine/src/core/expert_source.cpp` | `STRATA_CAPTURE_XF` capture hook; `STRATA_PREDICTOR_BIAS` load in `start()` + apply in `run()` |
| `predictor-exp/` | capture/train/eval/bench pipeline, trained `predictor_bias.bin`, result records, README |
| `PROGRESS.md` | this document |

Explicitly **not** changed: routing decisions, expert computation, cache policies,
prefill, arena mode, server/frontends. With both env vars unset the engine is stock.

## 10. Reproduction checklist

1. Build (see §2 for the cuBLAS/GCC workarounds on this machine):
   `cmake -S engine -B engine/build-capture -G Ninja -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86-real -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -I<overlay>/include" -DCUDAToolkit_ROOT=<overlay> -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF --target strata`
2. Capture: serve with `STRATA_CAPTURE_XF=<out.xf>` (predictor off), send prompts
   (`make_prompts.py` → `gen_capture.py`). Convert with `dataset.py`.
3. Extract routers: `extract_routers.py` (prepared trunk GGUF → `routers.npy`).
4. Train: `train_eval.py --variant biasonly --epochs 8 --lr 0.01 --out best_bias.pt`;
   evaluate corrections with `--init-from best_bias.pt --freeze-bias` for the two-stage variants.
5. Export + run: `export_bias.py best_bias.pt predictor_bias.bin`, serve with
   `STRATA_PREDICTOR_BIAS=<path>` (file-tier/mmap mode), optionally
   `STRATA_IO_PREFETCH_DEPTH=4` (and `STRATA_IO_PF_GATE=0` to keep read-ahead open) to exercise deeper horizons.
6. Verify: `measure_accuracy.py`, `significance.py`, `bench_ab.py` / `bench_quick.py` / `bench_cold.py`.

Paths in the scripts default to the experiment machine (`~/Desktop/Strata-src`,
`~/Desktop/Strata/data`, `~/.local/share/strata/terminal/0.1.78`); adjust before reuse elsewhere.
Datasets, `.xf` captures, and checkpoints are gitignored (regenerable); `predictor_bias.bin`
is committed as the trained artifact for GSQ-RCO-IQ3_XXS at the pinned revision.
The bias table is model/quant-specific — retrain per GGUF revision.

## 11. Limitations and next steps

- Accuracy gains are proven for this model/quant and prompt mix; corrections beyond the
  bias term need far more prompt diversity (the paused 600-request capture is the obvious
  next dataset — corrections trained at 27k rows overfit; retry two-stage with the larger set).
- Speed benefit is bottleneck-dependent: demonstrated fault/read reduction when cold, but no
  measurable decode gain on this hardware in either cache state. A cold-cache test with
  `drop_caches` (sudo) and slower storage would be the decisive configuration.
- Depth >2 requires the decode gate open (`STRATA_IO_PF_GATE=0` or a genuinely storage-bound
  workload); upstream may prefer bias application inside the existing scored-warm path
  (`warm_scored`) rather than raw logit bias — behavior is equivalent for the top-k cut.
- The capture hook stores bf16 `x_f`; a future hook could also store the token id per row,
  enabling token-embedding trajectory features at the same parameter budget.

## Detailed expert-prefetch methodology

The complete methodology for increasing expert-prefetch accuracy — including the
capture format, training procedure, exact engine diff/code, evaluation,
significance analysis, rejected alternatives, and reproduction commands — is
documented separately in [`progress2-expert-prefetch-accuracy.md`](progress2-expert-prefetch-accuracy.md).

## 12. Addendum: SoloSpec self-speculative drafter (in training)

After the bias predictor, the next experiment targets decode speed directly: train a
SoloSpec-style LoRA "diffusion drafter" for this exact GSQ-RCO model (adapter-on parallel
block draft + adapter-off causal verify, expected-length + CE losses; method: NVIDIA
SoloSpec, MIT code in `solospec-test/SoloSpec/`).

Verified setup facts on this machine:

- Unsloth GGUF training loads the local GSQ-RCO IQ3_XXS shards directly
  (`gguf_packed=True`, `offload_layers=40`); all tensor types are standard GGML quants.
- Plain LoRA step: 3.0 s steady-state per 256-token step at rank 16, peak VRAM 3.66 GB,
  loss decreasing. Rank 128 (attention+GDN) = **114.0M trainable params**.
- Adapter toggle (`disable_adapter`) is exact; bidirectional draft masks are honored by the
  packed attention; `<|fim_pad|>` (248063) is the draft mask token.
- Trainer (`solospec-test/solo_train.py`, adapted from NVIDIA's MIT trainer): full-sequence
  forwards instead of persistent KV caches (GDN-safe), hard top-1 carry tokens (packed
  offload wrapper only handles the `input_ids` path), resumable checkpoints every 5 steps
  (adapter + AdamW8bit state + slot token lists + carry). Smoke + resume verified.
- Training is run in resumable chunks (machine shutdowns between sessions lose ≤5 steps);
  see `solospec-test/TRAINING.md` for launch/resume commands and the acceptance gate:
  integrate into Strata (replacing/augmenting the blk.40 MTP drafter) only if held-out
  acceptance reaches ~4+ tokens/block, vs MTP's current ~2.5–3 tokens/window.
