# Progress 2 — Increasing Strata expert-prefetch accuracy (complete methodology)

## 0. Executive summary

Stock Strata already contains a routing-aware expert prefetcher,
`RouterLookahead`. When layer `l` starts, a background CPU thread applies layer
`l+1`'s router matrix to layer `l`'s current MoE input, takes the top experts,
discards experts already resident on the GPU, and warms the pages/bytes for the
rest.

This experiment kept that mechanism intact and learned a very small calibration
on top of its logits:

\[
\boxed{
\operatorname{score}_{l,d,e}
=
a_d \cdot \operatorname{stale\_logit}_{l,d,e}
+
b_{l+d,e}
}
\]

where:

- \(l\) is the current/source layer;
- \(d\in\{1,2,3,4\}\) is the prediction horizon;
- \(l+d\) is the target layer;
- \(e\) is an expert;
- \(\operatorname{stale\_logit}_{l,d,e}=(R_{l+d}x_l)_e\), using the target
  layer's real router matrix \(R\) and the current layer's captured MoE input
  \(x_l\);
- \(a_d\) is one learned scale per horizon;
- \(b_{t,e}\) is a learned bias for target layer \(t\) and expert \(e\).

The shipped model has only:

- \(40\times256=10{,}240\) bias parameters;
- 4 horizon-scale parameters;
- **10,244 learned parameters in total**.

It does **not** replace the router and does **not** change which experts are
actually computed for a token. It only changes the ranking used to decide which
experts are warmed/prefetched. The target layer's real router remains
authoritative when that layer executes.

### Headline held-out result

On a separate capture session whose prompts/files were not used for training,
recall of the true top-8 routed experts was:

| horizon | stock @16 | enhanced @16 | gain |
|---:|---:|---:|---:|
| 1 layer ahead | 75.6% | 78.0% | +2.4 points |
| 2 layers ahead | 64.8% | 72.2% | +7.4 points |
| 3 layers ahead | 62.1% | 70.6% | +8.5 points |
| 4 layers ahead | 61.1% | 69.2% | +8.1 points |

The improvement was also present when evaluation was restricted to experts
**not already resident in the GPU expert cache** (+8.4 points @16 at horizon 4),
which is the subset for which prefetching can matter.

End-to-end decode speed did not materially improve on the test laptop in the
tested warm-cache/mmap conditions (about +1.2% mean on long prompts, within
noise). The accuracy result and the speed result are both reported below; they
measure different things.

---

## 1. Stock mechanism that was extended

Relevant upstream files in the cloned source:

- `engine/include/strata/core/expert_source.hpp`
  - `RouterLookahead` declaration and comments.
- `engine/src/core/expert_source.cpp`
  - `RouterLookahead::start`
  - `RouterLookahead::submit`
  - `RouterLookahead::run`
  - submission from `expert_pool_dispatch_multi`
- `engine/src/program/generate.cpp`
  - startup construction/copying of per-layer BF16 routers;
  - decision to attach `RouterLookahead` to the dispatch state.

At startup, the relevant upstream path copies each layer's
`blk.{l}.ffn_gate_inp.weight` from device to host if it is BF16-in-F32 with the
expected shape. Those host matrices are the same matrices reused by this
experiment's offline stale-logit calculation.

During decode/verify dispatch, upstream code submits:

```cpp
d.lookahead->submit(d.layers, x_f, n_tok, d.host_res);   // CS-T: warm layer + 1
```

`RouterLookahead::submit` in stock Strata:

- copies at most 8 token rows of `x_f`;
- sets the internal target to `layer + 1`;
- snapshots the residency table;
- wakes a worker thread without blocking decode.

The worker then, in upstream code:

1. computes router logits with BF16 dot products;
2. takes each token's top-\(k\) experts (default \(k=10\));
3. deduplicates across the window;
4. discards experts whose residency entry indicates GPU residence;
5. calls `src_->warm(...)` or `src_->warm_scored(...)`;
6. optionally feeds predicted experts to `ForesightSwap`.

The experiment inserted calibration **between step 1 and step 2**. Nothing
downstream of the ranking was changed.

### Why calibration was a plausible improvement

The MoE router is a linear map:

\[
\operatorname{logits}_t = R_t x_t.
\]

Stock prediction substitutes \(x_l\) for the unavailable future activation
\(x_{l+d}\). That approximation deteriorates with distance, and the raw stale
logits are not calibrated for:

- the expert popularity distribution of the *target* layer; or
- the effective noise/temperature of stale logits at each horizon.

A per-target-layer bias captures the first effect. A per-horizon multiplier
captures a first-order temperature correction for the second. This is why a
10k-parameter affine calibration was tried before larger nonlinear models.

---

## 2. Exact production code changes

The shipped predictor is commit `3c4cfd933` on branch
`predictor-bias-lookahead`. Relative to upstream base `68d642db5`, the engine
changes are confined to two files:

```text
engine/include/strata/core/expert_source.hpp |  6 ++++++
engine/src/core/expert_source.cpp            | 90 ++++++++++++++++++++++++++++
```

No `.cu` or `.cuh` CUDA kernel was changed.

### 2.1 Header: new predictor state

Added inside `RouterLookahead`'s private section:

```cpp
// STRATA_PREDICTOR_BIAS (local experiment): optional learned per-target-layer expert bias +
// per-horizon stale-logit scale, applied to the predicted logits before the top-k cut.
// File: magic "PB01", u32 n_layers, u32 n_expert, f32 scale[4], f32 bias[n_layers][n_expert].
std::vector<float> pred_bias_;
float pred_scale_[4] = {1.f, 1.f, 1.f, 1.f};
bool pred_on_ = false;
```

### 2.2 Load the bias artifact in `RouterLookahead::start`

Inserted after `routers_`, `n_embd_`, and `n_expert_` are assigned:

```cpp
{   // STRATA_PREDICTOR_BIAS: optional learned bias+scale over the predicted logits (see header)
    const char* pb = std::getenv("STRATA_PREDICTOR_BIAS");
    if (pb != nullptr && *pb != '\0') {
        std::FILE* pf = std::fopen(pb, "rb");
        if (pf != nullptr) {
            uint32_t magic = 0, nl = 0, ne = 0;
            float scales[4] = {1.f, 1.f, 1.f, 1.f};
            bool ok = std::fread(&magic, 4, 1, pf) == 1 && magic == 0x31304250u;  // 'P','B','0','1' LE
            ok = ok && std::fread(&nl, 4, 1, pf) == 1 && std::fread(&ne, 4, 1, pf) == 1;
            ok = ok && std::fread(scales, 4, 4, pf) == 4;
            std::vector<float> bias;
            if (ok && nl == routers_.size() && ne == (uint32_t) n_expert_) {
                bias.assign((size_t) nl * ne, 0.f);
                ok = std::fread(bias.data(), 4, bias.size(), pf) == bias.size();
            } else ok = false;
            std::fclose(pf);
            if (ok) {
                pred_bias_ = std::move(bias);
                for (int i = 0; i < 4; ++i) pred_scale_[i] = scales[i];
                pred_on_ = true;
                std::fprintf(stderr, "strata lookahead: predictor bias loaded (%u layers, scales %.3f %.3f %.3f %.3f)\n",
                             nl, pred_scale_[0], pred_scale_[1], pred_scale_[2], pred_scale_[3]);
            } else {
                std::fprintf(stderr, "strata lookahead: predictor bias file %s rejected (shape/magic mismatch)\n", pb);
            }
        }
    }
}
```

Important behavior:

- Environment variable unset/empty: predictor completely off.
- File missing: silently off (the `fopen` result is null and no error is printed).
- File present but invalid shape/magic/truncated: rejected and predictor remains off.
- Valid file: log line shown above is emitted.

### 2.3 Apply scale+bias in `RouterLookahead::run`

Inserted immediately after the router logits for a target layer have been
computed and immediately before the existing top-\(k\)/statistics logic:

```cpp
if (pred_on_) {   // learned per-target-layer bias + per-horizon scale (STRATA_PREDICTOR_BIAS)
    const float sc = pred_scale_[dj < 4 ? dj : 3];
    const float* brow = pred_bias_.data() + (size_t) layer * (size_t) n_expert_;
    for (int64_t t = 0; t < nt; ++t) {
        float* lt = logits.data() + (size_t) t * (size_t) n_expert_;
        for (int64_t e = 0; e < n_expert_; ++e) lt[e] = sc * lt[e] + brow[e];
    }
}
```

Here `dj` is the existing zero-based depth loop index:

- `dj == 0` → target \(l+1\), scale index 0;
- `dj == 1` → target \(l+2\), scale index 1;
- `dj == 2` → target \(l+3\), scale index 2;
- `dj == 3` → target \(l+4\), scale index 3.

If a future stock depth were somehow greater than 4, the code clamps to scale
index 3. Stock depth itself is clamped to 4 when set through
`RouterLookahead::set_depth`.

Because insertion is before the existing candidate selection, the calibrated
logits flow into all existing downstream paths unchanged:

- top-\(k\) partial sort;
- resident-expert filtering;
- `warm` / `warm_scored`;
- optional ForesightSwap prediction;
- optional lookahead statistics.

### 2.4 Training-data capture hook (experiment only)

A second change was made solely to collect training data efficiently from the
real engine. It is not needed at inference time.

In `expert_pool_dispatch_multi`, immediately after the existing lookahead
submission:

```cpp
xf_capture_record(d.layers, x_f, n_tok, ids, k);   // STRATA_CAPTURE_XF: no-op unless set
```

The helper captures, for every dispatched layer:

- the exact router-input activation rows `x_f` received by the CPU expert pool;
- the exact expert ids routed by the engine for that layer;
- token-row count and routing width \(k\).

Its core logic is:

```cpp
struct XfCapture {
    std::mutex mu;
    std::FILE* f = nullptr;
    bool tried = false;
    uint32_t next_step = 0, cur_step = 0;
    uint64_t records = 0;

    void record(int64_t layer, const float* x, int64_t n_tok,
                const int32_t* ids, int64_t k) {
        std::lock_guard<std::mutex> lk(mu);
        if (!tried) {
            tried = true;
            const char* p = std::getenv("STRATA_CAPTURE_XF");
            if (p != nullptr && *p != '\0') {
                f = std::fopen(p, "wb");
                if (f != nullptr) {
                    const uint32_t magic = 0x01304658u;
                    const uint32_t embd = (uint32_t) strata::kernels::cpu::H;
                    std::fwrite(&magic, 4, 1, f);
                    std::fwrite(&embd, 4, 1, f);
                    std::setvbuf(f, nullptr, _IOFBF, 1 << 20);
                }
            }
        }
        if (f == nullptr || x == nullptr || ids == nullptr ||
            n_tok <= 0 || k <= 0) return;
        if (layer == 0) cur_step = next_step++;

        const int64_t embd = strata::kernels::cpu::H;
        const uint32_t hdr[4] = {
            cur_step, (uint32_t) layer, (uint32_t) n_tok, (uint32_t) k};
        std::fwrite(hdr, 4, 4, f);

        std::vector<uint16_t> row((size_t) embd);
        for (int64_t t = 0; t < n_tok; ++t) {
            const float* src = x + (size_t) t * (size_t) embd;
            for (int64_t i = 0; i < embd; ++i) {
                // round-to-nearest bf16, as the router's own cast
                uint32_t bits;
                std::memcpy(&bits, src + i, 4);
                const uint32_t r = bits + 0x7fffu + ((bits >> 16) & 1u);
                row[(size_t) i] = (uint16_t) (r >> 16);
            }
            std::fwrite(row.data(), 2, (size_t) embd, f);
        }
        std::fwrite(ids, 4, (size_t) (n_tok * k), f);
        if ((++records & 0x3f) == 0) std::fflush(f);
    }
};
```

Capture file format:

| offset | field | type |
|---:|---|---|
| 0 | magic numeric value `0x01304658` | `uint32` little-endian |
| 4 | embedding width (2048 for this model) | `uint32` |
| then per record | step, layer, token rows, routing width | 4 × `uint32` |
| then per record | `n_tok × embd` bf16 activations | `uint16` each |
| then per record | `n_tok × k` routed expert ids | `int32` each |

The numeric magic writes bytes `58 46 30 01` (`XF0\x01`) rather than ASCII
`XF01`; the Python parser accepts both forms. This quirk is preserved here for
exact reproducibility.

The capture is synchronous on the dispatch path when enabled. It was used only
for offline data collection, never as part of the shipped predictor's runtime
path.

---

## 3. Hardware, model, and operating mode

Measurements were made on the experiment laptop:

- CPU: Intel Core i5-12450H (4 P-cores + 4 E-cores)
- RAM: 32 GB
- GPU: NVIDIA GeForce RTX 3050 Laptop, 6 GB VRAM, sm_86
- OS: Fedora Linux
- Model: Qwen4-35B-A3B GSQ-RCO IQ3_XXS
  - 40 trunk layers
  - 256 routed experts per layer
  - top-8 routing
  - hidden width 2048
  - one MTP block (`blk.40`) in the source GGUF, not part of the 40 trunk layers
    used by this predictor

The predictor was evaluated in the file-tier/mmap operating mode. This matters:
`RouterLookahead` is attached for the file expert source when that source
reports that it can warm bytes. In a pure pinned-arena configuration, the stock
lookahead ordinarily is not attached because there are no file pages to warm;
therefore the bias enhancer likewise has no prediction list to modify there.

---

## 4. Training-data methodology

### 4.1 Prompt generation

The original capture prompts were generated by
`predictor-exp/make_prompts.py`:

- Source text/files:
  - C++ and header files under `engine/src` and `engine/include`;
  - Python files under `terminal`;
  - Markdown docs under `docs`.
- File list was shuffled with seed 7 and capped at 4,000 files.
- For each selected file, up to one 1,600-character chunk was sampled.
- Continuation prompts used the template:

```text
Continue the following file exactly where it stops. Output only the continuation, no preamble:

```text
<chunk>

```

- A small set of hand-written general/code tasks was added.
- The five `terminal/data/quant_quality/v1/*.txt` prompt files (agent, code, docs,
  English, multilingual) were also added as task prompts.

Train/test splitting was by **source-file path hash**, not by random prompt:

```python
def session_of(src):
    return "test" if int(hashlib.md5(src.encode()).hexdigest(), 16) % 10 >= 7 else "train"
```

Resulting prompt files committed with the experiment:

- `predictor-exp/requests_train.jsonl`: 1,671 prompts
- `predictor-exp/requests_test.jsonl`: 725 prompts

The 30% test-session files were not used to fit the shipped bias model.

### 4.2 Capture sessions

The patched engine was run through the existing terminal frontend. The frontend
configuration pointed the engine executable at the locally built capture binary
and set:

```text
STRATA_CAPTURE_XF=<capture-file>
```

Requests were sent sequentially to the OpenAI-compatible chat endpoint by
`predictor-exp/gen_capture.py`:

- temperature: 0.8;
- maximum completion tokens in the request files: 192;
- one request at a time (server configured with parallel = 1).

Captured datasets used for the shipped predictor:

| session | requests sent | generated tokens reported by API | captured rows after parsing |
|---|---:|---:|---:|
| smoke | 2 | 384 | 468 |
| train | 120 | 22,955 | 27,361 |
| test (held out) | 40 | 7,680 | 9,341 |

A row is one token-row in one verify/decode window. Windows may contain draft
rows from speculative decoding; every row is nevertheless a genuine forward row
with a genuine router input and genuine routed ids for that row.

Incomplete final windows at the end of a live capture (for example, a window
whose later layer records had not yet been flushed when parsing) are skipped by
`predictor-exp/dataset.py`.

### 4.3 Parsed dataset shape

`dataset.py` converts `.xf` records into:

```text
<tag>_X.npy     float16 [n_rows, 40, 2048]
<tag>_ids.npy   int16   [n_rows, 40, 8]
<tag>_steps.npy int32   [n_rows]  decode-window/step id per row
```

For the shipped model:

- train arrays: 27,361 rows;
- test arrays: 9,341 rows.

Capture alignment was verified before training/evaluation. For sampled rows,
recomputing the top-8 from \(R_lx_l\) reproduced the engine-recorded ids at
layer \(l\) with overlap:

- layer 0: 99.9%
- layer 5: 99.9%
- layer 20: 99.6%
- layer 39: 98.4%

Small differences are consistent with bf16 activation storage, router
implementation details, and near-tie selections.

### 4.4 Router extraction

`predictor-exp/extract_routers.py` parses the prepared trunk GGUF
(`trunk40-GSQ-RCO-IQ3_XXS.gguf`) without loading the whole model:

- reads the GGUF v3 header and tensor directory;
- finds `blk.{0..39}.ffn_gate_inp.weight`;
- expects GGUF dimensions `(2048, 256)`;
- supports the F32 storage used in the prepared trunk (and BF16 in the parser);
- writes `routers.npy` with shape `[40, 256, 2048]`, stored as float16.

This gives the exact \(R_t\) matrices needed to compute stale logits offline.

---

## 5. Offline supervised-learning formulation

### 5.1 Sample construction

Each supervised sample is a tuple:

\[
(\text{row }r,\ \text{source layer }l,\ \text{horizon }d)
\]

with \(1\le d\le4\) and \(l+d<40\).

Inputs and targets:

\[
x = X[r,l,\mathbin{:}] \quad\text{(captured router input, 2048 BF16 values converted to float)}
\]

\[
s = R_{l+d} x \quad\text{(stock stale logits, 256 values)}
\]

\[
y_e =
\begin{cases}
1,&e\in \operatorname{ids}[r,l+d] \text{ (the true top-8 routed experts)}\\
0,&\text{otherwise}
\end{cases}
\]

The enhanced scores are computed only from \(s\), target layer \(t=l+d\), and
horizon \(d\):

\[
\hat{s}_e = a_d s_e + b_{t,e}.
\]

No token id, prompt text, future activation, or future routed id is an input to
the shipped model. The future routed ids are used solely as supervised targets
during offline training and as ground truth during evaluation.

### 5.2 Shipped model class

The exact shipped PyTorch class is:

```python
class BiasOnly(nn.Module):
    """logits = scale_d * stale_logits + bias[target_layer, expert]. 10,244 params."""
    use_stale = True

    def __init__(self, **kw):
        super().__init__()
        self.bias_tl = nn.Parameter(torch.zeros(NL, NE))
        self.stale_scale = nn.Parameter(torch.ones(4))

    def nparams(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        return self.stale_scale[horizon].unsqueeze(-1) * stale_logits + self.bias_tl[tl]
```

Parameter accounting:

- `bias_tl`: \(40 \times 256 = 10{,}240\)
- `stale_scale`: 4
- total: **10,244**

Routers \(R\) are not counted as predictor parameters: they are pre-existing
model/engine weights already loaded by stock Strata for its own lookahead.

### 5.3 Learned values

Exported scales, indexed by horizon \(d=1,2,3,4\):

```text
[0.8914430141448975,
 1.1583470106124878,
 1.3567378520965576,
 1.3916747570037842]
```

Bias-table statistics over all 10,240 values:

- mean: −0.080247
- standard deviation: 0.246486
- minimum: −0.466644
- maximum: 0.683754

### 5.4 Training procedure used for the shipped artifact

The shipped checkpoint is `predictor-exp/best_bias.pt`, exported to
`predictor-exp/predictor_bias.bin`.

Training harness: `predictor-exp/train_eval.py`.

Exact shipped-model run configuration:

```bash
python3 predictor-exp/train_eval.py \
  --train predictor-exp/train \
  --test predictor-exp/test \
  --variant biasonly \
  --epochs 8 \
  --bs 4096 \
  --layers-per-row 16 \
  --lr 0.01 \
  --out predictor-exp/best_bias.pt
```

Internal protocol:

1. Split the *train capture* by unique decode-step id:
   - first 85% of unique steps: fit subset;
   - last 15% of unique steps: validation subset used for checkpoint selection.
2. The separate test capture session is not used for gradient fitting or
   checkpoint selection in this harness; it is reported at the end.
3. Each optimizer step uses one homogeneous \((l,d)\) batch:
   - sample 4,096 rows with replacement from the fit subset;
   - sample one horizon \(d\) uniformly from \(\{1,2,3,4\}\);
   - sample one source layer \(l\) uniformly from valid layers for that horizon;
   - gather \(x=X[r,l]\);
   - compute stale logits \(s=xR_{l+d}^{T}\);
   - gather true top-8 ids at \(l+d\).
4. Construct a 256-way multi-label target vector with ones at the true ids.
5. Optimize binary cross-entropy over all 256 expert logits:

```python
logits = model(x, src, hor, stale, traj)
y = torch.zeros_like(logits).scatter_(1, tgt_ids.long(), 1.0)
loss = F.binary_cross_entropy_with_logits(logits, y)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
```

6. Optimizer/schedule:
   - AdamW;
   - peak/max learning rate \(10^{-2}\);
   - weight decay \(10^{-4}\);
   - OneCycleLR over the run's total optimizer steps;
   - gradient clipping at global norm 1.0;
   - 8 epochs;
   - `steps_per_epoch = floor(fit_rows × 16 / 4096)`.
7. After each epoch, evaluate validation recall@16 averaged over horizons.
   Save the checkpoint whenever that validation score improves. The exported
   artifact comes from that best-validation checkpoint (`best_bias.pt`), then
   final held-out test metrics are printed by the harness.

This is a calibration fit, not end-to-end model training: the base model and
routers are frozen; only the 10,244 calibration parameters move.

---

## 6. Export format

`predictor-exp/export_bias.py` converts `best_bias.pt` into the engine artifact:

```python
bias = st["bias_tl"].float().numpy()
scales = st["stale_scale"].float().numpy()
assert bias.shape == (40, 256) and scales.shape == (4,)

with open(sys.argv[2], "wb") as f:
    f.write(struct.pack("<III", 0x31304250, 40, 256))
    f.write(scales.tobytes())
    f.write(bias.tobytes())
```

Binary layout (40,988 bytes total):

| offset | contents | size |
|---:|---|---:|
| 0 | magic `0x31304250` (`PB01` little-endian bytes) | 4 |
| 4 | `n_layers = 40` | 4 |
| 8 | `n_expert = 256` | 4 |
| 12 | scales \(a_1..a_4\) | 16 |
| 28 | bias table \([40][256]\) | 40,960 |

The C++ loader validates magic, layer count against the already-loaded router
count, expert count, and exact read length before enabling the predictor.

---

## 7. Evaluation methodology

### 7.1 Primary offline metric

For every evaluated pair \((r,l,d)\) with \(t=l+d<40\):

- compute stock logits \(s=R_tx_l\);
- compute enhanced logits \(\hat{s}=a_ds+b_t\);
- take each method's top-\(K\) experts;
- compare with the recorded true top-8 ids at layer \(t\).

Recall@\(K\) is:

\[
\frac{|\operatorname{topK}(\text{scores})\cap\operatorname{trueTop8}|}{8}.
\]

Results are averaged over rows and source layers for each horizon and reported
for \(K=8,10,16,32\). This is a paired evaluation: stock and enhanced methods
see exactly the same captured activations and targets.

### 7.2 Full held-out accuracy table

Held-out test capture: 9,341 rows, prompts/files disjoint from training by the
source-file split described above.

| horizon | method | @8 | @10 | @16 | @32 |
|---:|---|---:|---:|---:|---:|
| 1 | stock | 59.2% | 65.3% | 75.6% | 85.8% |
| 1 | enhanced | 60.5% | 66.9% | 78.0% | 89.2% |
| 2 | stock | 48.8% | 54.4% | 64.8% | 77.1% |
| 2 | enhanced | 54.6% | 60.8% | 72.2% | 84.7% |
| 3 | stock | 46.1% | 51.5% | 62.1% | 75.4% |
| 3 | enhanced | 52.9% | 59.0% | 70.6% | 83.3% |
| 4 | stock | 45.3% | 50.6% | 61.1% | 74.6% |
| 4 | enhanced | 51.7% | 57.7% | 69.2% | 82.3% |

### 7.3 Significance analysis

`predictor-exp/significance.py` performs a paired cluster bootstrap:

1. For each horizon and each row, sum hit counts over all valid source layers.
2. Convert each method's hits to recall per row
   (denominator \(8(40-d)\)).
3. Compute per-row paired delta: enhanced − stock.
4. Cluster rows by `step // 50`, giving 76 prompt-sized step blocks in the
   test capture.
5. Resample clusters with replacement 2,000 times (seed 0), recomputing the
   mean delta for each horizon and each \(K\in\{16,32\}\).
6. Report percentile 95% confidence intervals.

Results:

| horizon | metric | delta | cluster-bootstrap 95% CI |
|---:|---|---:|---:|
| 1 | @16 | +2.37 pts | [+2.00, +2.70] |
| 1 | @32 | +3.41 pts | [+3.14, +3.65] |
| 2 | @16 | +7.40 pts | [+7.00, +7.77] |
| 2 | @32 | +7.55 pts | [+7.23, +7.85] |
| 3 | @16 | +8.45 pts | [+8.09, +8.78] |
| 3 | @32 | +7.95 pts | [+7.65, +8.24] |
| 4 | @16 | +8.09 pts | [+7.76, +8.42] |
| 4 | @32 | +7.69 pts | [+7.39, +7.96] |

No bootstrap resample produced a non-positive delta for these reported
comparisons. Clustering by step-blocks is intentionally more conservative than
treating every row/layer pair as independent: rows from the same prompt/window
are correlated.

### 7.4 Non-resident-expert check

A possible confound was that bias mainly helps already-popular experts, many of
which are already in the GPU expert cache and therefore do not need prefetching.
This was checked explicitly:

1. Parse `expert-profile-40x256.bin`:
   - magic `STRP`;
   - header fields version, layers, experts, slots, ranked-pair count;
   - ranked `(layer, expert)` pairs as pairs of `uint16`.
2. Define the resident set as the first 1,059 ranked pairs, matching the
   1,059-slot cache reported by the engine in the relevant mode. This averages
   26.475 resident experts per layer.
3. For evaluation, set logits of resident experts to \(-\infty\) before top-\(k\).
4. Compute recall only over true routed experts that are **non-resident**.

Result on the first 4,000 test rows:

| horizon | stock @16 | enhanced @16 | gain | stock @32 | enhanced @32 | gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 78.1% | 80.8% | +2.7 pts | 87.4% | 90.9% | +3.5 pts |
| 2 | 67.7% | 75.5% | +7.8 pts | 79.6% | 87.0% | +7.5 pts |
| 4 | 63.9% | 72.4% | +8.4 pts | 76.9% | 84.6% | +7.7 pts |

Thus the gain is not explained by already-resident experts; it persists (and is
slightly larger at horizon 4) on the subset that prefetching can affect.

---

## 8. Alternative predictors tried and rejected

All alternatives were evaluated under the same 256k-parameter ceiling and the
same held-out test protocol. The shipped bias-only model was retained because
richer corrections repeatedly overfit prompt-specific patterns at the available
capture scale.

### 8.1 Full MLP correction — 250,356 parameters

Formula:

\[
\hat{s}=a_d s+b_t+\operatorname{MLP}
 \left(
 \operatorname{RMSNorm}(x)\text{ projected},
 \text{layer emb.},
 \text{horizon emb.},
 \text{trajectory emb.}
 \right).
\]

Components included a 2048→80 projection, 128-unit trunk, FiLM conditioning,
pooled embeddings of already-routed experts, and a 128→256 head initialized at
zero so training began at the stock+bias solution. Despite that initialization,
held-out recall fell well below stock at longer horizons. Best checkpoint on
test was still worse than the simple bias model by several points.

### 8.2 Basis-head mixture — 245,452 parameters

Shared features were formed from:

- a 2048→64 projection of RMS-normalized \(x\);
- compressed current-layer stale logits \(R_lx\) (256→24);
- pooled trajectory embeddings.

A per-\((\text{target layer},\text{horizon})\) coefficient vector mixed five
basis heads \(B_k\in\mathbb{R}^{256\times64}\):

\[
\Delta s=\sum_k c_{t,d,k}B_k f(x).
\]

The best validation checkpoint essentially remained at the stock solution;
continued training reduced held-out recall. This ruled out the hypothesis that
the problem was merely insufficient per-layer specialization in the simpler
FiLM design.

### 8.3 Trajectory-only correction — 18,696 parameters

\[
\hat{s}=a_ds+b_t+
\gamma_d W\,\operatorname{meanEmb}(\text{ids routed at }l,l-1).
\]

Co-occurrence of already-routed experts initially looked plausible, but on
held-out prompts it degraded the frozen-bias solution. Expert co-occurrence
learned from the training prompts did not transfer reliably enough.

### 8.4 Current-logit correction — 30,740 parameters

A correction was learned from compressed current-layer logits
\(R_lx_l\), using a 256→16 projection and per-horizon heads
\([4,256,16]\), added to the frozen bias solution. It also underperformed the
bias-only model on held-out data.

### 8.5 Combined trajectory + current-logit correction — 39,192 parameters

The two corrections above were combined with the bias frozen. Held-out recall
remained below bias-only, especially at horizon 1.

### 8.6 Per-horizon bias — 41,120 parameters

\[
\hat{s}_{t,d,e}=a_{t,d}s_e+b_{t,d,e}.
\]

This generalizes the shipped biases from \(b_{t,e}\) to \(b_{t,d,e}\), plus a
per-\((t,d)\) scale. On merged training data its best held-out @16 values were
78.31 / 71.39 / 69.61 / 68.75% for \(d=1..4\), versus 78.27 / 72.19 / 70.69 /
69.22% for bias-only refit on the same merged data. Extra freedom did not help
at horizons 2–4.

### 8.7 Quadratic calibration — 10,248 parameters

\[
\hat{s}=a_ds+q_ds^2+b_t.
\]

Best held-out @16 values on merged data were 78.59 / 72.44 / 70.92 / 69.38%,
only about +0.1 to +0.3 points over the corresponding bias-only refit and
within noise. It was not adopted because it would require an engine format/code
change for a negligible, uncertain gain.

### 8.8 List-space union and rank fusion

Two ways of using a weaker predictor as a supplement were also evaluated
offline (`predictor-exp/eval_union.py`):

- union of stock top-\(k\) and model top-\(k\);
- reciprocal-rank fusion (RRF) of stock and model rankings.

At equal total list budgets, every union/RRF variant was dominated by simply
using the bias-calibrated ranking directly. Example at horizon 4, budget 32:
bias-only recall@32 was 82.1–82.3%, union(stock16, bias16) was 72.0%, and
RRF@32 was 80.4%. The useful supplementation is therefore in **logit space**
(calibrated scores), not in list space (concatenated candidate lists).

### 8.9 Why richer models failed

The pattern across variants was consistent:

- training loss improved;
- validation (later steps of the same train session) often worsened after
  early epochs;
- held-out test recall fell below the bias-only model.

The effective sample size is much closer to the number of prompts/requests than
to the number of captured rows. A 10k-parameter popularity/temperature
calibration estimates robustly from the available captures; input-dependent
corrections have enough freedom to memorize prompt-specific routing patterns.

---

## 9. End-to-end speed evaluation

Accuracy was measured offline from captures; speed was measured separately with
the patched engine serving fixed prompts greedily. The relevant comparison for
the predictor is:

- **Stock basic predictor:** patched build, `STRATA_PREDICTOR_BIAS` unset;
- **Enhanced predictor:** same build and mode, `STRATA_PREDICTOR_BIAS` set.

Both arms retain stock `RouterLookahead`; only the learned logit calibration
differs. An installed stock engine was also run as a reference where noted.

### 9.1 Warm-cache, short context

Four short prompts, greedy, streaming timing:

| arm | mean decode | mean prefill |
|---|---:|---:|
| stock basic (same build) | 32.2 tok/s | 43.1 tok/s |
| enhanced | 32.3 tok/s (+0.4%) | 42.9 tok/s |
| installed stock engine | 33.7 tok/s | 40.0 tok/s |

All four enhanced outputs were byte-identical to stock-basic outputs in this
short test.

### 9.2 Warm-cache, longer prompts

Ten prompts of roughly 400 tokens, 256-token greedy completions, two
alternating rounds per arm:

- client-measured decode: **+1.24% mean** enhanced vs stock-basic;
- engine-internal decode totals: 33.38 tok/s stock-basic vs 33.75 tok/s
  enhanced (**+1.1%**);
- client prefill: **+0.83%**;
- per-prompt decode deltas ranged about −4.8% to +6.2%, i.e. noise-dominated.

The installed stock engine measured 32.4 tok/s engine-side decode in its single
reference round; because it is a different build and only one round, it was
treated as a sanity reference, not the primary causal comparison.

### 9.3 Why a large accuracy gain produced little speed gain

Engine logs from the warm-cache benchmarks show the mechanism:

```text
page cache held 100% of the decode's reads
io prefetch: 0 read ahead ... 22423 skipped (cached)
decode gate: ... closed ...
```

and per-request summaries such as tens of GB of expert reads served almost
entirely from page cache with only tens of MB actually read from storage.

Three consequences follow:

1. Most expert bytes were already in the OS page cache, so warming a different
   subset earlier saves little or no storage latency.
2. With the decode gate closed, `RouterLookahead` depth is forced to 1 in the
   relevant path; the large horizon-3/4 accuracy gains are mostly not exercised
   in that state.
3. Remaining fetch time is dominated by copying/computing expert bytes that must
   be read anyway. Better ranking changes *which* bytes are touched early; it
   does not reduce the mandatory expert compute for the experts ultimately
   routed.

Prefill is not expected to benefit from this predictor because
`RouterLookahead` submits from the decode/verify dispatch path, not from the
chunked prefill path.

### 9.4 Cold-cache test

A storage-bound condition was created without sudo by streaming a 26 GiB
unrelated file through the page cache to evict model pages, then measuring the
first requests. Both arms used the gate-off/depth-4 configuration so the
prefetch path was exercised.

First request after eviction (means over two rounds):

| metric | stock | enhanced |
|---|---:|---:|
| OS reads from storage | 10,756 MB | 9,370 MB (−13%) |
| major page faults | 268 | 200 (−25%) |
| decode fetch wait | 1,167 ms | 1,264 ms |
| decode speed | 29.2 tok/s | 28.8 tok/s |

Interpretation: the predictor demonstrably reduced storage faults/reads when
cold, but wall-clock decode did not improve in this small sample; overlapping
I/O and compute hid most of the latency, and additional predicted reads contend
for the same storage/RAM bandwidth.

---

## 10. Reproduction procedure

Paths below are the experiment-machine paths used originally. Adjust them for a
different checkout/home layout.

### 10.1 Build the capture/predictor engine

A local q4_lite CUDA build was produced with CMake/Ninja. On this machine the
working configuration required:

- geometry: `q4_lite`;
- CUDA architecture: `86-real`;
- `-allow-unsupported-compiler` for nvcc with the system GCC 16;
- a local CUDA overlay combining the toolkit with cuBLAS headers/libraries from
  the installed `nvidia-cublas-cu13` pip wheel, passed via
  `CUDAToolkit_ROOT` and an extra CUDA include path.

Conceptual build form:

```bash
cmake -S engine -B engine/build-capture -G Ninja \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86-real \
  -DCMAKE_CUDA_FLAGS="-allow-unsupported-compiler -I<cuBLAS-overlay>/include" \
  -DCUDAToolkit_ROOT=<cuBLAS-overlay> \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_BUILD_HY4_FLASH=OFF \
  -DSTRATA_PORTABLE=OFF

cmake --build engine/build-capture --target strata -j 4
```

### 10.2 Generate prompts and capture activations

```bash
# Writes requests_train.jsonl / requests_test.jsonl inside predictor-exp/.
python3 predictor-exp/make_prompts.py

# Creates a frontend config pointing at the patched binary and setting
# STRATA_CAPTURE_XF to the desired capture file.
python3 predictor-exp/make_serve_config.py \
  /absolute/path/capture_train.xf \
  predictor-exp/serve-config-train.json

# Run the terminal frontend against the patched engine, wait for /health, then:
python3 predictor-exp/gen_capture.py predictor-exp/requests_train.jsonl 120

# Repeat with a fresh capture file/config for the held-out session, e.g. 40 requests
# from requests_test.jsonl.
python3 predictor-exp/dataset.py capture_train.xf predictor-exp/train
python3 predictor-exp/dataset.py capture_test.xf predictor-exp/test
```

`make_serve_config.py` as committed contains the experiment machine's absolute
paths for the installed launch-state config and patched binary; adjust those
strings for another machine.

### 10.3 Extract routers and train the shipped model

```bash
python3 predictor-exp/extract_routers.py
# writes predictor-exp/routers.npy with shape [40, 256, 2048]

python3 predictor-exp/train_eval.py \
  --train predictor-exp/train \
  --test predictor-exp/test \
  --variant biasonly \
  --epochs 8 \
  --bs 4096 \
  --layers-per-row 16 \
  --lr 0.01 \
  --out predictor-exp/best_bias.pt

python3 predictor-exp/export_bias.py \
  predictor-exp/best_bias.pt \
  predictor-exp/predictor_bias.bin
```

The committed `predictor_bias.bin` is the artifact produced from
`best_bias.pt` (42 KB checkpoint; 40,988-byte exported artifact).

### 10.4 Evaluate accuracy and significance

```bash
python3 predictor-exp/measure_accuracy.py
python3 predictor-exp/significance.py
```

`measure_accuracy.py` loads the full held-out test arrays, the extracted
routers, and `best_bias.pt`, then reports stock vs enhanced recall for
horizons 1–4. `significance.py` recomputes per-row hits and performs the
step-block cluster bootstrap described above.

### 10.5 Run with the predictor enabled

The engine-side requirement is only the environment variable:

```bash
STRATA_PREDICTOR_BIAS=/absolute/path/predictor_bias.bin <launch patched engine>
```

When launched through the terminal frontend used in the experiments, the same
variable was placed in the frontend config's `env` object (and also in the
frontend process environment during manual launches). Expected startup lines
in the engine log:

```text
strata lookahead: predictor bias loaded (40 layers, scales 0.891 1.158 1.357 1.392)
strata generate: routing-aware prefetch on (the next layer's router, file tier)
```

To disable it, unset `STRATA_PREDICTOR_BIAS` or launch without it; the stock
ranking path is then used unchanged.

---

## 11. Exact code-change inventory

Core engine commit: `3c4cfd933`

| file | change |
|---|---|
| `engine/include/strata/core/expert_source.hpp` | +6 lines: predictor state members and format comment |
| `engine/src/core/expert_source.cpp` | +90 lines: artifact loading, logit calibration, capture hook |
| `predictor-exp/predictor_bias.bin` | trained artifact, 40,988 bytes |
| `predictor-exp/model.py` | predictor definitions used during experimentation |
| `predictor-exp/train_eval.py` | offline training/evaluation harness |
| `predictor-exp/dataset.py` | `.xf` capture parser |
| `predictor-exp/extract_routers.py` | GGUF router extraction |
| `predictor-exp/export_bias.py` | checkpoint → engine binary export |
| `predictor-exp/make_prompts.py`, `gen_capture.py`, `make_serve_config.py` | prompt and capture generation |
| `predictor-exp/measure_accuracy.py`, `significance.py`, `eval_union.py` | accuracy, significance, union/RRF analyses |
| `predictor-exp/bench_*.py`, result JSON files | end-to-end speed benchmarks |

Later follow-up commit `984fab08e` added the per-horizon-bias and quadratic
variants to the experiment code and recorded merged-data retraining. Those
variants were **not** adopted into the engine artifact.

No CUDA `.cu`/`.cuh` kernel was modified. No change was made to:

- actual expert routing at the target layer;
- expert computation kernels;
- expert-cache admission/eviction policy;
- KV-cache management;
- prefill execution;
- model weights in the GGUF.

---

## 12. Limitations and interpretation

1. **Distribution specificity.** Train/test separation is by source file, but
   both sessions use the same prompt-generation templates and largely code/docs
   continuation text from the same repository. The measured gain is strong for
   that distribution. A different deployment distribution (for example heavy
   mathematics or another language) may have different expert-popularity
   profiles and therefore a smaller gain.

2. **Exploratory test reuse.** The shipped bias checkpoint was selected by
   validation within the train session, not by test score. However, during the
   broader research process the held-out test set was repeatedly inspected to
   compare architectures. The final effect sizes are large and supported by
   bootstrap intervals, but the test set should be regarded as a held-out
   session for the shipped low-capacity model rather than a pristine,
   never-inspected benchmark for every exploratory variant.

3. **Accuracy is not speed.** The offline metric measures ranking quality
   against recorded routing. End-to-end benefit depends on cache state,
   residency filtering, gate state, chosen depth, storage/RAM bandwidth, and
   how much expert compute is overlapped with other work. On the tested
   warm-cache laptop configuration, those factors reduced the speed effect to
   noise level.

4. **Depth in practice.** The engine's normal depth in the warm-cache
   benchmarks was often effectively 1 because the read-ahead gate was closed.
   Horizon 3–4 accuracy therefore does not automatically translate into
   exercised prefetch behavior unless depth/gate configuration actually
   requests those horizons.

5. **Artifact specificity.** `predictor_bias.bin` is tied to:
   - this Qwen4-35B-A3B GSQ-RCO IQ3_XXS checkpoint/revision;
   - its router matrices and routing behavior;
   - the prompt distribution used for fitting.

   A different quant or model revision should be recaptured/recalibrated and
   revalidated before use.

6. **Capture hook scope.** The capture code is an experiment facility. It is
   no-op when `STRATA_CAPTURE_XF` is unset, but upstreaming it would warrant a
   separate review of overhead, file-format stability, and thread-safety
   assumptions. The production predictor path itself is only the artifact
   loader plus the eight-line logit adjustment in `run()`.

---

## 13. Bottom line

The accuracy improvement came from a deliberately small change:

> keep Strata's exact stale-router logits, then apply a learned
> **per-horizon temperature** and a learned **per-target-layer expert prior**.

That calibration is the only part that generalized. Richer input-dependent
corrections, list unions, and rank fusion were tested and rejected on held-out
data. The resulting artifact is 41 KB, has 10,244 learned parameters, is loaded
optionally by `RouterLookahead`, and leaves the model's actual routing and
expert computation untouched.
