#!/usr/bin/env python3
"""Paired significance of enhanced vs stock accuracy, clustered bootstrap.
Clusters = blocks of 50 consecutive decode steps (~one prompt's worth of windows:
test session had 40 requests / 3755 steps). Resamples clusters with replacement."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import NL
torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__))
R = torch.as_tensor(np.load(os.path.join(HERE, "routers.npy"))).float()
X = np.load(os.path.join(HERE, "test_X.npy"), mmap_mode="r"); I = np.load(os.path.join(HERE, "test_ids.npy")); S = np.load(os.path.join(HERE, "test_steps.npy"))
ck = torch.load(os.path.join(HERE, "best_bias.pt"), map_location="cpu")
bias = ck["state"]["bias_tl"].float(); scales = ck["state"]["stale_scale"].float()
KS = (16, 32)
# per-row hit counts per horizon (summed over source layers), for stock and enhanced
hits = {d: np.zeros((len(X), len(KS))) for d in (1,2,3,4)}
hits_e = {d: np.zeros((len(X), len(KS))) for d in (1,2,3,4)}
with torch.no_grad():
    for d in (1,2,3,4):
        for l in range(NL - d):
            tl = l + d
            for s in range(0, len(X), 2000):
                x = torch.as_tensor(np.asarray(X[s:s+2000, l])).float()
                tgt = torch.as_tensor(I[s:s+2000, tl]).long()
                stale = x @ R[tl].t(); enh = scales[d-1]*stale + bias[tl].unsqueeze(0)
                for arr, lg in ((hits[d], stale), (hits_e[d], enh)):
                    top = lg.topk(32, dim=1).indices
                    h = (top.unsqueeze(2) == tgt.unsqueeze(1)).any(2).float()
                    arr[s:s+2000] += h.cumsum(1)[:, [k-1 for k in KS]].numpy()
        print(f"d={d} computed", flush=True)
nlayers = {d: NL-d for d in (1,2,3,4)}
rng = np.random.default_rng(0)
blocks = np.unique(S // 50); block_rows = {b: np.where((S//50) == b)[0] for b in blocks}
print(f"{len(blocks)} step-blocks (clusters), {len(X)} rows")
B = 2000
for d in (1,2,3,4):
    for ki, k in enumerate(KS):
        delta_row = (hits_e[d][:,ki] - hits[d][:,ki]) / (8*nlayers[d])   # per-row recall delta
        obs = delta_row.mean()
        # naive paired SE (rows independent) for reference
        se_naive = delta_row.std(ddof=1)/np.sqrt(len(delta_row))
        boot = []
        for _ in range(B):
            pick = rng.choice(blocks, size=len(blocks), replace=True)
            idx = np.concatenate([block_rows[b] for b in pick])
            boot.append(delta_row[idx].mean())
        boot = np.array(boot); lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"d={d} @{k}: delta {obs*100:+.2f} pts | naive 95% CI [{(obs-1.96*se_naive)*100:+.2f}, {(obs+1.96*se_naive)*100:+.2f}]"
              f" | cluster-bootstrap 95% CI [{lo*100:+.2f}, {hi*100:+.2f}]  p≈{np.mean(boot<=0):.4f}")
np.savez(os.path.join(HERE,"significance_hits.npz"), **{f"stock{d}":hits[d] for d in hits}, **{f"enh{d}":hits_e[d] for d in hits_e})
