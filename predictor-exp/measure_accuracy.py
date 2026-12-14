#!/usr/bin/env python3
"""Prediction accuracy, stock basic predictor vs bias-enhanced, horizons 1..4.
Full held-out test set (capture_test session, prompts never trained on). CPU only."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import BiasOnly, NL, NE
torch.set_num_threads(8)
HERE = os.path.dirname(os.path.abspath(__file__))
R = torch.as_tensor(np.load(os.path.join(HERE, "routers.npy"))).float()
X = np.load(os.path.join(HERE, "test_X.npy"), mmap_mode="r"); I = np.load(os.path.join(HERE, "test_ids.npy"))
ck = torch.load(os.path.join(HERE, "best_bias.pt"), map_location="cpu")
bias = ck["state"]["bias_tl"].float(); scales = ck["state"]["stale_scale"].float()
print(f"test rows {len(X)}  bias scales {scales.tolist()}")
KS = (8, 10, 16, 32)
for d in (1, 2, 3, 4):
    agg = {"stale": np.zeros(len(KS)), "enhanced": np.zeros(len(KS))}; cnt = 0
    for l in range(NL - d):
        tl = l + d
        for s in range(0, len(X), 2000):
            x = torch.as_tensor(np.asarray(X[s:s+2000, l])).float()
            tgt = torch.as_tensor(I[s:s+2000, tl]).long()
            stale = x @ R[tl].t()
            enh = scales[d-1] * stale + bias[tl].unsqueeze(0)
            for name, lg in (("stale", stale), ("enhanced", enh)):
                top = lg.topk(32, dim=1).indices
                hit = (top.unsqueeze(2) == tgt.unsqueeze(1)).any(2).float()
                agg[name] += hit.cumsum(1)[:, [k-1 for k in KS]].sum(0).numpy() / 8.0
            cnt += len(x)
    st = (agg["stale"]/cnt*100).round(1); en = (agg["enhanced"]/cnt*100).round(1)
    print(f"d={d}  @8  stock {st[0]:.1f}%  enh {en[0]:.1f}% ({en[0]-st[0]:+.1f})"
          f" | @10 stock {st[1]:.1f}% enh {en[1]:.1f}% ({en[1]-st[1]:+.1f})"
          f" | @16 stock {st[2]:.1f}% enh {en[2]:.1f}% ({en[2]-st[2]:+.1f})"
          f" | @32 stock {st[3]:.1f}% enh {en[3]:.1f}% ({en[3]-st[3]:+.1f})", flush=True)
