#!/usr/bin/env python3
"""List-space supplement evaluation on held-out test rows (CPU, subset):
per horizon, recall@8/16/32 for stale and each checkpointed model solo, plus
union(stale_topk, model_topk) recall at equal max-budget, and RRF fusion."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import BiasOnly, BasisHeads, SsrcBias, Predictor, NL, NE
torch.set_num_threads(4)

HERE = os.path.dirname(os.path.abspath(__file__))
R = torch.as_tensor(np.load(os.path.join(HERE, "routers.npy"))).float()
X = np.load(os.path.join(HERE, "test_X.npy"), mmap_mode="r"); I = np.load(os.path.join(HERE, "test_ids.npy"))
rng = np.random.default_rng(1)
ROWS = np.sort(rng.choice(len(X), 2000, replace=False))

def load_model(name):
    if name == "bias": m = BiasOnly(); p = "best_bias.pt"
    elif name == "ssrc": m = SsrcBias(use_traj=False); p = "best_ssrcbias.pt"
    elif name == "basis": m = BasisHeads(proj=64, hidden=64, K=5); p = "best_basis.pt"
    elif name == "full": m = Predictor(); p = "best_full.pt"
    else: raise ValueError(name)
    ck = torch.load(os.path.join(HERE, p), map_location="cpu")
    m.load_state_dict(ck["state"]); m.eval()
    if hasattr(m, "routers"): m.routers.copy_(R.half())
    return m

def recall_at(top_idx, tgt, k):
    t = top_idx[:, :k]
    return (t.unsqueeze(2) == tgt.unsqueeze(1)).any(2).float().sum(1).mean().item() / 8.0

@torch.no_grad()
def eval_model(m, name):
    res = {d: {} for d in (1,2,3,4)}
    for d in (1,2,3,4):
        agg = {}
        def add(key, val): agg[key] = agg.get(key, 0.0) + val
        cnt = 0
        for l in range(NL - d):
            tl = l + d
            for s in range(0, len(ROWS), 1000):
                r = ROWS[s:s+1000]
                x = torch.as_tensor(np.asarray(X[r, l])).float()
                tgt = torch.as_tensor(I[r, tl]).long()
                stale = x @ R[tl].t()
                src = torch.full((len(r),), l, dtype=torch.long); hor = torch.full((len(r),), d-1, dtype=torch.long)
                traj = torch.as_tensor(np.concatenate([I[r, l], I[r, max(0,l-1)]], 1))
                pred = stale if m is None else m(x, src, hor, stale, traj)
                st32 = stale.topk(32, dim=1).indices; mo32 = pred.topk(32, dim=1).indices
                if m is None:
                    add("stale@16", recall_at(st32, tgt, 16)); add("stale@32", recall_at(st32, tgt, 32))
                else:
                    add("model@16", recall_at(mo32, tgt, 16)); add("model@32", recall_at(mo32, tgt, 32))
                    # union stale16 + model16 (budget <=32), union stale8+model8 (<=16)
                    for (a, b, key) in ((16,16,"union16+16"), (8,8,"union8+8"), (16,0,"stale16x")):
                        if b == 0: continue
                        u = torch.cat([st32[:, :a], mo32[:, :b]], 1)
                        # distinct-aware recall: count unique hits (union list has dupes; recall counts experts found in set)
                        hit = (u.unsqueeze(2) == tgt.unsqueeze(1)).any(2).any(0) if False else None
                        found = (tgt.unsqueeze(1) == u.unsqueeze(2)).any(1)  # [B,8] each true expert present?
                        add(key, found.float().mean().item())
                        if key == "union16+16":
                            add("union_distinct", torch.tensor([len(set(row)) for row in u.tolist()], dtype=torch.float).mean().item())
                    # RRF fusion of stale/model top32 rankings
                    def rrf(a, b, k=60.0):
                        sa = torch.zeros(len(r), NE); sb = torch.zeros(len(r), NE)
                        ranks = torch.arange(1, 33).float()
                        w = (1.0/(k+ranks)).unsqueeze(0).expand_as(a)
                        sa.scatter_(1, a, w); sb.scatter_(1, b, w)
                        return (sa+sb).topk(32, dim=1).indices
                    f = rrf(st32, mo32)
                    add("rrf@16", recall_at(f, tgt, 16)); add("rrf@32", recall_at(f, tgt, 32))
                cnt += 1
        res[d] = {k: round(v/cnt, 4) for k, v in agg.items()}
    print(f"== {name} ==")
    for d in (1,2,3,4): print(f" d={d} {res[d]}")
    return res

eval_model(None, "stale (reference)")
for nm in ("bias", "ssrc", "basis", "full"):
    eval_model(load_model(nm), nm)
