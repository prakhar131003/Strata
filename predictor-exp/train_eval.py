#!/usr/bin/env python3
"""Train/evaluate sub-256k routing predictors. Baselines: stale-router (Strata today) and
per-layer popularity prior. Metrics per horizon d=1..4: recall@8/16/32 of true top-8."""
import argparse, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Predictor, NL, NE, D

def load(prefix):
    X = np.load(f"{prefix}_X.npy", mmap_mode="r"); I = np.load(f"{prefix}_ids.npy"); S = np.load(f"{prefix}_steps.npy")
    return X, I, S

@torch.no_grad()
def evaluate(model, R, X, I, rows, horizons=(1,2,3,4), device="cuda", bs=8192, max_layers=None):
    """rows: indices into X. Returns dict horizon -> dict with stale/model/prior recall@k."""
    model.eval()
    ks = (8, 16, 32)
    acc = {d: {m: np.zeros(len(ks)) for m in ("stale", "model")} for d in horizons}
    cnt = {d: 0 for d in horizons}
    layers = list(range(NL)) if max_layers is None else list(range(max_layers))
    for d in horizons:
        for l in layers:
            tl = l + d
            if tl >= NL: continue
            for s in range(0, len(rows), bs):
                r = rows[s:s+bs]
                x = torch.as_tensor(np.asarray(X[r, l])).to(device).float()          # [B,2048]
                tgt = torch.as_tensor(I[r, tl]).to(device)                            # [B,8]
                stale = torch.einsum("be,oe->bo", x, R[tl].to(device).float())
                src = torch.full((len(r),), l, dtype=torch.long, device=device)
                hor = torch.full((len(r),), d-1, dtype=torch.long, device=device)
                traj = torch.as_tensor(np.concatenate([I[r, l], I[r, max(0,l-1)]] if l else [I[r, l], I[r, l]], 1)).to(device)
                pred = model(x, src, hor, stale, traj) if model is not None else stale
                for name,lg in (("stale",stale),("model",pred)):
                    top = lg.topk(32, dim=1).indices
                    hit = (top.unsqueeze(2) == tgt.unsqueeze(1)).any(2).float()       # [B,32]
                    rec = hit.cumsum(1)[:, [k-1 for k in ks]] / 8.0
                    acc[d][name] += rec.sum(0).cpu().numpy()
                cnt[d] += len(r)
    out = {}
    for d in horizons:
        out[d] = {m: (acc[d][m]/max(cnt[d],1)).round(4).tolist() for m in acc[d]}
    model.train()
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--variant", default="full")
    ap.add_argument("--proj", type=int, default=80); ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers-per-row", type=int, default=4, help="random (l,d) pairs per row per epoch (each = 1 sample)")
    ap.add_argument("--out", default="")
    ap.add_argument("--init-from", default="", help="load matching params (e.g. bias_tl) from checkpoint")
    ap.add_argument("--freeze-bias", action="store_true")
    ap.add_argument("--wd", type=float, default=1e-4)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = torch.as_tensor(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "routers.npy"))).to(dev)
    Xtr, Itr, Str = load(args.train); Xte, Ite, _ = load(args.test)
    print(f"train rows {Xtr.shape} test rows {Xte.shape} device {dev}", flush=True)
    # validation = last 15% of train steps (by unique step boundary)
    usteps = np.unique(Str); cut = usteps[int(len(usteps)*0.85)]
    tr_rows = np.where(Str < cut)[0]; va_rows = np.where(Str >= cut)[0]
    print(f"train-sub {len(tr_rows)} val {len(va_rows)}", flush=True)
    # popularity prior baseline on val (stale part of eval printed separately below)
    kw = dict(proj=args.proj, hidden=args.hidden)
    if args.variant == "nostale": kw["use_stale"] = False
    if args.variant == "notraj": kw["traj"] = 0
    if args.variant == "biasonly":
        from model import BiasOnly; model = BiasOnly().to(dev); kw = {}
    elif args.variant == "biashor":
        from model import BiasHor; model = BiasHor().to(dev); kw = {}
    elif args.variant == "biasquad":
        from model import BiasQuad; model = BiasQuad().to(dev); kw = {}
    elif args.variant == "trajbias":
        from model import TrajBias; model = TrajBias().to(dev); kw = {}
    elif args.variant == "ssrcbias":
        from model import SsrcBias; model = SsrcBias(use_traj=False).to(dev); model.routers.copy_(R); kw = {}
    elif args.variant == "bothbias":
        from model import SsrcBias; model = SsrcBias(use_traj=True).to(dev); model.routers.copy_(R); kw = {}
    elif args.variant == "basis":
        from model import BasisHeads; model = BasisHeads(proj=64, hidden=64, K=5).to(dev)
        model.routers.copy_(R); kw = {"proj": 64, "hidden": 64, "K": 5}
    else:
        model = Predictor(**kw).to(dev)
    print(f"params {model.nparams()} (budget 256000) {'OK' if model.nparams()<256000 else 'OVER'}", flush=True)
    assert model.nparams() < 256000
    if args.variant == "nostale": pass
    if args.init_from:
        st = torch.load(args.init_from)["state"]
        mine = model.state_dict()
        hit = [k for k in st if k in mine and st[k].shape == mine[k].shape]
        for k in hit: mine[k] = st[k].to(mine[k].dtype)
        model.load_state_dict(mine)
        print(f"init-from {args.init_from}: loaded {hit}", flush=True)
    if args.freeze_bias and hasattr(model, "bias_tl"):
        model.bias_tl.requires_grad_(False); model.stale_scale.requires_grad_(False)
        print("bias_tl/stale_scale frozen", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    rng = np.random.default_rng(0)
    steps_per_epoch = max(1, (len(tr_rows)*args.layers_per_row)//args.bs)
    total = args.epochs*steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total)
    Itr_t = torch.as_tensor(Itr)
    best = -1
    for ep in range(args.epochs):
        t0=time.time(); tot=0.0
        for st in range(steps_per_epoch):
            # one (l,d) per batch: stale logits are a single matmul with R[tl], no per-sample router gather
            r = rng.choice(tr_rows, size=args.bs, replace=True)
            d = int(rng.integers(1, 5)); l = int(rng.integers(0, NL-d)); tl = l + d
            x = torch.as_tensor(np.asarray(Xtr[r, l])).to(dev).float()
            tgt_ids = Itr_t[torch.as_tensor(r).long(), tl].to(dev)
            stale = x @ R[tl].float().t() if model.use_stale else None
            src = torch.full((len(r),), l, dtype=torch.long, device=dev)
            hor = torch.full((len(r),), d-1, dtype=torch.long, device=dev)
            tr1 = Itr[r, max(0, l-1)]; tr2 = Itr[r, l]
            traj = torch.as_tensor(np.concatenate([tr2, tr1],1)).to(dev)
            logits = model(x, src, hor, stale, traj)
            y = torch.zeros_like(logits).scatter_(1, tgt_ids.long(), 1.0)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        ev = evaluate(model, R, Xtr, Itr, va_rows[:4000], device=dev)
        score = np.mean([ev[d]["model"][1] for d in ev])  # mean recall@16
        print(f"epoch {ep} loss {tot/steps_per_epoch:.4f} {time.time()-t0:.0f}s val-recall@16 by d(1..4): "
              + " ".join(f"{ev[d]['model'][1]:.3f}(stale {ev[d]['stale'][1]:.3f})" for d in ev), flush=True)
        if score > best:
            best = score
            if args.out: torch.save({"state": model.state_dict(), "kw": kw, "nparams": model.nparams()}, args.out)
    print("== final test (held-out session) ==")
    ev = evaluate(model, R, Xte, Ite, np.arange(len(Xte)), device=dev)
    for d in ev: print(f"d={d} stale@8/16/32={ev[d]['stale']} model@8/16/32={ev[d]['model']}")
    if args.out:
        ck = torch.load(args.out); model.load_state_dict(ck["state"]); model.to(dev)
        ev = evaluate(model, R, Xte, Ite, np.arange(len(Xte)), device=dev)
        print("== best checkpoint on test ==")
        for d in ev: print(f"d={d} stale@8/16/32={ev[d]['stale']} model@8/16/32={ev[d]['model']}")

if __name__ == "__main__": main()
