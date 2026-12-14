#!/usr/bin/env python3
"""Sub-256k expert-routing predictors for Qwen4-35B-A3B (40 layers x 256 experts, top-8, d=2048).
All architectures share the expensive parts for free: the true routers R (already loaded by
RouterLookahead in the engine) provide stale logits s = R_target @ x_l at zero learned params.
Learned budget is spent on: a shared input projection, small conditioning embeddings
(source layer / horizon / target layer), a tiny MLP trunk, a per-target-layer expert bias
table, and (optionally) a pooled embedding of the token's already-routed experts."""
import torch, torch.nn as nn, torch.nn.functional as F

NL, NE, D, TOPK = 40, 256, 2048, 8

def rmsnorm(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

class Predictor(nn.Module):
    def __init__(self, proj=80, hidden=128, cond=16, traj=16, use_stale=True, router_mode="residual", seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.use_stale, self.router_mode = use_stale, router_mode
        self.proj = nn.Linear(D, proj)                                  # 2048*80
        self.emb_layer = nn.Embedding(NL, cond)                         # source layer (target reuses table)
        self.emb_hor = nn.Embedding(4, 8)
        self.traj_emb = nn.Embedding(NE, traj) if traj else None        # pooled routed-expert history
        tin = proj + cond + 8 + (traj if traj else 0)
        self.trunk1 = nn.Linear(tin, hidden)
        self.film = nn.Linear(cond + 8, 2*hidden)                       # FiLM from (layer, horizon)
        self.trunk2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, NE)
        self.bias_tl = nn.Parameter(torch.zeros(NL, NE))                # per-target-layer expert prior
        self.stale_scale = nn.Parameter(torch.ones(4))                  # per-horizon stale-logit scale
        for p in self.parameters():
            if p.dim() > 1: nn.init.xavier_uniform_(p, generator=g)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def nparams(self): return sum(p.numel() for p in self.parameters())
    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        # x [B,2048] captured router input; src_layer [B]; horizon 0..3 (d=1..4); stale_logits [B,256] or None
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        h = self.proj(rmsnorm(x.float()))
        cond_l = self.emb_layer(src_layer); cond_h = self.emb_hor(horizon)
        parts = [h, cond_l, cond_h]
        if self.traj_emb is not None and traj_ids is not None:
            parts.append(self.traj_emb(traj_ids.long().clamp(0, NE-1)).mean(1))
        z = self.trunk1(torch.cat(parts, -1))
        sc, sh = self.film(torch.cat([cond_l, cond_h], -1)).chunk(2, -1)
        z = F.gelu(z * (1 + sc) + sh)
        z = self.trunk2(F.gelu(z))
        out = self.head(z) + self.bias_tl[tl]
        if self.use_stale and stale_logits is not None:
            a = self.stale_scale[horizon].unsqueeze(-1)
            out = out + a * stale_logits if self.router_mode == "residual" else a * stale_logits + out
        return out

class BiasOnly(nn.Module):
    """logits = scale_d * stale_logits + bias[target_layer, expert]. 10,404 params."""
    use_stale = True
    def __init__(self, **kw):
        super().__init__()
        self.bias_tl = nn.Parameter(torch.zeros(NL, NE))
        self.stale_scale = nn.Parameter(torch.ones(4))
    def nparams(self): return sum(p.numel() for p in self.parameters())
    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        return self.stale_scale[horizon].unsqueeze(-1) * stale_logits + self.bias_tl[tl]

class BasisHeads(nn.Module):
    """Shared features f(x) (64-d proj + current-layer stale logits compressed + routed-id traj
    embedding) -> small trunk -> correction = sum_k c[tl,d,k] * (B_k @ f), B_k basis heads [256,64].
    Plus stale skip and per-target-layer bias. Routers R are a buffer (pre-existing engine
    weights, not counted as predictor parameters) used only to form s_src = R[src] @ x."""
    use_stale = True
    def __init__(self, proj=64, hidden=64, K=5, traj=16, ssrc=24, **kw):
        super().__init__()
        self.proj = nn.Linear(D, proj)
        self.ssrc_proj = nn.Linear(NE, ssrc)
        self.traj_emb = nn.Embedding(NE, traj) if traj else None
        tin = proj + ssrc + (traj if traj else 0)
        self.ln = nn.LayerNorm(tin)
        self.trunk1 = nn.Linear(tin, hidden)
        self.trunk2 = nn.Linear(hidden, hidden)
        self.basis = nn.Parameter(torch.empty(K, NE, hidden))
        self.coeff = nn.Parameter(torch.zeros(NL, 4, K))
        with torch.no_grad():
            self.coeff[:, :, 0] = 1.0
            self.coeff[:, :, 1:] = 0.1
        self.bias_tl = nn.Parameter(torch.zeros(NL, NE))
        self.stale_scale = nn.Parameter(torch.ones(4))
        self.register_buffer("routers", torch.zeros(NL, NE, D, dtype=torch.float16))
        nn.init.xavier_uniform_(self.basis)
    def nparams(self): return sum(p.numel() for p in self.parameters())
    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        xf = rmsnorm(x.float())
        # current-layer stale logits from the (free) router buffer; harness batches are
        # homogeneous in src_layer (one (l,d) per batch), with a per-sample fallback.
        if bool(torch.all(src_layer == src_layer[0])):
            s_src = xf @ self.routers[src_layer[0].long()].float().t()
        else:
            s_src = torch.einsum("be,boe->bo", xf, self.routers[src_layer.long()].float())
        parts = [self.proj(xf), self.ssrc_proj(s_src)]
        if self.traj_emb is not None and traj_ids is not None:
            parts.append(self.traj_emb(traj_ids.long().clamp(0, NE-1)).mean(1))
        z = self.trunk2(F.gelu(self.trunk1(F.gelu(self.ln(torch.cat(parts, -1))))))
        bh = torch.einsum("bh,keh->bke", z, self.basis)                    # [B,K,256]
        c = self.coeff[tl, horizon]                                        # [B,K]
        corr = (bh * c.unsqueeze(-1)).sum(1)
        return self.stale_scale[horizon].unsqueeze(-1) * stale_logits + corr + self.bias_tl[tl]

class BiasHor(nn.Module):
    """Per-(target-layer, horizon) bias + per-(target-layer, horizon) stale scale. 41,120 params."""
    use_stale = True
    def __init__(self, **kw):
        super().__init__()
        self.bias_tld = nn.Parameter(torch.zeros(NL, 4, NE))
        self.scale_tld = nn.Parameter(torch.ones(NL, 4))
    def nparams(self): return sum(p.numel() for p in self.parameters())
    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        return self.scale_tld[tl, horizon].unsqueeze(-1) * stale_logits + self.bias_tld[tl, horizon]

class BiasQuad(nn.Module):
    """scale_d * s + quad_d * s^2 + bias[target]. 10,248 params."""
    use_stale = True
    def __init__(self, **kw):
        super().__init__()
        self.bias_tl = nn.Parameter(torch.zeros(NL, NE))
        self.stale_scale = nn.Parameter(torch.ones(4))
        self.quad = nn.Parameter(torch.zeros(4))
    def nparams(self): return sum(p.numel() for p in self.parameters())
    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        return self.stale_scale[horizon].unsqueeze(-1) * stale_logits + self.quad[horizon].unsqueeze(-1) * stale_logits**2 + self.bias_tl[tl]

class TrajBias(nn.Module):
    """bias-only + co-occurrence correction from already-routed experts (ids at src, src-1 layers)."""
    use_stale = True
    def __init__(self, traj=16, **kw):
        super().__init__()
        self.bias_tl = nn.Parameter(torch.zeros(NL, NE))
        self.stale_scale = nn.Parameter(torch.ones(4))
        self.traj_emb = nn.Embedding(NE, traj)
        self.traj_head = nn.Linear(traj, NE)
        self.traj_scale = nn.Parameter(torch.ones(4))
        nn.init.zeros_(self.traj_head.weight); nn.init.zeros_(self.traj_head.bias)
    def nparams(self): return sum(p.numel() for p in self.parameters())
    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        out = self.stale_scale[horizon].unsqueeze(-1) * stale_logits + self.bias_tl[tl]
        if traj_ids is not None:
            m = self.traj_emb(traj_ids.long().clamp(0, NE-1)).mean(1)
            out = out + self.traj_scale[horizon].unsqueeze(-1) * self.traj_head(m)
        return out

class SsrcBias(nn.Module):
    """bias-only + correction from current-layer router logits s_src=R[src]@x (free via routers),
    compressed 256->16, per-horizon heads [4,256,16]. Optionally + traj term."""
    use_stale = True
    def __init__(self, dim=16, traj=16, use_traj=False, **kw):
        super().__init__()
        self.bias_tl = nn.Parameter(torch.zeros(NL, NE))
        self.stale_scale = nn.Parameter(torch.ones(4))
        self.ssrc_proj = nn.Linear(NE, dim)
        self.ssrc_heads = nn.Parameter(torch.zeros(4, NE, dim))
        self.use_traj = use_traj
        if use_traj:
            self.traj_emb = nn.Embedding(NE, traj)
            self.traj_head = nn.Linear(traj, NE)
            self.traj_scale = nn.Parameter(torch.ones(4))
            nn.init.zeros_(self.traj_head.weight); nn.init.zeros_(self.traj_head.bias)
        self.register_buffer("routers", torch.zeros(NL, NE, D, dtype=torch.float16))
    def nparams(self): return sum(p.numel() for p in self.parameters())
    def forward(self, x, src_layer, horizon, stale_logits, traj_ids=None):
        tl = (src_layer + horizon + 1).clamp(max=NL-1)
        xf = rmsnorm(x.float())
        if bool(torch.all(src_layer == src_layer[0])):
            s_src = xf @ self.routers[src_layer[0].long()].float().t()
        else:
            s_src = torch.einsum("be,boe->bo", xf, self.routers[src_layer.long()].float())
        z = self.ssrc_proj(s_src)
        corr = torch.empty(x.size(0), NE, device=x.device, dtype=torch.float32)
        for hv in horizon.unique():
            m = horizon == hv
            corr[m] = z[m] @ self.ssrc_heads[hv.long()].t()
        out = self.stale_scale[horizon].unsqueeze(-1) * stale_logits + self.bias_tl[tl] + corr
        if self.use_traj and traj_ids is not None:
            m2 = self.traj_emb(traj_ids.long().clamp(0, NE-1)).mean(1)
            out = out + self.traj_scale[horizon].unsqueeze(-1) * self.traj_head(m2)
        return out

def make(variant, **kw):
    if variant == "full":      return Predictor(**kw)
    if variant == "nostale":   return Predictor(use_stale=False, **kw)
    if variant == "notraj":    return Predictor(traj=0, **kw)
    if variant == "small64":   return Predictor(proj=64, **kw)
    raise ValueError(variant)
