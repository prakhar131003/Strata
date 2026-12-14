#!/usr/bin/env python3
"""SoloSpec-style online on-policy LoRA trainer adapted to Unsloth packed GGUF Qwen4 (GSQ-RCO IQ3_XXS).

Adapted from NVIDIA SoloSpec's trainer (MIT, solospec_train/train.py + loss.py structure):
draft 32-token block (LoRA on, bidirectional in block) -> verify (LoRA off, causal) ->
expected-length + CE loss on accepted prefix + first disagreement -> commit + prediction carry.
Differences for this hardware/model: full-sequence forwards instead of persistent KV caches
(no cache surgery; GDN recurrent state always recomputed consistently), single GPU, slots
processed sequentially with gradient accumulation, and resumable checkpoints (adapter +
optimizer + slot token lists + carry) so training survives shell/machine shutdowns between
sessions. Checkpoint every --save_every steps (atomic rename); SIGTERM also saves.

Run (headers bind-mount wrapper included):  ./run_solo_train.sh --total-steps 300 ...
Resume:  ./run_solo_train.sh --resume runs/<run>/step_N ...
"""
import argparse, json, math, os, random, signal, sys, time
import torch, torch.nn.functional as F

# --- losses copied/adapted from NVIDIA SoloSpec (MIT), solospec_train/loss.py ---
def el_loss(draft_logits, verify_logits, active):
    rows = active.nonzero(as_tuple=True)
    log_q = F.log_softmax(draft_logits[rows].float(), dim=-1)
    log_p = F.log_softmax(verify_logits[rows].float().detach(), dim=-1)
    accept = torch.logsumexp(torch.minimum(log_q, log_p), dim=-1).exp().clamp(0.0, 1.0)
    a = torch.ones(active.shape, dtype=accept.dtype, device=accept.device).index_put(rows, accept)
    expected_len = (torch.cumprod(a, dim=1) * active).sum(1)
    n = active.sum(1); has = n > 0
    return (1.0 - expected_len[has] / n[has]).sum() / has.sum().clamp_min(1)

def ce_loss(draft_logits, targets, active, decay):
    rows = active.nonzero(as_tuple=True)
    w = torch.exp(-decay * rows[1].float())
    ce = F.cross_entropy(draft_logits[rows].float(), targets[rows], reduction="none")
    return (ce * w).sum() / w.sum().clamp_min(1e-9)

# --- config / args ---
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", default="prompts.jsonl")
    p.add_argument("--output-dir", default="runs/solo1")
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--block-len", type=int, default=16)
    p.add_argument("--carry-topk", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=300)
    p.add_argument("--run-steps", type=int, default=None, help="stop after this many steps this launch (default: to total)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-prompt-len", type=int, default=768)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--think-prob", type=float, default=0.5)
    p.add_argument("--el-weight", type=float, default=2.7)
    p.add_argument("--ce-weight", type=float, default=0.3)
    p.add_argument("--ce-decay", type=float, default=0.043)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=16341)
    p.add_argument("--resume", default=None, help="checkpoint dir step_N to resume from")
    p.add_argument("--smoke", action="store_true", help="tiny config: rank16 slots1 block8 total3")
    return p.parse_args()

ARGS = parse_args()
if ARGS.smoke:
    ARGS.rank, ARGS.slots, ARGS.block_len, ARGS.total_steps, ARGS.max_new_tokens = 16, 1, 8, 3, 64
    ARGS.output_dir = ARGS.output_dir + "-smoke"
DEVICE = "cuda"
DL = "/home/trasadasyu/Downloads"
SHARD = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]

# --- prompts ---
class PromptStream:
    def __init__(self, path, tokenizer, max_len, think_prob, seed):
        self.rows = [json.loads(l) for l in open(path) if l.strip()]
        self.tok, self.max_len, self.think_prob = tokenizer, max_len, think_prob
        self.rng = random.Random(seed)
    def render(self, messages, thinking):
        try:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)
    def next(self):
        while True:
            row = self.rng.choice(self.rows)
            msgs = list(row["messages"])
            if msgs and msgs[-1].get("role") == "assistant": msgs = msgs[:-1]
            ids = self.render(msgs, self.rng.random() < self.think_prob)
            if 8 <= len(ids) <= self.max_len: return ids

# --- slot state: committed tokens (incl. pending as last), generated count, carry ---
class Slot:
    __slots__ = ("tokens", "generated", "finished", "carry_ids", "carry_probs")
    def __init__(self, mask_id, topk, block):
        self.tokens = []; self.generated = 0; self.finished = True
        self.carry_ids = torch.full((block, topk), mask_id, dtype=torch.long)
        self.carry_probs = torch.zeros(block, topk); self.carry_probs[:, 0] = 1.0

def load_everything():
    from unsloth import FastLanguageModel
    from peft import PeftModel
    model, tok = FastLanguageModel.from_pretrained(
        model_name=DL, gguf_file=SHARD, gguf_packed=True, offload_layers=40, max_seq_length=2048)
    if ARGS.resume:
        model = PeftModel.from_pretrained(model, ARGS.resume, is_trainable=True)
        # Packed/offloaded reload can leave some LoRA params on the meta device; materialize
        # them on CUDA and load checkpoint values explicitly (else backward sees meta grads).
        from safetensors.torch import load_file
        sd_path = os.path.join(ARGS.resume, "adapter_model.safetensors")
        sd = load_file(sd_path) if os.path.exists(sd_path) else {}
        n_meta = 0
        for n_, p in list(model.named_parameters()):
            if p.is_meta:
                n_meta += 1
                src = sd.get(n_)
                data = (src.to("cuda", torch.float32) if src is not None
                        else torch.zeros(p.shape, device="cuda", dtype=torch.float32))
                parent = model.get_submodule(".".join(n_.split(".")[:-1])) if "." in n_ else model
                setattr(parent, n_.split(".")[-1], torch.nn.Parameter(data))
        if n_meta: print(f"[solo] materialized {n_meta} meta LoRA params from checkpoint", flush=True)
    else:
        model = FastLanguageModel.get_peft_model(
            model, r=ARGS.rank, target_modules=TARGETS, lora_alpha=2 * ARGS.rank,
            lora_dropout=0.0, bias="none", use_gradient_checkpointing="unsloth", random_state=ARGS.seed)
    lora = [p for p in model.parameters() if p.requires_grad]
    for p in lora: p.data = p.data.float()
    return model, tok, lora

def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(ARGS.seed)
    model, tok, lora_params = load_everything()
    model.train()
    mask_id = tok.convert_tokens_to_ids("<|fim_pad|>")
    eos_id = tok.eos_token_id
    print(f"[solo] trainable {sum(p.numel() for p in lora_params)/1e6:.1f}M "
          f"rank={ARGS.rank} slots={ARGS.slots} block={ARGS.block_len} mask={mask_id} eos={eos_id}", flush=True)

    start_step = 0
    stream = PromptStream(ARGS.prompts, tok, ARGS.max_prompt_len, ARGS.think_prob, ARGS.seed + 1)
    slots = [Slot(mask_id, ARGS.carry_topk, ARGS.block_len) for _ in range(ARGS.slots)]

    def refill(slot):
        prompt = stream.next()
        with torch.no_grad(), model.disable_adapter():
            ids = torch.tensor([prompt], device=DEVICE)
            nxt = model(input_ids=ids, use_cache=False).logits[0, -1].argmax()
        slot.tokens = list(prompt) + [int(nxt)]
        slot.generated = 0; slot.finished = False
        slot.carry_ids.fill_(mask_id); slot.carry_probs.zero_(); slot.carry_probs[:, 0] = 1.0

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(lora_params, lr=ARGS.lr, weight_decay=ARGS.weight_decay)
        print("[solo] optimizer: AdamW8bit", flush=True)
    except Exception as e:
        print(f"[solo] AdamW8bit unavailable ({e!r}); using AdamW", flush=True)
        opt = torch.optim.AdamW(lora_params, lr=ARGS.lr, weight_decay=ARGS.weight_decay, fused=True)
    if ARGS.resume:
        st = torch.load(os.path.join(ARGS.resume, "trainer_state.pt"), map_location=DEVICE)
        opt.load_state_dict(st["optimizer"]); start_step = int(st["step"])
        for slot, saved in zip(slots, st["slots"]):
            slot.tokens = list(saved["tokens"]); slot.generated = int(saved["generated"])
            slot.finished = bool(saved["finished"])
            slot.carry_ids = saved["carry_ids"].clone(); slot.carry_probs = saved["carry_probs"].clone()
        stream.rng = random.Random(ARGS.seed + 1 + 1_000_000 * start_step)
        print(f"[solo] resumed from {ARGS.resume} at step {start_step}", flush=True)

    os.makedirs(ARGS.output_dir, exist_ok=True)
    state = {"want_save": False}
    def save_checkpoint(step):
        path = os.path.join(ARGS.output_dir, f"step_{step}")
        tmp = path + ".tmp"
        model.save_pretrained(tmp)
        torch.save({"step": step, "optimizer": opt.state_dict(),
                    "slots": [{"tokens": s.tokens, "generated": s.generated, "finished": s.finished,
                               "carry_ids": s.carry_ids.cpu(), "carry_probs": s.carry_probs.cpu()} for s in slots]},
                   os.path.join(tmp, "trainer_state.pt"))
        if os.path.exists(path):
            import shutil; shutil.rmtree(path)
        os.rename(tmp, path)
        for old in os.listdir(ARGS.output_dir):  # keep only newest trainer_state (adapter + slot state still needed)
            if old.startswith("step_") and old != f"step_{step}":
                p = os.path.join(ARGS.output_dir, old, "trainer_state.pt")
                if os.path.exists(p): os.remove(p)
        print(f"[solo] checkpoint step_{step} -> {path}", flush=True)

    def handler(signum, frame): state["want_save"] = True
    signal.signal(signal.SIGTERM, handler); signal.signal(signal.SIGINT, handler)

    embed = model.get_input_embeddings()
    block = ARGS.block_len
    last_step = ARGS.total_steps if ARGS.run_steps is None else min(ARGS.total_steps, start_step + ARGS.run_steps)
    step = start_step
    window_t0 = time.time()
    while step < last_step:
        step += 1
        tot_el = tot_ce = tot_acc = tot_tok = 0.0
        for slot in slots:
            if slot.finished: refill(slot)
            prefix = slot.tokens[:-1]; pending = slot.tokens[-1]
            P = len(prefix)
            carry_ids = slot.carry_ids.to(DEVICE)
            # Draft inputs as hard tokens (top-1 of carry per position, pending at row 0): the packed
            # GGUF offload wrapper only handles the input_ids device path, not soft inputs_embeds.
            block_ids = carry_ids[:, 0].clone(); block_ids[0] = pending
            draft_ids = torch.tensor([prefix + block_ids.tolist()], device=DEVICE)
            L = P + block
            # draft mask: prefix rows causal; block rows see everything
            mask = torch.full((1, 1, L, L), float("-inf"), device=DEVICE, dtype=torch.bfloat16)
            qi = torch.arange(L, device=DEVICE)
            causal = qi.unsqueeze(1) >= qi.unsqueeze(0)
            mask[0, 0, :P, :] = torch.where(causal[:P], torch.zeros((), device=DEVICE, dtype=torch.bfloat16), mask[0, 0, :P])
            mask[0, 0, P:, :] = 0.0
            pos = qi.unsqueeze(0)
            draft_logits_full = model(input_ids=draft_ids, attention_mask=mask, position_ids=pos, use_cache=False).logits
            draft_block = draft_logits_full[0, P:P+block].clone()  # row j = diffusion output at block position j
            # rows: block position j (0-based from pending) uses draft row for that position; row0 output unused for proposal
            draft_block[:, mask_id] = -1e4
            proposal = draft_block.detach().argmax(-1)
            proposal[0] = pending
            # verify (adapter off, causal, full sequence = prefix-excl-pending + proposal)
            with torch.no_grad(), model.disable_adapter():
                vseq = torch.tensor([prefix + proposal.tolist()], device=DEVICE)
                vlog_full = model(input_ids=vseq, use_cache=False).logits[0]
            verify_block = vlog_full[P-1:P-1+block]          # row j predicts token after proposal[j]
            greedy = verify_block.argmax(-1)                  # greedy[j] = verifier token for position j+1
            if block > 1:
                n_accept = int((proposal[1:] == greedy[:-1]).int().cumprod(0).sum().item())
            else:
                n_accept = 0
            bonus = int(greedy[n_accept].item()) if n_accept < block else int(greedy[-1].item())
            # boundaries (adapted from SoloSpec block_boundaries)
            remaining = max(ARGS.max_new_tokens - slot.generated, 0)
            positions = torch.arange(block, device=DEVICE)
            first_eos = int(torch.where(proposal == eos_id, positions, block).min().item())
            verified = 1 + n_accept
            kept = min(verified, first_eos, remaining)
            active = (positions > 0) & (positions <= kept) & (positions < remaining)
            finished = (kept < verified) or (kept == remaining) or (bonus == eos_id)
            # teacher aligned to block positions: teacher[j] = verifier distribution predicting position j
            teacher = torch.zeros_like(draft_block)
            teacher[1:] = verify_block[:-1]
            if block > 1: teacher[0] = vlog_full[P-2] if P >= 2 else verify_block[0]
            elif P >= 2: teacher[0] = vlog_full[P-2]
            targets = teacher.argmax(-1)
            if bool(active.any()):
                el = el_loss(draft_block.unsqueeze(0), teacher.unsqueeze(0), active.unsqueeze(0))
                ce = ce_loss(draft_block.unsqueeze(0), targets.unsqueeze(0), active.unsqueeze(0), ARGS.ce_decay)
                ((ARGS.el_weight * el + ARGS.ce_weight * ce) / ARGS.slots).backward()
                tot_el += el.item(); tot_ce += ce.item()
            # commit tokens: pending + accepted proposal[1:kept] (+ bonus as new pending unless finished/eos)
            committed = [pending] + proposal[1:kept].tolist()
            if committed and committed[-1] == eos_id: committed = committed[:-1]
            slot.tokens = prefix + committed
            slot.generated += len(committed)
            if finished or bonus == eos_id:
                slot.finished = True
            else:
                slot.tokens = slot.tokens + [bonus]
            # carry (adapted from SoloSpec carry()): verifier top-k shifted by kept
            with torch.no_grad():
                probs = torch.softmax(verify_block.float(), dim=-1)
                tp, ti = probs.topk(ARGS.carry_topk, dim=-1)
                tp = tp * (ti != mask_id); tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-9)
                nid = torch.full((block, ARGS.carry_topk), mask_id, dtype=torch.long)
                npr = torch.zeros(block, ARGS.carry_topk)
                for mpos in range(1, block):
                    r = kept + mpos - 1
                    if r <= block - 2:
                        nid[mpos] = ti[r]; npr[mpos] = tp[r]
                    else:
                        npr[mpos, 0] = 1.0
                nid[0] = mask_id; npr[0] = 0.0; nid[0, 0] = bonus; npr[0, 0] = 1.0
                slot.carry_ids = nid.cpu(); slot.carry_probs = npr.cpu()
            tot_acc += kept; tot_tok += kept
        grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        lr = ARGS.lr * 0.5 * (1.0 + math.cos(math.pi * step / ARGS.total_steps))
        if torch.isfinite(grad_norm):
            for g in opt.param_groups: g["lr"] = lr
            opt.step()
        opt.zero_grad(set_to_none=True)
        dt = time.time() - window_t0; window_t0 = time.time()
        print(f"step {step} | el {tot_el/max(ARGS.slots,1):.4f} ce {tot_ce/max(ARGS.slots,1):.4f} "
              f"| accept/block {tot_acc/max(ARGS.slots,1):.2f} | lr {lr:.2e} gnorm {float(grad_norm):.2f} "
              f"| {dt:.1f}s | mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
        with open(os.path.join(ARGS.output_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "el": tot_el/ARGS.slots, "ce": tot_ce/ARGS.slots,
                                  "accept_len": tot_acc/ARGS.slots, "lr": lr, "s_per_step": dt}) + "\n")
        if step % ARGS.save_every == 0 or step == last_step or state["want_save"]:
            save_checkpoint(step); state["want_save"] = False
        if state["want_save"]:
            print("[solo] shutdown requested after checkpoint; exiting", flush=True); break
    print(f"[solo] done at step {step}", flush=True)

if __name__ == "__main__":
    main()
