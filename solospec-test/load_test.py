#!/usr/bin/env python3
"""Load test: Unsloth GGUF training on the local GSQ-RCO IQ3_XXS shards, CPU/RAM offload,
LoRA on attention+GDN, one manual optimizer step. Prints stage markers + timing + VRAM."""
import os, sys, time, traceback
os.environ.setdefault("UNSLOTH_ENABLE_LOGGING", "1")
from unsloth import FastLanguageModel
import torch

DL = "/home/trasadasyu/Downloads"
SHARD1 = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]

def try_load(label, **kw):
    print(f"--- try {label}: {kw}", flush=True)
    t0 = time.time()
    model, tokenizer = FastLanguageModel.from_pretrained(**kw)
    print(f"LOAD_OK {label} in {time.time()-t0:.0f}s", flush=True)
    return model, tokenizer

model = tokenizer = None
errors = []
for label, kw in [
    ("local-dir+gguf_file", dict(model_name=DL, gguf_file=SHARD1, gguf_packed=True,
                                 offload_layers="auto", max_seq_length=1024)),
    ("direct-file-path", dict(model_name=os.path.join(DL, SHARD1), gguf_packed=True,
                              offload_layers="auto", max_seq_length=1024)),
]:
    try:
        model, tokenizer = try_load(label, **kw); break
    except Exception as e:
        errors.append((label, repr(e)[:400])); traceback.print_exc()

if model is None:
    print("LOAD_FAILED_ALL", errors, flush=True); sys.exit(1)

t0 = time.time()
model = FastLanguageModel.get_peft_model(
    model, r=16, target_modules=TARGETS, lora_alpha=16, lora_dropout=0,
    bias="none", use_gradient_checkpointing="unsloth", random_state=3407)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all = sum(p.numel() for p in model.parameters())
print(f"PEFT_OK in {time.time()-t0:.0f}s trainable={n_train/1e6:.1f}M total={n_all/1e6:.1f}M", flush=True)

model.train()
text = "Write a Python function to compute Fibonacci numbers iteratively, with a short explanation."
enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
ids = enc["input_ids"].cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
t0 = time.time()
out = model(input_ids=ids, labels=ids)
loss = out.loss
loss.backward()
opt.step(); opt.zero_grad(set_to_none=True)
torch.cuda.synchronize()
print(f"STEP_OK loss={loss.item():.4f} in {time.time()-t0:.1f}s peakVRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB tokens={ids.shape}", flush=True)
