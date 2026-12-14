#!/usr/bin/env python3
"""Steady-state step timing: load GSQ GGUF in Unsloth, LoRA r16 attn+GDN, 3 steps @256 tokens."""
import os, time
from unsloth import FastLanguageModel
import torch
DL = "/home/trasadasyu/Downloads"
t0 = time.time()
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=DL, gguf_file="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    gguf_packed=True, offload_layers="auto", max_seq_length=1024)
print(f"LOAD {time.time()-t0:.0f}s", flush=True)
model = FastLanguageModel.get_peft_model(
    model, r=16, target_modules=["q_proj","k_proj","v_proj","o_proj","in_proj_qkv","in_proj_z","out_proj"],
    lora_alpha=16, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=3407)
print(f"PEFT trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M", flush=True)
model.train()
text = ("def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
        "The Fibonacci sequence appears in many natural systems, from pinecone spirals to "
        "branching patterns in trees. Dynamic programming avoids recomputing overlapping "
        "subproblems by storing previously computed values in a table. ") * 4
ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)["input_ids"].cuda()
print("tokens", ids.shape, flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
for i in range(3):
    t0 = time.time()
    out = model(input_ids=ids, labels=ids)
    out.loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"STEP{i} loss={out.loss.item():.4f} {time.time()-t0:.1f}s peakVRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
