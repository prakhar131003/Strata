#!/usr/bin/env python3
"""Introspect Unsloth packed GGUF Qwen4: module types, adapter toggle, mask effect, cache mode."""
import torch
from unsloth import FastLanguageModel

DL = "/home/trasadasyu/Downloads"
model, tok = FastLanguageModel.from_pretrained(
    model_name=DL, gguf_file="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    gguf_packed=True, offload_layers=40, max_seq_length=1024)
print("MODEL_CLASS", type(model).__name__, flush=True)
print("CONFIG", type(model.config).__name__, getattr(model.config, "architectures", None), flush=True)
print("MASK_ID fim_pad=", tok.convert_tokens_to_ids("<|fim_pad|>"), "eos=", tok.eos_token_id, flush=True)

model = FastLanguageModel.get_peft_model(
    model, r=16, target_modules=["q_proj","k_proj","v_proj","o_proj","in_proj_qkv","in_proj_z","out_proj"],
    lora_alpha=16, bias="none", use_gradient_checkpointing="unsloth", random_state=3407)

# find a LoRA q_proj module and inspect
found = []
for name, m in model.named_modules():
    if name.endswith("q_proj") and ("lora" in type(m).__name__.lower() or "packed" in type(m).__name__.lower() or "gguf" in type(m).__name__.lower()):
        found.append((name, type(m).__name__, [a for a in dir(m) if "scaling" in a.lower() or "lora" in a.lower()][:8]))
    if len(found) >= 2: break
print("LORA_QPROJ_SAMPLE", found, flush=True)
print("HAS_DISABLE_ADAPTER", hasattr(model, "disable_adapter"), flush=True)

ids = tok("def fib(n):\n    a, b = 0, 1\n    for _ in range(n):", return_tensors="pt")["input_ids"].cuda()
print("IDS", ids.shape, flush=True)
model.eval()
with torch.no_grad():
    base_out = model(input_ids=ids).logits[0, -1]
    # perturb one LoRA B matrix to nonzero, then test toggle
    perturbed = []
    for n_, p in model.named_parameters():
        if "lora_B" in n_:
            p.data.fill_(0.01); perturbed.append(n_)
            if len(perturbed) >= 3: break
    print("PERTURBED", perturbed, flush=True)
    on_out = model(input_ids=ids).logits[0, -1]
    print("ADAPTER_EFFECT maxdiff", (on_out-base_out).abs().max().item(), flush=True)
    try:
        with model.disable_adapter():
            off_out = model(input_ids=ids).logits[0, -1]
        print("DISABLE_ADAPTER maxdiff vs base", (off_out-base_out).abs().max().item(), flush=True)
    except Exception as e:
        print("DISABLE_ADAPTER_FAIL", repr(e)[:300], flush=True)

# bidirectional mask test: full-sequence forward, change a future token, see if earlier logits change
with torch.no_grad():
    ids2 = ids.clone(); ids2[0, -1] = 1000
    # causal mask (default None): last-but-one position logits should NOT change when last token embedding changes...
    # actually logits at position -2 attend to <= -2 only under causal; under bidi mask they change.
    out_a = model(input_ids=ids).logits[0, -2]
    out_b = model(input_ids=ids2).logits[0, -2]
    print("CAUSAL_DEFAULT effect of future token on pos-2 logits:", (out_a-out_b).abs().max().item(), flush=True)
    L = ids.shape[1]
    mask = torch.zeros(1, 1, L, L, device="cuda", dtype=torch.bfloat16)  # fully bidirectional
    out_c = model(input_ids=ids, attention_mask=mask).logits[0, -2]
    out_d = model(input_ids=ids2, attention_mask=mask).logits[0, -2]
    print("BIDI_MASK effect of future token on pos-2 logits:", (out_c-out_d).abs().max().item(), flush=True)
print("INTROSPECT_DONE", flush=True)
