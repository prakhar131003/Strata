#!/usr/bin/env python3
"""Build chat prompts for capture generation from local corpora (code/docs/prose in this repo
plus terminal quant_quality prompts). Split train/test by source-file hash (no file leakage)."""
import glob, hashlib, json, os, random, re
ROOT = "/home/trasadasyu/Desktop/Strata-src"
rng = random.Random(7)

def chunks(text, n, size=1600):
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) < size: return []
    starts = list(range(0, len(text)-size, size//2))
    rng.shuffle(starts)
    return [text[s:s+size] for s in starts[:n]]

prompts = []
files = (glob.glob(ROOT+"/engine/src/**/*.cpp", recursive=True) + glob.glob(ROOT+"/engine/src/**/*.hpp", recursive=True)
         + glob.glob(ROOT+"/engine/include/**/*.hpp", recursive=True) + glob.glob(ROOT+"/terminal/**/*.py", recursive=True)
         + glob.glob(ROOT+"/docs/*.md"))[:4000]
rng.shuffle(files)
for path in files:
    try: text = open(path, errors="ignore").read()
    except OSError: continue
    for c in chunks(text, 1):
        kind = "code" if path.endswith((".cpp", ".hpp", ".py")) else "docs"
        prompts.append({"source": os.path.relpath(path, ROOT), "kind": kind, "chunk": c})
print("chunk prompts", len(prompts))

tasks = [
 "Write a Python function that parses durations like '1h30m' and returns total seconds, with doctests.",
 "Explain how a hash table with open addressing handles deletions, with a small C++ example.",
 "Write a short design note: caching expert weights for a mixture-of-experts model on a 6 GiB GPU.",
 "Debug this logic: a ring buffer loses items when producer and consumer run at the same speed. Explain and fix in Rust-like pseudocode.",
 "Summarize the trade-offs between mmap and pread for reading large model files, in five bullet points.",
 "Write a haiku about a scheduler waiting for tokens, then explain each image in one line.",
 "Translate to French and German: 'The cache warmed while the layer computed.'",
 "Draft a commit message for a change that adds router-lookahead prefetching to an inference engine.",
 "Write unit tests (pytest) for a token-bucket rate limiter.",
 "Explain backpropagation through a mixture-of-experts gating network to an undergraduate.",
 "Write a SQL query: for each user, the day of their most recent login, excluding test accounts.",
 "Describe how you would bisect a performance regression with interleaved A/B runs.",
]
for t in tasks:
    prompts.append({"source": "synthetic", "kind": "task", "chunk": None, "prompt": t})
for name in ("agent", "code", "docs", "english", "multilingual"):
    p = f"{ROOT}/terminal/data/quant_quality/v1/{name}.txt"
    if os.path.exists(p):
        prompts.append({"source": f"quant_quality/{name}.txt", "kind": "task", "prompt": open(p).read()[:3000]})

def session_of(src): return "test" if int(hashlib.md5(src.encode()).hexdigest(), 16) % 10 >= 7 else "train"
out = {"train": [], "test": []}
for i, p in enumerate(prompts):
    if p["kind"] == "task":
        user = p["prompt"]
    else:
        head = "Continue the following file exactly where it stops. Output only the continuation, no preamble:\n\n"
        user = head + "```\n" + p["chunk"] + "\n```"
    rec = {"id": i, "source": p["source"], "kind": p["kind"],
           "messages": [{"role": "user", "content": user}], "max_tokens": 192, "temperature": 0.8}
    out[session_of(p["source"])].append(rec)
for k, v in out.items():
    with open(f"{ROOT}/predictor-exp/requests_{k}.jsonl", "w") as f:
        for r in v: f.write(json.dumps(r) + "\n")
    print(k, len(v))
