#!/usr/bin/env python3
"""Quick short-context A/B: stock basic predictor vs enhanced predictor vs installed stock engine."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_ab import run_arm, STOCK_INSTALLED, OURS

qs = [
 "Write a small Python function that reverses a string. Output only the code.",
 "Explain in two sentences what a hash table is.",
 "Translate 'good morning' into French, German and Spanish.",
 "List the first 10 prime numbers, comma separated.",
]
prompts = [{"id": 100+i, "messages": [{"role": "user", "content": q}]} for i, q in enumerate(qs)]
warmup = [{"id": 99, "messages": [{"role": "user", "content": "Say hello in one word."}]}]

arms = {}
for label, pred, exe in [("q-off(stock-basic)", False, OURS), ("q-on(enhanced)", True, OURS),
                         ("q-installed-stock", False, STOCK_INSTALLED)]:
    res, m0, m1 = run_arm(label, pred, prompts, warmup, exe=exe)
    arms[label] = res
    print(f"-- {label} done", flush=True)

print("\n=== SHORT-CONTEXT RESULTS ===")
for x in arms["q-off(stock-basic)"]:
    o = arms["q-on(enhanced)"][x["id"]-100]; i = arms["q-installed-stock"][x["id"]-100]
    print(f"id={x['id']} decode stock-basic {x['decode_tps']:.1f} enhanced {o['decode_tps']:.1f} "
          f"({(o['decode_tps']/x['decode_tps']-1)*100:+.1f}%) installed {i['decode_tps']:.1f} | "
          f"prefill stock {x['prefill_tps']:.0f} enhanced {o['prefill_tps']:.0f} | identical={o['out_sha']==x['out_sha']}")
def mean(key, label): 
    v = [x[key] for x in arms[label]]; return sum(v)/len(v)
for key in ("decode_tps", "prefill_tps"):
    off, on, ins = mean(key, "q-off(stock-basic)"), mean(key, "q-on(enhanced)"), mean(key, "q-installed-stock")
    print(f"{key}: stock-basic {off:.1f}  enhanced {on:.1f} ({(on/off-1)*100:+.1f}%)  installed-stock {ins:.1f}  (enhanced vs installed {(on/ins-1)*100:+.1f}%)")
