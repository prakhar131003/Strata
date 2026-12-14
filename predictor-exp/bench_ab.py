#!/usr/bin/env python3
"""A/B: patched engine, predictor OFF vs ON (mmap/nodup mode), alternating rounds.
Greedy, fixed prompts. Measures prefill tok/s, decode tok/s, output identity, /metrics file MB."""
import hashlib, json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TERM = os.path.expanduser("~/.local/share/strata/terminal/0.1.78")
PY = os.path.join(TERM, "python/bin/python3.12")
BASE = "http://127.0.0.1:18081"
BIAS = os.path.join(HERE, "predictor_bias.bin")

def get(path, timeout=30):
    with urllib.request.urlopen(BASE+path, timeout=timeout) as r: return json.loads(r.read())

def stream_chat(messages, max_tokens):
    body = {"model": "qwen4-35b-a3b-gsq-rco-iq3_xxs", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE+"/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; text = ""; usage = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode(errors="ignore").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            try: obj = json.loads(d)
            except ValueError: continue
            if obj.get("usage"): usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if t_first is None: t_first = time.time()
                    text += piece
    t_end = time.time()
    pt = usage.get("prompt_tokens", 0); ct = usage.get("completion_tokens", 0)
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": (t_first-t0) if t_first else t_end-t0,
            "gen_s": (t_end-t_first) if t_first else t_end-t0, "wall_s": t_end-t0,
            "prefill_tps": pt/((t_first-t0) if t_first else t_end-t0),
            "decode_tps": max(ct-1,1)/max((t_end-t_first),1e-9) if t_first else 0,
            "out_sha": hashlib.sha256(text.encode()).hexdigest()[:12]}

OURS = "/home/trasadasyu/Desktop/Strata-src/engine/build-capture/strata"
STOCK_INSTALLED = os.path.expanduser("~/.local/share/strata/components/shapes/q4_lite/engine/0.1.77-linux-x86_64-cuda-cuda13/strata")

def write_config(label, predictor, exe=OURS):
    src = os.path.expanduser("~/.local/state/strata/launch/qwen4-iq3xxs-128k-nodup.json")
    cfg = json.load(open(src))
    cfg["exe"] = exe
    env = {"STRATA_RAM_KEEP_GIB": "24"}
    if predictor: env["STRATA_PREDICTOR_BIAS"] = BIAS
    cfg["env"] = env
    cfg["log"] = f"/tmp/opencode/bench-{label}.engine.log"
    p = os.path.join(HERE, f"serve-config-bench-{label}.json")
    json.dump(cfg, open(p, "w"), indent=1)
    return p

def run_arm(label, predictor, prompts, warmup, exe=OURS):
    cfg = write_config(label, predictor, exe)
    env = dict(os.environ); env["STRATA_RAM_KEEP_GIB"] = "24"
    if predictor: env["STRATA_PREDICTOR_BIAS"] = BIAS
    logp = f"/tmp/opencode/bench-{label}.frontend.log"
    lf = open(logp, "wb")
    proc = subprocess.Popen([PY, "-m", "serve.server", "--engine", "strata", "--config", cfg,
                             "--host", "127.0.0.1", "--port", "18081", "--parallel", "1"],
                            cwd=TERM, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            try:
                if get("/health").get("loaded"): break
            except Exception: pass
            time.sleep(5)
        else: raise RuntimeError(f"{label}: server did not come up")
        m0 = get("/metrics")
        for r in warmup:
            stream_chat(r["messages"], 64)
        res = []
        for r in prompts:
            x = stream_chat(r["messages"], 256); x["id"] = r["id"]; res.append(x)
            print(f"[{label}] id={r['id']} prefill {x['prefill_tps']:.0f} tok/s decode {x['decode_tps']:.1f} tok/s sha={x['out_sha']}", flush=True)
        m1 = get("/metrics")
        return res, m0, m1
    finally:
        proc.terminate()
        try: proc.wait(timeout=30)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=10)
        lf.close()

def main():
    reqs = [json.loads(l) for l in open(os.path.join(HERE, "requests_test.jsonl"))]
    warmup, prompts = reqs[:2], reqs[2:12]
    # arms: OFF = stock basic predictor (stale-router lookahead, no enhancer) in our build;
    # ON = same + learned bias enhancer; INSTALLED = your shipped stock engine binary as-is.
    rounds = [(False, True), (True, False)]
    allres = {}
    for ri, arms in enumerate(rounds):
        for pred in arms:
            label = f"r{ri}-{'on' if pred else 'off'}"
            res, m0, m1 = run_arm(label, pred, prompts, warmup)
            allres[label] = {"res": res, "metrics_before": m0, "metrics_after": m1}
            json.dump(allres, open(os.path.join(HERE, "bench_ab_results.json"), "w"), indent=1, default=str)
    res, m0, m1 = run_arm("installed-stock", False, prompts, warmup, exe=STOCK_INSTALLED)
    allres["installed-stock"] = {"res": res, "metrics_before": m0, "metrics_after": m1}
    json.dump(allres, open(os.path.join(HERE, "bench_ab_results.json"), "w"), indent=1, default=str)
    # paired comparison per prompt: decode tok/s ON vs OFF (avg over rounds)
    print("\n=== paired per-prompt (mean of 2 rounds each) ===")
    by = {}
    for label, v in allres.items():
        if label == "installed-stock": continue
        on = label.endswith("on")
        for x in v["res"]: by.setdefault(x["id"], {True: [], False: []})[on].append(x)
    inst = {x["id"]: x for x in allres["installed-stock"]["res"]} if "installed-stock" in allres else {}
    dp, pp, same = [], [], 0
    for pid, d in sorted(by.items()):
        on = np_mean([x["decode_tps"] for x in d[True]]); off = np_mean([x["decode_tps"] for x in d[False]])
        onp = np_mean([x["prefill_tps"] for x in d[True]]); offp = np_mean([x["prefill_tps"] for x in d[False]])
        ident = d[True][0]["out_sha"] == d[False][0]["out_sha"]
        same += ident
        dp.append(on/off-1); pp.append(onp/offp-1)
        print(f"id={pid} decode OFF {off:.1f} ON {on:.1f} ({(on/off-1)*100:+.1f}%) prefill OFF {offp:.0f} ON {onp:.0f} ({(onp/offp-1)*100:+.1f}%) identical={ident}")
    print(f"MEAN decode delta ON-vs-stockbasic {(sum(dp)/len(dp))*100:+.2f}%  prefill delta {(sum(pp)/len(pp))*100:+.2f}%  identical outputs {same}/{len(by)}")
    if inst:
        dd = []
        for pid, d in sorted(by.items()):
            on = np_mean([x["decode_tps"] for x in d[True]]); ins = inst[pid]["decode_tps"]
            dd.append(on/ins-1)
            print(f"id={pid} decode INSTALLED-stock {ins:.1f} ON(enhanced) {on:.1f} ({(on/ins-1)*100:+.1f}%)")
        print(f"MEAN decode delta ON-vs-installed-stock {(sum(dd)/len(dd))*100:+.2f}%")

def np_mean(a): return sum(a)/len(a)

if __name__ == "__main__": main()
