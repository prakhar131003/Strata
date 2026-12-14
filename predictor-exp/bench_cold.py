#!/usr/bin/env python3
"""Cold-cache A/B: evict model pages from OS page cache by streaming a 26 GiB unrelated file,
then measure the FIRST requests per arm (storage-bound), gate off + depth 4 for both arms.
Arms: stock-basic predictor (enhancer off) vs enhanced (bias on), two alternating rounds."""
import json, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_ab
from bench_ab import OURS, BIAS
bench_ab.BASE = "http://127.0.0.1:18081"

HERE = os.path.dirname(os.path.abspath(__file__))
FLOOD = os.path.join(HERE, "flood.bin")  # /tmp is a 16G tmpfs here; keep the flood file on /home
TERM = os.path.expanduser("~/.local/share/strata/terminal/0.1.78")
PYBIN = os.path.join(TERM, "python/bin/python3.12")
SIZE = 26 << 30

def ensure_flood():
    if os.path.exists(FLOOD) and os.path.getsize(FLOOD) >= SIZE: return
    print("creating flood file...", flush=True)
    subprocess.run(["dd", "if=/dev/zero", f"of={FLOOD}", "bs=4M", f"count={SIZE//(4<<20)}", "status=none"], check=True)

def evict():
    t0 = time.time(); n = 0
    with open(FLOOD, "rb", buffering=0) as f:
        while True:
            b = f.read(4 << 20)
            if not b: break
            n += len(b)
    cached = [l for l in open("/proc/meminfo") if l.startswith("Cached")]
    print(f"evicted via {n>>30} GiB flood read in {time.time()-t0:.0f}s ({cached[0].strip()})", flush=True)

def write_config(label, predictor):
    src = os.path.expanduser("~/.local/state/strata/launch/qwen4-iq3xxs-128k-nodup.json")
    cfg = json.load(open(src)); cfg["exe"] = OURS
    env = {"STRATA_RAM_KEEP_GIB": "24", "STRATA_IO_PF_GATE": "0", "STRATA_IO_PREFETCH_DEPTH": "4"}
    if predictor: env["STRATA_PREDICTOR_BIAS"] = BIAS
    cfg["env"] = env; cfg["log"] = f"/tmp/opencode/benchcold-{label}.engine.log"
    p = os.path.join(HERE, f"serve-config-cold-{label}.json")
    json.dump(cfg, open(p, "w"), indent=1); return p

def run_cold(label, predictor, prompts):
    cfg = write_config(label, predictor)
    env = dict(os.environ); env.update({"STRATA_RAM_KEEP_GIB": "24", "STRATA_IO_PF_GATE": "0", "STRATA_IO_PREFETCH_DEPTH": "4"})
    if predictor: env["STRATA_PREDICTOR_BIAS"] = BIAS
    logp = f"/tmp/opencode/benchcold-{label}.frontend.log"; lf = open(logp, "wb")
    proc = subprocess.Popen([PYBIN, "-m", "serve.server", "--engine", "strata", "--config", cfg,
                             "--host", "127.0.0.1", "--port", "18081", "--parallel", "1"],
                            cwd=TERM, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            try:
                if bench_ab.get("/health").get("loaded"): break
            except Exception: pass
            time.sleep(5)
        else: raise RuntimeError("server did not come up")
        evict()
        res = []
        for r in prompts:
            x = bench_ab.stream_chat(r["messages"], 256); x["id"] = r["id"]; res.append(x)
            print(f"[{label}] id={r['id']} prefill {x['prefill_tps']:.0f} decode {x['decode_tps']:.1f} tok/s wall {x['wall_s']:.1f}s ct={x['completion_tokens']}", flush=True)
        return res
    finally:
        proc.terminate()
        try: proc.wait(timeout=30)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=10)
        lf.close()

def parse_engine(label):
    out = []
    try: txt = open(f"/tmp/opencode/benchcold-{label}.engine.log").read()
    except OSError: return out
    for m in re.finditer(r"OS read ([\d.]+) MB from storage \((\d+) major faults\).*?decode waited ([\d.]+) ms in (\d+) fetches", txt):
        out.append({"os_read_mb": float(m.group(1)), "major_faults": int(m.group(2)), "wait_ms": float(m.group(3)), "fetches": int(m.group(4))})
    return out

def main():
    ensure_flood()
    reqs = [json.loads(l) for l in open(os.path.join(HERE, "requests_test.jsonl"))]
    prompts = reqs[2:5]
    arms = {}
    for label, pred in [("c-r0-off", False), ("c-r0-on", True), ("c-r1-on", True), ("c-r1-off", False)]:
        arms[label] = run_cold(label, pred, prompts)
        arms[label+"_engine"] = parse_engine(label)
        json.dump(arms, open(os.path.join(HERE, "bench_cold_results.json"), "w"), indent=1, default=str)
    print("\n=== COLD-CACHE RESULTS (first requests after eviction) ===")
    for i in range(3):
        off = [arms[f"c-r{r}-off"][i] for r in (0,1)]; on = [arms[f"c-r{r}-on"][i] for r in (0,1)]
        eo = [arms[f"c-r{r}-off_engine"][i] if i < len(arms[f"c-r{r}-off_engine"]) else None for r in (0,1)]
        en = [arms[f"c-r{r}-on_engine"][i] if i < len(arms[f"c-r{r}-on_engine"]) else None for r in (0,1)]
        def mean(v, k): 
            xs = [x[k] for x in v if x]; return sum(xs)/len(xs) if xs else float("nan")
        print(f"request#{i+1}: decode stock {mean(off,'decode_tps'):.1f} enh {mean(on,'decode_tps'):.1f} | "
              f"prefill stock {mean(off,'prefill_tps'):.0f} enh {mean(on,'prefill_tps'):.0f} | "
              f"OS-read MB stock {mean(eo,'os_read_mb'):.0f} enh {mean(en,'os_read_mb'):.0f} | "
              f"major faults stock {mean(eo,'major_faults'):.0f} enh {mean(en,'major_faults'):.0f} | "
              f"decode-wait ms stock {mean(eo,'wait_ms'):.0f} enh {mean(en,'wait_ms'):.0f}")

if __name__ == "__main__": main()
