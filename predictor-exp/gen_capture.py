#!/usr/bin/env python3
"""Sequentially send prompt requests to a running Strata serve instance (capture runs in-engine
via STRATA_CAPTURE_XF). Usage: gen_capture.py requests_train.jsonl [limit]"""
import json, os, sys, time, urllib.request

BASE = f"http://127.0.0.1:{os.environ.get('STRATA_PORT', '8080')}"
def get(path):
    with urllib.request.urlopen(BASE+path, timeout=30) as r: return json.loads(r.read())
def post(path, body):
    req = urllib.request.Request(BASE+path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r: return json.loads(r.read())

def main():
    path = sys.argv[1]; limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    model = get("/v1/models")["data"][0]["id"]
    reqs = [json.loads(l) for l in open(path)][start:start+limit]
    print(f"model={model} requests={len(reqs)}", flush=True)
    tot = 0
    for i, r in enumerate(reqs):
        t0 = time.time()
        resp = post("/v1/chat/completions", {"model": model, "messages": r["messages"],
                      "max_tokens": r["max_tokens"], "temperature": r["temperature"], "stream": False})
        n = resp.get("usage", {}).get("completion_tokens", 0); tot += n
        print(f"[{i+1}/{len(reqs)}] id={r['id']} src={r['source']} gen={n}tok {time.time()-t0:.1f}s cum={tot}", flush=True)

if __name__ == "__main__": main()
