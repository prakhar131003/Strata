#!/usr/bin/env python3
"""Parse STRATA_CAPTURE_XF files (magic XF01) into row-major arrays:
  X    : bf16 memmap [n_rows, 40, 2048]  (router input x_f per layer, per token row)
  ids  : int16 [n_rows, 40, 8]           (true routed experts per layer)
  meta : per-row window step id
Records arrive grouped by decode window (step): one record per layer, rows = window tokens
(1 accepted + MTP drafts in spec windows; every row is a real forward row with true routing).
"""
import struct, sys
import numpy as np

def parse(path):
    out_x, out_ids, out_step = [], [], []
    with open(path, "rb") as f:
        magic = f.read(4); assert magic in (b"XF01", b"XF0\x01"), magic  # C++ wrote 0x01304658 LE
        embd, = struct.unpack("<I", f.read(4))
        cur_step, cur = None, {}
        skipped = [0]
        def flush():
            if cur:
                layers = sorted(cur)
                if layers != list(range(40)):
                    skipped[0] += 1; return
                nt = cur[0][0].shape[0]
                if any(cur[l][0].shape[0] != nt for l in layers):
                    skipped[0] += 1; return
                out_x.append(np.stack([cur[l][0] for l in layers], axis=1))      # [nt,40,D]
                out_ids.append(np.stack([cur[l][1] for l in layers], axis=1))    # [nt,40,K]
                out_step.extend([cur_step]*nt)
        while True:
            hdr = f.read(16)
            if len(hdr) < 16: break
            step, layer, nt, k = struct.unpack("<IIII", hdr)
            xb = f.read(nt*embd*2)
            if len(xb) < nt*embd*2: break          # truncated tail (live capture)
            xraw = np.frombuffer(xb, dtype=np.uint16).astype(np.uint32) << 16
            x = xraw.view(np.float32).reshape(nt, embd)
            ib = f.read(nt*k*4)
            if len(ib) < nt*k*4: break
            ids = np.frombuffer(ib, dtype=np.int32).reshape(nt, k).astype(np.int16)
            if step != cur_step:
                flush(); cur, cur_step = {}, step
            cur[layer] = (x, ids)
        flush()
        print(f"skipped incomplete windows: {skipped[0]}")
    X = np.concatenate(out_x) if out_x else np.zeros((0,40,embd), np.float32)
    I = np.concatenate(out_ids) if out_ids else np.zeros((0,40,8), np.int16)
    return X.astype(np.float16), I, np.array(out_step)

if __name__ == "__main__":
    X, I, S = parse(sys.argv[1])
    tag = sys.argv[2]
    np.save(f"{tag}_X.npy", X); np.save(f"{tag}_ids.npy", I); np.save(f"{tag}_steps.npy", S)
    print(tag, "rows", X.shape, "ids", I.shape, "steps", len(np.unique(S)))
