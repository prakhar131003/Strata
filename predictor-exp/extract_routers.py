#!/usr/bin/env python3
"""Extract blk.{0..39}.ffn_gate_inp.weight (BF16, [2048,256] GGUF dims) from the prepared
trunk GGUF into routers.npy [40,256,2048] float16. Minimal GGUF v3 reader, header only reads
plus the 40 router tensors (~84 MB)."""
import struct, sys
import numpy as np

GGUF = "/home/trasadasyu/Desktop/Strata/data/models/qwen4-35b-a3b/prepared/GSQ-RCO-IQ3_XXS/trunk40-GSQ-RCO-IQ3_XXS.gguf"
OUT = "/home/trasadasyu/Desktop/Strata-src/predictor-exp/routers.npy"
NL, NE, D = 40, 256, 2048

TYPE_SIZE = {0:4,1:2,2:2,6:4,7:1,12:8,13:4,30:2}  # incl F32,F16,BF16=30
def main():
    f = open(GGUF, "rb")
    magic = f.read(4); assert magic == b"GGUF", magic
    ver, = struct.unpack("<I", f.read(4)); assert ver in (2,3), ver
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
    def rdstr():
        n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode()
    def rdval(t):
        if t == 9:
            et, = struct.unpack("<I", f.read(4)); ln, = struct.unpack("<Q", f.read(8))
            return [rdval(et) for _ in range(ln)]
        if t == 8: return rdstr()
        fmt = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<B",10:"<Q",11:"<q",12:"<d"}[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    align = 32
    for _ in range(n_kv):
        k = rdstr(); t, = struct.unpack("<I", f.read(4)); v = rdval(t)
        if k == "general.alignment": align = int(v)
    tensors = {}
    for _ in range(n_tensors):
        name = rdstr()
        nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<"+"Q"*nd, f.read(8*nd))
        typ, = struct.unpack("<I", f.read(4))
        off, = struct.unpack("<Q", f.read(8))
        tensors[name] = (dims, typ, off)
    pos = f.tell()
    data_start = (pos + align - 1) // align * align
    print(f"alignment={align} data_start={data_start} tensors={n_tensors}")
    R = np.zeros((NL, NE, D), dtype=np.float16)
    for l in range(NL):
        name = f"blk.{l}.ffn_gate_inp.weight"
        dims, typ, off = tensors[name]
        assert dims == (D, NE) and typ in (30, 0), (name, dims, typ)  # BF16, or F32 in the prepared trunk
        f.seek(data_start + off)
        if typ == 30:
            raw = np.frombuffer(f.read(NE*D*2), dtype=np.uint16).reshape(NE, D).astype(np.uint32) << 16
            R[l] = raw.view(np.float32).astype(np.float16)
        else:
            R[l] = np.frombuffer(f.read(NE*D*4), dtype=np.float32).reshape(NE, D).astype(np.float16)
    np.save(OUT, R)
    print("saved", OUT, R.shape, "norms[:4]=", np.linalg.norm(R[:4].astype(np.float32), axis=(1,2)))
main()
