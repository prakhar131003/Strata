#!/usr/bin/env python3
"""Export a BiasOnly checkpoint (best_bias.pt) to predictor_bias.bin for the engine:
magic 'PB01' u32le, n_layers u32, n_expert u32, scale[4] f32, bias[40][256] f32."""
import struct, sys
import torch
ck = torch.load(sys.argv[1], map_location="cpu")
st = ck["state"]
bias = st["bias_tl"].float().numpy(); scales = st["stale_scale"].float().numpy()
assert bias.shape == (40, 256) and scales.shape == (4,), (bias.shape, scales.shape)
with open(sys.argv[2], "wb") as f:
    f.write(struct.pack("<III", 0x31304250, 40, 256))
    f.write(scales.tobytes()); f.write(bias.tobytes())
print("wrote", sys.argv[2], "scales", scales.tolist())
