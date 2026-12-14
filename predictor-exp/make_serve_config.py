#!/usr/bin/env python3
"""Copy the installed arena launch-state config, point exe at our patched build, set capture env.
Usage: make_serve_config.py <capture.xf> <out.json>"""
import json, os, sys
src = os.path.expanduser("~/.local/state/strata/launch/qwen4-iq3xxs-128k-6gb.json")
cfg = json.load(open(src))
cfg["exe"] = "/home/trasadasyu/Desktop/Strata-src/engine/build-capture/strata"
cfg["env"] = {"STRATA_CAPTURE_XF": sys.argv[1]}
cfg.pop("log", None)
json.dump(cfg, open(sys.argv[2], "w"), indent=1)
print("wrote", sys.argv[2], "exe:", cfg["exe"], "env:", cfg["env"])
