#!/bin/bash
# Wrapper: bind-mount locally-extracted Python 3.14 headers (Triton compile needs Python.h,
# not installed on this system), then run the SoloSpec trainer in the venv.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec unshare -rm bash -c '
mount --bind "'"$HERE"'/rpm/x64/usr/include/python3.14" /usr/include/python3.14
cd "'"$HERE"'"
exec .venv/bin/python -u solo_train.py "$@"
' _ "$@"
