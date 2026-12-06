#!/bin/bash
# GenAI: written by GenAI under our direction.
# Runs the glass_tracks.py stages on Palisades (GPU 3, workdir /dev/shm/edison_polar3d):
# VGGT point tracking for the rgb / int_aolp_hsv / hsv_tint encodings, the refraction trace
# (glass only), then analysis + figures into $W/glass_tracks. HF_HUB_OFFLINE=1 uses the cached weights in $W/hf.
# set -e: any stage failure aborts. Emits GLASS_TRACKS_DONE on stdout when finished.
set -e
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf HF_HUB_OFFLINE=1 PYTHONPATH=.:scripts:$W/pydeps:pydeps
PY=~/code/abc-release/.venv/bin/python
OUT=$W/glass_tracks
$PY scripts/glass_tracks.py --root $W/data/paper --out $OUT --inputs rgb,int_aolp_hsv,hsv_tint --stage vggt
$PY scripts/glass_tracks.py --root $W/data/paper --out $OUT --inputs rgb,int_aolp_hsv,hsv_tint --materials glass --stage trace
$PY scripts/glass_tracks.py --root $W/data/paper --out $OUT --stage analyze,figs
echo "GLASS_TRACKS_DONE $(date)"
