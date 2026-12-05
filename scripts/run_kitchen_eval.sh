#!/bin/bash
# Kitchen evaluation: K1, K4, multi-view (K7 sets inside paper_multiview), fusion F1/F7. GPU 3.
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
until grep -q KITCHEN_RENDER_DONE logs/kitchen_render.log && grep -q R3_DONE logs/paper_eval3.log; do sleep 60; done
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf HF_HUB_OFFLINE=1 PYTHONPATH=.:scripts:$W/pydeps:pydeps
PY=~/code/abc-release/.venv/bin/python
$PY scripts/paper_eval.py --exp K1 K4 --root $W/data/paper --out $W/outputs/paper || exit 1
$PY scripts/paper_multiview.py --root $W/data/paper --out $W/outputs/paper || exit 1
$PY scripts/paper_fusion.py --root $W/data/paper --out $W/outputs/paper || exit 1
echo "KITCHEN_EVAL_DONE $(date)"
