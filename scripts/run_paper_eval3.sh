#!/bin/bash
# Round 3: all experiments over the 18-object set + fusion (F1, F7). GPU 3, data in /dev/shm.
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf HF_HUB_OFFLINE=1 PYTHONPATH=.:scripts:$W/pydeps:pydeps
PY=~/code/abc-release/.venv/bin/python
while true; do
  fin=0; grep -q PAPER_RENDER2_DONE logs/paper_render2.log && fin=1
  $PY scripts/paper_eval.py --exp E1 E3 E8 E6 E11 E4 E9 --root $W/data/paper --out $W/outputs/paper || exit 1
  $PY scripts/paper_fusion.py --only F1 --root $W/data/paper --out $W/outputs/paper || exit 1
  [ $fin = 1 ] && break
  sleep 60
done
$PY scripts/paper_multiview.py --root $W/data/paper --out $W/outputs/paper || exit 1
$PY scripts/paper_fusion.py --only F7 --root $W/data/paper --out $W/outputs/paper || exit 1
echo "R3_DONE $(date)"
