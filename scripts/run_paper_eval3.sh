#!/bin/bash
# GenAI: written by GenAI under our direction.
# Round-3 evaluation on Palisades (GPU 3, workdir /dev/shm/edison_polar3d), run alongside
# run_paper_renders2.sh: re-evaluates every 60 s on whatever captures exist so far, until
# PAPER_RENDER2_DONE appears in logs/paper_render2.log; then does the final multi-view and F7
# fusion runs. Emits R3_DONE (awaited by run_kitchen_eval.sh in logs/paper_eval3.log).
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf HF_HUB_OFFLINE=1 PYTHONPATH=.:scripts:$W/pydeps:pydeps
PY=~/code/abc-release/.venv/bin/python
while true; do
  # read the sentinel before evaluating, so the last pass is guaranteed to see every render
  fin=0; grep -q PAPER_RENDER2_DONE logs/paper_render2.log && fin=1
  $PY scripts/paper_eval.py --exp E1 E3 E8 E6 E11 E4 E9 --root $W/data/paper --out $W/outputs/paper || exit 1
  $PY scripts/paper_fusion.py --only F1 --root $W/data/paper --out $W/outputs/paper || exit 1
  [ $fin = 1 ] && break
  sleep 60
done
$PY scripts/paper_multiview.py --root $W/data/paper --out $W/outputs/paper || exit 1
$PY scripts/paper_fusion.py --only F7 --root $W/data/paper --out $W/outputs/paper || exit 1
echo "R3_DONE $(date)"
