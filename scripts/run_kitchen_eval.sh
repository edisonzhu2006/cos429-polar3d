#!/bin/bash
# GenAI: written by GenAI under our direction.
# Kitchen-scene evaluation on Palisades (GPU 3, workdir /dev/shm/edison_polar3d).
# Waits for KITCHEN_RENDER_DONE (logs/kitchen_render.log) and R3_DONE (logs/paper_eval3.log, from
# run_paper_eval3.sh) so it never shares the GPU with those jobs, then runs paper_eval K1/K4,
# paper_multiview and paper_fusion. Emits KITCHEN_EVAL_DONE (awaited by run_water_and_models.sh
# and run_catchup.sh, which expect it in logs/kitchen_eval.log).
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
until grep -q KITCHEN_RENDER_DONE logs/kitchen_render.log && grep -q R3_DONE logs/paper_eval3.log; do sleep 60; done
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf HF_HUB_OFFLINE=1 PYTHONPATH=.:scripts:$W/pydeps:pydeps
PY=~/code/abc-release/.venv/bin/python
$PY scripts/paper_eval.py --exp K1 K4 --root $W/data/paper --out $W/outputs/paper || exit 1
$PY scripts/paper_multiview.py --root $W/data/paper --out $W/outputs/paper || exit 1
$PY scripts/paper_fusion.py --root $W/data/paper --out $W/outputs/paper || exit 1
echo "KITCHEN_EVAL_DONE $(date)"
