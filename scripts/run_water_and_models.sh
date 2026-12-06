#!/bin/bash
# Liquids + cross-model experiments. GPU 3, everything in /dev/shm.
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
PY=~/code/abc-release/.venv/bin/python
R="$PY scripts/render_mitsuba.py --scene kitchen --kitchen-dir $W/kitchen --out $W/data/paper/kitchen --materials glass --clutter-seeds 0 --cam-az -40 -20 0 20 40 --cam-el 20 35 --size 384 --spp 768"
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf
# 1. renders (background): water in all 8 vessels, wine in 3
( PYTHONPATH=.:pydeps $R --shapes cup wineglass bottle bowl mug vase jar carafe --fill 0.65 --liquid water &&
  PYTHONPATH=.:pydeps $R --shapes wineglass carafe bottle --fill 0.6 --liquid wine &&
  echo WATER_RENDER_DONE ) > logs/water_render.log 2>&1 &
# 2. cross-model on data that already exists, then kitchens, then liquids
export PYTHONPATH=.:scripts:$W/pydeps_m:$W/pydeps:pydeps
for m in da2 moge2; do $PY scripts/paper_eval.py --model $m --exp M1 M3 --root $W/data/paper --out $W/outputs/paper || exit 1; done
until grep -q KITCHEN_RENDER_DONE logs/kitchen_render.log; do sleep 60; done
for m in da2 moge2; do $PY scripts/paper_eval.py --model $m --exp M2 --root $W/data/paper --out $W/outputs/paper || exit 1; done
until grep -q WATER_RENDER_DONE logs/water_render.log; do sleep 60; done
for m in da2 moge2 vggt; do $PY scripts/paper_eval.py --model $m --exp MW --root $W/data/paper --out $W/outputs/paper || exit 1; done
# 3. VGGT liquids with all controls, after the kitchen VGGT jobs (same results file)
until grep -q KITCHEN_EVAL_DONE logs/kitchen_eval.log; do sleep 60; done
$PY scripts/paper_eval.py --exp W1 --root $W/data/paper --out $W/outputs/paper || exit 1
echo "WATER_MODELS_DONE $(date)"
