#!/bin/bash
# GenAI: written by GenAI under our direction.
# Liquid renders + cross-model (Depth Anything V2, MoGe-2, VGGT) evals on Palisades
# (GPU 3, workdir /dev/shm/edison_polar3d). $W/pydeps_m holds the extra model dependencies.
#   background: water then wine kitchen renders -> logs/water_render.log, ending with WATER_RENDER_DONE
#   foreground: M1/M3 for da2+moge2; after KITCHEN_RENDER_DONE (logs/kitchen_render.log) M2;
#               after WATER_RENDER_DONE, MW for all three models; after KITCHEN_EVAL_DONE
#               (logs/kitchen_eval.log), the W1 liquid eval.
# Emits WATER_MODELS_DONE (awaited by run_catchup.sh in logs/water_models.log).
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
PY=~/code/abc-release/.venv/bin/python
R="$PY scripts/render_mitsuba.py --scene kitchen --kitchen-dir $W/kitchen --out $W/data/paper/kitchen --materials glass --clutter-seeds 0 --cam-az -40 -20 0 20 40 --cam-el 20 35 --size 384 --spp 768"
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf
# liquid renders run in the background while the M1/M3 model evals proceed in the foreground
( PYTHONPATH=.:pydeps $R --shapes cup wineglass bottle bowl mug vase jar carafe --fill 0.65 --liquid water &&
  PYTHONPATH=.:pydeps $R --shapes wineglass carafe bottle --fill 0.6 --liquid wine &&
  echo WATER_RENDER_DONE ) > logs/water_render.log 2>&1 &
export PYTHONPATH=.:scripts:$W/pydeps_m:$W/pydeps:pydeps
for m in da2 moge2; do $PY scripts/paper_eval.py --model $m --exp M1 M3 --root $W/data/paper --out $W/outputs/paper || exit 1; done
until grep -q KITCHEN_RENDER_DONE logs/kitchen_render.log; do sleep 60; done
for m in da2 moge2; do $PY scripts/paper_eval.py --model $m --exp M2 --root $W/data/paper --out $W/outputs/paper || exit 1; done
until grep -q WATER_RENDER_DONE logs/water_render.log; do sleep 60; done
for m in da2 moge2 vggt; do $PY scripts/paper_eval.py --model $m --exp MW --root $W/data/paper --out $W/outputs/paper || exit 1; done
until grep -q KITCHEN_EVAL_DONE logs/kitchen_eval.log; do sleep 60; done
$PY scripts/paper_eval.py --exp W1 --root $W/data/paper --out $W/outputs/paper || exit 1
echo "WATER_MODELS_DONE $(date)"
