#!/bin/bash
# GenAI: written by GenAI under our direction.
# Catch-up chain on Palisades (GPU 3, workdir /dev/shm/edison_polar3d): finishes the kitchen
# and liquid renders, waits for the parallel eval jobs, then reruns the kitchen/liquid evals.
#   1. kitchen renders (2 clutter seeds), then water + wine renders
#   2. waits for KITCHEN_EVAL_DONE (logs/kitchen_eval.log) and WATER_MODELS_DONE (logs/water_models.log)
#   3. paper_eval K1/K4/W1, cross-model M2/MW, paper_multiview, paper_fusion
# Emits KITCHEN_RENDER_COMPLETE, LIQUID_RENDER_COMPLETE, CATCHUP_DONE on stdout; also appends
# WATER_RENDER_DONE to logs/water_render.log so run_water_and_models.sh's wait can proceed.
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
PY=~/code/abc-release/.venv/bin/python
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf
K="$PY scripts/render_mitsuba.py --scene kitchen --kitchen-dir $W/kitchen --out $W/data/paper/kitchen --materials glass --cam-az -40 -20 0 20 40 --cam-el 20 35 --size 384 --spp 768"
# Mitsuba occasionally segfaults mid-run; render_mitsuba.py skips captures that already have
# meta.json, so rerunning the same command resumes where it crashed (up to 5 attempts).
retry() { for i in 1 2 3 4 5; do PYTHONPATH=.:pydeps "$@" && return 0; echo "render crashed (try $i), resuming"; sleep 10; done; return 1; }
retry $K --shapes cup wineglass bottle bowl mug vase jar carafe --clutter-seeds 0 1 || exit 1
echo KITCHEN_RENDER_COMPLETE
# wait for any liquid render already running (from run_water_and_models.sh) to exit, to avoid duplicating it;
# the [r] trick stops pgrep from matching this line's own command
while pgrep -f "[r]ender_mitsuba.py.*--fill" >/dev/null; do sleep 30; done
retry $K --shapes cup wineglass bottle bowl mug vase jar carafe --clutter-seeds 0 --fill 0.65 --liquid water || exit 1
retry $K --shapes wineglass carafe bottle --clutter-seeds 0 --fill 0.6 --liquid wine || exit 1
# unblock run_water_and_models.sh, whose MW stage waits on this sentinel
grep -q WATER_RENDER_DONE logs/water_render.log || echo WATER_RENDER_DONE >> logs/water_render.log
echo LIQUID_RENDER_COMPLETE
until grep -q KITCHEN_EVAL_DONE logs/kitchen_eval.log && grep -q WATER_MODELS_DONE logs/water_models.log; do sleep 60; done
# eval stage: scripts/ on the path for cross-script imports, pydeps_m for the DA2/MoGe deps
export PYTHONPATH=.:scripts:$W/pydeps_m:$W/pydeps:pydeps
$PY scripts/paper_eval.py --exp K1 K4 W1 --root $W/data/paper --out $W/outputs/paper || exit 1
for m in da2 moge2 vggt; do $PY scripts/paper_eval.py --model $m --exp M2 MW --root $W/data/paper --out $W/outputs/paper || exit 1; done
$PY scripts/paper_multiview.py --root $W/data/paper --out $W/outputs/paper || exit 1
$PY scripts/paper_fusion.py --root $W/data/paper --out $W/outputs/paper || exit 1
echo "CATCHUP_DONE $(date)"
