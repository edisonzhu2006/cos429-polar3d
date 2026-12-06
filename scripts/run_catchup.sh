#!/bin/bash
# Catch-up after the Dr.Jit CUDA crash: finish missing kitchen + liquid renders (skip existing, retry on
# crash), then re-run every kitchen/liquid evaluation (all resumable: only missing rows are computed).
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
PY=~/code/abc-release/.venv/bin/python
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf
K="$PY scripts/render_mitsuba.py --scene kitchen --kitchen-dir $W/kitchen --out $W/data/paper/kitchen --materials glass --cam-az -40 -20 0 20 40 --cam-el 20 35 --size 384 --spp 768"
retry() { for i in 1 2 3 4 5; do PYTHONPATH=.:pydeps "$@" && return 0; echo "render crashed (try $i), resuming"; sleep 10; done; return 1; }
retry $K --shapes cup wineglass bottle bowl mug vase jar carafe --clutter-seeds 0 1 || exit 1
echo KITCHEN_RENDER_COMPLETE
# liquid renders: the first water job may still be running; wait for it to end, then fill gaps
while pgrep -f "[r]ender_mitsuba.py.*--fill" >/dev/null; do sleep 30; done
retry $K --shapes cup wineglass bottle bowl mug vase jar carafe --clutter-seeds 0 --fill 0.65 --liquid water || exit 1
retry $K --shapes wineglass carafe bottle --clutter-seeds 0 --fill 0.6 --liquid wine || exit 1
grep -q WATER_RENDER_DONE logs/water_render.log || echo WATER_RENDER_DONE >> logs/water_render.log
echo LIQUID_RENDER_COMPLETE
# evaluations: wait for the earlier chains, then fill every gap
until grep -q KITCHEN_EVAL_DONE logs/kitchen_eval.log && grep -q WATER_MODELS_DONE logs/water_models.log; do sleep 60; done
export PYTHONPATH=.:scripts:$W/pydeps_m:$W/pydeps:pydeps
$PY scripts/paper_eval.py --exp K1 K4 W1 --root $W/data/paper --out $W/outputs/paper || exit 1
for m in da2 moge2 vggt; do $PY scripts/paper_eval.py --model $m --exp M2 MW --root $W/data/paper --out $W/outputs/paper || exit 1; done
$PY scripts/paper_multiview.py --root $W/data/paper --out $W/outputs/paper || exit 1
$PY scripts/paper_fusion.py --root $W/data/paper --out $W/outputs/paper || exit 1
echo "CATCHUP_DONE $(date)"
