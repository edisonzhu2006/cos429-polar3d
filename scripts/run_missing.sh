#!/bin/bash
# GenAI: written by GenAI under our direction.
# Re-renders the round-2 captures (new shapes, bunny mesh, tinted/frosted materials) directly
# into /dev/shm/edison_polar3d/data/paper on Palisades (GPU 3), then reruns the evals over them:
# paper_eval E1/E3/E8/E6/E11, paper_multiview, paper_fusion.
# Emits MISSING_RENDER_DONE after rendering and MISSING_DONE at the end.
W=/dev/shm/edison_polar3d
cd ~/code/edison/polar3d
PY=~/code/abc-release/.venv/bin/python
OUT=$W/data/paper
NEW="torus knot ellipsoid fluted gem prism lens mug"
OLD="sphere cube cup cylinder bottle bowl vase flask wineglass"
BUNNY="--mesh data/meshes/bunny.ply"
R="$PY scripts/render_mitsuba.py --size 384 --spp 768 --out $OUT/main"
AZ5="-60 -30 0 30 60"; EL5="10 20 35 50 65"; AZ3="-30 0 30"; EL3="20 35 50"
export CUDA_VISIBLE_DEVICES=3 HF_HOME=$W/hf
# Mitsuba occasionally segfaults mid-run; render_mitsuba.py skips captures that already have
# meta.json, so rerunning the same command resumes where it crashed (up to 5 attempts).
retry() { for i in 1 2 3 4 5; do PYTHONPATH=.:pydeps "$@" && return 0; echo "render crashed (try $i), resuming"; sleep 10; done; return 1; }

retry $R --light softbox --backgrounds dark --shapes $NEW --materials glass --cam-az $AZ5 --cam-el $EL5 || exit 1
retry $R --light softbox --backgrounds dark $BUNNY --materials glass --cam-az $AZ5 --cam-el $EL5 || exit 1
retry $R --light softbox --backgrounds textured --shapes $NEW --materials glass --cam-az $AZ3 --cam-el $EL3 || exit 1
retry $R --light softbox --backgrounds textured $BUNNY --materials glass --cam-az $AZ3 --cam-el $EL3 || exit 1
retry $R --light monitor --shapes $OLD $NEW --materials tinted frosted --cam-az $AZ3 --cam-el $EL3 || exit 1
retry $R --light monitor $BUNNY --materials tinted frosted --cam-az $AZ3 --cam-el $EL3 || exit 1
echo MISSING_RENDER_DONE

# eval stage: weights are already cached in $W/hf
export HF_HUB_OFFLINE=1 PYTHONPATH=.:scripts:$W/pydeps:pydeps
$PY scripts/paper_eval.py --exp E1 E3 E8 E6 E11 --root $OUT --out $W/outputs/paper || exit 1
$PY scripts/paper_multiview.py --root $OUT --out $W/outputs/paper || exit 1
$PY scripts/paper_fusion.py --root $OUT --out $W/outputs/paper || exit 1
echo "MISSING_DONE $(date)"
