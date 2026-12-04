#!/bin/bash
# Round 2 renders: 9 new objects (8 procedural + Stanford bunny) and 2 new glass types.
# Writes straight to /dev/shm (Palisades home disk is nearly full). GPU 3 only.
cd ~/code/edison/polar3d
export CUDA_VISIBLE_DEVICES=3 PYTHONPATH=.:pydeps
PY=~/code/abc-release/.venv/bin/python
OUT=/dev/shm/edison_polar3d/data/paper
NEW="torus knot ellipsoid fluted gem prism lens mug"
OLD="sphere cube cup cylinder bottle bowl vase flask wineglass"
R="$PY scripts/render_mitsuba.py --size 384 --spp 768"
AZ5="-60 -30 0 30 60"; EL5="10 20 35 50 65"; AZ3="-30 0 30"; EL3="20 35 50"
set -x
# E10: new shapes, same grid as E1 (+ textured backdrop like E6)
for L in monitor softbox; do
  $R --out $OUT/main --light $L --backgrounds dark --shapes $NEW --materials glass --cam-az $AZ5 --cam-el $EL5
  $R --out $OUT/main --light $L --backgrounds dark --mesh data/meshes/bunny.ply --materials glass --cam-az $AZ5 --cam-el $EL5
done
$R --out $OUT/main --light softbox --backgrounds textured --shapes $NEW --materials glass --cam-az $AZ3 --cam-el $EL3
$R --out $OUT/main --light softbox --backgrounds textured --mesh data/meshes/bunny.ply --materials glass --cam-az $AZ3 --cam-el $EL3
# E11: tinted + frosted glass, all 18 objects
$R --out $OUT/main --light monitor --shapes $OLD $NEW --materials tinted frosted --cam-az $AZ3 --cam-el $EL3
$R --out $OUT/main --light monitor --mesh data/meshes/bunny.ply --materials tinted frosted --cam-az $AZ3 --cam-el $EL3
echo PAPER_RENDER2_DONE
