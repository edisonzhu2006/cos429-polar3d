#!/bin/bash
# GenAI: written by GenAI under our direction.
# Round-1 paper renders on Palisades (GPU 3) of the original nine shapes, written under
# the repo's data/paper (not /dev/shm):
#   main  glass under monitor + dark softbox (5x5 views); black/twin under monitor (3x3 views);
#         glass in front of a textured background (3x3 views)
#   ior1.33, ior1.7  IOR sweep on a five-shape subset
# set -x echoes each command into the log. Emits PAPER_RENDER_DONE.
cd ~/code/edison/polar3d
export CUDA_VISIBLE_DEVICES=3 PYTHONPATH=.:pydeps
PY=~/code/abc-release/.venv/bin/python
ALL="sphere cube cup cylinder bottle bowl vase flask wineglass"
R="$PY scripts/render_mitsuba.py --size 384 --spp 768"
AZ5="-60 -30 0 30 60"; EL5="10 20 35 50 65"; AZ3="-30 0 30"; EL3="20 35 50"
set -x
$R --out data/paper/main --light monitor  --shapes $ALL --materials glass --cam-az $AZ5 --cam-el $EL5
$R --out data/paper/main --light softbox --backgrounds dark --shapes $ALL --materials glass --cam-az $AZ5 --cam-el $EL5
$R --out data/paper/main --light monitor --shapes $ALL --materials black twin --cam-az $AZ3 --cam-el $EL3
for ior in 1.33 1.7; do
  $R --out data/paper/ior$ior --light monitor --ior $ior --shapes sphere cup bottle vase wineglass --materials glass --cam-az $AZ3 --cam-el $EL3
done
$R --out data/paper/main --light softbox --backgrounds textured --shapes $ALL --materials glass --cam-az $AZ3 --cam-el $EL3
echo PAPER_RENDER_DONE
