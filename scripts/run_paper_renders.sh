#!/bin/bash
# Paper renders (polar3d). GPU 3 only. Outputs under ~/code/edison/polar3d/data/paper, pulled to the Mac and deleted as they finish.
cd ~/code/edison/polar3d
export CUDA_VISIBLE_DEVICES=3 PYTHONPATH=.:pydeps
PY=~/code/abc-release/.venv/bin/python
ALL="sphere cube cup cylinder bottle bowl vase flask wineglass"
R="$PY scripts/render_mitsuba.py --size 384 --spp 768"
AZ5="-60 -30 0 30 60"; EL5="10 20 35 50 65"; AZ3="-30 0 30"; EL3="20 35 50"
set -x
# E1 main grid: glass, 9 shapes x 25 views x 2 lights
$R --out data/paper/main --light monitor  --shapes $ALL --materials glass --cam-az $AZ5 --cam-el $EL5
$R --out data/paper/main --light softbox --backgrounds dark --shapes $ALL --materials glass --cam-az $AZ5 --cam-el $EL5
# E2 opaque controls
$R --out data/paper/main --light monitor --shapes $ALL --materials black twin --cam-az $AZ3 --cam-el $EL3
# E5 IOR
for ior in 1.33 1.7; do
  $R --out data/paper/ior$ior --light monitor --ior $ior --shapes sphere cup bottle vase wineglass --materials glass --cam-az $AZ3 --cam-el $EL3
done
# E6 textured background
$R --out data/paper/main --light softbox --backgrounds textured --shapes $ALL --materials glass --cam-az $AZ3 --cam-el $EL3
echo PAPER_RENDER_DONE
