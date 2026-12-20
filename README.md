# Can Polarization Help a Frozen 3D Foundation Model See Glass?

Edison Zhu, Jianyi Zhang, Joshua Song · Princeton University

![Inputs and the surface normals VGGT predicts from each](figures/readme/teaser.png)

*Left: the three inputs we compare, for a glass cup in the lab and a wine glass in a
kitchen. Right: the surface normals a frozen VGGT predicts from each input, with the depth
correlation r.*

## What this is

Models such as VGGT [1] take ordinary photos and return depth, camera poses and point
tracks in one forward pass. They fail on glass. In a photo, a glass object mostly shows
whatever is behind it, bent by refraction, so the pixels say little about the glass
surface itself.

Polarization is a property of light that a normal camera does not record: the direction
in which the light wave oscillates. Most backgrounds give off light with no preferred
direction. Glass gives the light it reflects and transmits a preferred direction, and that
direction depends on how the surface is tilted. A polarization camera measures this with
four filters at 0°, 45°, 90° and 135°, which give two numbers per pixel:

- **DoLP** (degree of linear polarization): the fraction of the light that is polarized.
  It is high on glass and near zero on diffuse backgrounds.
- **AoLP** (angle of linear polarization): the direction of the polarized part. It is
  tied to the direction in which the surface tilts.

We test whether a **frozen** VGGT can use this information when it is drawn into an
ordinary RGB image. Nothing is trained or fine-tuned; only the input image changes.

![Pipeline](figures/readme/pipeline.png)

## The inputs

Code names are the ones used in the scripts and result files.

| Paper name | Code name | What the model sees |
|---|---|---|
| Photo | `rgb` | the ordinary image (baseline) |
| Polarized light | `glare_only` | only the polarized part of the light; the unpolarized background goes dark |
| Angle color | `int_aolp_hsv` | the photo in grayscale, with polarized pixels colored by their AoLP |
| Single tint (ablation) | `hsv_tint` | the same pixels colored with one constant hue |
| Shuffled colors (ablation) | `hsv_shuffle` | the same colors, randomly permuted among those pixels |
| True-azimuth color (oracle) | `hsv_oracle_dgate` | the same pixels colored by the ground-truth tilt direction |
| True-outline tint (oracle) | `gt_mask_tint` | one hue on the ground-truth object mask |

Polarization can tell the model two things: where the glass is, and how its surface is
oriented. The ablations remove the orientation while marking the same pixels, and the
oracles replace the measurement with ground truth, so the two can be separated.

![Ablations and oracle](figures/readme/ablations_grid.png)

## The data

Real glass datasets with polarization and exact geometry are scarce, so every capture is
rendered with Mitsuba 3 [2], which simulates polarization and gives exact depth, normals
and masks. There are 18 glass objects (nine simple, nine complex) in three settings: a
backlit lab, a textured backdrop, and cluttered kitchens under eight real indoor lighting
environments from Poly Haven [3]. That is about 1,800 captures at 384×384.

![Dataset](figures/readme/dataset.png)

## Results

Single-view depth correlation *r* between VGGT's depth and ground truth on the object
(higher is better).

| Input | Lab, simple | Lab, complex | Textured backdrop | Kitchen |
|---|---|---|---|---|
| Photo | 0.718 | 0.706 | 0.150 | 0.282 |
| Polarized light | **0.865** | 0.746 | **0.893** | 0.654 |
| Angle color | 0.802 | 0.734 | 0.590 | 0.409 |
| Single tint (ablation) | 0.832 | 0.731 | 0.402 | 0.311 |
| Shuffled colors (ablation) | 0.788 | 0.682 | 0.542 | 0.235 |
| True-azimuth color (oracle) | 0.837 | **0.779** | 0.584 | **0.722** |
| True-outline tint (oracle) | 0.828 | 0.738 | 0.501 | 0.571 |

**VGGT fails on glass.** On opaque copies of the same shapes, *r* is 0.94. On glass it
drops to 0.72 in the lab and 0.28 in kitchens.

**The polarized-light image helps in every setting.** It removes the misleading
background and keeps the glass.

**On simple shapes, the model only needs to know where the glass is.** A single flat tint
does as well as the true tilt direction.

**On complex shapes and in clutter, orientation helps too**, beyond a perfect mask. The
measured angle delivers only part of that, for the reason shown below.

### Why the measured angle falls short

Light transmitted through glass is polarized along the tilt direction, and light reflected
off it is polarized 90° away. The camera sees the sum of the two, so the measured angle
flips by 90° wherever reflection dominates. About half of the glass pixels are flipped.

![Polarization angle on a glass sphere](figures/readme/angle_physics.png)

### Point tracks

VGGT's point tracks drift by 11.5 px on glass, against 2.4 px on the opaque copies.
Marking the glass with a single tint halves the error.

![Point tracks](figures/readme/tracks_qual.png)

### Five views

With several views VGGT must also register the cameras. Angle color, which keeps the
photo, improves the reconstruction. The polarized-light image removes the background
texture VGGT uses for registration, so it breaks objects such as the cube in the lab. In
kitchens the clutter stays visible and it more than halves the 3D error.

![Five-view reconstructions](figures/readme/pointclouds_qual.png)

### Limits

- Sensor noise of 0.5% of full scale removes the gain in the lab.
- Depth Anything V2 [4] gains about half as much as VGGT in the lab, and MoGe-2 [5] gains
  nothing in kitchens.
- All results are in simulation.

More plots are in [figures/](figures/), indexed in [figures/README.md](figures/README.md).

## Setup

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest

uv pip install -e ".[vggt]"   # VGGT-1B, about 5 GB of weights on first run
uv pip install -e ".[sim]"    # Mitsuba 3, for rendering
```

The cross-model runs also need `transformers` (Depth Anything V2) and
[MoGe](https://github.com/microsoft/MoGe) (MoGe-2).

## Reproducing the paper

Render a few captures and evaluate them:

```bash
python scripts/render_mitsuba.py --out data/paper/main --light monitor \
    --shapes sphere cup --materials glass --cam-az -30 0 30 --cam-el 35 --size 384 --spp 768
python scripts/paper_eval.py --exp E1 E3 E8 --root data/paper --out outputs/paper
python scripts/paper_tables.py --out outputs/paper
```

Full pipeline:

| Step | Script | Output |
|---|---|---|
| Render captures | [scripts/render_mitsuba.py](scripts/render_mitsuba.py) | `data/paper/{main,ior*,kitchen}/…/{stokes.npz, gt.npz, meta.json}` |
| Single-view evaluation | [scripts/paper_eval.py](scripts/paper_eval.py) | `outputs/paper/results.jsonl` (`--model da2`/`moge2` for the other models) |
| Five-view reconstruction | [scripts/paper_multiview.py](scripts/paper_multiview.py) | `outputs/paper/multiview.jsonl` |
| Combining two inputs | [scripts/paper_fusion.py](scripts/paper_fusion.py) | fusion rows in `results.jsonl`, `fusion_multiview_v2.jsonl` |
| Point tracks | [scripts/glass_tracks.py](scripts/glass_tracks.py) | `outputs/glass_tracks/` |
| Tables with bootstrap CIs and permutation tests | [scripts/paper_tables.py](scripts/paper_tables.py) | `outputs/paper/tables.md` |
| Figures | [scripts/make_figures.py](scripts/make_figures.py) | `figures/` |

Rendering and evaluation are resumable: rerunning a command skips finished captures and
rows. The `scripts/run_*.sh` files record the exact render and evaluation commands behind
the paper; their paths are specific to our GPU machine.

Experiment IDs for `paper_eval.py --exp`: `E1` lab glass, `E2` opaque copies, `E3`
ablations and oracle, `E4` sensor noise, `E5` refractive index, `E6` textured backdrop,
`E8` ground-truth oracles, `K1`/`K4` kitchens and kitchen noise, `M1`–`M3` other models,
`W1`/`MW` water and wine.

Notes on rendering:

- Use the CPU (`llvm`) or CUDA Mitsuba variants. The Metal variant on macOS produces
  wrong polarized images at 384 pixels and above.
- Kitchen scenes need Poly Haven assets (CC0) under `data/kitchen/hdri/*.hdr` and
  `data/kitchen/tex/*.jpg`. The bunny needs `data/meshes/bunny.ply` from the Stanford 3D
  Scanning Repository [6].
- In the front-lit settings the light panel hides the object from 6 of the 25 viewpoints.
  Those views are detected geometrically and excluded from every result.

## Layout

```
polar3d/
  polarization.py   Stokes parameters, DoLP, AoLP, sRGB linearization
  inputs.py         polarization-to-RGB encodings
  eval.py           depth and normal metrics (scale-shift aligned), normals from depth
  vggt_runner.py    VGGT-1B wrapper, single-view and multi-view
  models.py         Depth Anything V2 and MoGe-2 behind the same interface
  mitsuba_render.py polarized Mitsuba 3 scenes: objects, materials, lab and kitchen, ground truth
  sfp.py, synthetic.py, io.py   classical shape from polarization, toy sphere, file loading
scripts/            experiment drivers, statistics and figure scripts (table above)
tests/              polarization math, renderer angle conventions, blocked views
figures/            result plots; figures/readme/ holds the images on this page
data/, outputs/     captures and results (gitignored)
```

[scripts/rgb_sfp.py](scripts/rgb_sfp.py), [scripts/vggt_inputs.py](scripts/vggt_inputs.py),
[scripts/vggt_compare.py](scripts/vggt_compare.py), [scripts/q2_fusion.py](scripts/q2_fusion.py),
[scripts/light_angles.py](scripts/light_angles.py) and
[scripts/vggt_light_inputs.py](scripts/vggt_light_inputs.py) are earlier explorations
(classical shape from polarization and a polarized backlight) that the paper's main
results do not use.

## Conventions

- Image frame is OpenCV (x right, y down). AoLP and polarizer angles are measured from
  image +x toward +y, in [0, π).
- Mitsuba measures polarization angles with y pointing up, which flips the sign of S2;
  the renderer corrects this and a unit test checks the rendered angle against theory.
- Ground truth is the first visible surface of the object.

## References

Code, models and assets this repo uses:

1. Wang, Chen, Karaev, Vedaldi, Rupprecht, Novotny. *VGGT: Visual Geometry Grounded Transformer.* CVPR 2025. [Code](https://github.com/facebookresearch/vggt), weights `facebook/VGGT-1B`.
2. Jakob, Speierer, Roussel, Nimier-David, Vicini, Zeltner, Nicolet, Crespo, Leroy, Zhang. *Mitsuba 3 Renderer.* 2022. <https://mitsuba-renderer.org>
3. Poly Haven. Public-domain HDRI environment maps and textures (CC0). <https://polyhaven.com>
4. Yang, Kang, Huang, Zhao, Xu, Feng, Zhao. *Depth Anything V2.* NeurIPS 2024. Weights `depth-anything/Depth-Anything-V2-Large-hf`.
5. Wang, Xu, Dong, Deng, Xiang, Lv, Sun, Tong, Yang. *MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details.* NeurIPS 2025. Weights `Ruicheng/moge-2-vitl-normal`.
6. Turk, Levoy. *Zippered Polygon Meshes from Range Images.* SIGGRAPH 1994 (the Stanford bunny).

Background on polarization and glass:

7. Wolff, Boult. *Constraining Object Features Using a Polarization Reflectance Model.* TPAMI 1991.
8. Miyazaki, Kagesawa, Ikeuchi. *Transparent Surface Modeling from a Pair of Polarization Images.* TPAMI 2004.
9. Atkinson, Hancock. *Recovery of Surface Orientation from Diffuse Polarization.* TIP 2006.
10. Kadambi, Taamazyan, Shi, Raskar. *Polarized 3D: High-Quality Depth Sensing with Polarization Cues.* ICCV 2015.
11. Ba, Gilbert, Wang, Yang, Chen, Wang, Yan, Shi, Kadambi. *Deep Shape from Polarization.* ECCV 2020.
12. Kalra, Taamazyan, Rao, Venkataraman, Raskar, Kadambi. *Deep Polarization Cues for Transparent Object Segmentation.* CVPR 2020.
13. Sajjan, Moore, Pan, Nagaraja, Lee, Zeng, Song. *ClearGrasp: 3D Shape Estimation of Transparent Objects for Manipulation.* ICRA 2020.
14. Mei, Dong, Dong, Yang, Baek, Heide, Peers, Wei, Yang. *Glass Segmentation Using Intensity and Spectral Polarization Cues.* CVPR 2022.
15. Shao, Xia, Yang, Huang, Wang. *Transparent Shape from a Single View Polarization Image.* ICCV 2023.

Each source file states at its top whether it was written by hand, with GenAI assistance,
or by GenAI under our direction.
