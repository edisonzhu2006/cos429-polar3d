# Polarization-Guided 3D Reconstruction of Transparent Objects (COS 429)

Glass breaks 3D foundation models: in an RGB photo a transparent object mostly
shows the background. Polarization still sees the glass surface. We ask:

- **Q1.** Does feeding VGGT polarization-derived images (instead of plain RGB) improve 3D accuracy on transparent objects?
- **Q2.** Does fusing polarization physics with VGGT's output improve it further?

Opaque twins of each object serve as the control.

| | Code |
|---|---|
| Q1 input variants | [polar3d/inputs.py](polar3d/inputs.py), [scripts/vggt_inputs.py](scripts/vggt_inputs.py) |
| Q2 fusion | [polar3d/sfp.py](polar3d/sfp.py), [scripts/vggt_compare.py](scripts/vggt_compare.py) |
| VGGT wrapper, metrics | [polar3d/vggt_runner.py](polar3d/vggt_runner.py), [polar3d/eval.py](polar3d/eval.py) |
| Synthetic glass + twin captures (Mitsuba 3) | [polar3d/mitsuba_render.py](polar3d/mitsuba_render.py), [scripts/render_mitsuba.py](scripts/render_mitsuba.py) |
| Polarized NeRF (not in current scope, kept for reference) | [polar3d/nerf/](polar3d/nerf/), [scripts/train_nerf.py](scripts/train_nerf.py) |

## Setup

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest
```

## Quick start

```bash
# Pipeline B on a synthetic sphere (ground truth included)
python scripts/make_synthetic.py --out data/synthetic_sphere
python scripts/rgb_sfp.py --captures data/synthetic_sphere --out outputs/sphere_sfp

# Q1: VGGT on each polarization input variant, scored against GT
# (needs: uv pip install -e ".[vggt]"; ~5 GB weights on first run)
cd scripts && python vggt_inputs.py --captures ../data/synthetic_sphere --out ../outputs/q1_sphere && cd ..

# Q2: polarization SfP vs VGGT vs fusion
cd scripts && python vggt_compare.py --captures ../data/synthetic_sphere --out ../outputs/sphere_vggt && cd ..

# Physically based glass + opaque-twin captures with exact GT (Mitsuba 3, CPU)
# needs: uv pip install -e ".[sim]"; writes data/mitsuba/<shape>_<bg>/<glass|twin>_v<deg>/
python scripts/render_mitsuba.py --shapes sphere cube cup cylinder bottle --backgrounds dark textured --views 0 90 180
cd scripts && python vggt_inputs.py --captures ../data/mitsuba/cup_textured/glass_v000 --out ../outputs/q1_cup_glass && cd ..

# Pipeline B on a real capture: 4 photos, polarizer at 0/45/90/135 deg, tripod
python scripts/rgb_sfp.py --captures data/mug_front --ior 1.5

# Pipeline A on a multi-view capture (format: docs/data_format.md)
python scripts/train_nerf.py --scene data/mug --lambda-pol 0.1   # polarized
python scripts/train_nerf.py --scene data/mug --lambda-pol 0 --out outputs/nerf_rgb_only  # baseline
```

## Layout

```
polar3d/
  polarization.py   Stokes fit (any angles), DoLP, AoLP, sRGB linearization
  sfp.py            diffuse/specular DoLP models, zenith inversion, pi-ambiguity, Frankot-Chellappa
  synthetic.py      synthetic polarized sphere with ground truth (analytic, diffuse only)
  mitsuba_render.py Mitsuba 3 polarized path tracing: glass/twin, 5 shapes or any mesh, GT normals/depth
  io.py             loading angle stacks, visualizations
  inputs.py         Q1 input variants (glare-reduced, glare-only, false-color, ...)
  eval.py           normal/depth metrics (scale-shift aligned), normals from point maps
  vggt_runner.py    VGGT-1B single-image depth/normals, resampled to the input grid
  nerf/             minimal NeRF + density normals + AoLP loss + dataset loader
scripts/            make_synthetic.py, rgb_sfp.py, vggt_inputs.py, vggt_compare.py, train_nerf.py
tests/              physics round-trips, sphere end-to-end, NeRF gradient check
data/               captures (gitignored)
```

## Conventions

- Image frame is OpenCV (x right, y down). AoLP and polarizer angles are measured
  from image +x toward +y, in [0, pi).
- NeRF poses use the NeRF/OpenGL convention (x right, y up, z back); conversion
  to the image frame happens in `world_normals_to_image_azimuth`.
- Phone/DSLR JPEGs are gamma encoded; images are linearized before fitting Stokes.
  Shoot RAW if you can, and lock exposure, white balance, and ISO across angles.

## References

- Atkinson and Hancock, *Recovery of surface orientation from diffuse polarization*, TIP 2006
- Mildenhall et al., *NeRF*, ECCV 2020
- Dave et al., *PANDORA: Polarization-Aided Neural Decomposition of Radiance*, ECCV 2022
- Ba et al., *Deep Shape from Polarization*, ECCV 2020
- Kadambi et al., *Polarized 3D*, ICCV 2015
