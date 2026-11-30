# Polarization-Guided 3D Reconstruction (COS 429)

Light reflected off a surface becomes partially linearly polarized, and the
angle of that polarization (AoLP) encodes the surface normal's azimuth while
the degree (DoLP) encodes its zenith. This project uses that signal to improve
3D reconstruction in two ways:

| | Pipeline A: Polarized NeRF | Pipeline B: RGB shape-from-polarization |
|---|---|---|
| Input | many views, each shot at 3+ polarizer angles | one view at 3+ polarizer angles |
| Hardware | RGB camera + rotating linear polarizer (or a polarization camera) | same |
| Output | radiance field, normals, depth, mesh | per-pixel normals and relative depth |
| How polarization is used | AoLP supervises the NeRF's density-gradient normals | AoLP/DoLP are inverted directly to normals, then integrated |
| Code | [polar3d/nerf/](polar3d/nerf/), [scripts/train_nerf.py](scripts/train_nerf.py) | [polar3d/sfp.py](polar3d/sfp.py), [scripts/rgb_sfp.py](scripts/rgb_sfp.py) |

The two are complementary: B is fast and single-shot but has a pi ambiguity in
azimuth and a refractive-index assumption; A is slow but multi-view consistent.
A's rendered normals can resolve B's ambiguity (`rgb_sfp.py --ref-normals`).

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

# Pipeline B vs VGGT vs GT (needs: uv pip install -e ".[vggt]"; ~5 GB weights on first run)
cd scripts && python vggt_compare.py --captures ../data/synthetic_sphere --out ../outputs/sphere_vggt && cd ..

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
  synthetic.py      synthetic polarized sphere with ground truth
  io.py             loading angle stacks, visualizations
  eval.py           normal/depth metrics (scale-shift aligned), normals from point maps
  vggt_runner.py    VGGT-1B single-image depth/normals, resampled to the input grid
  nerf/             minimal NeRF + density normals + AoLP loss + dataset loader
scripts/            make_synthetic.py, rgb_sfp.py, vggt_compare.py, train_nerf.py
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
