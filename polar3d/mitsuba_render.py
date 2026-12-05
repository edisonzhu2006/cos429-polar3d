"""Physically based polarized renders of glass objects (and opaque twins) with Mitsuba 3.

Produces captures in the pipeline-B format (pol_<angle>.png + gt.npz) so the Q1/Q2
scripts run on them unchanged, but with exact ground truth and full control over
shape, IOR, background, and lighting.

Requires `pip install mitsuba` (the `sim` extra). Mitsuba is imported lazily so the
rest of polar3d works without it.

Conventions (checked in tests/test_mitsuba.py):
- GT normals/depth are in the OpenCV camera frame (x right, y down, z forward),
  normals facing the camera have n_z < 0, depth is z-depth (> 0), NaN off-object.
- Mitsuba's `stokes` integrator reports S2 with the opposite sign to this repo's
  AoLP convention (measured from image +x toward +y), so we negate it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Preference order. Metal is deliberately excluded: on Mitsuba 3.9.1 / Dr.Jit 1.5 (macOS)
# it returns wrong, run-to-run nondeterministic Stokes images at >= ~384 px depending on
# what was rendered before. Opt in with variant="metal_ad_spectral_polarized" only for
# quick previews. On a Mac, `brew install llvm` enables the much faster llvm variant
# (set DRJIT_LIBLLVM_PATH=$(brew --prefix llvm)/lib/libLLVM.dylib if it is not found).
VARIANTS = ("cuda_ad_spectral_polarized", "llvm_ad_spectral_polarized", "scalar_spectral_polarized")

# Channel layout of the `stokes` integrator output: R G B, S0.RGB, S1.RGB, S2.RGB, S3.RGB
_S0, _S1, _S2 = slice(3, 6), slice(6, 9), slice(9, 12)


def init_mitsuba(variant: str | None = None):
    """Import mitsuba and select the fastest available polarized variant."""
    import mitsuba as mi
    for v in ([variant] if variant else VARIANTS):
        if v not in mi.variants():
            continue
        try:
            mi.set_variant(v)
            if v.startswith("metal"):
                import warnings
                warnings.warn("Metal variant gives unreliable polarized renders; use for previews only")
            return mi
        except Exception:  # backend listed but unusable (e.g. no LLVM / no GPU)
            continue
    raise RuntimeError(f"no usable polarized Mitsuba variant among {mi.variants()}")


# ---------------------------------------------------------------- shapes

# Profiles in the (r, y) half-plane, revolved around the y axis. Each profile is a
# list of polyline segments, traversed counterclockwise around the material so the
# lathed surface faces outward. Segments meet at sharp edges (no normal smoothing
# across them). Heights are ~1 unit, the object sits on y = 0.

def _arc(r0, y0, r1, y1, n=24):
    t = np.linspace(0, 1, n)
    s = 0.5 - 0.5 * np.cos(np.pi * t)  # smooth S-curve between the two radii
    return np.stack([r0 + (r1 - r0) * s, y0 + (y1 - y0) * t], -1)


def _profiles():
    R, H, w, b = 0.32, 0.85, 0.025, 0.06
    cup = [[(0, 0), (R, 0)], [(R, 0), (R, H)], [(R, H), (R - w, H)],
           [(R - w, H), (R - w, b)], [(R - w, b), (0, b)]]
    rod = [[(0, 0), (R, 0)], [(R, 0), (R, H)], [(R, H), (0, H)]]
    # bottle: body, shoulder S-curve, neck; hollow with wall thickness w
    Rb, rn, w2 = 0.26, 0.07, 0.02
    outer = np.concatenate([[(Rb, 0.0), (Rb, 0.55)], _arc(Rb, 0.55, rn, 0.85)[1:], [(rn, 1.1)]])
    inner = np.concatenate([[(rn - w2, 1.1)], _arc(rn - w2, 0.85, Rb - w2, 0.55)[:-1], [(Rb - w2, 0.55), (Rb - w2, b)]])
    bottle = [[(0, 0), (Rb, 0)], outer.tolist(), [(rn, 1.1), (rn - w2, 1.1)], inner.tolist(), [(Rb - w2, b), (0, b)]]
    shapes = {"cup": cup, "cylinder": rod, "bottle": bottle}

    def vessel(r_of_y, top, w, base, n=40):
        """Hollow lathe vessel: outer wall r(y) for y in [0, top], wall thickness w, solid base."""
        ys = np.linspace(0, top, n)
        outer = [(float(r_of_y(y)), float(y)) for y in ys]
        inner = [(float(r_of_y(y)) - w, float(y)) for y in ys[::-1] if y >= base] + [(float(r_of_y(base)) - w, base)]
        return [[(0, 0), outer[0]], outer, [outer[-1], inner[0]], inner, [inner[-1], (0, base)]]

    shapes["bowl"] = vessel(lambda y: 0.14 + 0.30 * np.sin(0.5 * np.pi * y / 0.42), 0.42, 0.02, 0.04)
    shapes["vase"] = vessel(lambda y: 0.17 + 0.09 * np.sin(np.pi * (1.6 * y - 0.1)), 1.0, 0.015, 0.05)
    # Erlenmeyer-style flask: cone body into a straight neck
    shapes["flask"] = vessel(lambda y: 0.30 - 0.22 * np.clip(y / 0.6, 0, 1) ** 0.8, 1.0, 0.018, 0.04)
    # wine glass: solid foot + stem, hollow bowl
    yb = np.linspace(0.45, 0.95, 30)
    r_out = 0.025 + 0.20 * np.sin(np.pi * np.clip((yb - 0.45) / 0.36, 0, 0.5)) ** 0.9 - 0.04 * np.clip((yb - 0.75) / 0.2, 0, 1)
    bowl_out = list(zip(r_out, yb))
    bowl_in = [(r - 0.012, y) for r, y in bowl_out[::-1] if y >= 0.49] + [(0, 0.49)]
    # storage jar: straight wall, short shoulder to a wide mouth
    shapes["jar"] = vessel(lambda y: 0.22 - 0.05 * np.clip((y - 0.5) / 0.08, 0, 1), 0.66, 0.018, 0.04)
    # carafe: round body, long narrow neck
    shapes["carafe"] = vessel(lambda y: np.where(y < 0.62, 0.09 + 0.17 * np.sin(np.pi * np.clip(y / 0.7, 0, 1)) ** 0.8,
                                                 0.075 + 0.01 * (y - 0.62)), 1.05, 0.014, 0.04, n=60)
    shapes["wineglass"] = [[(0, 0), (0.2, 0), (0.2, 0.012), (0.03, 0.035), (0.025, 0.45)],
                           bowl_out, [bowl_out[-1], bowl_in[0]], bowl_in]
    return shapes


LATHE_SHAPES = tuple(_profiles())


def _lathe_segment(mi, name, seg, bsdf: dict, rotation_deg: float = 0.0, n_theta=160):
    seg = np.asarray(seg, dtype=np.float64)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    verts, idx = [], np.zeros((len(seg), n_theta), dtype=np.int64)
    for i, (r, y) in enumerate(seg):
        if r < 1e-9:  # axis point: one shared vertex, no degenerate triangles
            idx[i] = len(verts)
            verts.append((0.0, y, 0.0))
        else:
            idx[i] = np.arange(len(verts), len(verts) + n_theta)
            verts.extend(zip(r * np.cos(th), np.full(n_theta, y), -r * np.sin(th)))
    faces = []
    for i in range(len(seg) - 1):
        for j in range(n_theta):
            a, b = idx[i, j], idx[i, (j + 1) % n_theta]
            c, d = idx[i + 1, j], idx[i + 1, (j + 1) % n_theta]
            for tri in ((a, b, d), (a, d, c)):
                if len(set(tri)) == 3:
                    faces.append(tri)
    return _mk_mesh(mi, name, np.asarray(verts, np.float64), np.asarray(faces, np.uint32), bsdf, rotation_deg)


def _mk_mesh(mi, name, verts, faces, bsdf: dict, rotation_deg: float = 0.0, smooth: bool = True):
    """Mitsuba mesh from numpy arrays, turntable-rotated about +y. smooth=False: flat facets
    (vertices are split per face so normals stay sharp across edges)."""
    a = np.radians(rotation_deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    verts = np.asarray(verts, np.float64) @ R.T
    faces = np.asarray(faces, np.uint32)
    if not smooth:
        verts, faces = verts[faces.ravel()], np.arange(faces.size, dtype=np.uint32).reshape(-1, 3)
    props = mi.Properties()
    props["bsdf"] = mi.load_dict(bsdf)
    mesh = mi.Mesh(name, len(verts), len(faces), props=props, has_vertex_normals=smooth)
    p = mi.traverse(mesh)
    p["vertex_positions"] = verts.astype(np.float32).ravel()
    p["faces"] = faces.ravel()
    p.update()
    if smooth:
        mesh.recompute_vertex_normals()
    return mesh


def _grid_faces(nu, nv, wrap_u=True, wrap_v=False):
    """Quad-grid triangulation for an (nu x nv) vertex grid, vertex index = i * nv + j."""
    f = []
    for i in range(nu if wrap_u else nu - 1):
        for j in range(nv if wrap_v else nv - 1):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = i * nv + (j + 1) % nv, ((i + 1) % nu) * nv + (j + 1) % nv
            f += [(a, b, d), (a, d, c)]
    return np.array(f)


def _tube(curve, radius, n_ring=24):
    """Closed tube along a closed curve (N, 3): returns verts, faces."""
    N = len(curve)
    t = np.roll(curve, -1, 0) - np.roll(curve, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    ref = np.array([0.0, 1.0, 0.0]) if abs(t[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    nrm, out = [], []
    n = np.cross(t[0], ref); n /= np.linalg.norm(n)
    for i in range(N):  # parallel transport frame, no twisting
        n = n - t[i] * (n @ t[i]); n /= np.linalg.norm(n); nrm.append(n)
    b = np.cross(t, np.array(nrm))
    ang = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    for i in range(N):
        out += [curve[i] + radius * (np.cos(a) * nrm[i] + np.sin(a) * b[i]) for a in ang]
    return np.array(out), _grid_faces(N, n_ring, True, True)[:, [0, 2, 1]]  # outward normals


def _radial_solid(r_of, ys, n_theta=160):
    """Solid of revolution with angle-dependent radius r(theta, y), capped top and bottom."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    V = [(r_of(t, y) * np.cos(t), y, -r_of(t, y) * np.sin(t)) for y in ys for t in th]
    V = np.array(V + [(0, ys[0], 0), (0, ys[-1], 0)])
    F = [tuple(x) for x in _grid_faces(len(ys), n_theta, False, True)[:, [0, 2, 1]]]  # outward
    nb, nt = len(V) - 2, len(V) - 1
    top = (len(ys) - 1) * n_theta
    F += [(nb, (j + 1) % n_theta, j) for j in range(n_theta)]
    F += [(nt, top + j, top + (j + 1) % n_theta) for j in range(n_theta)]
    return V, np.array(F)


def _procedural(shape):
    """Non-lathe test objects: (verts, faces, smooth). Units: ~1 tall/wide, resting on y = 0."""
    if shape == "torus":  # ring standing on its edge, tilted back 20 deg
        u = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        V, F = _tube(np.stack([0.3 * np.cos(u), 0.3 * np.sin(u), 0 * u], 1), 0.09, 32)
        c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
        V = V @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
        return V - [0, V[:, 1].min(), 0], F, True
    if shape == "knot":  # trefoil tube
        u = np.linspace(0, 2 * np.pi, 300, endpoint=False)
        C = np.stack([np.sin(u) + 2 * np.sin(2 * u), np.cos(u) - 2 * np.cos(2 * u), -np.sin(3 * u)], 1) * 0.11
        V, F = _tube(C, 0.055, 24)
        return V - [0, V[:, 1].min(), 0], F, True
    if shape == "ellipsoid":  # triaxial, not rotationally symmetric
        u, v = np.linspace(0, 2 * np.pi, 96, endpoint=False), np.linspace(0, np.pi, 49)
        V = [(0.38 * np.sin(b) * np.cos(a), 0.3 * np.cos(b), 0.2 * np.sin(b) * np.sin(a)) for a in u for b in v]
        V = np.array(V); F = _grid_faces(96, 49, True, False)[:, [0, 2, 1]]
        return V - [0, V[:, 1].min(), 0], F, True
    if shape == "fluted":  # column with 8 rounded flutes
        V, F = _radial_solid(lambda t, y: 0.2 * (1 + 0.12 * np.cos(8 * t)) * (1 - 0.25 * y), np.linspace(0, 0.9, 40))
        return V, F, True
    if shape == "gem":  # faceted icosahedron, sharp edges
        g = (1 + 5 ** 0.5) / 2
        V = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
                      (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)], float)
        F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                      (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                      (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
        V = V / np.linalg.norm(V[0]) * 0.38
        a = np.radians(20); V = V @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T
        return V - [0, V[:, 1].min(), 0], F, False
    if shape == "prism":  # upright triangular prism, sharp edges
        a = np.radians([90, 210, 330]); r, h = 0.32, 0.8
        B = np.stack([r * np.cos(a), 0 * a, r * np.sin(a)], 1); T_ = B + [0, h, 0]
        V = np.vstack([B, T_])
        F = np.array([(0, 2, 1), (3, 4, 5), (0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (2, 0, 3), (2, 3, 5)])
        return V, F, False
    if shape == "lens":  # biconvex lens standing on its rim, facing the camera (+z)
        R_, rad, edge, th = 0.9, 0.36, 0.015, np.linspace(0, 2 * np.pi, 120, endpoint=False)
        rr = np.linspace(rad, 0, 30)  # rim -> center
        z = edge + np.sqrt(R_ ** 2 - rr ** 2) - np.sqrt(R_ ** 2 - rad ** 2)
        rows = [(r, zz) for r, zz in zip(rr[::-1], -z[::-1])] + [(rad, 0.0)] + [(r, zz) for r, zz in zip(rr, z)]
        rows = rows[1:-1]  # drop the two center rings (radius 0): poles added below
        V = np.array([(r * np.cos(t), r * np.sin(t), zz) for r, zz in rows for t in th])
        n = len(rows)
        F = list(map(tuple, _grid_faces(n, 120, False, True)))
        V = np.vstack([V, [(0, 0, -z[-1]), (0, 0, z[-1])]])
        pb, pf, last = len(V) - 2, len(V) - 1, (n - 1) * 120
        F += [(pb, j, (j + 1) % 120) for j in range(120)] + [(pf, last + (j + 1) % 120, last + j) for j in range(120)]
        return V + [0, rad, 0], np.array(F), True
    raise KeyError(shape)


PROCEDURAL = ("torus", "knot", "ellipsoid", "fluted", "gem", "prism", "lens", "mug")
SHAPES = ("sphere", "cube") + LATHE_SHAPES + PROCEDURAL


LIQUIDS = {
    "water": {"type": "dielectric", "int_ior": 1.333, "ext_ior": 1.0},
    "wine": {"type": "dielectric", "int_ior": 1.34, "ext_ior": 1.0,
             "specular_transmittance": {"type": "rgb", "value": [0.45, 0.03, 0.08]}},
}


def liquid_profile(shape: str, fill: float, gap: float = 0.003):
    """Closed lathe profile of liquid filling a vessel's cavity to `fill` (fraction of cavity height).
    The cavity is segment 3 of the vessel profile (inner wall, top -> bottom). The liquid stays `gap`
    inside the wall: Mitsuba cannot nest dielectrics, so a thin air gap stands in for the glass/water
    interface (small error in the Fresnel terms at that interface)."""
    inner = np.asarray(_profiles()["cup" if shape == "mug" else shape][3], float)[::-1]  # bottom -> top
    y0, y1 = inner[:, 1].min(), inner[:, 1].max()
    yf = y0 + fill * (y1 - y0)
    ys = np.linspace(y0 + gap, yf, 30)
    order = np.argsort(inner[:, 1])
    r = np.interp(ys, inner[order, 1], inner[order, 0]) - gap
    r = np.clip(r, 0.0, None)
    # axis -> along the bottom -> up the wall -> across the surface -> axis (counter-clockwise: outward)
    return [[(0.0, ys[0]), (r[0], ys[0])], list(zip(r, ys)), [(r[-1], ys[-1]), (0.0, ys[-1])]]


def object_shapes(mi, shape: str, bsdf: dict, rotation_deg: float = 0.0, mesh_path: str | None = None,
                  fill: float = 0.0, liquid: str = "water") -> dict:
    out = _object_shapes(mi, shape, bsdf, rotation_deg, mesh_path)
    if fill > 0:
        for k, seg in enumerate(liquid_profile(shape, fill)):
            out[f"liquid{k}"] = _lathe_segment(mi, f"liquid{k}", seg, LIQUIDS[liquid], rotation_deg)
    return out


def _object_shapes(mi, shape: str, bsdf: dict, rotation_deg: float = 0.0, mesh_path: str | None = None) -> dict:
    """Scene-dict entries for one object resting on y = 0, rotated about y (the turntable)."""
    T = mi.ScalarTransform4f
    rot = T().rotate([0, 1, 0], rotation_deg)
    if mesh_path:
        kind = mesh_path.rsplit(".", 1)[-1].lower()
        m = mi.load_dict({"type": kind, "filename": mesh_path})
        bb = m.bbox()
        lo, hi = np.array(bb.min), np.array(bb.max)
        s = 1.0 / float(np.max(hi - lo))  # longest side -> 1 unit
        c = (lo + hi) / 2
        to_world = rot @ T().scale(s) @ T().translate([-c[0], -lo[1], -c[2]])
        return {"obj": {"type": kind, "filename": mesh_path, "to_world": to_world, "bsdf": bsdf}}
    if shape == "sphere":
        return {"obj": {"type": "sphere", "radius": 0.35, "center": [0, 0.35, 0], "bsdf": bsdf}}
    if shape == "cube":
        return {"obj": {"type": "cube", "bsdf": bsdf,
                        "to_world": rot @ T().rotate([0, 1, 0], 30) @ T().translate([0, 0.3, 0]) @ T().scale(0.3)}}
    if shape == "mug":  # cup + a loop handle just outside the wall (no intersecting volumes)
        out = {f"obj{k}": _lathe_segment(mi, f"obj{k}", seg, bsdf, rotation_deg) for k, seg in enumerate(_profiles()["cup"])}
        u = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        Vh, Fh = _tube(np.stack([0.46 + 0.1 * np.cos(u), 0.42 + 0.22 * np.sin(u), 0 * u], 1), 0.035, 20)
        out["handle"] = _mk_mesh(mi, "handle", Vh, Fh, bsdf, rotation_deg)
        return out
    if shape in PROCEDURAL:
        V, F, smooth = _procedural(shape)
        F = np.asarray(F)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:  # closed mesh with inward normals: flip
            F = F[:, [0, 2, 1]]
        return {"obj": _mk_mesh(mi, "obj", V, F, bsdf, rotation_deg, smooth)}
    return {f"obj{k}": _lathe_segment(mi, f"obj{k}", seg, bsdf, rotation_deg)
            for k, seg in enumerate(_profiles()[shape])}


# ---------------------------------------------------------------- scene

@dataclass
class SceneConfig:
    shape: str = "sphere"
    mesh_path: str | None = None
    material: str = "glass"            # glass | twin (matte white) | black (glossy black)
    ior: float = 1.5
    background: str = "dark"           # dark | textured
    rotation_deg: float = 0.0          # turntable angle
    size: int = 512
    spp: int = 256
    fov: float = 28.0
    distance: float = 3.2
    elevation_deg: float = 30.0        # camera looks down at the object, as in the capture protocol
    light_radiance: float = 3.0
    camera_azimuth_deg: float = 0.0    # camera orbits the object (light and object stay put)
    light: str = "softbox"             # softbox (lighting A) | monitor (lighting B, behind the object)
    light_pol_deg: float | None = None # monitor only: linear polarizer angle on the monitor; None = unpolarized
    scene: str = "lab"                 # lab (ground + backdrop/monitor) | kitchen (HDRI + counter + clutter)
    hdri: str | None = None            # kitchen: path to an equirectangular .hdr (lighting + background)
    hdri_rot_deg: float = 0.0          # kitchen: rotation of the environment about +y
    counter_tex: str | None = None     # kitchen: countertop diffuse texture (.jpg)
    clutter_seed: int = 0              # kitchen: random layout of the opaque clutter objects
    fill: float = 0.0                  # liquid level as a fraction of the vessel's cavity height (0 = empty)
    liquid: str = "water"              # water | wine


def _camera(cfg: SceneConfig):
    e = np.radians(cfg.elevation_deg)
    target = np.array([0.0, 0.4, 0.0])
    a = np.radians(cfg.camera_azimuth_deg)
    origin = target + cfg.distance * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    return origin, target, np.array([0.0, 1.0, 0.0])


def _bsdf(cfg: SceneConfig) -> dict:
    if cfg.material == "glass":
        return {"type": "dielectric", "int_ior": cfg.ior, "ext_ior": 1.0}
    if cfg.material == "tinted":  # green bottle glass: colored transmission, same surface
        return {"type": "dielectric", "int_ior": cfg.ior, "ext_ior": 1.0,
                "specular_transmittance": {"type": "rgb", "value": [0.35, 0.75, 0.4]}}
    if cfg.material == "frosted":  # rough (sand-blasted) glass, GGX roughness 0.15
        return {"type": "roughdielectric", "distribution": "ggx", "alpha": 0.15, "int_ior": cfg.ior, "ext_ior": 1.0}
    if cfg.material == "twin":
        # Opaque matte twin. Not "diffuse": Mitsuba's Lambertian BSDF depolarizes, so it has
        # no diffuse polarization. pplastic (Baek et al. 2018) matches diffuse_dolp() theory.
        return {"type": "pplastic", "diffuse_reflectance": {"type": "rgb", "value": [0.6, 0.6, 0.58]},
                "alpha": 0.3, "int_ior": cfg.ior}
    if cfg.material == "black":
        # Glossy black plastic twin: same Fresnel surface reflection as glass, nothing
        # transmitted and almost no diffuse light. Glass vs black isolates transparency.
        return {"type": "pplastic", "diffuse_reflectance": {"type": "rgb", "value": [0.02, 0.02, 0.02]},
                "alpha": 0.05, "int_ior": cfg.ior}
    raise ValueError(cfg.material)


def _texture(mi, cfg: SceneConfig):
    if cfg.background == "dark":
        return {"type": "rgb", "value": 0.02}
    # high-frequency "newspaper" pattern: random text-like blocks on light paper
    rng = np.random.default_rng(0)
    img = np.full((1024, 1024, 3), 0.75, np.float32)
    for _ in range(2500):
        y, x = rng.integers(0, 1010, 2)
        h, wd = rng.integers(3, 10), rng.integers(8, 60)
        img[y:y + h, x:x + wd] = rng.uniform(0.02, 0.2)
    for _ in range(12):  # a few photos / color blocks
        y, x = rng.integers(0, 850, 2)
        img[y:y + rng.integers(60, 170), x:x + rng.integers(60, 170)] = rng.uniform(0.05, 0.7, 3)
    return {"type": "bitmap", "bitmap": mi.Bitmap(img), "filter_type": "bilinear"}


def _pp(rgb, alpha=0.2):  # glossy dielectric-coated opaque material (ceramic, fruit skin, painted wood)
    return {"type": "pplastic", "diffuse_reflectance": {"type": "rgb", "value": list(rgb)}, "alpha": alpha}


def _clutter_item(mi, kind, rng, name, x, z):
    """One opaque kitchen object at (x, 0, z). Returns (scene entries, footprint radius)."""
    T = mi.ScalarTransform4f
    rot = float(rng.uniform(0, 360))

    def lathe(profile, scale, bsdf):
        out = {}
        for k, seg in enumerate(_profiles()[profile]):
            seg = [(r * scale, y * scale) for r, y in seg]
            m = _lathe_segment(mi, f"{name}_{k}", seg, bsdf, rot, n_theta=96)
            out[f"{name}_{k}"] = m
        return out

    ceramic = [(0.85, 0.82, 0.75), (0.25, 0.45, 0.7), (0.75, 0.3, 0.25), (0.3, 0.3, 0.32), (0.9, 0.9, 0.9)]
    if kind == "mug":
        s_ = float(rng.uniform(0.38, 0.45)); b = _pp(ceramic[rng.integers(len(ceramic))], 0.1)
        return _shift(mi, lathe("cup", s_, b), x, z, b), 0.34 * s_ + 0.05
    if kind == "bowl":
        s_ = float(rng.uniform(0.6, 0.8)); b = _pp(ceramic[rng.integers(len(ceramic))], 0.1)
        return _shift(mi, lathe("bowl", s_, b), x, z, b), 0.44 * s_
    if kind == "plate":
        s_ = 1.0; b = _pp(ceramic[rng.integers(len(ceramic))], 0.08)
        seg = [[(0, 0), (0.3, 0)], [(0.3, 0), (0.3, 0.025)], [(0.3, 0.025), (0, 0.025)]]
        d = {f"{name}_{k}": _lathe_segment(mi, f"{name}_{k}", g, b, 0, n_theta=96) for k, g in enumerate(seg)}
        return _shift(mi, d, x, z, b), 0.3
    if kind == "bottle":  # opaque dark wine bottle
        s_ = float(rng.uniform(0.75, 0.9)); b = _pp((0.03, 0.08, 0.04), 0.05)
        return _shift(mi, lathe("bottle", s_, b), x, z, b), 0.27 * s_
    if kind == "can":
        b = {"type": "roughconductor", "material": "Al", "alpha": 0.15}
        seg = [[(0, 0), (0.07, 0)], [(0.07, 0), (0.07, 0.25)], [(0.07, 0.25), (0, 0.25)]]
        d = {f"{name}_{k}": _lathe_segment(mi, f"{name}_{k}", g, b, 0, n_theta=64) for k, g in enumerate(seg)}
        return _shift(mi, d, x, z, b), 0.08
    if kind == "fruit":
        r = float(rng.uniform(0.08, 0.12))
        col = [(0.95, 0.45, 0.05), (0.7, 0.05, 0.05), (0.35, 0.65, 0.1), (0.95, 0.85, 0.15)][rng.integers(4)]
        return {name: {"type": "sphere", "radius": r, "center": [x, r, z], "bsdf": _pp(col, 0.25)}}, r
    if kind == "board":  # cutting board, lying flat
        w, l_ = float(rng.uniform(0.3, 0.4)), float(rng.uniform(0.22, 0.3))
        return {name: {"type": "cube", "bsdf": _pp((0.55, 0.38, 0.22), 0.3),
                       "to_world": T().translate([x, 0.02, z]) @ T().rotate([0, 1, 0], rot) @ T().scale([w, 0.02, l_])}}, max(w, l_)
    raise ValueError(kind)


def _shift(mi, d, x, z, bsdf):
    out = {}
    for k, m in d.items():
        pr = mi.traverse(m)
        v = np.array(pr["vertex_positions"]).reshape(-1, 3) + [x, 0, z]
        f = np.array(pr["faces"]).reshape(-1, 3)
        out[k] = _mk_mesh(mi, k, v, f, bsdf)
    return out


CLUTTER = ("mug", "bowl", "plate", "bottle", "can", "fruit", "fruit", "board")


def _kitchen(mi, cfg: SceneConfig) -> dict:
    """HDRI kitchen: environment light + background, glossy textured counter, opaque clutter placed
    behind and beside the glass object (never between it and the camera orbit, |az| <= 45 deg)."""
    T = mi.ScalarTransform4f
    rng = np.random.default_rng(cfg.clutter_seed)
    out = {"env": {"type": "envmap", "filename": cfg.hdri,
                   "to_world": T().rotate([0, 1, 0], cfg.hdri_rot_deg)}}
    counter_bsdf = {"type": "pplastic", "alpha": 0.15,
                    "diffuse_reflectance": {"type": "bitmap", "filename": cfg.counter_tex,
                                            "to_uv": mi.ScalarTransform4f().scale([3, 3, 1])}}
    out["counter"] = {"type": "rectangle", "to_world": T().translate([0, 0, -0.5]) @ T().rotate([1, 0, 0], -90) @ T().scale([3, 1.6, 1]),
                      "bsdf": counter_bsdf}
    placed = [(0.0, 0.0, 0.42)]  # the glass object's footprint
    items = list(rng.choice(CLUTTER, size=int(rng.integers(5, 8)), replace=True))
    for i, kind in enumerate(items):
        for _ in range(60):
            if rng.random() < 0.6:  # behind the object: seen through the glass
                x, z = rng.uniform(-1.1, 1.1), rng.uniform(-1.6, -0.55)
            else:                   # beside it
                x, z = rng.choice([-1, 1]) * rng.uniform(0.75, 1.25), rng.uniform(-0.6, 0.0)
            d, r = _clutter_item(mi, kind, np.random.default_rng(rng.integers(1 << 30)), f"clutter{i}", x, z)
            if all(np.hypot(x - px, z - pz) > r + pr + 0.03 for px, pz, pr in placed):
                placed.append((x, z, r)); out.update(d)
                break
    return out


def build_scene(mi, cfg: SceneConfig, object_only: bool = False):
    T = mi.ScalarTransform4f
    o, t, up = _camera(cfg)
    scene = {
        "type": "scene",
        "sensor": {
            "type": "perspective", "fov": cfg.fov, "fov_axis": "x",
            "to_world": T().look_at(origin=o.tolist(), target=t.tolist(), up=up.tolist()),
            "film": {"type": "hdrfilm", "width": cfg.size, "height": cfg.size,
                     "pixel_format": "rgb", "rfilter": {"type": "box"}},
            "sampler": {"type": "independent", "sample_count": cfg.spp},
        },
    }
    scene.update(object_shapes(mi, cfg.shape, _bsdf(cfg), cfg.rotation_deg, cfg.mesh_path, cfg.fill, cfg.liquid))
    if object_only:
        return mi.load_dict(scene)
    if cfg.scene == "kitchen":
        scene.update(_kitchen(mi, cfg))
        scene["integrator"] = {"type": "stokes", "integrator": {"type": "path", "max_depth": 16}}
        return mi.load_dict(scene)
    tex = _texture(mi, cfg)
    scene["ground"] = {"type": "rectangle", "to_world": T().rotate([1, 0, 0], -90).scale(4),
                       "bsdf": {"type": "diffuse", "reflectance": tex}}
    if cfg.light == "monitor":
        # Lighting B: a large uniform white monitor right behind the object. LCDs emit linearly
        # polarized light; model it as an emitter with a linear polarizer sheet just in front.
        mon = T().translate([0, 1.0, -1.2]).scale([1.8, 1.4, 1])
        scene["monitor"] = {"type": "rectangle", "to_world": mon,
                            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": cfg.light_radiance * 2}}}
        if cfg.light_pol_deg is not None:
            scene["monitor_polarizer"] = {"type": "rectangle", "to_world": T().translate([0, 0, 0.02]) @ mon,
                                          "bsdf": {"type": "polarizer", "theta": float(cfg.light_pol_deg)}}
        scene["ambient"] = {"type": "constant", "radiance": {"type": "rgb", "value": 0.01}}
    else:
        scene["backdrop"] = {"type": "rectangle", "to_world": T().translate([0, 2, -1.2]).scale(4),
                             "bsdf": {"type": "diffuse", "reflectance": tex}}
        # large softbox to the side and slightly in front, as in lighting A
        scene["softbox"] = {"type": "rectangle",
                            "to_world": T().look_at(origin=[-2.0, 1.8, 1.2], target=[0, 0.4, 0], up=[0, 1, 0]).scale(1.2),
                            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": cfg.light_radiance}}}
        scene["ambient"] = {"type": "constant", "radiance": {"type": "rgb", "value": 0.03}}
    scene["integrator"] = {"type": "stokes", "integrator": {"type": "path", "max_depth": 16}}
    return mi.load_dict(scene)


# ---------------------------------------------------------------- render

def camera_frame(cfg: SceneConfig):
    """Camera origin, and OpenCV axes (right, down, forward) as world vectors."""
    o, t, up = _camera(cfg)
    f = (t - o) / np.linalg.norm(t - o)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return o, r, d, f


def intrinsics(cfg: SceneConfig) -> np.ndarray:
    fx = 0.5 * cfg.size / np.tan(np.radians(cfg.fov) / 2)
    c = (cfg.size - 1) / 2
    return np.array([[fx, 0, c], [0, fx, c], [0, 0, 1.0]])


MAX_SAMPLES_PER_LAUNCH = 2 ** 23


def render_stokes(mi, cfg: SceneConfig, seed: int = 0) -> np.ndarray:
    """Linear Stokes (3, H, W, 3): S0, S1, S2 per RGB channel, in the repo's AoLP convention."""
    scene = build_scene(mi, cfg)
    # Bound memory per launch (and, on Metal, avoid its worst failure mode where large
    # launches return S1 = S2 = 0). Passes use distinct seeds and are averaged.
    spp_pass = max(1, min(cfg.spp, MAX_SAMPLES_PER_LAUNCH // (cfg.size * cfg.size)))
    n_pass = -(-cfg.spp // spp_pass)
    out = sum(np.array(mi.render(scene, spp=spp_pass, seed=seed * 1000 + k), dtype=np.float64)
              for k in range(n_pass)) / n_pass
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)  # rare NaN paths through glass
    return np.stack([out[..., _S0], out[..., _S1], -out[..., _S2]])


def render_gt(mi, cfg: SceneConfig) -> dict:
    """First-surface GT (what a spray-coated capture would give): normals, depth, mask, K."""
    aov = mi.load_dict({"type": "aov", "aovs": "p:position,n:sh_normal"})
    g = np.array(mi.render(build_scene(mi, cfg, object_only=True), integrator=aov, spp=1), dtype=np.float64)
    g = g[..., -6:]  # some versions prepend RGB(A); the AOVs are always last
    p, n = g[..., 0:3], g[..., 3:6]
    mask = np.linalg.norm(n, axis=-1) > 0.5
    o, r, d, f = camera_frame(cfg)
    nc = np.stack([n @ r, n @ d, n @ f], -1)
    nc /= np.maximum(np.linalg.norm(nc, axis=-1, keepdims=True), 1e-12)
    nc[~mask] = 0.0
    depth = np.where(mask, (p - o) @ f, np.nan)
    if cfg.scene == "kitchen":  # clutter may hide parts of the object: keep only visible object pixels
        full = np.array(mi.render(build_scene(mi, cfg), integrator=mi.load_dict({"type": "aov", "aovs": "p:position"}),
                                  spp=1), dtype=np.float64)[..., -3:]
        d_full = (full - o) @ f
        mask = mask & (np.abs(d_full - np.nan_to_num(depth)) < 1e-3)
        nc[~mask] = 0.0
        depth = np.where(mask, depth, np.nan)
    return {"normals": nc, "depth": depth, "mask": mask, "K": intrinsics(cfg)}


def polarizer_images(S: np.ndarray, angles_rad) -> np.ndarray:
    """Ideal linear polarizer at each angle: I = 0.5 (S0 + S1 cos 2t + S2 sin 2t). Returns (K, H, W, 3)."""
    return np.stack([0.5 * (S[0] + S[1] * np.cos(2 * t) + S[2] * np.sin(2 * t)) for t in angles_rad])
