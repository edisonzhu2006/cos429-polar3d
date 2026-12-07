# GenAI: implemented with GenAI assistance; we specified the design and reviewed the code.
"""Polarized Mitsuba 3 renderer for the synthetic transparent-object dataset.

Builds a scene (one hero object plus either a "lab" stage or a cluttered "kitchen"
counter), path-traces it with Mitsuba's ``stokes`` integrator, and returns per-pixel
Stokes vectors (S0, S1, S2) per RGB channel. `render_gt` renders first-surface
depth and normals for the same camera. `polarizer_images` turns Stokes into the
images a camera would see through a rotating linear polarizer.
`scripts/render_mitsuba.py` drives this to write the captures that every
downstream experiment (SfP, VGGT input variants, fusion) reads.

Conventions: world is y-up, objects stand on the y = 0 plane, scene units are
roughly the object height (~1). Camera-frame outputs (normals, depth, AoLP) use
OpenCV axes: x right, y down, z forward.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Polarized spectral variants in order of preference: GPU, then CPU JIT, then scalar CPU.
VARIANTS = ("cuda_ad_spectral_polarized", "llvm_ad_spectral_polarized", "scalar_spectral_polarized")

# Channel layout of the ``stokes`` integrator output: 0:3 is the plain RGB image,
# then S0, S1, S2 (and S3, unused) as RGB triplets.
_S0, _S1, _S2 = slice(3, 6), slice(6, 9), slice(9, 12)


def init_mitsuba(variant: str | None = None):
    """Import Mitsuba and set the requested variant, or the first usable one in VARIANTS.

    Returns the ``mitsuba`` module. A variant can be compiled in yet still fail to set
    (e.g. no CUDA driver), so failures fall through to the next candidate.
    """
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
        except Exception:
            continue
    raise RuntimeError(f"no usable polarized Mitsuba variant among {mi.variants()}")


def _arc(r0, y0, r1, y1, n=24):
    """n (r, y) points from (r0, y0) to (r1, y1): y linear, r cosine-eased, for a smooth shoulder."""
    t = np.linspace(0, 1, n)
    s = 0.5 - 0.5 * np.cos(np.pi * t)
    return np.stack([r0 + (r1 - r0) * s, y0 + (y1 - y0) * t], -1)


def _profiles():
    """Return lathe profiles for every surface-of-revolution shape.

    Each shape is a list of polylines of (r, y) points (radius from the y axis,
    height). Each polyline becomes one mesh when revolved (see `_lathe_segment`).
    Hollow vessels are ordered: base disk, outer wall, rim, inner wall, inner floor,
    so index 3 is always the inner wall, which `liquid_profile` relies on.
    """
    # R: outer radius, H: height, w: wall thickness, b: inner floor height.
    R, H, w, b = 0.32, 0.85, 0.025, 0.06
    cup = [[(0, 0), (R, 0)], [(R, 0), (R, H)], [(R, H), (R - w, H)],
           [(R - w, H), (R - w, b)], [(R - w, b), (0, b)]]
    rod = [[(0, 0), (R, 0)], [(R, 0), (R, H)], [(R, H), (0, H)]]
    # Bottle: body radius Rb, neck radius rn, wall w2; the shoulder is an eased arc.
    Rb, rn, w2 = 0.26, 0.07, 0.02
    outer = np.concatenate([[(Rb, 0.0), (Rb, 0.55)], _arc(Rb, 0.55, rn, 0.85)[1:], [(rn, 1.1)]])
    inner = np.concatenate([[(rn - w2, 1.1)], _arc(rn - w2, 0.85, Rb - w2, 0.55)[:-1], [(Rb - w2, 0.55), (Rb - w2, b)]])
    bottle = [[(0, 0), (Rb, 0)], outer.tolist(), [(rn, 1.1), (rn - w2, 1.1)], inner.tolist(), [(Rb - w2, b), (0, b)]]
    shapes = {"cup": cup, "cylinder": rod, "bottle": bottle}

    def vessel(r_of_y, top, w, base, n=40):
        """Hollow vessel from an outer-radius function r_of_y, height top, wall w, inner floor at base."""
        ys = np.linspace(0, top, n)
        outer = [(float(r_of_y(y)), float(y)) for y in ys]
        inner = [(float(r_of_y(y)) - w, float(y)) for y in ys[::-1] if y >= base] + [(float(r_of_y(base)) - w, base)]
        return [[(0, 0), outer[0]], outer, [outer[-1], inner[0]], inner, [inner[-1], (0, base)]]

    shapes["bowl"] = vessel(lambda y: 0.14 + 0.30 * np.sin(0.5 * np.pi * y / 0.42), 0.42, 0.02, 0.04)
    shapes["vase"] = vessel(lambda y: 0.17 + 0.09 * np.sin(np.pi * (1.6 * y - 0.1)), 1.0, 0.015, 0.05)
    shapes["flask"] = vessel(lambda y: 0.30 - 0.22 * np.clip(y / 0.6, 0, 1) ** 0.8, 1.0, 0.018, 0.04)
    # Wine glass bowl: outer radius swells from the stem top (y=0.45) and pulls in
    # slightly toward the rim; inner surface is 0.012 inside, with its floor at y=0.49.
    yb = np.linspace(0.45, 0.95, 30)
    r_out = 0.025 + 0.20 * np.sin(np.pi * np.clip((yb - 0.45) / 0.36, 0, 0.5)) ** 0.9 - 0.04 * np.clip((yb - 0.75) / 0.2, 0, 1)
    bowl_out = list(zip(r_out, yb))
    bowl_in = [(r - 0.012, y) for r, y in bowl_out[::-1] if y >= 0.49] + [(0, 0.49)]
    shapes["jar"] = vessel(lambda y: 0.22 - 0.05 * np.clip((y - 0.5) / 0.08, 0, 1), 0.66, 0.018, 0.04)
    shapes["carafe"] = vessel(lambda y: np.where(y < 0.62, 0.09 + 0.17 * np.sin(np.pi * np.clip(y / 0.7, 0, 1)) ** 0.8,
                                                 0.075 + 0.01 * (y - 0.62)), 1.05, 0.014, 0.04, n=60)
    # Foot disk + stem as one polyline, then bowl outer, rim, bowl inner (index 3).
    shapes["wineglass"] = [[(0, 0), (0.2, 0), (0.2, 0.012), (0.03, 0.035), (0.025, 0.45)],
                           bowl_out, [bowl_out[-1], bowl_in[0]], bowl_in]
    return shapes


LATHE_SHAPES = tuple(_profiles())


def _lathe_segment(mi, name, seg, bsdf: dict, rotation_deg: float = 0.0, n_theta=160):
    """Revolve one (r, y) polyline around the y axis into a triangle mesh.

    Points with r = 0 collapse to a single on-axis vertex, and the degenerate
    triangles that produces are dropped.
    """
    seg = np.asarray(seg, dtype=np.float64)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    verts, idx = [], np.zeros((len(seg), n_theta), dtype=np.int64)
    for i, (r, y) in enumerate(seg):
        if r < 1e-9:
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
    """Build a Mitsuba Mesh from numpy verts (N, 3) and faces (M, 3), rotated by rotation_deg about +y.

    smooth=True shares vertices and uses interpolated vertex normals (smooth glass).
    smooth=False gives each face its own three vertices and no vertex normals, so
    facets stay sharp (gem, prism).
    """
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
    """Triangulate an nu x nv vertex grid (index i * nv + j), optionally wrapping either axis."""
    f = []
    for i in range(nu if wrap_u else nu - 1):
        for j in range(nv if wrap_v else nv - 1):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = i * nv + (j + 1) % nv, ((i + 1) % nu) * nv + (j + 1) % nv
            f += [(a, b, d), (a, d, c)]
    return np.array(f)


def _tube(curve, radius, n_ring=24):
    """Sweep a circle of `radius` along a closed (N, 3) curve; returns (verts, faces).

    Uses a parallel-transport frame (project the previous normal off each new
    tangent) so the tube does not twist. Faces are flipped to point outward.
    """
    N = len(curve)
    t = np.roll(curve, -1, 0) - np.roll(curve, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    ref = np.array([0.0, 1.0, 0.0]) if abs(t[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    nrm, out = [], []
    n = np.cross(t[0], ref); n /= np.linalg.norm(n)
    for i in range(N):
        n = n - t[i] * (n @ t[i]); n /= np.linalg.norm(n); nrm.append(n)
    b = np.cross(t, np.array(nrm))
    ang = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    for i in range(N):
        out += [curve[i] + radius * (np.cos(a) * nrm[i] + np.sin(a) * b[i]) for a in ang]
    return np.array(out), _grid_faces(N, n_ring, True, True)[:, [0, 2, 1]]


def _radial_solid(r_of, ys, n_theta=160):
    """Closed solid around the y axis whose radius r_of(theta, y) may vary with angle, capped top and bottom."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    V = [(r_of(t, y) * np.cos(t), y, -r_of(t, y) * np.sin(t)) for y in ys for t in th]
    V = np.array(V + [(0, ys[0], 0), (0, ys[-1], 0)])
    F = [tuple(x) for x in _grid_faces(len(ys), n_theta, False, True)[:, [0, 2, 1]]]
    nb, nt = len(V) - 2, len(V) - 1
    top = (len(ys) - 1) * n_theta
    F += [(nb, (j + 1) % n_theta, j) for j in range(n_theta)]
    F += [(nt, top + j, top + (j + 1) % n_theta) for j in range(n_theta)]
    return V, np.array(F)


def _procedural(shape):
    """Return (verts, faces, smooth) for a non-lathe shape, translated to rest on y = 0."""
    if shape == "torus":
        # Torus standing upright in the xy plane, tilted 20 deg about x so it is not edge-on.
        u = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        V, F = _tube(np.stack([0.3 * np.cos(u), 0.3 * np.sin(u), 0 * u], 1), 0.09, 32)
        c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
        V = V @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T
        return V - [0, V[:, 1].min(), 0], F, True
    if shape == "knot":
        u = np.linspace(0, 2 * np.pi, 300, endpoint=False)
        # Standard trefoil knot parametrization.
        C = np.stack([np.sin(u) + 2 * np.sin(2 * u), np.cos(u) - 2 * np.cos(2 * u), -np.sin(3 * u)], 1) * 0.11
        V, F = _tube(C, 0.055, 24)
        return V - [0, V[:, 1].min(), 0], F, True
    if shape == "ellipsoid":
        u, v = np.linspace(0, 2 * np.pi, 96, endpoint=False), np.linspace(0, np.pi, 49)
        V = [(0.38 * np.sin(b) * np.cos(a), 0.3 * np.cos(b), 0.2 * np.sin(b) * np.sin(a)) for a in u for b in v]
        V = np.array(V); F = _grid_faces(96, 49, True, False)[:, [0, 2, 1]]
        return V - [0, V[:, 1].min(), 0], F, True
    if shape == "fluted":
        # 8 vertical flutes, tapering by 25% toward the top.
        V, F = _radial_solid(lambda t, y: 0.2 * (1 + 0.12 * np.cos(8 * t)) * (1 - 0.25 * y), np.linspace(0, 0.9, 40))
        return V, F, True
    if shape == "gem":
        # Icosahedron (golden-ratio vertices), scaled to radius 0.38, faceted.
        g = (1 + 5 ** 0.5) / 2
        V = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
                      (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)], float)
        F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                      (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                      (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
        V = V / np.linalg.norm(V[0]) * 0.38
        a = np.radians(20); V = V @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T
        return V - [0, V[:, 1].min(), 0], F, False
    if shape == "prism":
        # Upright triangular prism, faceted.
        a = np.radians([90, 210, 330]); r, h = 0.32, 0.8
        B = np.stack([r * np.cos(a), 0 * a, r * np.sin(a)], 1); T_ = B + [0, h, 0]
        V = np.vstack([B, T_])
        F = np.array([(0, 2, 1), (3, 4, 5), (0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (2, 0, 3), (2, 3, 5)])
        return V, F, False
    if shape == "lens":
        # Biconvex lens facing the camera (+z): two spherical caps of radius R_ over an
        # aperture of radius rad, edge thickness 2 * edge, raised so its rim touches y = 0.
        R_, rad, edge, th = 0.9, 0.36, 0.015, np.linspace(0, 2 * np.pi, 120, endpoint=False)
        rr = np.linspace(rad, 0, 30)
        z = edge + np.sqrt(R_ ** 2 - rr ** 2) - np.sqrt(R_ ** 2 - rad ** 2)
        rows = [(r, zz) for r, zz in zip(rr[::-1], -z[::-1])] + [(rad, 0.0)] + [(r, zz) for r, zz in zip(rr, z)]
        rows = rows[1:-1]
        V = np.array([(r * np.cos(t), r * np.sin(t), zz) for r, zz in rows for t in th])
        n = len(rows)
        F = list(map(tuple, _grid_faces(n, 120, False, True)))
        V = np.vstack([V, [(0, 0, -z[-1]), (0, 0, z[-1])]])
        pb, pf, last = len(V) - 2, len(V) - 1, (n - 1) * 120
        F += [(pb, j, (j + 1) % 120) for j in range(120)] + [(pf, last + (j + 1) % 120, last + j) for j in range(120)]
        return V + [0, rad, 0], np.array(F), True
    raise KeyError(shape)


# "mug" is listed here so SHAPES includes it, but it is built separately in
# `_object_shapes` (lathe cup + tube handle), not by `_procedural`.
PROCEDURAL = ("torus", "knot", "ellipsoid", "fluted", "gem", "prism", "lens", "mug")
SHAPES = ("sphere", "cube") + LATHE_SHAPES + PROCEDURAL


# Liquid BSDFs. ext_ior is 1.0 because the liquid is separated from the glass by a
# thin air gap (see `liquid_profile`), not in optical contact with it.
LIQUIDS = {
    "water": {"type": "dielectric", "int_ior": 1.333, "ext_ior": 1.0},
    "wine": {"type": "dielectric", "int_ior": 1.34, "ext_ior": 1.0,
             "specular_transmittance": {"type": "rgb", "value": [0.45, 0.03, 0.08]}},
}


def liquid_profile(shape: str, fill: float, gap: float = 0.003):
    """Lathe profile of liquid filling a vessel's cavity to `fill` (fraction of cavity height).

    Follows the vessel's inner wall (profile index 3), inset by `gap` so the liquid
    and glass surfaces never coincide (coincident surfaces confuse the path tracer).
    Returns three polylines: bottom disk, side wall, flat top surface.
    """
    inner = np.asarray(_profiles()["cup" if shape == "mug" else shape][3], float)[::-1]
    y0, y1 = inner[:, 1].min(), inner[:, 1].max()
    yf = y0 + fill * (y1 - y0)
    ys = np.linspace(y0 + gap, yf, 30)
    order = np.argsort(inner[:, 1])
    r = np.interp(ys, inner[order, 1], inner[order, 0]) - gap
    r = np.clip(r, 0.0, None)
    return [[(0.0, ys[0]), (r[0], ys[0])], list(zip(r, ys)), [(r[-1], ys[-1]), (0.0, ys[-1])]]


def object_shapes(mi, shape: str, bsdf: dict, rotation_deg: float = 0.0, mesh_path: str | None = None,
                  fill: float = 0.0, liquid: str = "water") -> dict:
    """Scene-dict entries for the hero object (and its liquid when fill > 0), keyed by shape id."""
    out = _object_shapes(mi, shape, bsdf, rotation_deg, mesh_path)
    if fill > 0:
        for k, seg in enumerate(liquid_profile(shape, fill)):
            out[f"liquid{k}"] = _lathe_segment(mi, f"liquid{k}", seg, LIQUIDS[liquid], rotation_deg)
    return out


def _object_shapes(mi, shape: str, bsdf: dict, rotation_deg: float = 0.0, mesh_path: str | None = None) -> dict:
    """Scene-dict entries for the hero object alone. Values are dicts or prebuilt Mesh objects."""
    T = mi.ScalarTransform4f
    rot = T().rotate([0, 1, 0], rotation_deg)
    if mesh_path:
        kind = mesh_path.rsplit(".", 1)[-1].lower()
        m = mi.load_dict({"type": kind, "filename": mesh_path})
        bb = m.bbox()
        lo, hi = np.array(bb.min), np.array(bb.max)
        # Normalize an external mesh: largest extent 1, centered in x/z, resting on y = 0.
        s = 1.0 / float(np.max(hi - lo))
        c = (lo + hi) / 2
        to_world = rot @ T().scale(s) @ T().translate([-c[0], -lo[1], -c[2]])
        return {"obj": {"type": kind, "filename": mesh_path, "to_world": to_world, "bsdf": bsdf}}
    if shape == "sphere":
        return {"obj": {"type": "sphere", "radius": 0.35, "center": [0, 0.35, 0], "bsdf": bsdf}}
    if shape == "cube":
        return {"obj": {"type": "cube", "bsdf": bsdf,
                        "to_world": rot @ T().rotate([0, 1, 0], 30) @ T().translate([0, 0.3, 0]) @ T().scale(0.3)}}
    if shape == "mug":
        out = {f"obj{k}": _lathe_segment(mi, f"obj{k}", seg, bsdf, rotation_deg) for k, seg in enumerate(_profiles()["cup"])}
        u = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        Vh, Fh = _tube(np.stack([0.46 + 0.1 * np.cos(u), 0.42 + 0.22 * np.sin(u), 0 * u], 1), 0.035, 20)
        out["handle"] = _mk_mesh(mi, "handle", Vh, Fh, bsdf, rotation_deg)
        return out
    if shape in PROCEDURAL:
        V, F, smooth = _procedural(shape)
        F = np.asarray(F)
        # Signed volume via the divergence theorem; if negative the winding is inside-out,
        # so flip it. Dielectrics use the normal to decide inside vs outside.
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
            F = F[:, [0, 2, 1]]
        return {"obj": _mk_mesh(mi, "obj", V, F, bsdf, rotation_deg, smooth)}
    return {f"obj{k}": _lathe_segment(mi, f"obj{k}", seg, bsdf, rotation_deg)
            for k, seg in enumerate(_profiles()[shape])}


@dataclass
class SceneConfig:
    """Everything that defines one render. Angles are in degrees, distances in scene units.

    scene="lab" uses background/light/light_pol_deg; scene="kitchen" uses
    hdri/hdri_rot_deg/counter_tex/clutter_seed instead. fov is horizontal.
    light_pol_deg=None means the monitor light is unpolarized.
    """
    shape: str = "sphere"
    mesh_path: str | None = None
    material: str = "glass"
    ior: float = 1.5
    background: str = "dark"
    rotation_deg: float = 0.0
    size: int = 512
    spp: int = 256
    fov: float = 28.0
    distance: float = 3.2
    elevation_deg: float = 30.0
    light_radiance: float = 3.0
    camera_azimuth_deg: float = 0.0
    light: str = "softbox"
    light_pol_deg: float | None = None
    scene: str = "lab"
    hdri: str | None = None
    hdri_rot_deg: float = 0.0
    counter_tex: str | None = None
    clutter_seed: int = 0
    fill: float = 0.0
    liquid: str = "water"


def _camera(cfg: SceneConfig):
    """Return (origin, target, up) for a camera orbiting the object.

    Azimuth 0 looks from +z toward -z; positive azimuth swings toward +x. The target
    sits 0.4 above the floor, roughly the middle of a ~0.85-tall object.
    """
    e = np.radians(cfg.elevation_deg)
    target = np.array([0.0, 0.4, 0.0])
    a = np.radians(cfg.camera_azimuth_deg)
    origin = target + cfg.distance * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    return origin, target, np.array([0.0, 1.0, 0.0])


def _bsdf(cfg: SceneConfig) -> dict:
    """Mitsuba BSDF for the hero object.

    glass/tinted/frosted are transparent dielectrics. "twin" is an opaque grey
    polarized plastic with the same geometry, the diffuse-SfP reference case; "black"
    is a near-black glossy plastic where specular polarization dominates.
    """
    if cfg.material == "glass":
        return {"type": "dielectric", "int_ior": cfg.ior, "ext_ior": 1.0}
    if cfg.material == "tinted":
        return {"type": "dielectric", "int_ior": cfg.ior, "ext_ior": 1.0,
                "specular_transmittance": {"type": "rgb", "value": [0.35, 0.75, 0.4]}}
    if cfg.material == "frosted":
        return {"type": "roughdielectric", "distribution": "ggx", "alpha": 0.15, "int_ior": cfg.ior, "ext_ior": 1.0}
    if cfg.material == "twin":
        return {"type": "pplastic", "diffuse_reflectance": {"type": "rgb", "value": [0.6, 0.6, 0.58]},
                "alpha": 0.3, "int_ior": cfg.ior}
    if cfg.material == "black":
        return {"type": "pplastic", "diffuse_reflectance": {"type": "rgb", "value": [0.02, 0.02, 0.02]},
                "alpha": 0.05, "int_ior": cfg.ior}
    raise ValueError(cfg.material)


def _texture(mi, cfg: SceneConfig):
    """Ground/backdrop texture: near-black for "dark", else a fixed procedural pattern.

    The textured pattern (light grey with thousands of dark text-like dashes plus a
    few colored patches, seed 0 so identical across renders) gives refraction
    something visible to distort.
    """
    if cfg.background == "dark":
        return {"type": "rgb", "value": 0.02}
    rng = np.random.default_rng(0)
    img = np.full((1024, 1024, 3), 0.75, np.float32)
    for _ in range(2500):
        y, x = rng.integers(0, 1010, 2)
        h, wd = rng.integers(3, 10), rng.integers(8, 60)
        img[y:y + h, x:x + wd] = rng.uniform(0.02, 0.2)
    for _ in range(12):
        y, x = rng.integers(0, 850, 2)
        img[y:y + rng.integers(60, 170), x:x + rng.integers(60, 170)] = rng.uniform(0.05, 0.7, 3)
    return {"type": "bitmap", "bitmap": mi.Bitmap(img), "filter_type": "bilinear"}


def _pp(rgb, alpha=0.2):
    """Shorthand for a polarized-plastic BSDF of color rgb and roughness alpha."""
    return {"type": "pplastic", "diffuse_reflectance": {"type": "rgb", "value": list(rgb)}, "alpha": alpha}


def _clutter_item(mi, kind, rng, name, x, z):
    """Build one opaque kitchen prop at floor position (x, z).

    Returns (scene-dict entries, footprint radius); the radius is used by `_kitchen`
    to keep props from overlapping.
    """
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
    if kind == "bottle":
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
    if kind == "board":
        w, l_ = float(rng.uniform(0.3, 0.4)), float(rng.uniform(0.22, 0.3))
        return {name: {"type": "cube", "bsdf": _pp((0.55, 0.38, 0.22), 0.3),
                       "to_world": T().translate([x, 0.02, z]) @ T().rotate([0, 1, 0], rot) @ T().scale([w, 0.02, l_])}}, max(w, l_)
    raise ValueError(kind)


def _shift(mi, d, x, z, bsdf):
    """Translate prebuilt meshes by (x, 0, z) by rebuilding them with offset vertices."""
    out = {}
    for k, m in d.items():
        pr = mi.traverse(m)
        v = np.array(pr["vertex_positions"]).reshape(-1, 3) + [x, 0, z]
        f = np.array(pr["faces"]).reshape(-1, 3)
        out[k] = _mk_mesh(mi, k, v, f, bsdf)
    return out


# Prop types sampled with replacement; fruit is listed twice to make it twice as likely.
CLUTTER = ("mug", "bowl", "plate", "bottle", "can", "fruit", "fruit", "board")


def _kitchen(mi, cfg: SceneConfig) -> dict:
    """Kitchen environment: HDRI lighting, a textured counter, and 5-7 random props.

    Everything is drawn from rng(clutter_seed), so a seed fully determines the layout.
    """
    T = mi.ScalarTransform4f
    rng = np.random.default_rng(cfg.clutter_seed)
    out = {"env": {"type": "envmap", "filename": cfg.hdri,
                   "to_world": T().rotate([0, 1, 0], cfg.hdri_rot_deg)}}
    counter_bsdf = {"type": "pplastic", "alpha": 0.15,
                    "diffuse_reflectance": {"type": "bitmap", "filename": cfg.counter_tex,
                                            "to_uv": mi.ScalarTransform4f().scale([3, 3, 1])}}
    # Unit rectangle scaled to 6 x 3.2, laid flat (normal +y), shifted back so most of
    # it is behind the object where the camera sees it.
    out["counter"] = {"type": "rectangle", "to_world": T().translate([0, 0, -0.5]) @ T().rotate([1, 0, 0], -90) @ T().scale([3, 1.6, 1]),
                      "bsdf": counter_bsdf}
    # (x, z, radius) of occupied spots; the hero object at the origin is reserved first.
    placed = [(0.0, 0.0, 0.42)]
    items = list(rng.choice(CLUTTER, size=int(rng.integers(5, 8)), replace=True))
    for i, kind in enumerate(items):
        # Rejection-sample a non-overlapping spot: 60% behind the object, 40% beside it.
        # A prop that finds no free spot in 60 tries is dropped.
        for _ in range(60):
            if rng.random() < 0.6:
                x, z = rng.uniform(-1.1, 1.1), rng.uniform(-1.6, -0.55)
            else:
                x, z = rng.choice([-1, 1]) * rng.uniform(0.75, 1.25), rng.uniform(-0.6, 0.0)
            d, r = _clutter_item(mi, kind, np.random.default_rng(rng.integers(1 << 30)), f"clutter{i}", x, z)
            if all(np.hypot(x - px, z - pz) > r + pr + 0.03 for px, pz, pr in placed):
                placed.append((x, z, r)); out.update(d)
                break
    return out


def build_scene(mi, cfg: SceneConfig, object_only: bool = False):
    """Load the Mitsuba scene for cfg. object_only=True drops everything but camera and object (for GT)."""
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
        # stokes wraps a path tracer and outputs Stokes vectors; glass needs many bounces.
        scene["integrator"] = {"type": "stokes", "integrator": {"type": "path", "max_depth": 16}}
        return mi.load_dict(scene)
    tex = _texture(mi, cfg)
    scene["ground"] = {"type": "rectangle", "to_world": T().rotate([1, 0, 0], -90).scale(4),
                       "bsdf": {"type": "diffuse", "reflectance": tex}}
    # Lighting B: a bright screen behind the object, optionally behind a linear polarizer
    # sheet 2 cm in front of it, so polarized backlight shows through the glass.
    if cfg.light == "monitor":
        mon = T().translate([0, 1.0, -1.2]).scale([1.8, 1.4, 1])
        scene["monitor"] = {"type": "rectangle", "to_world": mon,
                            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": cfg.light_radiance * 2}}}
        if cfg.light_pol_deg is not None:
            scene["monitor_polarizer"] = {"type": "rectangle", "to_world": T().translate([0, 0, 0.02]) @ mon,
                                          "bsdf": {"type": "polarizer", "theta": float(cfg.light_pol_deg)}}
        scene["ambient"] = {"type": "constant", "radiance": {"type": "rgb", "value": 0.01}}
    else:
        # Lighting A: textured backdrop wall plus an area softbox up and to the front-left.
        scene["backdrop"] = {"type": "rectangle", "to_world": T().translate([0, 2, -1.2]).scale(4),
                             "bsdf": {"type": "diffuse", "reflectance": tex}}
        scene["softbox"] = {"type": "rectangle",
                            "to_world": T().look_at(origin=list(SOFTBOX_ORIGIN), target=list(SOFTBOX_TARGET), up=[0, 1, 0]).scale(SOFTBOX_HALF),
                            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": cfg.light_radiance}}}
        scene["ambient"] = {"type": "constant", "radiance": {"type": "rgb", "value": 0.03}}
    scene["integrator"] = {"type": "stokes", "integrator": {"type": "path", "max_depth": 16}}
    return mi.load_dict(scene)


def camera_frame(cfg: SceneConfig):
    """Return (origin, right, down, forward) world-space camera axes in the OpenCV convention."""
    o, t, up = _camera(cfg)
    f = (t - o) / np.linalg.norm(t - o)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return o, r, d, f


# Decision: the softbox panel sits inside the camera orbit (2.7 vs 3.2 units from the target), so cameras
# behind it see only its unlit back. The panel stays where the dataset was rendered and those views are
# skipped (softbox_blocked_fraction), instead of moving it, so existing captures remain reproducible.
SOFTBOX_ORIGIN = (-2.0, 1.8, 1.2)
SOFTBOX_TARGET = (0.0, 0.4, 0.0)
SOFTBOX_HALF = 1.2
ARC_AZ = {"dark": (-60, -30, 0, 30, 60), "textured": (-30, 0, 30)}


def softbox_blocked_fraction(cfg: SceneConfig, n: int = 96) -> float:
    """Fraction of the image in which the softbox panel hides the scene (0 for other lighting)."""
    if cfg.scene != "lab" or cfg.light != "softbox":
        return 0.0
    o, right, down, fwd = camera_frame(cfg)
    c = np.array(SOFTBOX_ORIGIN)
    nrm = np.array(SOFTBOX_TARGET) - c
    nrm /= np.linalg.norm(nrm)
    ex = np.cross([0.0, 1.0, 0.0], nrm)
    ex /= np.linalg.norm(ex)
    ey = np.cross(nrm, ex)
    u = (np.arange(n) + 0.5) / n * 2 - 1
    uu, vv = np.meshgrid(u, u)
    k = np.tan(np.radians(cfg.fov) / 2)
    d = fwd + k * (uu[..., None] * right + vv[..., None] * down)
    denom = d @ nrm
    t = ((c - o) @ nrm) / np.where(np.abs(denom) < 1e-12, np.nan, denom)
    q = o + t[..., None] * d - c
    hit = (t > 0) & (np.abs(q @ ex) <= SOFTBOX_HALF) & (np.abs(q @ ey) <= SOFTBOX_HALF)
    return float(hit.mean())


def softbox_view_blocked(az: float, el: float) -> bool:
    """True if the softbox panel hides any part of the view from this camera azimuth/elevation."""
    return softbox_blocked_fraction(SceneConfig(camera_azimuth_deg=float(az), elevation_deg=float(el), light="softbox")) > 0


def row_blocked(r: dict) -> bool:
    """True for a results row from a softbox-lit lab scene whose view the panel hides.

    Rows of a multi-view set carry no azimuth; they are blocked if any view of the set's arc is.
    """
    bg = r.get("background")
    if bg not in ARC_AZ:
        return False
    azs = [r["az"]] if "az" in r else ARC_AZ[bg]
    return any(softbox_view_blocked(a, r["el"]) for a in azs)


def intrinsics(cfg: SceneConfig) -> np.ndarray:
    """3x3 pinhole K for the square film: focal length from the horizontal fov, principal point at the image center."""
    fx = 0.5 * cfg.size / np.tan(np.radians(cfg.fov) / 2)
    c = (cfg.size - 1) / 2
    return np.array([[fx, 0, c], [0, fx, c], [0, 0, 1.0]])


# Cap on pixels x spp in a single mi.render call, to bound GPU memory; larger spp
# is split into several passes with different seeds and averaged.
MAX_SAMPLES_PER_LAUNCH = 2 ** 23


def render_stokes(mi, cfg: SceneConfig, seed: int = 0) -> np.ndarray:
    """Path-trace cfg and return linear Stokes of shape (3, H, W, 3): [S0, S1, S2] x RGB.

    S1/S2 are expressed so that AoLP = 0.5 * atan2(S2, S1) is measured in image
    coordinates (x right, y down), matching `camera_frame` and the GT normals.
    """
    scene = build_scene(mi, cfg)
    spp_pass = max(1, min(cfg.spp, MAX_SAMPLES_PER_LAUNCH // (cfg.size * cfg.size)))
    n_pass = -(-cfg.spp // spp_pass)
    out = sum(np.array(mi.render(scene, spp=spp_pass, seed=seed * 1000 + k), dtype=np.float64)
              for k in range(n_pass)) / n_pass
    # Zero out any NaN/inf samples so they do not poison downstream fits.
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    # Negate S2: Mitsuba's Stokes reference frame is y-up, ours is image y-down, and
    # flipping one axis flips the sign of the angle. tests/test_mitsuba.py checks this.
    return np.stack([out[..., _S0], out[..., _S1], -out[..., _S2]])


def render_gt(mi, cfg: SceneConfig) -> dict:
    """First-surface ground truth for the hero object, as if it were spray-coated opaque.

    Returns normals (H, W, 3) in the OpenCV camera frame (facing the camera, z < 0),
    depth (H, W) as z-distance along the optical axis (nan off-object), the boolean
    object mask, and intrinsics K. Pixels outside the mask have zero normals.
    """
    aov = mi.load_dict({"type": "aov", "aovs": "p:position,n:sh_normal"})
    g = np.array(mi.render(build_scene(mi, cfg, object_only=True), integrator=aov, spp=1), dtype=np.float64)
    # The AOV channels are appended last: position (3) then shading normal (3).
    g = g[..., -6:]
    p, n = g[..., 0:3], g[..., 3:6]
    # Background rays hit nothing and return a zero normal.
    mask = np.linalg.norm(n, axis=-1) > 0.5
    o, r, d, f = camera_frame(cfg)
    nc = np.stack([n @ r, n @ d, n @ f], -1)
    nc /= np.maximum(np.linalg.norm(nc, axis=-1, keepdims=True), 1e-12)
    nc[~mask] = 0.0
    depth = np.where(mask, (p - o) @ f, np.nan)
    # In the kitchen, props can occlude the object. Render positions of the full scene
    # and keep only pixels where the first hit is still the object (same depth).
    if cfg.scene == "kitchen":
        full = np.array(mi.render(build_scene(mi, cfg), integrator=mi.load_dict({"type": "aov", "aovs": "p:position"}),
                                  spp=1), dtype=np.float64)[..., -3:]
        d_full = (full - o) @ f
        mask = mask & (np.abs(d_full - np.nan_to_num(depth)) < 1e-3)
        nc[~mask] = 0.0
        depth = np.where(mask, depth, np.nan)
    return {"normals": nc, "depth": depth, "mask": mask, "K": intrinsics(cfg)}


def polarizer_images(S: np.ndarray, angles_rad) -> np.ndarray:
    """Intensity behind an ideal linear polarizer at each angle: 0.5 * (S0 + S1 cos 2t + S2 sin 2t).

    S is (3, ...); returns (len(angles), ...).
    """
    return np.stack([0.5 * (S[0] + S[1] * np.cos(2 * t) + S[2] * np.sin(2 * t)) for t in angles_rad])
