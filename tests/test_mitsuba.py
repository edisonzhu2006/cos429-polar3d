"""Convention checks for the Mitsuba renderer (skipped if mitsuba is not installed).

Uses the scalar CPU variant at tiny resolution so it is deterministic and fast.
"""
import numpy as np
import pytest

mi_mod = pytest.importorskip("mitsuba")

from polar3d import mitsuba_render as M  # noqa: E402
from polar3d.polarization import aolp, dolp  # noqa: E402
from polar3d.sfp import diffuse_dolp  # noqa: E402


@pytest.fixture(scope="module")
def mi():
    return M.init_mitsuba("scalar_spectral_polarized")


def _ang_err_deg(a, b):  # pi-periodic angle difference
    return np.degrees(np.abs(np.angle(np.exp(2j * (a - b))))) / 2


@pytest.mark.parametrize("shape", M.SHAPES)
def test_gt_normals_face_camera(mi, shape):
    gt = M.render_gt(mi, M.SceneConfig(shape=shape, size=64, rotation_deg=25))
    m = gt["mask"]
    assert m.mean() > 0.05
    assert np.mean(gt["normals"][m][:, 2] < 0) > 0.99  # OpenCV frame: facing camera means n_z < 0
    assert np.all(gt["depth"][m] > 0)


def test_twin_aolp_matches_azimuth_and_diffuse_dolp(mi):
    """Opaque twin: AoLP = normal azimuth (OpenCV image frame), DoLP follows diffuse theory.
    Fails if the S2 sign flip or the camera basis is wrong."""
    cfg = M.SceneConfig(shape="sphere", material="twin", size=96, spp=64)
    S = M.render_stokes(mi, cfg).mean(-1)
    gt = M.render_gt(mi, cfg)
    n = gt["normals"]
    az = np.arctan2(n[..., 1], n[..., 0])
    zen = np.arccos(np.clip(-n[..., 2], -1, 1))
    m = gt["mask"] & (zen > np.radians(40))
    assert np.median(_ang_err_deg(aolp(S), az)[m]) < 5
    assert abs(np.median(dolp(S)[m]) - np.median(diffuse_dolp(zen[m]))) < 0.03


def test_polarizer_images_roundtrip():
    rng = np.random.default_rng(0)
    S = np.stack([rng.uniform(0.5, 1, (4, 4, 3)), rng.uniform(-0.2, 0.2, (4, 4, 3)), rng.uniform(-0.2, 0.2, (4, 4, 3))])
    from polar3d.polarization import fit_stokes
    ang = np.radians([0, 45, 90, 135])
    assert np.allclose(fit_stokes(M.polarizer_images(S, ang), ang), S)
