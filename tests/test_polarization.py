# GenAI: written together with GenAI.
import numpy as np
import pytest

from polar3d.polarization import aolp, dolp, fit_stokes, malus, stokes_from_four
from polar3d.sfp import (angular_error_deg, diffuse_dolp, disambiguate_convex, frankot_chellappa,
                         normals_from_angles, zenith_from_diffuse_dolp)
from polar3d.synthetic import render_polarized, sphere


def test_stokes_roundtrip_arbitrary_angles():
    rng = np.random.default_rng(0)
    s0 = rng.uniform(0.2, 1.0, (16, 16))
    rho = rng.uniform(0.0, 0.9, (16, 16))
    phi = rng.uniform(0, np.pi, (16, 16))
    angles = np.radians([0, 30, 60, 100, 150])
    imgs = np.stack([malus(s0, rho, phi, t) for t in angles])
    S = fit_stokes(imgs, angles)
    assert np.allclose(S[0], s0, atol=1e-9)
    assert np.allclose(dolp(S), rho, atol=1e-9)
    d = np.angle(np.exp(2j * (aolp(S) - phi)))
    assert np.abs(d)[rho > 1e-3].max() < 1e-6


def test_four_angle_closed_form_matches_lstsq():
    rng = np.random.default_rng(1)
    imgs = rng.uniform(0, 1, (4, 8, 8))
    S1 = fit_stokes(imgs, np.radians([0, 45, 90, 135]))
    S2 = stokes_from_four(*imgs)
    assert np.allclose(S1, S2)


def test_diffuse_dolp_inversion():
    z = np.linspace(0, np.radians(85), 50)
    assert np.allclose(zenith_from_diffuse_dolp(diffuse_dolp(z)), z, atol=1e-3)


def test_sphere_sfp_end_to_end():
    n_gt, depth_gt, mask = sphere(128, 128)
    angles = np.radians([0, 45, 90, 135])
    imgs = render_polarized(n_gt, mask, angles)[..., 1]
    S = fit_stokes(imgs, angles)
    m = mask & (dolp(S) > 0.01)
    az = disambiguate_convex(aolp(S), mask)
    n = normals_from_angles(az, zenith_from_diffuse_dolp(dolp(S)))
    assert angular_error_deg(n, n_gt, m) < 1.0

    z = frankot_chellappa(np.where(mask[..., None], n_gt, 0), mask)
    corr = np.corrcoef(z[mask], depth_gt[mask])[0, 1]
    assert corr > 0.95
