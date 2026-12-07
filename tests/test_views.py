# GenAI: written together with GenAI.
"""Checks that need neither Mitsuba nor a GPU: blocked softbox views and sign-aware alignment."""
import numpy as np

from polar3d.eval import align_scale_shift
from polar3d.mitsuba_render import SceneConfig, row_blocked, softbox_blocked_fraction, softbox_view_blocked
from polar3d.models import align_positive_scale


def test_softbox_blocks_the_known_views():
    grid = [(a, e) for a in (-60, -30, 0, 30, 60) for e in (10, 20, 35, 50, 65)]
    blocked = {v for v in grid if softbox_view_blocked(*v)}
    assert blocked == {(-60, 10), (-60, 20), (-60, 35), (-60, 50), (-30, 35), (-30, 50)}
    frac = lambda a, e: softbox_blocked_fraction(SceneConfig(camera_azimuth_deg=a, elevation_deg=e, light="softbox"))
    assert frac(-60, 20) == 1.0
    assert 0.55 < frac(-30, 35) < 0.65          # measured on stored captures: 0.60
    assert softbox_blocked_fraction(SceneConfig(camera_azimuth_deg=-60, elevation_deg=20, light="monitor")) == 0.0


def test_row_blocked_only_affects_softbox_lit_lab_rows():
    assert row_blocked({"background": "dark", "az": -60.0, "el": 20.0})
    assert row_blocked({"background": "textured", "az": -30.0, "el": 50.0})
    assert not row_blocked({"background": "dark", "az": 0.0, "el": 20.0})
    assert not row_blocked({"background": "monitor", "az": -60.0, "el": 20.0})
    assert not row_blocked({"background": "kitchen", "az": -40.0, "el": 35.0})
    # multi-view set rows have no azimuth: blocked if any view of the arc is
    assert row_blocked({"background": "dark", "el": 35.0}) and not row_blocked({"background": "dark", "el": 65.0})
    assert row_blocked({"background": "textured", "el": 50.0}) and not row_blocked({"background": "textured", "el": 20.0})


def test_positive_alignment_keeps_an_inverted_prediction_inverted():
    rng = np.random.default_rng(0)
    gt = rng.uniform(1.0, 2.0, (16, 16))
    mask = np.ones_like(gt, bool)
    inverted = -3.0 * gt + 5.0 + 0.01 * rng.normal(size=gt.shape)
    r = lambda a: np.corrcoef(a[mask], gt[mask])[0, 1]
    assert r(align_scale_shift(inverted, gt, mask)) > 0.99
    assert r(align_positive_scale(inverted, gt, mask)) < -0.99
    good = 2.0 * gt - 1.0
    assert np.allclose(align_positive_scale(good, gt, mask), gt)
