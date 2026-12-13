import numpy as np
import pytest

from sctaudit.dose import HUtoRED, rpl, rpl_errors
from sctaudit.perturb import error_field
from sctaudit.phantom import head_phantom


@pytest.fixture(scope="module")
def ph():
    return head_phantom(shape=(48, 48, 32))


def test_calibration_points():
    c = HUtoRED()
    assert c(np.array([-1000.0]))[0] == pytest.approx(0.0)
    assert c(np.array([0.0]))[0] == pytest.approx(1.0)
    assert c(np.array([-500.0]))[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        HUtoRED(((0, 1), (0, 2)))
    with pytest.raises(ValueError):
        HUtoRED(((0, 1),))


def test_calibration_csv(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("hu,red\n-1000,0\n0,1\n1000,1.5\n")
    c = HUtoRED.from_csv(str(f))
    assert c(np.array([500.0]))[0] == pytest.approx(1.25)


def test_rpl_water_slab():
    vol = np.zeros((10, 20, 5), np.float32)  # water = 0 HU -> RED 1
    m = np.ones_like(vol, bool)
    r = rpl(HUtoRED()(vol), m, axis=1, spacing_mm=2.0)
    assert np.allclose(r, 40.0)


def test_rpl_errors_zero_and_offset(ph):
    z = rpl_errors(ph["ct"], ph["ct"], ph["mask"], min_rpl_mm=10)
    assert z["mean_abs_mm"] == 0.0
    assert z["within_pct"]["1"] == 1.0
    o = rpl_errors(ph["ct"] + 50, ph["ct"], ph["mask"], min_rpl_mm=10)
    assert o["mean_mm"] > 0


def test_rpl_shape_errors(ph):
    with pytest.raises(ValueError):
        rpl_errors(ph["ct"][:-1], ph["ct"], ph["mask"])
    with pytest.raises(ValueError):
        rpl_errors(ph["ct"], ph["ct"], ph["mask"], min_rpl_mm=1e6)


@pytest.mark.parametrize("kind", ["iid", "smooth", "offset", "bone"])
def test_error_field_mae(ph, kind):
    f = error_field(kind, ph["ct"], ph["mask"], 40.0, sigma_mm=5)
    assert np.mean(np.abs(f[ph["mask"]])) == pytest.approx(40.0, rel=1e-4)


def test_structured_beats_iid_in_rpl(ph):
    iid = error_field("iid", ph["ct"], ph["mask"], 40.0)
    off = error_field("offset", ph["ct"], ph["mask"], 40.0)
    e_iid = rpl_errors(ph["ct"] + iid, ph["ct"], ph["mask"], min_rpl_mm=10)["mean_abs_pct"]
    e_off = rpl_errors(ph["ct"] + off, ph["ct"], ph["mask"], min_rpl_mm=10)["mean_abs_pct"]
    assert e_off > 3 * e_iid


def test_error_field_bad():
    ph = head_phantom(shape=(16, 16, 16))
    with pytest.raises(ValueError):
        error_field("nope", ph["ct"], ph["mask"], 10)
    with pytest.raises(ValueError):
        error_field("iid", ph["ct"], ph["mask"], -1)
    assert not error_field("iid", ph["ct"], ph["mask"], 0).any()


def test_calibration_csv_variants(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("﻿hu;red\n# comment\n-1000;0\n0;1\n")
    assert HUtoRED.from_csv(str(f))(np.array([0.0]))[0] == pytest.approx(1.0)
    f.write_text("hu,red\n0,1\n-1000,0\n")
    with pytest.raises(ValueError):
        HUtoRED.from_csv(str(f))
    f.write_text("hu,red\n0\n")
    with pytest.raises(ValueError):
        HUtoRED.from_csv(str(f))


def test_rpl_zero_threshold_finite(ph):
    r = rpl_errors(ph["ct"] + 10, ph["ct"], ph["mask"], min_rpl_mm=0)
    assert np.isfinite(r["mean_abs_pct"])
    with pytest.raises(ValueError):
        rpl_errors(ph["ct"], ph["ct"], ph["mask"], min_rpl_mm=-1)


def test_smooth_sigma_uses_spacing():
    ph = head_phantom(shape=(48, 48, 32))
    a = error_field("smooth", ph["ct"], ph["mask"], 40.0, sigma_mm=8, spacing_mm=1.0, seed=3)
    b = error_field("smooth", ph["ct"], ph["mask"], 40.0, sigma_mm=8, spacing_mm=2.0, seed=3)
    # same sigma in mm on coarser voxels = fewer voxels of correlation -> rougher field
    assert np.abs(np.diff(b, axis=0)).mean() > np.abs(np.diff(a, axis=0)).mean()
