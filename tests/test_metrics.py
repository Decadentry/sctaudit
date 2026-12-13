import numpy as np
import pytest

from sctaudit.metrics import CONVENTIONS, Convention, band_mae, convention_grid, evaluate, mae, me, psnr, ssim
from sctaudit.phantom import head_phantom


@pytest.fixture(scope="module")
def ph():
    return head_phantom(shape=(32, 32, 24))


def test_mae_me_known():
    ref = np.zeros((10, 10))
    pred = ref + 5.0
    pred[0, 0] = -5.0
    assert mae(pred, ref) == pytest.approx(5.0)
    assert me(pred, ref) == pytest.approx((99 * 5 - 5) / 100)


def test_mask_restricts():
    ref = np.zeros((8, 8))
    pred = np.zeros((8, 8))
    pred[0] = 100
    m = np.zeros((8, 8), bool)
    m[4:] = True
    assert mae(pred, ref, m) == 0.0
    assert mae(pred, ref) == pytest.approx(100 / 8)


def test_psnr_formula():
    ref = np.zeros((4, 4))
    pred = ref + 10.0
    assert psnr(pred, ref, peak=1000.0) == pytest.approx(10 * np.log10(1000 ** 2 / 100))
    assert psnr(ref, ref, peak=1.0) == float("inf")


def test_ssim_identical_is_one(ph):
    assert ssim(ph["ct"], ph["ct"], ph["mask"], data_range=4024) == pytest.approx(1.0)
    assert ssim(ph["ct"], ph["ct"], ph["mask"], data_range=4024, mode="2d") == pytest.approx(1.0)


def test_ssim_matches_skimage_full_array():
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(0)
    a = rng.normal(size=(20, 20, 20))
    b = a + rng.normal(scale=0.3, size=a.shape)
    assert ssim(b, a, None, data_range=8.0) == pytest.approx(structural_similarity(a, b, data_range=8.0))


def test_errors():
    with pytest.raises(ValueError):
        mae(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError):
        mae(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3), bool))
    with pytest.raises(ValueError):
        mae(np.full((3, 3), np.nan), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        psnr(np.zeros((3, 3)), np.zeros((3, 3)), peak=0)
    with pytest.raises(ValueError):
        evaluate(np.zeros((9, 9)), np.zeros((9, 9)), None, Convention(clip=(1, 0)))
    with pytest.raises(ValueError):
        mae(np.zeros((2, 2, 2, 2)), np.zeros((2, 2, 2, 2)))


def test_bands(ph):
    b = band_mae(ph["ct"] + 10, ph["ct"], ph["mask"])
    assert b["bone"]["mae"] == pytest.approx(10.0)
    assert b["soft_tissue"]["n_voxels"] > 0


def test_conventions_change_numbers(ph):
    pred = ph["ct"] + np.random.default_rng(1).normal(0, 30, ph["ct"].shape).astype(np.float32)
    g = convention_grid(pred, ph["ct"], ph["mask"])
    assert set(g) == set(CONVENTIONS)
    assert g["C1"]["mae"] != g["C0"]["mae"]  # fov vs mask
    assert g["C3"]["psnr"] != g["C0"]["psnr"]  # peak choice
    assert g["C5"]["ssim"] != g["C0"]["ssim"]  # SSIM scaling
    for v in g.values():
        assert "convention" in v


def test_evaluate_clip_applies():
    ref = np.zeros((10, 10, 10), np.float32)
    pred = ref.copy()
    pred[0, 0, 0] = 5000
    a = evaluate(pred, ref, None, Convention(clip=(-1024, 3000)), with_ssim=False)
    b = evaluate(pred, ref, None, Convention(clip=None, psnr_peak=1000.0), with_ssim=False)
    assert a["mae"] == pytest.approx(3000 / 1000)
    assert b["mae"] == pytest.approx(5000 / 1000)


def test_convention_validation():
    with pytest.raises(ValueError):
        Convention("x", region="body")
    with pytest.raises(ValueError):
        Convention("x", ssim_scale="norm")
    with pytest.raises(ValueError):
        Convention("x", psnr_peak="max")
    with pytest.raises(ValueError):
        evaluate(np.zeros((9, 9)), np.zeros((9, 9)), None, "C9")


def test_ssim_nan_outside_mask_raises(ph):
    pred = ph["ct"].copy()
    pred[~ph["mask"]] = np.nan
    with pytest.raises(ValueError):
        ssim(pred, ph["ct"], ph["mask"], data_range=4024)


def test_ssim_2d_no_valid_slices():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        evaluate(rng.random((5, 5, 20)), rng.random((5, 5, 20)) * 100, None, "C6")
