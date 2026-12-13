import json

import numpy as np
import pytest

from sctaudit.baselines import CentreLinear, GBMMapper, Identity, LinearHU, QuantileMap, ensemble_predict, features
from sctaudit.cli import main
from sctaudit.metrics import mae
from sctaudit.phantom import head_phantom
from sctaudit.report import card, to_markdown
from sctaudit.stats import boot_ci, paired_diff
from sctaudit.uncertainty import uncertainty_error


@pytest.fixture(scope="module")
def data():
    shape = (32, 32, 24)
    return [head_phantom(shape, seed=s) for s in range(3)], head_phantom(shape, seed=9)


def test_linear_recovers_gain(data):
    train, test = data
    m = LinearHU().fit(train)
    assert m.a == pytest.approx(1 / 0.9, rel=0.1)
    assert mae(m.predict(test), test["ct"], test["mask"]) < mae(Identity().predict(test), test["ct"], test["mask"])


def test_quantile_robust_to_offset(data):
    train, _ = data
    shifted = head_phantom((32, 32, 24), seed=9, cbct_offset=1200.0)
    lin = LinearHU().fit(train)
    q = QuantileMap().fit(train)
    assert mae(q.predict(shifted), shifted["ct"], shifted["mask"]) < mae(lin.predict(shifted), shifted["ct"], shifted["mask"])


def test_gbm_and_ensemble(data):
    train, test = data
    ms = [GBMMapper(normalise=True, n_per_case=3000, max_iter=30, seed=s, bootstrap=True).fit(train) for s in range(2)]
    mean, sd = ensemble_predict(ms, test)
    assert mean.shape == test["ct"].shape and (sd >= 0).all()
    assert mae(mean, test["ct"], test["mask"]) < 150
    assert features(test["cbct"], test["mask"], False).shape == test["ct"].shape + (6,)


def test_uncertainty_error():
    rng = np.random.default_rng(0)
    sd = rng.uniform(1, 10, (20, 20, 20))
    err = sd * rng.uniform(0.5, 1.5, sd.shape)
    r = uncertainty_error(sd, err, np.ones(sd.shape, bool))
    assert r["spearman"] > 0.5
    assert r["sparsification"]["0.5"]["mae_by_uncertainty"] < r["sparsification"]["0"]["mae_by_uncertainty"]


def test_stats():
    c = boot_ci([1, 2, 3, 4])
    assert c["lo"] <= c["mean"] <= c["hi"]
    assert paired_diff([2, 3], [1, 2])["mean"] == pytest.approx(1)
    with pytest.raises(ValueError):
        boot_ci([np.nan])
    with pytest.raises(ValueError):
        paired_diff([1], [1, 2])


def test_card(data):
    _, test = data
    c = card(test["ct"] + 5, test["ct"], test["mask"], with_ssim=False, min_rpl_mm=10)
    assert "Not a medical device" in to_markdown(c)
    assert c["image"]["mae"] == pytest.approx(5.0, rel=1e-5)


def _nii(tmp_path, name, arr):
    import nibabel as nib

    p = tmp_path / name
    nib.save(nib.Nifti1Image(arr.astype(np.float32), np.eye(4)), str(p))
    return str(p)


def test_cli(tmp_path, capsys):
    ph = head_phantom((32, 32, 24))
    ref = _nii(tmp_path, "ct.nii.gz", ph["ct"])
    pred = _nii(tmp_path, "sct.nii.gz", ph["ct"] + 20)
    mask = _nii(tmp_path, "mask.nii.gz", ph["mask"].astype(np.float32))
    assert main(["evaluate", "--pred", pred, "--ref", ref, "--mask", mask, "--json", "--no-ssim", "--min-rpl-mm", "10"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["image"]["mae"] == pytest.approx(20.0, rel=1e-5)
    assert main(["conventions"]) == 0
    assert main(["conventions", "--pred", pred, "--ref", ref, "--mask", mask, "--no-ssim"]) == 0
    assert main(["demo"]) == 0
    with pytest.raises(SystemExit):
        main(["evaluate", "--pred", str(tmp_path / "missing.nii.gz"), "--ref", ref])
    with pytest.raises(SystemExit):
        main(["conventions", "--pred", pred])
    bad = _nii(tmp_path, "bad.nii.gz", np.zeros((5, 5, 5)))
    with pytest.raises(SystemExit):
        main(["evaluate", "--pred", bad, "--ref", ref])


def test_centre_linear():
    a = [dict(head_phantom((24, 24, 16), seed=s), centre="A") for s in range(2)]
    b = [dict(head_phantom((24, 24, 16), seed=s, cbct_offset=1500.0, cbct_gain=0.5), centre="B") for s in range(2, 4)]
    m = CentreLinear().fit(a + b)
    assert m.lines["A"].a == pytest.approx(1 / 0.9, rel=0.1)
    assert m.lines["B"].a == pytest.approx(1 / 0.5, rel=0.1)
    t = dict(head_phantom((24, 24, 16), seed=7, cbct_offset=1500.0, cbct_gain=0.5), centre="B")
    assert mae(m.predict(t), t["ct"], t["mask"]) < mae(m.pooled.predict(t), t["ct"], t["mask"])
    t["centre"] = "Z"
    assert np.allclose(m.predict(t), m.pooled.predict(t))


def test_cli_json_strict_and_calibration_error(tmp_path, capsys):
    ph = head_phantom((32, 32, 24))
    ref = _nii(tmp_path, "ct.nii.gz", ph["ct"])
    mask = _nii(tmp_path, "mask.nii.gz", ph["mask"].astype(np.float32))
    assert main(["evaluate", "--pred", ref, "--ref", ref, "--mask", mask, "--json", "--no-ssim", "--min-rpl-mm", "10"]) == 0
    out = json.loads(capsys.readouterr().out, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert out["image"]["psnr"] is None
    bad = tmp_path / "c.csv"
    bad.write_text("hu,red\n0,1\n-1000,0\n")
    with pytest.raises(SystemExit):
        main(["evaluate", "--pred", ref, "--ref", ref, "--calibration", str(bad)])


def test_cache_respects_mask():
    from sctaudit.baselines import _training_sample, clear_cache

    c = head_phantom((24, 24, 16))
    x1, _ = _training_sample(c, True, 500, 0)
    m2 = np.zeros_like(c["mask"])
    m2[10:15, 10:15, 6:11] = True
    x2, _ = _training_sample(dict(c, mask=m2), True, 500, 0)
    assert len(x2) == 125 and len(x1) == 500
    clear_cache()
