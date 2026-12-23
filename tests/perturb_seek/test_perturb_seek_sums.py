# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import os

import numpy as np
import pytest

from cellarium.ml.models import NegativeBinomialRegression, PerturbSeekSums
from tests.perturb_seek.common import N_GROUP, VAR_NAMES_G, design_of, fit, train

N_BATCH, N_LOG_COVARIATES, N_COVARIATES = 3, 2, 1
# guides 0 and 1 are tested, in rows 1 and 0; guides 1 and 2 share reference row 0, guide 3 has row 1
TESTED_ROW_K = np.array([1, 0, -1, -1])
REFERENCE_ROW_K = np.array([-1, 0, 0, 1])


def oracle(data: dict, fit_model: NegativeBinomialRegression) -> dict[str, np.ndarray]:
    """The sums, from dense float64 residuals of every cell."""
    beta, theta = fit_model.beta_gd.numpy(), fit_model.theta_g.numpy()
    y = data["x_ng"].astype(np.float64)
    mu = np.exp(design_of(data, N_BATCH) @ beta.T)
    a = (y - mu) / (1 + mu / theta)
    tested, reference = (np.append(rows, -1)[data["group_index_n"]] for rows in (TESTED_ROW_K, REFERENCE_ROW_K))
    h = data["batch_index_n"]
    values = {"a": a, "a2": a**2, "a3": a**3, "nonzero": y > 0, "y": y, "mu": mu, "y2": y**2, "y_mu": y * mu}
    values["mu2"] = mu**2
    out = {f"tested_{name}": np.stack([v[tested == r].sum(0) for r in range(2)]) for name, v in values.items()}
    out["tested_n"] = np.array([[np.sum((tested == r) & (h == s)) for s in range(N_BATCH)] for r in range(2)])
    for name in ("a", "a2", "a3"):
        per_row_stratum = [[values[name][(reference == r) & (h == s)].sum(0) for s in range(N_BATCH)] for r in range(2)]
        out[f"reference_{name}"] = np.array(per_row_stratum)
    out["reference_nonzero"] = np.stack([(y[reference == r] > 0).sum(0) for r in range(2)])
    out["reference_n"] = np.array([[np.sum((reference == r) & (h == s)) for s in range(N_BATCH)] for r in range(2)])
    return out


def actual(model: PerturbSeekSums) -> dict[str, np.ndarray]:
    out = {f"tested_{name}": v.numpy() for name, v in model.tested_sums.items()}
    out |= {f"reference_{name}": v.numpy() for name, v in model.reference_sums.items()}
    out |= {"tested_n": model.tested_n_rh.numpy(), "reference_n": model.reference_n_rh.numpy()}
    return out | {"reference_nonzero": model.reference_nonzero_rg.numpy()}


def sums_model(**kwargs) -> PerturbSeekSums:
    return PerturbSeekSums(
        VAR_NAMES_G,
        TESTED_ROW_K,
        REFERENCE_ROW_K,
        n_batch=N_BATCH,
        n_log_covariates=N_LOG_COVARIATES,
        n_covariates=N_COVARIATES,
        fold_change_se=True,
        **kwargs,
    )


@pytest.mark.parametrize("accumulator_dtype,rtol", [("float64", 1e-10), ("float32", 1e-5)])
def test_perturb_seek_sums_multi_device(accumulator_dtype: str, rtol: float):
    devices = int(os.environ.get("TEST_DEVICES", "1"))
    sim, fit_model, _ = fit(N_BATCH, N_LOG_COVARIATES, N_COVARIATES, exclude=False, devices=devices)
    model = sums_model(fit=fit_model, accumulator_dtype=accumulator_dtype)
    trainer = train(model, sim["data"], devices, max_epochs=10)
    if trainer.global_rank != 0:
        return

    assert trainer.current_epoch == 1  # one pass
    expected, got = oracle(sim["data"], fit_model), actual(model)
    assert got.keys() == expected.keys()
    for name, value in expected.items():
        # also relative to the largest sum: the sums of odd powers of a cancel (gene 0's are NaN)
        scale = np.nanmax(np.abs(value))
        np.testing.assert_allclose(got[name], value, rtol=rtol, atol=rtol * scale, err_msg=name)
    assert np.isnan(got["tested_a"][:, 0]).all()  # gene 0 has no fit


def test_the_fit_must_match_and_be_finished():
    _, fit_model, _ = fit(N_BATCH, N_LOG_COVARIATES, N_COVARIATES, exclude=False)
    with pytest.raises(ValueError, match="n_batch"):
        PerturbSeekSums(VAR_NAMES_G, TESTED_ROW_K, REFERENCE_ROW_K, fit_model, n_batch=N_BATCH)
    unfinished = NegativeBinomialRegression(VAR_NAMES_G, n_batch=N_BATCH)
    with pytest.raises(ValueError, match="not finished"):
        PerturbSeekSums(VAR_NAMES_G, TESTED_ROW_K, REFERENCE_ROW_K, unfinished, n_batch=N_BATCH)


def test_cells_without_a_summed_guide_are_ignored():
    sim, fit_model, _ = fit(N_BATCH, N_LOG_COVARIATES, N_COVARIATES, exclude=False)
    model = sums_model(fit=fit_model)
    data = dict(sim["data"], group_index_n=np.full(len(sim["data"]["x_ng"]), N_GROUP))  # no cell has a guide
    train(model, data, max_epochs=1)
    assert all(not v.any() for v in actual(model).values())
