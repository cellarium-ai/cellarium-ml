# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import os

import numpy as np
import pytest

from cellarium.ml.models import PerturbSeekResidualGather
from tests.perturb_seek.common import VAR_NAMES_G, fit, residuals_of, train

N_BATCH, N_LOG_COVARIATES, N_COVARIATES = 3, 2, 1
# guides 0 and 3 share row 0, guide 2 has row 1 and guide 1 none; row 2 has no cells
ROW_K = np.array([0, -1, 1, 0])
N_ROWS = 3
# the blocks (row, gene), with gene 0 not fit; row 1 has none
BLOCK_ROW_J = np.array([0, 0, 0, 2])
BLOCK_GENE_J = np.array([1, 4, 0, 2])


def rows_and_ranks(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each cell's row (-1 if none) and its rank in the row, by batch then position, and the cells of each row."""
    row_n = np.append(ROW_K, -1)[data["group_index_n"]]
    order = np.lexsort((np.arange(len(row_n)), data["batch_index_n"], row_n))  # by row, batch, then position
    n_cells_r = np.bincount(row_n[row_n >= 0], minlength=N_ROWS)
    rank_n = np.empty(len(row_n))
    sorted_rows = row_n[order]
    rank_n[order] = np.arange(len(order)) - np.searchsorted(sorted_rows, sorted_rows)
    return row_n, rank_n, n_cells_r


def gather_model(data: dict, fit_model, **kwargs) -> PerturbSeekResidualGather:
    _, _, n_cells_r = rows_and_ranks(data)
    return PerturbSeekResidualGather(
        VAR_NAMES_G,
        ROW_K,
        n_cells_r,
        BLOCK_ROW_J,
        BLOCK_GENE_J,
        fit_model,
        n_batch=N_BATCH,
        n_log_covariates=N_LOG_COVARIATES,
        n_covariates=N_COVARIATES,
        **kwargs,
    )


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-5)])
def test_perturb_seek_gather_multi_device(dtype: str, rtol: float):
    devices = int(os.environ.get("TEST_DEVICES", "1"))
    sim, fit_model, _ = fit(N_BATCH, N_LOG_COVARIATES, N_COVARIATES, exclude=False, devices=devices)
    row_n, rank_n, n_cells_r = rows_and_ranks(sim["data"])
    model = gather_model(sim["data"], fit_model, dtype=dtype)
    data = dict(sim["data"], rank_n=rank_n[:, None])  # as a CellValuesField gives it
    trainer = train(model, data, devices, max_epochs=10)
    if trainer.global_rank != 0:
        return

    assert trainer.current_epoch == 1  # one pass
    assert n_cells_r[2] == 0 and len(model.residuals_s) == 3 * n_cells_r[0]
    _, _, a = residuals_of(sim["data"], fit_model)
    for j, (r, g) in enumerate(zip(BLOCK_ROW_J, BLOCK_GENE_J)):
        cells = np.flatnonzero(row_n == r)
        expected = a[cells[np.argsort(rank_n[cells])], g]
        np.testing.assert_allclose(model.block(j).numpy(), expected, rtol=rtol, atol=rtol, err_msg=f"block {j}")
    assert np.isnan(model.block(2).numpy()).all()  # gene 0 has no fit


def test_a_row_not_read_whole_is_an_error():
    sim, fit_model, _ = fit(N_BATCH, N_LOG_COVARIATES, N_COVARIATES, exclude=False)
    row_n, rank_n, _ = rows_and_ranks(sim["data"])
    rank_n[np.flatnonzero(row_n == 1)[0]] += 1000  # out of its row
    with pytest.raises(RuntimeError, match="row 1 has"):
        train(gather_model(sim["data"], fit_model), dict(sim["data"], rank_n=rank_n), max_epochs=1)


def test_the_blocks_must_be_sorted_by_row():
    sim, fit_model, _ = fit(N_BATCH, N_LOG_COVARIATES, N_COVARIATES, exclude=False)
    with pytest.raises(ValueError, match="nondecreasing"):
        PerturbSeekResidualGather(
            VAR_NAMES_G,
            ROW_K,
            np.array([1, 1, 0]),
            np.array([0, 1, 0]),
            np.array([0, 0, 0]),
            fit_model,
            N_BATCH,
            N_LOG_COVARIATES,
            N_COVARIATES,
        )
