# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cellarium.ml.api import _cnmf_consensus as cc


def planted_replicates(r: int = 12, k: int = 3, g: int = 40, noise: float = 0.05, seed: int = 0):
    """The factors of ``r`` replicate runs that recover ``k`` programs, in a random order in each replicate."""
    generator = torch.Generator().manual_seed(seed)
    programs_kg = torch.rand(k, g, generator=generator) ** 3
    replicates = []
    for _ in range(r):
        factors_kg = programs_kg + noise * torch.rand(k, g, generator=generator)
        replicates.append(factors_kg[torch.randperm(k, generator=generator)])
    return torch.stack(replicates), programs_kg


def test_consensus_recovers_the_planted_programs():
    D_rkg, programs_kg = planted_replicates()
    result = cc.consensus_factors(D_rkg, density_threshold=0.5, local_neighborhood_size=0.3)

    consensus_kg = result["consensus_D_kg"]
    assert consensus_kg.shape == (3, 40)
    assert torch.allclose(consensus_kg.sum(dim=-1), torch.ones(3))  # L1-normalized
    # every planted program is the closest consensus factor to exactly one consensus factor (up to the order)
    planted_kg = torch.nn.functional.normalize(programs_kg, p=1, dim=-1)
    nearest = torch.cdist(planted_kg, consensus_kg).argmin(dim=1)
    assert sorted(nearest.tolist()) == [0, 1, 2]
    assert result["stability"] > 0.8
    assert result["n_neighbors"] == int(12 * 0.3)
    assert result["all_neighbor_distances"].shape == (12 * 3, result["n_neighbors"])
    assert result["density_threshold"] == 0.5
    assert result["local_neighborhood_size"] == 0.3


def test_consensus_does_not_hold_the_quadratic_distance_matrix():
    D_rkg, _ = planted_replicates()
    result = cc.consensus_factors(D_rkg, density_threshold=0.5, local_neighborhood_size=0.3)
    assert "filtered_euclidean_distance_matrix" not in result
    assert not any(isinstance(v, torch.Tensor) and v.shape == (36, 36) for v in result.values())


def test_filtered_distance_matrix_is_recomputed_on_demand():
    D_rkg, _ = planted_replicates()
    matrix_ff = cc.filtered_distance_matrix(D_rkg, density_threshold=0.5, local_neighborhood_size=0.3)
    assert matrix_ff.shape[0] == matrix_ff.shape[1] <= 36
    assert torch.allclose(matrix_ff, matrix_ff.T)
    assert torch.all(matrix_ff.diagonal() == 0)


def test_single_replicate_is_its_own_consensus():
    D_rkg, _ = planted_replicates(r=1)
    result = cc.consensus_factors(D_rkg, density_threshold=0.5, local_neighborhood_size=0.3)
    assert torch.allclose(result["consensus_D_kg"], torch.nn.functional.normalize(D_rkg[0], p=1, dim=-1))
    assert result["stability"] == 1.0
    assert result["all_neighbor_distances"] is None
    assert result["n_neighbors"] == 0


@pytest.mark.parametrize("local_neighborhood_size", [0.0, 1.0, -0.1])
def test_consensus_rejects_a_local_neighborhood_size_out_of_range(local_neighborhood_size):
    D_rkg, _ = planted_replicates()
    with pytest.raises(ValueError, match="local_neighborhood_size must be between 0 and 1"):
        cc.consensus_factors(D_rkg, density_threshold=0.5, local_neighborhood_size=local_neighborhood_size)


@pytest.mark.parametrize("density_threshold", [0.0, 1.5])
def test_consensus_rejects_a_density_threshold_out_of_range(density_threshold):
    D_rkg, _ = planted_replicates()
    with pytest.raises(ValueError, match="density_threshold must be"):
        cc.consensus_factors(D_rkg, density_threshold=density_threshold, local_neighborhood_size=0.3)


def test_consensus_rejects_a_neighborhood_of_fewer_than_two_replicates():
    D_rkg, _ = planted_replicates(r=5)  # int(5 * 0.3) = 1
    with pytest.raises(ValueError, match="too small"):
        cc.consensus_factors(D_rkg, density_threshold=0.5, local_neighborhood_size=0.3)


def test_consensus_rejects_a_density_threshold_that_leaves_too_few_replicates():
    D_rkg, _ = planted_replicates()
    with pytest.raises(ValueError, match="too few to cluster"):
        cc.consensus_factors(D_rkg, density_threshold=1e-6, local_neighborhood_size=0.3)


def test_find_local_minima_finds_the_gap_between_two_modes():
    rng = np.random.default_rng(0)
    distances = torch.from_numpy(np.concatenate([rng.normal(0.1, 0.02, 500), rng.normal(0.6, 0.02, 100)]))
    minima = cc.find_local_minima(distances.clamp(0, 1))
    # the gap is empty, so its minima are at its edges, between the modes at 0.1 and 0.6
    assert any(0.15 < m < 0.55 for m in minima)
    assert all(isinstance(m, float) for m in minima)


@pytest.mark.parametrize("search", ["fast", "exhaustive"])
def test_maximal_stability_consensus_is_at_least_as_stable_as_any_threshold_it_could_try(search):
    D_rkg, _ = planted_replicates(noise=0.4)
    limits = (0.05, 0.3)
    best = cc.maximal_stability_consensus(D_rkg, density_threshold_limits=limits, search=search)
    assert limits[0] <= best["density_threshold"] <= limits[1] + 1e-9

    stabilities = []
    for density_threshold in np.arange(limits[0], limits[1] + 1e-9, 0.01):
        try:
            stabilities.append(cc.consensus_factors(D_rkg, float(density_threshold), 0.3)["stability"])
        except ValueError:
            pass
    if search == "exhaustive":
        assert best["stability"] == pytest.approx(max(stabilities))
    else:
        assert best["stability"] <= max(stabilities) + 1e-9


def test_maximal_stability_consensus_rejects_an_unknown_search():
    D_rkg, _ = planted_replicates()
    with pytest.raises(ValueError, match="'fast' or 'exhaustive'"):
        cc.maximal_stability_consensus(D_rkg, search="slow")  # type: ignore[arg-type]


def test_maximal_stability_consensus_errors_if_no_threshold_can_cluster():
    D_rkg, _ = planted_replicates(noise=2.0)
    with pytest.raises(ValueError, match="No density threshold"):
        cc.maximal_stability_consensus(D_rkg, density_threshold_limits=(1e-6, 1e-5), search="exhaustive")


# ---- per-program statistics ----


def block_program(j: int, g: int = 40, seed: int = 0) -> torch.Tensor:
    """A program on genes 5j, ..., 5j + 4, with a little weight on the others."""
    program_g = 0.01 * torch.rand(g, generator=torch.Generator().manual_seed(100 + seed))
    program_g[5 * j : 5 * j + 5] += 1.0
    return program_g


def replicates_of(programs_kg: torch.Tensor, r: int = 12, noise: float = 0.02, seed: int = 0) -> torch.Tensor:
    """The factors of ``r`` replicate runs that recover ``programs_kg``, in a random order in each replicate."""
    generator = torch.Generator().manual_seed(seed)
    k, g = programs_kg.shape
    replicates = []
    for _ in range(r):
        factors_kg = programs_kg + noise * torch.rand(k, g, generator=generator)
        replicates.append(factors_kg[torch.randperm(k, generator=generator)])
    return torch.stack(replicates)


def test_program_silhouettes_average_to_the_stability():
    D_rkg, _ = planted_replicates(noise=0.3)
    result = cc.consensus_factors(D_rkg, density_threshold=0.5, local_neighborhood_size=0.3)
    n_members_k = result["program_n_members_k"]
    silhouette_k = result["program_silhouette_k"]

    kept = (cc.compute_neighbors(D_rkg, 0.3).mean_neighbor_distance_m < 0.5).sum()
    assert n_members_k.sum() == kept
    assert float((silhouette_k * n_members_k).sum() / n_members_k.sum()) == pytest.approx(result["stability"])
    assert result["n_replicates"] == 12
    assert (result["program_n_runs_k"] <= torch.minimum(n_members_k, torch.tensor(12))).all()


def test_support_counts_runs_and_duplicates_show_as_extra_members():
    r = 10
    programs_kg = torch.stack([block_program(0), block_program(1)])
    D_rkg = replicates_of(programs_kg, r=r)
    # run 0 finds program 0 twice and not program 1
    D_rkg[0] = programs_kg[0] + 0.02 * torch.rand(2, 40, generator=torch.Generator().manual_seed(7))

    result = cc.consensus_factors(D_rkg, density_threshold=1.0, local_neighborhood_size=0.3)

    nearest = torch.cdist(F.normalize(programs_kg, p=1, dim=-1), result["consensus_D_kg"]).argmin(dim=1)
    a, b = int(nearest[0]), int(nearest[1])
    assert (result["program_n_members_k"][a], result["program_n_runs_k"][a]) == (r + 1, r)  # one duplicate
    assert (result["program_n_members_k"][b], result["program_n_runs_k"][b]) == (r - 1, r - 1)


def test_a_single_replicate_has_full_support_and_no_silhouette():
    D_rkg, _ = planted_replicates(r=1)
    result = cc.consensus_factors(D_rkg, density_threshold=0.5, local_neighborhood_size=0.3)
    assert result["n_replicates"] == 1
    assert torch.isnan(result["program_silhouette_k"]).all()
    assert (result["program_n_runs_k"] == 1).all()
    assert cc.has_program_statistics(result)


# ---- pooled consensus ----


def fake_consensus(programs_kg: torch.Tensor, silhouette, n_runs, r: int = 10) -> dict:
    """A per-k consensus with the given programs and per-program statistics."""
    return {
        "consensus_D_kg": F.normalize(programs_kg, p=1, dim=-1),
        "density_threshold": 0.5,
        "local_neighborhood_size": 0.3,
        "n_replicates": r,
        "program_silhouette_k": torch.tensor(silhouette, dtype=torch.float64),
        "program_n_members_k": torch.tensor(n_runs),
        "program_n_runs_k": torch.tensor(n_runs),
    }


def test_the_distances_between_pooled_programs_are_as_defined():
    p, q = block_program(0), block_program(0, seed=1) + 0.5 * block_program(1)
    consensus_by_k = {2: fake_consensus(torch.stack([p, q]), [0.5, 0.5], [10, 10])}
    p_g, q_g = consensus_by_k[2]["consensus_D_kg"].double()

    cosine = cc.pool_programs(consensus_by_k, "cosine").distances[0]
    assert cosine == pytest.approx(float(torch.sqrt(2 - 2 * F.cosine_similarity(p_g, q_g, dim=0))))
    hellinger = cc.pool_programs(consensus_by_k, "hellinger").distances[0]
    assert hellinger == pytest.approx(float(torch.sqrt(((p_g.sqrt() - q_g.sqrt()) ** 2).sum() / 2)))


@pytest.mark.parametrize("metric", ["cosine", "hellinger"])
def test_pooling_keeps_the_programs_that_persist_across_k(metric):
    blocks = [block_program(j) for j in range(5)]
    mixture = blocks[0] + blocks[1]  # what k=2 finds instead of programs 0 and 1
    programs_by_k = {2: [mixture, blocks[2]], 3: blocks[:3], 4: blocks[:4], 5: blocks[:5]}
    consensus_by_k = {
        k: cc.consensus_factors(replicates_of(torch.stack(programs), seed=k), 0.5, 0.3)
        for k, programs in programs_by_k.items()
    }

    result = cc.pooled_consensus(
        cc.pool_programs(consensus_by_k, metric), cutoff=0.3, n_programs=None, min_persistence=0.5
    )

    # block 2 at every k, blocks 0 and 1 at 3 of the 4, block 3 at 2 of them; block 4 and the mixture at only one
    programs = result["programs"]
    assert programs["persistence"].tolist() == [1.0, 0.75, 0.75, 0.5]
    planted_jg = F.normalize(torch.stack(blocks), p=1, dim=-1)
    found = torch.cdist(result["consensus_D_kg"].float(), planted_jg).argmin(dim=1).tolist()
    assert found[0] == 2 and sorted(found[1:3]) == [0, 1] and found[3] == 3
    members = result["members"]
    k2 = consensus_by_k[2]["consensus_D_kg"]
    mixture_index = int(torch.cdist(F.normalize(mixture, p=1, dim=0)[None], k2).argmin())
    assert members.loc[(members["source_k"] == 2) & (members["source_index"] == mixture_index), "program"].item() == -1
    assert (programs["n_split_k"] == 0).all()
    assert result["per_k_density_threshold"] == {2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5}
    assert result["effective_cutoff"] <= 0.3


def representative_scenario() -> dict:
    """Program A at k = 2, ..., 5: most stable at k=4 but with little support there, then at k=3."""
    a = [block_program(0, seed=k) for k in range(6)]
    others = [block_program(j) for j in range(1, 5)]
    return {
        2: fake_consensus(torch.stack([a[2], others[0]]), [0.6, 0.5], [10, 10]),
        3: fake_consensus(torch.stack([a[3], *others[:2]]), [0.8, 0.5, 0.5], [10, 10, 10]),
        4: fake_consensus(torch.stack([a[4], *others[:3]]), [0.95, 0.5, 0.5, 0.5], [2, 10, 10, 10]),
        5: fake_consensus(torch.stack([a[5], *others[:4]]), [0.3, 0.5, 0.5, 0.5, 0.5], [10, 10, 10, 10, 10]),
    }


@pytest.mark.parametrize("representative, source_k", [("most_stable", 3), ("max_k", 5), ("medoid", None)])
def test_the_representative_is_chosen_among_the_supported_members(representative, source_k):
    pooled = cc.pool_programs(representative_scenario())
    result = cc.pooled_consensus(pooled, cutoff=0.3, n_programs=None, representative=representative)

    programs = result["programs"].set_index("cluster")
    members = result["members"]
    cluster_a = members.loc[(members["source_k"] == 2) & (members["source_index"] == 0), "cluster"].item()
    row = programs.loc[cluster_a]
    assert row["persistence"] == pytest.approx(0.75)  # its member at k=4 lacks support, and does not count
    assert row["support"] >= 0.5
    if source_k is not None:
        assert row["source_k"] == source_k
    program = int(members.loc[members["cluster"] == cluster_a, "program"].iloc[0])
    mask = torch.as_tensor((pooled.source_k_p == row["source_k"]) & (pooled.source_index_p == 0))
    expected = pooled.programs_pg[mask][0]
    assert torch.equal(result["consensus_D_kg"][program], expected)  # one of the programs, as it was


def test_a_cluster_without_supported_members_is_represented_with_a_warning():
    # program 0 (a new version at each k) is found by 1 of the 10 runs, program 1 by all of them
    programs = {k: torch.stack([block_program(0, seed=k), block_program(1)]) for k in (2, 3)}
    consensus_by_k = {k: fake_consensus(programs[k], [0.5, 0.5], [1, 10]) for k in (2, 3)}
    with pytest.warns(UserWarning, match="no member with support"):
        result = cc.pooled_consensus(cc.pool_programs(consensus_by_k), cutoff=0.3, n_programs=None, min_persistence=0.0)
    assert len(result["programs"]) == 2
    assert sorted(result["programs"]["persistence"]) == [0.0, 1.0]


def test_occupancy_shows_splits():
    blocks = [block_program(j) for j in range(3)]
    consensus_by_k = {
        2: fake_consensus(torch.stack([blocks[0], blocks[1]]), [0.5, 0.5], [10, 10]),
        3: fake_consensus(torch.stack([blocks[0], block_program(0, seed=1), blocks[1]]), [0.5] * 3, [10, 10, 2]),
    }
    pooled = cc.pool_programs(consensus_by_k)
    labels_p = cc.cut_pooled(pooled, cutoff=0.3, n_programs=None)
    cluster_0, cluster_1 = labels_p[0], labels_p[1]
    category = cc.occupancy(pooled, labels_p, [cluster_0, cluster_1], min_support=0.5)
    assert category.tolist() == [
        [cc.OCCUPANCY_SUPPORTED, cc.OCCUPANCY_SPLIT],
        [cc.OCCUPANCY_SUPPORTED, cc.OCCUPANCY_UNSUPPORTED],
    ]


def test_a_redundant_program_is_explained_by_the_others():
    programs_kg = F.normalize(torch.stack([block_program(0), block_program(1)]), p=1, dim=-1).double().numpy()
    with_mixture = np.concatenate([programs_kg, programs_kg.mean(axis=0, keepdims=True)])
    explained = cc._fraction_explained_by_others(with_mixture)
    assert explained[2] == pytest.approx(1.0, abs=1e-6)
    assert explained[0] < 0.9


def test_pooled_consensus_warns_about_programs_closer_than_the_cutoff():
    # programs on an arc, at angles a=0, b=0.2, c=0.39 and d=0.6: complete linkage merges b and c, then a with them,
    # so a cut at 0.39 leaves {a, b, c} (0.385 wide) and {d}, and c represents the first: it is 0.21 from d
    def at(angle: float) -> torch.Tensor:
        return torch.tensor([np.cos(angle), np.sin(angle)])

    consensus_by_k = {
        2: fake_consensus(torch.stack([at(0.0), at(0.6)]), [0.1, 0.5], [10, 10]),
        3: fake_consensus(torch.stack([at(0.2), at(0.39)]), [0.1, 0.9], [10, 10]),
    }
    pooled = cc.pool_programs(consensus_by_k)
    with pytest.warns(UserWarning, match=r"\[\(0, 1\)\] are closer to each other than the effective cutoff"):
        result = cc.pooled_consensus(pooled, cutoff=0.39, n_programs=None, min_persistence=0.0)
    assert result["effective_cutoff"] == pytest.approx(2 * np.sin(0.39 / 2))
    assert result["programs"]["nearest_distance"].tolist() == pytest.approx([2 * np.sin(0.21 / 2)] * 2)


def test_pooled_consensus_checks_its_parameters():
    pooled = cc.pool_programs(representative_scenario())
    with pytest.raises(ValueError, match="exactly one of cutoff and n_programs"):
        cc.pooled_consensus(pooled, cutoff=0.3, n_programs=3)
    with pytest.raises(ValueError, match="exactly one of cutoff and n_programs"):
        cc.pooled_consensus(pooled, cutoff=None, n_programs=None)
    with pytest.raises(ValueError, match="n_programs must be between"):
        cc.pooled_consensus(pooled, cutoff=None, n_programs=pooled.n_programs + 1)
    with pytest.raises(ValueError, match="min_persistence must be in"):
        cc.pooled_consensus(pooled, cutoff=0.3, n_programs=None, min_persistence=1.5)
    with pytest.raises(ValueError, match="representative must be"):
        cc.pooled_consensus(pooled, cutoff=0.3, n_programs=None, representative="best")  # type: ignore[arg-type]
    distinct = {
        k: fake_consensus(torch.stack([block_program(0, seed=k), block_program(1, seed=10 + k)]), [0.5] * 2, [10] * 2)
        for k in (2, 3)
    }
    with pytest.raises(ValueError, match="No cluster persists"):  # every program in a cluster of its own
        cc.pooled_consensus(cc.pool_programs(distinct), cutoff=1e-9, n_programs=None, min_persistence=1.0)
    with pytest.raises(ValueError, match="metric must be"):
        cc.pool_programs(representative_scenario(), "euclidean")  # type: ignore[arg-type]
    old = representative_scenario()
    del old[2]["program_silhouette_k"]
    with pytest.raises(ValueError, match="no per-program statistics"):
        cc.pool_programs(old)


def test_cluster_counts_by_cutoff_count_the_persistent_clusters():
    pooled = cc.pool_programs(representative_scenario())
    cutoffs, counts = cc.cluster_counts_by_cutoff(pooled, [0.5, 1.0], min_support=0.5, n_cutoffs=50)
    assert counts.shape == (2, 50) and cutoffs[0] == 0 and cutoffs[-1] == pytest.approx(pooled.linkage[-1, 2])
    assert (counts[1] <= counts[0]).all()  # fewer clusters persist at every k than at half of them
    labels_p = cc.cut_pooled(pooled, cutoff=0.3, n_programs=None)
    persistence_c = cc.cluster_persistence(pooled, labels_p, 0.5)
    i = int(np.searchsorted(cutoffs, 0.3)) - 1  # the last cutoff below 0.3, which cuts the same way here
    assert counts[0, i] == (persistence_c >= 0.5).sum()
