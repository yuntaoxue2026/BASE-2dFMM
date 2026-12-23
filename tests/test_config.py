import numpy as np
import pandas as pd

from base2dfmm.config import load_config
from base2dfmm.nhanes_compare import assign_psu_folds
from base2dfmm.smoothers import SIGMA_T_GRID


def test_config_values_match_paper(repo_root):
    cfg = load_config(repo_root)
    sim = cfg["simulations"]
    assert sim["cao"]["replicates"] == 100
    assert sim["cao"]["n_total"] == 100 and sim["cao"]["n_train"] == 80
    assert sim["ablation"]["replicates"] == 200
    assert sim["shared_contrast"]["replicates"] == 200
    assert sim["dictionary"]["scales"] == list(SIGMA_T_GRID)
    assert sim["cao"]["seed_base"] == 20261217
    assert sim["ablation"]["seed_base"] == 20261218
    assert cfg["nhanes"]["repeats"] == 3 and cfg["nhanes"]["folds"] == 2
    assert cfg["figures"]["surface_rep"] == 0
    assert cfg["figures"]["matplotlib_jitter_seed"] == 4871


def test_psu_folds_keep_units_together_and_balance():
    strata = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    psu = np.array([1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3])
    fold = assign_psu_folds(strata, psu, seed=20261220, n_folds=2)
    frame = pd.DataFrame(dict(strata=strata, psu=psu, fold=fold))
    # Each PSU belongs to exactly one fold.
    assert frame.groupby(["strata", "psu"]).fold.nunique().max() == 1
    # PSU counts are balanced within each stratum.
    for _, g in frame.drop_duplicates(["strata", "psu"]).groupby("strata"):
        assert abs((g.fold == 0).sum() - (g.fold == 1).sum()) <= 1
    # Deterministic given the seed.
    assert np.array_equal(fold, assign_psu_folds(strata, psu, seed=20261220, n_folds=2))
    assert not np.array_equal(fold, assign_psu_folds(strata, psu, seed=20261221, n_folds=2))


def test_archived_nhanes_arrays(repo_root):
    main = np.load(repo_root / "data/derived/nhanes_rmfd.npz")
    sens = np.load(repo_root / "data/derived/nhanes_rmfd_sens.npz")
    assert main["Y"].shape == (3088, 7, 48)
    assert sens["Y"].shape == (4525, 7, 48)
    assert np.isfinite(main["Y"]).all()
    assert main["counts"].min() >= 20
    assert sens["counts"].min() >= 10
    assert set(np.unique(main["cycle"])) <= {"G", "H"}
    meta = pd.read_csv(repo_root / "data/derived/nhanes_rmfd_meta.csv")
    assert len(meta) == 3088
    assert meta["seqn"].is_unique
