import pytest

from base2dfmm.verification import validate_regeneration


@pytest.mark.slow
def test_regeneration_matches_archive(repo_root):
    report = validate_regeneration(repo_root, write_report=False)
    errors = [row["base_ise_error"] for row in report["retained"]["regenerated_base_checks"]]
    assert len(errors) == 10
    assert max(errors) < 1e-10
    assert report["retained"]["contrast_shared_rotation_error"] < 1e-6
    assert report["nhanes_pairs"] == 96
    assert report["checks"]["holdout_perturbation_train_change"] == 0.0
    assert report["checks"]["global_block_error"] < 1e-10
