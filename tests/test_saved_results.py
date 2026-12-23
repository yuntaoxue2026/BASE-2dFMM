from base2dfmm.verification import verify_figures, verify_saved_results


def test_saved_results_are_consistent(repo_root):
    report = verify_saved_results(repo_root)
    assert report["status"] == "PASS"
    assert report["counts"] == dict(ablation=4800, cao=500, shared=1000, nhanes=96)


def test_figure_summaries_match_paired_results(repo_root):
    assert verify_figures(repo_root).startswith("PASS")
