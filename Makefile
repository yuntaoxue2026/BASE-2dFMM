PYTHON ?= python3
RSCRIPT ?= Rscript

.PHONY: install test verify cao ablation shared tables figures all clean

install:
	$(PYTHON) -m pip install -e ".[test,figures,nhanes]"

test:
	$(PYTHON) -m pytest -q

# Fast checks against the archived results (no R, no external data).
verify:
	$(PYTHON) scripts/verify_saved_results.py
	$(PYTHON) scripts/validate_regeneration.py --no-write
	$(PYTHON) scripts/verify_figures.py

# Paired comparison with the author-code GCV smoother (requires R and refund 0.1-40).
cao:
	$(PYTHON) scripts/run_cao_study.py
	$(PYTHON) scripts/fetch_cao_source.py
	$(RSCRIPT) R/run_cao_gcv.R .

ablation:
	$(PYTHON) scripts/run_ablation_study.py

shared:
	$(PYTHON) scripts/run_shared_contrast.py

tables:
	$(PYTHON) scripts/build_tables.py

figures:
	$(PYTHON) scripts/make_figures.py
	$(PYTHON) scripts/export_figure_pngs.py

# Simulation-only reproduction (no R, no external data).
all: ablation shared cao tables figures

clean:
	rm -rf results/cao/inputs Rlib build .pytest_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
