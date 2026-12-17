# make install && make test && make replay
PYTHON = python
# Commands of this challenge: one shell line each. `make eval` and `make train` stop with an error until they are set.
EVAL_CMD =
TRAIN_CMD =
# One path: an episode log, a folder of logs or a results.json. Spaces are allowed.
DASHBOARD_INPUT = runs/replay

.PHONY: install test replay eval train clean
.PHONY: fetch-eval fetch-train
.PHONY: dashboard

install:
	$(PYTHON) -m pip install -e ".[test]"

test:
	$(PYTHON) -m pytest -q

# Tier 1: offline synthetic replay on a CPU, under 30 s.
replay:
	python scripts/bm_1_11_replay.py

# Tier 2 and tier 3 inputs: pinned revisions, SHA-256 checked.
fetch-eval:
	$(PYTHON) scripts/fetch_artifacts.py --tier eval

fetch-train:
	$(PYTHON) scripts/fetch_artifacts.py --tier train

eval: fetch-eval
train: fetch-train

eval:
	$(if $(EVAL_CMD),$(EVAL_CMD),@echo "eval: EVAL_CMD is not set in the Makefile" >&2; exit 2)

train:
	$(if $(TRAIN_CMD),$(TRAIN_CMD),@echo "train: TRAIN_CMD is not set in the Makefile" >&2; exit 2)

# Writes docs/dashboard/index.html. Check what every image shows, and its licence, before you commit it.
dashboard:
	mkdir -p docs/dashboard
	$(PYTHON) scripts/build_review_dashboard.py "$(DASHBOARD_INPUT)" -o docs/dashboard/index.html

# Build and test leftovers only. Downloaded artifacts, runs/ and the committed dashboard are kept.
clean:
	rm -rf build dist .pytest_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
