# make install && make test && make replay
PYTHON = python
# Commands of this challenge: one shell line each. `make eval` and `make train` stop with an error until they are set.
EVAL_CMD =
TRAIN_CMD =

.PHONY: install test replay eval train clean
.PHONY: fetch-eval fetch-train
.PHONY: viewer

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

# The offline viewer needs no build step. The Viewer Pages workflow (started by hand) serves the same files
# after checking each against its reviewed SHA-256.
viewer:
	@echo "Open submission/challenge_1_11/viewer/index.html in a browser (offline, no build step)."

# Build and test leftovers only. Downloaded artifacts and runs/ are kept.
clean:
	rm -rf build dist .pytest_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
