"""Challenge 1.11 redesigned roadmap (RD-M0..RD-M5) modules.

RD-M0 freezes the split (``splits``), the trinary target contract (``targets``) and the phantom-calibrated
measurability thresholds (``m0_phantoms``) before any RD-M1 training run (AGENTS.md B-2). Plan:
``knowledge/handoff/plan_1_11_redesigned_roadmap.md``. Frozen pilot code (``mic_agent.pilot_1_11``,
``scripts/mic_1_11_eval.py``, ``scripts/mic_bio_loss_registry.py``) is imported read-only and never edited.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_REL = 'data/challenges_2026/1.11'


def load_script_module(name: str, repo: Path = REPO_ROOT) -> ModuleType:
    """Import ``scripts/<name>.py`` read-only (the frozen scripts are not a package)."""
    key = f'_bm_1_11_frozen_{name}'
    if key in sys.modules:
        return sys.modules[key]
    path = repo / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot import scripts/{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(key, None)
        raise
    return mod
