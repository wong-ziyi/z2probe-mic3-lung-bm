# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
r"""Standalone basement-membrane inference and apparent-width morphometry CLI (Challenge 1.11, DEC-41e E1).

One TEM micrograph, one SBF-SEM slice or a folder of slices in; per image out::

    prob_map.png  prob_map.npz  morphometry.json  sites.csv  irregularities.json  qc_overlay.png

(plus ``morphometry_stack.json`` for a slice folder, with one sub-folder per slice).

Usage::

    # CPU path: precomputed logits, PyTorch is never imported
    python scripts/bm_1_11_predict_morphometry.py --image frame.png --px-nm 5.510343 \
        --modality tem --logits frame_logits.npz --out out_dir

    # model path: one .pt checkpoint or a folder of them (needs PyTorch, transformers and the pinned
    # facebook/dinov2-base weights in the local Hugging Face cache; nothing is downloaded)
    python scripts/bm_1_11_predict_morphometry.py --image frame.tif --px-nm 5.510343 \
        --modality tem --checkpoint weights/tem_c2_nnpu --out out_dir

    # SBF-SEM slice folder with a (Z, H, W) logit stack
    python scripts/bm_1_11_predict_morphometry.py --image slices/ --px-nm 7.0 \
        --modality sbfsem --logits stack_logits.npy --out out_dir

Flags: ``--image`` (file or folder, required), ``--px-nm`` (required), ``--modality {tem,sbfsem}`` (default
``tem``), ``--checkpoint``, ``--logits`` (at least one of the two; precomputed logits take precedence),
``--probs-input`` (``--logits`` holds probabilities), ``--threshold`` (logit; default: the frozen cutoff of the
modality, ``4.32604325`` for TEM and ``3.127776`` for SBF-SEM), ``--archetype-model``, ``--frame-id``, ``--device``,
``--max-sites`` (site cap per image, frozen default 1500) and ``--out`` (required).

All logic lives in ``mic_agent.bm_1_11.morphometry_cli``. Claim ceiling (DEC-39): apparent 2D width only, never
physical thickness truth; hotspots are candidates for visual review.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))

from mic_agent.bm_1_11 import morphometry_cli  # noqa: E402


def main(argv=None) -> int:
    return morphometry_cli.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
