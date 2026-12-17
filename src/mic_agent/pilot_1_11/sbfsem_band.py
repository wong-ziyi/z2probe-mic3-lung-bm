"""SBF-SEM dark-centre band detector and aligned one-sided Z-persistence.

Contrast in the SBF-SEM stack is inverted relative to TEM (protocol M10): the band core is dark and its surroundings are
pale. Only the dark polarity exists here. The TEM pale-band model is never run on this modality.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dual_rail_dp import DUAL_RAIL, RailConfig, edge_filter, offset_grid, sample_profiles
from .strokes import Chain

SBF_CONFIG = RailConfig(polarities=('dark',), max_sep_nm=300.0, grazing_ramp_nm=50.0)
Z_MATCH_NM = 50.0


def check_sbf_config(cfg: RailConfig) -> RailConfig:
    if tuple(cfg.polarities) != ('dark',):
        raise ValueError('the SBF-SEM model is dark-centre only')
    return cfg


def load_shifts(data_root: Path) -> dict[str, tuple[float, float]]:
    with open(data_root / 'index' / 'sbfsem_alignment.json') as fh:
        raw = json.load(fh)['cumulative_shifts_px']
    return {k: (float(v['dy_px']), float(v['dx_px'])) for k, v in raw.items()}


def map_points(pts: np.ndarray, src: tuple[float, float], dst: tuple[float, float]) -> np.ndarray:
    """Coordinates of the same tissue point in another slice. A cumulative shift moves a slice onto the anchor."""
    return pts + np.asarray(src) - np.asarray(dst)


def z_persistence(slices: list[np.ndarray], shifts: list[tuple[float, float]], own_shift: tuple[float, float], c: Chain,
                  left_nm: np.ndarray, right_nm: np.ndarray, dual: np.ndarray, px_nm: float,
                  noises: list[dict[str, float]], cfg: RailConfig) -> np.ndarray:
    """Consecutive slices, counted away from the stack end, that keep an opposing dark-band edge pair near the same place.

    ``slices`` are ordered by distance from the scored slice. A slice keeps a site when both edges are >= the edge
    threshold after one common lateral move of at most 50 nm.
    """
    offs, _, _ = offset_grid(px_nm, cfg)
    n = c.n
    run, alive = np.zeros(n, int), dual.copy()
    moves = np.arange(-int(Z_MATCH_NM / px_nm), int(Z_MATCH_NM / px_nm) + 1)
    mid = len(offs) // 2
    for img, sh, ns in zip(slices, shifts, noises):
        pts = map_points(c.pts, own_shift, sh)
        _, g = edge_filter(sample_profiles(img, pts, c.normal, offs), px_nm, cfg)
        z = -g / ns['grad_mad']                                              # dark band: falls on the left, rises on the right
        keep = np.zeros(n, bool)
        for i in np.flatnonzero(alive):
            a = mid + int(round(left_nm[i] / px_nm)) + moves
            b = mid + int(round(right_nm[i] / px_nm)) + moves
            ok = (a >= 0) & (b < z.shape[1])
            keep[i] = bool(np.any((z[i, a[ok]] >= cfg.edge_mad) & (-z[i, b[ok]] >= cfg.edge_mad)))
        run[keep] += 1
        alive = keep
    return run


__all__ = ['SBF_CONFIG', 'check_sbf_config', 'load_shifts', 'map_points', 'z_persistence', 'DUAL_RAIL']
