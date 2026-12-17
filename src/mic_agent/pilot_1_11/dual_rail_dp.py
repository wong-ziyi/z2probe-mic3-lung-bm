"""Dual-rail edge snapping on the native pixel grid in physical nm.

Along each stroke normal the detector looks for two opposing edges that bracket a band. A dynamic programme links the
pair (left, right) over 10 nm arc steps and may fall back to an explicit one-rail or no-rail state. The image is only
*sampled* on the normals; it is never resampled to another pixel size.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d, map_coordinates

from .strokes import ARC_STEP_NM, Chain

NO_RAIL, ONE_RAIL, DUAL_RAIL = 0, 1, 2
STATE_NAMES = {NO_RAIL: 'no_rail', ONE_RAIL: 'one_rail', DUAL_RAIL: 'dual_rail'}


@dataclass(frozen=True)
class RailConfig:
    """Every number that decides a snap. Frozen in scoring_manifest.json before the binding run."""
    search_nm: float = 200.0
    flank_nm: float = 30.0
    min_sep_px: float = 4.0
    min_sep_nm: float = 25.0
    max_sep_nm: float = 300.0
    edge_sigma_nm: float = 4.0          # Gaussian-derivative sigma along the normal (never below 1 native px)
    arc_sigma_sites: float = 4.0        # averaging along the stroke
    edge_mad: float = 2.0
    edge_cap: float = 5.0
    over_cap_gain: float = 0.1          # small reward above the cap, so a rail prefers the crest of its own edge
    refine_nm: float = 15.0             # the rail then climbs to the nearest crest of |gradient| within this distance
    shift_per_nm: float = 0.02
    switch_cost: float = 1.5
    one_rail_gain: float = 0.5
    one_rail_cost: float = 0.5
    centre_per_nm: float = 0.005
    contrast_weight: float = 1.0
    contrast_cap: float = 3.0
    inner_edge_weight: float = 1.0       # cost of a strong edge *inside* the band (membrane-band-membrane sandwich)
    inner_edge_cap: float = 6.0
    inner_margin_nm: float = 12.0
    tie_fraction: float = 0.10
    tie_min_move_nm: float = 25.0
    tie_half_window_sites: int = 5
    grazing_ramp_nm: float = 40.0
    polarities: tuple[str, ...] = ('pale', 'dark')   # the first one is the prior (TEM: pale band, protocol M10)
    polarity_coverage: float = 0.25     # the prior is kept while its dual-rail path covers this share of the chain

    def as_dict(self) -> dict:
        return asdict(self)


def sample_profiles(img: np.ndarray, pts: np.ndarray, nrm: np.ndarray, offsets_px: np.ndarray) -> np.ndarray:
    r = pts[:, :1] + nrm[:, :1] * offsets_px
    c = pts[:, 1:] + nrm[:, 1:] * offsets_px
    return map_coordinates(img, [r, c], order=1, mode='nearest', output=np.float32)


def offset_grid(px_nm: float, cfg: RailConfig) -> tuple[np.ndarray, int, int]:
    """Native-pixel offsets: (all offsets, pad, half search width K)."""
    k = int(np.floor(cfg.search_nm / px_nm))
    pad = int(np.ceil(cfg.flank_nm / px_nm)) + 2
    return np.arange(-k - pad, k + pad + 1, dtype=float), pad, k


def edge_filter(p: np.ndarray, px_nm: float, cfg: RailConfig) -> tuple[np.ndarray, np.ndarray]:
    """(arc-averaged profiles, gradient per nm along the normal)."""
    ps = gaussian_filter1d(p, cfg.arc_sigma_sites, axis=0, mode='nearest') if len(p) > 1 else p
    sig = max(1.0, cfg.edge_sigma_nm / px_nm)
    return ps, gaussian_filter1d(ps, sig, axis=1, order=1, mode='nearest') / px_nm


def frame_noise(img: np.ndarray, px_nm: float, cfg: RailConfig, seed: int = 111, n_seg: int = 400) -> dict[str, float]:
    """Frame-wide, label-free scale of the edge filter: the same filter on randomly placed, randomly turned segments."""
    rng = np.random.default_rng(seed)
    offs = np.arange(-20, 21, dtype=float)
    n = 15
    reach = 20 + n * ARC_STEP_NM / px_nm
    h, w = img.shape
    grads, levels = [], []
    for _ in range(n_seg):
        p0 = np.array([rng.uniform(reach, h - reach), rng.uniform(reach, w - reach)])
        a = rng.uniform(0, np.pi)
        t = np.array([np.sin(a), np.cos(a)])
        pts = p0 + np.arange(n)[:, None] * t * ARC_STEP_NM / px_nm
        ps, g = edge_filter(sample_profiles(img, pts, np.tile([-t[1], t[0]], (n, 1)), offs), px_nm, cfg)
        grads.append(g[n // 2, 8:-8])
        levels.append(ps[n // 2, 8:-8])
    g, v = np.concatenate(grads), np.concatenate(levels)
    med = np.median(v)
    return {'grad_mad': float(max(1.4826 * np.median(np.abs(g - np.median(g))), 1e-6)),
            'level_mad': float(max(1.4826 * np.median(np.abs(v - med)), 1e-6)), 'level_median': float(med)}


@njit(cache=True)
def _emission(ps, g, sign, gmad, lmad, pad, k, px, min_sep, max_sep, thr, cap, over, wc, ccap, wi, icap, margin, centre, flank):
    """Evidence of every (left, right) pair at every site; -1e9 marks a pair that breaks a hard rule."""
    n, m = ps.shape[0], 2 * k + 1
    out = np.full((n, m, m), -1e9, np.float32)
    single = np.full((n, 2, m), -1e9, np.float32)
    for i in range(n):
        c1 = np.zeros(ps.shape[1] + 1)
        for j in range(ps.shape[1]):
            v = (ps[i, j] - ps[i, 0]) / lmad
            c1[j + 1] = c1[j] + v
        for a in range(m):
            z = sign * g[i, a + pad] / gmad
            if z >= thr:
                single[i, 0, a] = min(z, cap) - thr + over * max(z - cap, 0.0)
            if -z >= thr:
                single[i, 1, a] = min(-z, cap) - thr + over * max(-z - cap, 0.0)
        for a in range(m):
            if single[i, 0, a] < -1e8:
                continue
            ja = a + pad
            fl = (c1[ja - 1] - c1[ja - 1 - flank]) / flank
            inner, seen = 0.0, ja + margin          # strongest edge met so far inside the band
            for b in range(a + min_sep, min(m, a + max_sep + 1)):
                while seen <= b + pad - margin:
                    inner = max(inner, abs(g[i, seen]) / gmad)
                    seen += 1
                if single[i, 1, b] < -1e8:
                    continue
                jb = b + pad
                lo, hi = ja + 1, jb            # interior samples, rails excluded
                q = hi - lo
                mean = (c1[hi] - c1[lo]) / q
                fr = (c1[jb + 2 + flank] - c1[jb + 2]) / flank
                worst = min(sign * (mean - fl), sign * (mean - fr))
                con = max(-ccap, min(ccap, worst))
                out[i, a, b] = (single[i, 0, a] + single[i, 1, b] + wc * con - wi * min(max(inner - thr, 0.0), icap)
                                - centre * px * abs(0.5 * (a + b) - k))
    return out, single


@njit(cache=True)
def _relax(cost, lam):
    """In-place min over L1 moves: cost[a,b] <- min_{a',b'} cost[a',b'] + lam(|a-a'| + |b-b'|)."""
    m, q = cost.shape
    for a in range(1, m):
        for b in range(q):
            cost[a, b] = min(cost[a, b], cost[a - 1, b] + lam)
    for a in range(m - 2, -1, -1):
        for b in range(q):
            cost[a, b] = min(cost[a, b], cost[a + 1, b] + lam)
    for a in range(m):
        for b in range(1, q):
            cost[a, b] = min(cost[a, b], cost[a, b - 1] + lam)
        for b in range(q - 2, -1, -1):
            cost[a, b] = min(cost[a, b], cost[a, b + 1] + lam)


@njit(cache=True)
def _dp(em, single, lam, switch, gain1, cost1):
    """Minimum-cost path over dual(left,right), one-rail(side,pos) and no-rail. Returns state, left, right, total."""
    n, m = em.shape[0], em.shape[1]
    inf = np.float32(1e9)
    fd = np.empty((n, m, m), np.float32)
    fs = np.empty((n, 2, m), np.float32)
    fn = np.empty(n, np.float32)
    bd = np.empty(n)
    bs = np.empty(n)
    for i in range(n):
        if i:
            pd = fd[i - 1].copy()
            _relax(pd, lam)
            ps = fs[i - 1].copy()
            for s in range(2):
                for a in range(1, m):
                    ps[s, a] = min(ps[s, a], ps[s, a - 1] + lam)
                for a in range(m - 2, -1, -1):
                    ps[s, a] = min(ps[s, a], ps[s, a + 1] + lam)
            best = min(bd[i - 1], bs[i - 1], fn[i - 1]) + switch
        bd[i], bs[i] = inf, inf
        for a in range(m):
            for b in range(m):
                e = em[i, a, b]
                if e < -1e8:
                    fd[i, a, b] = inf
                    continue
                prev = 0.0 if i == 0 else min(pd[a, b], best)
                fd[i, a, b] = prev - e
                bd[i] = min(bd[i], fd[i, a, b])
        for s in range(2):
            for a in range(m):
                e = single[i, s, a]
                if e < -1e8:
                    fs[i, s, a] = inf
                    continue
                prev = 0.0 if i == 0 else min(ps[s, a], best)
                fs[i, s, a] = prev - (gain1 * e - cost1)
                bs[i] = min(bs[i], fs[i, s, a])
        fn[i] = 0.0 if i == 0 else min(fn[i - 1], best)
    state = np.zeros(n, np.int64)
    left = np.full(n, -1, np.int64)
    right = np.full(n, -1, np.int64)
    total = min(bd[n - 1], bs[n - 1], fn[n - 1])

    def pick(i, kind):
        ba, bb, v = -1, -1, np.float32(2e9)
        if kind == 2:
            for a in range(m):
                for b in range(m):
                    if fd[i, a, b] < v:
                        ba, bb, v = a, b, fd[i, a, b]
        elif kind == 1:
            for s in range(2):
                for a in range(m):
                    if fs[i, s, a] < v:
                        ba, bb, v = s, a, fs[i, s, a]
        return ba, bb

    i = n - 1
    kind = 2 if bd[i] <= total else (1 if bs[i] <= total else 0)
    a, b = pick(i, kind)
    while True:
        state[i] = kind
        if kind == 2:
            left[i], right[i] = a, b
        elif kind == 1:
            left[i] = b if a == 0 else -1
            right[i] = b if a == 1 else -1
        if i == 0:
            break
        # Cheapest way into (kind, a, b): stay with a lateral move, or switch state.
        j = i - 1
        best = min(bd[j], bs[j], fn[j]) + switch
        stay, sa, sb = np.float32(2e9), -1, -1
        if kind == 2:
            for x in range(m):
                for y in range(m):
                    v = fd[j, x, y] + lam * (abs(x - a) + abs(y - b))
                    if v < stay:
                        stay, sa, sb = v, x, y
        elif kind == 1:
            for y in range(m):
                v = fs[j, a, y] + lam * abs(y - b)
                if v < stay:
                    stay, sa, sb = v, a, y
        else:
            stay = fn[j]
        if stay <= best:
            a, b = sa, sb
        else:
            floor = best - switch
            kind = 2 if bd[j] <= floor else (1 if bs[j] <= floor else 0)
            a, b = pick(j, kind)
        i = j
    return state, left, right, total


@njit(cache=True)
def _ties(em, state, left, right, half, move, frac):
    """True where another rail pair, moved by at least ``move`` px on one side, has >= (1-frac) of the local evidence."""
    n, m = em.shape[0], em.shape[1]
    tie = np.zeros(n, np.bool_)
    ratio = np.zeros(n)
    for i in range(n):
        if state[i] != 2:
            continue
        js = [j for j in range(max(0, i - half), min(n, i + half + 1)) if state[j] == 2]
        own = 0.0
        for j in js:
            own += em[j, left[j], right[j]]
        if own <= 0:
            tie[i] = True
            ratio[i] = np.inf
            continue
        best = 0.0
        for da in range(-left[i], m - left[i]):
            for db in range(-right[i], m - right[i]):
                if abs(da) < move and abs(db) < move:
                    continue
                if right[i] + db <= left[i] + da:
                    continue
                s = 0.0
                for j in js:
                    a, b = left[j] + da, right[j] + db
                    if 0 <= a < m and 0 <= b < m and em[j, a, b] > 0:
                        s += em[j, a, b]
                if s > best:
                    best = s
        ratio[i] = best / own
        tie[i] = ratio[i] >= 1.0 - frac
    return tie, ratio


def _climb(sg: np.ndarray, j: int, reach: int) -> int:
    """Nearest crest of the signed edge strength ``sg``, at most ``reach`` samples from ``j``."""
    start = j
    while 1 < j < len(sg) - 2 and abs(j - start) < reach:
        step = 1 if sg[j + 1] > sg[j] and sg[j + 1] >= sg[j - 1] else -1 if sg[j - 1] > sg[j] else 0
        if not step:
            break
        j += step
    return j


def _subpixel(absg: np.ndarray, j: int) -> float:
    a, b, c = absg[j - 1], absg[j], absg[j + 1]
    den = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < -1e-12 else 0.0


def _ramp_nm(ps: np.ndarray, j: int, px_nm: float, reach: int) -> float:
    """10-90 % edge ramp width around sample ``j`` on the native profile (nm)."""
    lo, hi = max(0, j - reach), min(len(ps) - 1, j + reach)
    seg = ps[lo:hi + 1].astype(float)
    if ps[min(j + 1, len(ps) - 1)] < ps[max(j - 1, 0)]:
        seg = -seg
    c = j - lo
    a = c
    while a > 0 and seg[a - 1] < seg[a]:
        a -= 1
    b = c
    while b < len(seg) - 1 and seg[b + 1] > seg[b]:
        b += 1
    v0, v1 = seg[a], seg[b]
    if v1 - v0 <= 1e-9 or b == a:
        return float('nan')
    x = np.arange(a, b + 1, dtype=float)
    y = np.maximum.accumulate(seg[a:b + 1])
    x10 = np.interp(v0 + 0.1 * (v1 - v0), y, x)
    x90 = np.interp(v0 + 0.9 * (v1 - v0), y, x)
    return float((x90 - x10) * px_nm)


def snap_chain(img: np.ndarray, c: Chain, px_nm: float, noise: dict[str, float], cfg: RailConfig) -> dict[str, np.ndarray]:
    """Snap one centre line. Offsets are nm along the normal, positive to the right of the (-dc, dr) tangent normal."""
    offs, pad, k = offset_grid(px_nm, cfg)
    raw = sample_profiles(img, c.pts, c.normal, offs)
    ps, g = edge_filter(raw, px_nm, cfg)
    min_sep = int(np.ceil(max(cfg.min_sep_px, cfg.min_sep_nm / px_nm)))
    max_sep = int(np.floor(cfg.max_sep_nm / px_nm))
    flank = max(2, int(round(cfg.flank_nm / px_nm)) - 2)
    flank = min(flank, pad - 2)
    best = None
    totals = {}
    for pol in cfg.polarities:
        sign = 1.0 if pol == 'pale' else -1.0
        em, single = _emission(ps, g, sign, noise['grad_mad'], noise['level_mad'], pad, k, px_nm, min_sep, max_sep,
                               cfg.edge_mad, cfg.edge_cap, cfg.over_cap_gain, cfg.contrast_weight, cfg.contrast_cap, cfg.inner_edge_weight,
                               cfg.inner_edge_cap, max(1, int(round(cfg.inner_margin_nm / px_nm))), cfg.centre_per_nm, flank)
        res = _dp(em, single, cfg.shift_per_nm * px_nm, cfg.switch_cost, cfg.one_rail_gain, cfg.one_rail_cost)
        totals[pol] = round(float(res[3]), 3)
        cover = float((res[0] == DUAL_RAIL).mean())
        # Raw evidence cannot choose the polarity: the outer faces of the whole air-blood barrier (dark between two pale
        # lumens) are stronger edges than the faces of the band inside it.
        if best is None or (best[3] < cfg.polarity_coverage and cover > best[3]):
            best = (pol, res, em, cover)
        else:
            break
    pol, (state, li, ri, _), em, _ = best
    move = max(1, int(np.ceil(cfg.tie_min_move_nm / px_nm)))
    tie, ratio = _ties(em, state, li, ri, cfg.tie_half_window_sites, move, cfg.tie_fraction)
    n = c.n
    nan = np.full(n, np.nan)
    left, right, evid, wl, wr, con = (nan.copy() for _ in range(6))
    reach = int(np.ceil(80.0 / px_nm))
    climb = max(1, int(round(cfg.refine_nm / px_nm)))
    for i in range(n):
        if state[i] == DUAL_RAIL:
            ja, jb = li[i] + pad, ri[i] + pad
            up = g[i] if pol == 'pale' else -g[i]
            ja, jb = _climb(up, ja, climb), _climb(-up, jb, climb)
            if jb - ja < min_sep:                                        # both rails slid onto one edge: keep the path
                ja, jb = li[i] + pad, ri[i] + pad
            absg = np.abs(g[i])
            left[i] = (offs[ja] + _subpixel(absg, ja)) * px_nm
            right[i] = (offs[jb] + _subpixel(absg, jb)) * px_nm
            evid[i] = em[i, li[i], ri[i]]
            wl[i], wr[i] = _ramp_nm(ps[i], ja, px_nm, reach), _ramp_nm(ps[i], jb, px_nm, reach)
            inner = ps[i, ja + 1:jb].mean()
            lo, hi = max(1, ja - 1), min(ps.shape[1] - 1, jb + 2)              # a rail near +-200 nm keeps a shorter flank
            outer = 0.5 * (ps[i, max(0, lo - flank):lo].mean() + ps[i, hi:hi + flank].mean())
            con[i] = (inner - outer) / noise['level_mad']
        elif state[i] == ONE_RAIL:
            j = li[i] if li[i] >= 0 else ri[i]
            (left if li[i] >= 0 else right)[i] = offs[j + pad] * px_nm
    final = state.copy()
    final[(state == DUAL_RAIL) & tie] = NO_RAIL
    w_blur = np.where(np.isfinite(wl) & np.isfinite(wr), 0.5 * (wl + wr), np.fmax(wl, wr))
    thick = np.where(final == DUAL_RAIL, right - left, np.nan)
    return {'state': final, 'dp_state': state, 'tie': tie, 'tie_ratio': ratio, 'left_nm': left, 'right_nm': right,
            'thickness_nm': thick, 'evidence': np.where(final == DUAL_RAIL, np.maximum(np.nan_to_num(evid), 0.0), 0.0),
            'evidence_dp': np.where(state == DUAL_RAIL, np.maximum(np.nan_to_num(evid), 0.0), 0.0),
            'w_blur_nm': w_blur, 'contrast': con, 'grazing': (final == DUAL_RAIL) & (w_blur >= cfg.grazing_ramp_nm),
            'polarity': np.full(n, 1 if pol == 'pale' else -1), 'polarity_totals': totals}


def window_starts(ok: np.ndarray, window_sites: int) -> list[int]:
    """First sites of consecutive non-overlapping windows made only of eligible sites."""
    out = []
    i, n = 0, len(ok)
    while i + window_sites <= n:
        bad = np.flatnonzero(~ok[i:i + window_sites])
        if len(bad):
            i += int(bad[-1]) + 1
            continue
        out.append(i)
        i += window_sites
    return out


def window_scores(values: np.ndarray, ok: np.ndarray, window_sites: int) -> list[float]:
    return [float(values[i:i + window_sites].mean()) for i in window_starts(ok, window_sites)]


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(tie)."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float('nan')
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
