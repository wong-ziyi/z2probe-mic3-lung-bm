"""The 8 + 2 blind packet. Crops hold tissue, so they are written only below the git-ignored pilot run directory."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

CROP_PX = 512
LEGEND_PX = 36
SCALE_BAR_NM = 500.0
CLEARANCE = 'PENDING_HUMAN_CONFIRMATION'
N_ITEMS = 10


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def salted_sha256(salt_hex: str, obj: Any) -> str:
    return sha256(bytes.fromhex(salt_hex) + canonical_json(obj))


def salted_rng(salt_hex: str, label: str) -> np.random.Generator:
    return np.random.default_rng(np.frombuffer(hashlib.sha256(bytes.fromhex(salt_hex) + label.encode()).digest(), np.uint32))


def plan_packet(positives: dict[str, list[dict]], controls: dict[str, list[dict]], tiers: dict[str, float],
                salt_hex: str) -> dict[str, Any]:
    """Draw 4 unique crops per pitch tier (one per frame; one of them a control candidate) and 1 hidden repeat per tier.

    In each tier the frame with the strongest collagen candidate supplies the control; ties go to the lower frame ID. If
    a tier has no control candidate, that frame gives a positive crop instead and the shortage is recorded.
    """
    rng = salted_rng(salt_hex, 'sampling')
    unique: list[dict[str, Any]] = []
    repeats: list[dict[str, Any]] = []
    shortage: list[str] = []
    for tier in sorted(set(tiers.values())):
        frames = sorted(f for f in tiers if tiers[f] == tier)
        best = {f: max((c['score'] for c in controls.get(f, [])), default=0) for f in frames}
        ctrl = min(frames, key=lambda f: (-best[f], f)) if max(best.values()) > 0 else None
        if ctrl is None:
            shortage.append(f'no control candidate at {tier} nm/px')
        pos_here = []
        for f in frames:
            if f == ctrl:
                top = [c for c in controls[f] if c['score'] == best[f]]
                pick = dict(top[int(rng.integers(len(top)))], kind='control_candidate')
            elif positives.get(f):
                pick = dict(positives[f][int(rng.integers(len(positives[f])))], kind='positive')
            else:
                shortage.append(f'no positive crop in {f}')
                continue
            pick.update(frame=f, pixel_size_nm=tier, rotate180=False, repeat_of=None)
            unique.append(pick)
            if pick['kind'] == 'positive':
                pos_here.append(pick)
        if pos_here:
            src = pos_here[int(rng.integers(len(pos_here)))]
            repeats.append(dict(src, rotate180=True, repeat_of=[src['frame'], src['row'], src['col']]))
    items = unique + repeats
    order = salted_rng(salt_hex, 'order').permutation(len(items))
    items = [dict(items[j], item_id=f'CROP_111_{i + 1:02d}') for i, j in enumerate(order)]
    return {'crop_px': CROP_PX, 'quota': '4 unique per tier (1 control candidate), 1 hidden repeat per tier',
            'sampling': 'uniform over candidates with a generator seeded by SHA-256(salt + label)', 'shortage': shortage,
            'duplicate_rule': 'uniform over the positive crops of the tier, shown rotated by 180 degrees',
            'positive_candidates': positives, 'control_candidates': controls, 'items': items}


def _sanitizer(repo: Path):
    path = repo / 'runs' / 'pilot_1_19_1_11' / 'monitor' / 'telemetry.py'
    if not path.is_file():
        return strip_png_metadata
    spec = importlib.util.spec_from_file_location('_pilot_telemetry', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.sanitize_png_bytes


def strip_png_metadata(data: bytes) -> bytes:
    """Fallback when the git-ignored monitor is absent: keep IHDR, IDAT and IEND only."""
    out, pos = [data[:8]], 8
    while pos < len(data):
        size = int.from_bytes(data[pos:pos + 4], 'big')
        if data[pos + 4:pos + 8] in (b'IHDR', b'IDAT', b'IEND'):
            out.append(data[pos:pos + 12 + size])
        pos += 12 + size
    return b''.join(out)


def render_crop(img: np.ndarray, row: int, col: int, px_nm: float, rotate180: bool, repo: Path) -> bytes:
    """Raw gray crop with a scale bar in a strip below the tissue. No stroke, rail or source name is drawn."""
    tile = img[row:row + CROP_PX, col:col + CROP_PX]
    if tile.shape != (CROP_PX, CROP_PX):
        raise ValueError('the crop leaves the frame')
    if rotate180:
        tile = tile[::-1, ::-1]
    im = Image.new('L', (CROP_PX, CROP_PX + LEGEND_PX), 255)
    im.paste(Image.fromarray(np.clip(tile, 0, 255).astype(np.uint8)), (0, 0))
    d = ImageDraw.Draw(im)
    bar = int(round(SCALE_BAR_NM / px_nm))
    d.rectangle([12, CROP_PX + 20, 12 + bar, CROP_PX + 26], fill=0)
    d.text((12, CROP_PX + 4), f'{SCALE_BAR_NM:.0f} nm', fill=0)
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    return _sanitizer(repo)(buf.getvalue())


def to_crop_xy(rc: np.ndarray, row: int, col: int, rotate180: bool) -> np.ndarray:
    """Frame (row, col) to crop (x, y) pixels."""
    xy = np.c_[rc[:, 1] - col, rc[:, 0] - row]
    return (CROP_PX - 1) - xy if rotate180 else xy


def public_packet(plan: dict[str, Any], manifest_sha: str, predictions_sha: str) -> dict[str, Any]:
    items = [{'item_id': it['item_id'], 'pixel_size_nm': it['pixel_size_nm'],
              'images': {'crop': f"blind_crops/{it['item_id']}.png"}} for it in plan['items']]
    return {'track': '1.11', 'blind_manifest_salted_sha256': manifest_sha, 'blind_manifest_1_11_salted_sha256': manifest_sha,
            'predictions_sha256': predictions_sha, 'predictions_1_11_sha256': predictions_sha, 'local_only': True,
            'human_release_clearance': CLEARANCE, 'items': items}


def ensure_local_only(path: Path, repo: Path) -> Path:
    """Refuse any destination for tissue pixels other than the git-ignored pilot run directory."""
    p, base = path.resolve(), (repo / 'runs' / 'pilot_1_19_1_11' / 'track_b_1_11').resolve()
    if not p.is_relative_to(base):
        raise PermissionError('1.11 tissue pixels may only be written below runs/pilot_1_19_1_11/track_b_1_11')
    return p
