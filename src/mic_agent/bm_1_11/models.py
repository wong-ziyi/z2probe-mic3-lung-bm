"""SPEC-1.11-RD-03 Tier-1 public core: a small native-grid residual U-Net (original code, MIT).

``NativeResUNet2D`` is a 4-stage encoder-decoder (residual 3x3 Conv + GroupNorm + SiLU blocks, ``MaxPool2d(2)`` down,
bilinear up with ``1x1`` skip fusion) with two heads:

* ``bm_logits`` ``(B, 2, H, W)``: basement-membrane foreground logits ([bg, fg]),
* ``ori_vec`` ``(B, 2, H, W)``: unnormalised double-angle tangent ``(cos 2theta, sin 2theta)``.

The interior-EDT head (plan section 3.1, head 3) is deliberately absent: ``edt_head_enabled = False`` and
``lambda_edt = 0.0``, because no independently verified clean boundaries exist on the training frames.

``predict_sliding_window`` runs on the native grid (e.g. ``2048 x 2048``) with Hann-window blending; images are never
resampled to ``5 nm/px``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LAMBDA_EDT = 0.0
EDT_STATUS = 'DISABLED_BY_GATE (lambda_EDT=0.0; no independent clean boundaries on training frames)'


def _groups(ch: int) -> int:
    for g in (8, 6, 4, 3, 2, 1):
        if ch % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_groups(cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_groups(cout), cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.gn1(self.conv1(x)))
        y = self.gn2(self.conv2(y))
        return self.act(y + self.skip(x))


class UpBlock(nn.Module):
    """Bilinear x2 upsample, concatenate the skip, ``1x1`` fusion, then a residual block."""

    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.fuse = nn.Conv2d(cin + cskip, cout, 1, bias=False)
        self.block = ResBlock(cout, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.block(self.fuse(torch.cat([x, skip], 1)))


class NativeResUNet2D(nn.Module):
    edt_head_enabled = False
    lambda_edt = LAMBDA_EDT

    def __init__(self, in_channels: int = 1, base_channels: int = 24, num_classes: int = 2) -> None:
        super().__init__()
        c = [base_channels * m for m in (1, 2, 4, 8)]
        self.in_channels = in_channels
        self.enc = nn.ModuleList([ResBlock(in_channels, c[0]), ResBlock(c[0], c[1]), ResBlock(c[1], c[2]),
                                  ResBlock(c[2], c[3])])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResBlock(c[3], 2 * c[3])
        self.dec = nn.ModuleList([UpBlock(2 * c[3], c[3], c[3]), UpBlock(c[3], c[2], c[2]),
                                  UpBlock(c[2], c[1], c[1]), UpBlock(c[1], c[0], c[0])])
        self.bm_head = nn.Conv2d(c[0], num_classes, 1)
        self.ori_head = nn.Conv2d(c[0], 2, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else self.pool(x))
            skips.append(x)
        x = self.bottleneck(self.pool(x))
        for blk, s in zip(self.dec, reversed(skips)):
            x = blk(x, s)
        return {'bm_logits': self.bm_head(x), 'ori_vec': self.ori_head(x)}


def hann2d(tile: int, floor: float = 1e-3) -> np.ndarray:
    w = np.hanning(tile + 2)[1:-1]
    return (np.outer(w, w) + floor).astype(np.float32)


def tile_starts(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    out = list(range(0, n - tile + 1, stride))
    if out[-1] != n - tile:
        out.append(n - tile)
    return out


@torch.no_grad()
def predict_sliding_window(model: nn.Module, features_chw: np.ndarray, device, tile_size: int = 512,
                           stride: int = 256, batch: int = 8, amp_dtype: torch.dtype | None = torch.bfloat16
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(prob_fg (H, W), ori (2, H, W))`` float32 on the native grid, Hann-blended over overlapping tiles.

    Images smaller than ``tile_size`` are reflect-padded to it and cropped back; nothing is resampled.
    """
    x = np.asarray(features_chw, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError('features_chw must be (C, H, W)')
    c, h0, w0 = x.shape
    ph, pw = max(0, tile_size - h0), max(0, tile_size - w0)
    if ph or pw:
        x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode='reflect')
    _, h, w = x.shape
    win = hann2d(tile_size)
    acc = np.zeros((3, h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    coords = [(r, q) for r in tile_starts(h, tile_size, stride) for q in tile_starts(w, tile_size, stride)]
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    for i in range(0, len(coords), batch):
        cc = coords[i:i + batch]
        xb = torch.from_numpy(np.stack([x[:, r:r + tile_size, q:q + tile_size] for r, q in cc])).to(dev)
        if amp_dtype is not None and dev.type == 'cuda':
            with torch.autocast('cuda', dtype=amp_dtype):
                out = model(xb)
        else:
            out = model(xb)
        prob = torch.softmax(out['bm_logits'].float(), 1)[:, 1].cpu().numpy()
        ori = out['ori_vec'].float().cpu().numpy()
        for j, (r, q) in enumerate(cc):
            acc[0, r:r + tile_size, q:q + tile_size] += prob[j] * win
            acc[1:, r:r + tile_size, q:q + tile_size] += ori[j] * win
            wsum[r:r + tile_size, q:q + tile_size] += win
    if was_training:
        model.train()
    acc /= wsum[None]
    return acc[0, :h0, :w0].copy(), acc[1:, :h0, :w0].copy()
