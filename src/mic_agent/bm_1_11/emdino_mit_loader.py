# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Clean-room MIT loader for the DEC-41f EM-DINO LoRA segmenter (Challenge 1.11, Stage F1).

Original code. It depends only on the MIT ``omniem`` package (EM-DINO ViT-L/14 backbone, ``omniem-30df5c9``),
PyTorch, NumPy and Pillow. It contains no code from, and never imports, any unlicensed third-party segmentation
repository. The base weights ``backbone_emdino_v1.pt`` are never copied or redistributed: the caller passes their
path, and the loader only hashes and reads them.

Released adapters hold exactly 104 tensors:

* ``pfm.vit.blocks.{0..23}.attn.qkv.lora_a`` ``(1024, 16)`` and ``.lora_b`` ``(16, 3072)``: rank-16 LoRA deltas on
  the fused QKV projection of all 24 ViT-L blocks (``alpha / r = 1``);
* ``decoder.conv_more`` ``Conv3x3(1024 -> 512, no bias) + BN + ReLU`` on the ``32 x 32`` patch-token grid;
* ``decoder.blocks.{0..3}``: ``up + [Conv3x3 + BN + ReLU] x 2`` with widths ``256, 128, 64, 16`` and bilinear
  (``align_corners=True``) scale factors ``2, 2, 2, 1.75`` (``32 -> 448``: the patch-14 grid back to the tile);
* ``head.0`` ``Conv3x3(16 -> 2)``; the scalar basement-membrane logit is ``out[:, 1] - out[:, 0]``.

The decoder scale order, ``align_corners`` and the blend-denominator floor were fixed by the Stage F1 1-frame GPU
parity check against a saved float32 reference logit (see ``scripts/bm_1_11_emdino_f1_f2.py``), not copied.

Import contract: importing this module needs only the standard library. ``torch``, ``omniem``, ``PIL`` and the rest
load lazily inside the functions that need them, so the pure-dict auditor runs in torch-free environments.
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    'EXPECTED_BACKBONE_SHA256', 'EXPECTED_ADAPTER_KEY_COUNT', 'EMDINO_TARGET_PX_NM', 'EMDINO_TARGET_PX_NM_HELPER',
    'LORA_RANK', 'LORA_ALPHA', 'N_VIT_BLOCKS', 'EMBED_DIM', 'PATCH_PX', 'STRIDE_PX', 'DECODER_WIDTHS',
    'DECODER_SCALES', 'BLEND_DEN_FLOOR',
    'expected_adapter_schema', 'validate_adapter_state_dict_keys', 'audit_adapter_weights', 'sha256_file',
    'resampled_shape', 'tile_starts', 'build_emdino_lora_segmenter', 'infer_full_logits_emdino',
]

EXPECTED_BACKBONE_SHA256 = 'a3ceefa01f289aebabdb4fce08ae4ee36fea9c019a6fa4fa7008aeb3a24eb68d'
EXPECTED_ADAPTER_KEY_COUNT = 104
EMDINO_TARGET_PX_NM = 5.510343           # the 5.51 nm/px TEM tier (Os80_IIb_11 / 28 / 38 / 39 pitch, 5.51034327)
EMDINO_TARGET_PX_NM_HELPER = 5.51        # the rounded default the adapters were trained and inferred at
LORA_RANK = 16
LORA_ALPHA = 16.0
N_VIT_BLOCKS = 24
EMBED_DIM = 1024
QKV_OUT = 3 * EMBED_DIM
PATCH_PX = 448
STRIDE_PX = 224
DECODER_IN = 512
DECODER_WIDTHS = (256, 128, 64, 16)
DECODER_SCALES = (2.0, 2.0, 2.0, 1.75)   # 32 -> 64 -> 128 -> 256 -> 448 (= 32 x 14), bilinear, align_corners=True
BLEND_DEN_FLOOR = 1e-8                   # Hann-blend denominator floor (matters only at the extreme frame corners)
N_CLASSES = 2

_BN_SUFFIXES = ('weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked')
_LORA_RE = re.compile(r'^pfm\.vit\.blocks\.(\d+)\.attn\.qkv\.(lora_a|lora_b)$')


# =============================================================================================== pure-dict audit ==
def _conv_bn(prefix: str, cin: int, cout: int) -> dict[str, tuple[int, ...]]:
    out = {f'{prefix}.0.weight': (cout, cin, 3, 3)}
    for s in _BN_SUFFIXES:
        out[f'{prefix}.1.{s}'] = () if s == 'num_batches_tracked' else (cout,)
    return out


def expected_adapter_schema(lora_blocks: int = N_VIT_BLOCKS, rank: int = LORA_RANK) -> dict[str, tuple[int, ...]]:
    """Exact ``{key: shape}`` of a released adapter (104 keys for 24 LoRA blocks at rank 16)."""
    sch: dict[str, tuple[int, ...]] = {}
    for i in range(N_VIT_BLOCKS - lora_blocks, N_VIT_BLOCKS):
        sch[f'pfm.vit.blocks.{i}.attn.qkv.lora_a'] = (EMBED_DIM, rank)
        sch[f'pfm.vit.blocks.{i}.attn.qkv.lora_b'] = (rank, QKV_OUT)
    sch.update(_conv_bn('decoder.conv_more', EMBED_DIM, DECODER_IN))
    cin = DECODER_IN
    for b, w in enumerate(DECODER_WIDTHS):
        sch.update(_conv_bn(f'decoder.blocks.{b}.conv1', cin, w))
        sch.update(_conv_bn(f'decoder.blocks.{b}.conv2', w, w))
        cin = w
    sch['head.0.weight'] = (N_CLASSES, DECODER_WIDTHS[-1], 3, 3)
    sch['head.0.bias'] = (N_CLASSES,)
    return sch


def validate_adapter_state_dict_keys(keys_and_shapes: Mapping[str, tuple[int, ...]], expected_lora_blocks: int = 24,
                                     expected_rank: int = 16, *, raise_on_fail: bool = False) -> dict[str, Any]:
    """Audit an adapter's ``{key: shape}`` map without importing torch.

    Checks the exact key count, that every ``pfm.*`` key is a LoRA factor of a ViT block's fused QKV
    (``non_lora_pfm_keys == []``: no frozen base weight is shipped), and the exact decoder / head keys and shapes.
    Returns a structured record with ``ok``; with ``raise_on_fail=True`` a failed audit raises ``ValueError``.
    """
    got = {str(k): tuple(int(d) for d in v) for k, v in keys_and_shapes.items()}
    exp = expected_adapter_schema(expected_lora_blocks, expected_rank)
    lo = N_VIT_BLOCKS - expected_lora_blocks
    pfm_keys = sorted(k for k in got if k.startswith('pfm.'))
    non_lora = []
    for k in pfm_keys:
        m = _LORA_RE.match(k)
        if m is None or not lo <= int(m.group(1)) < N_VIT_BLOCKS:
            non_lora.append(k)
    missing = sorted(set(exp) - set(got))
    unexpected = sorted(set(got) - set(exp))
    bad_shape = {k: {'got': list(got[k]), 'expected': list(exp[k])} for k in sorted(set(exp) & set(got))
                 if got[k] != exp[k]}
    n_lora = sum(1 for k in pfm_keys if k not in non_lora)
    rec = {'n_keys': len(got), 'expected_n_keys': len(exp), 'n_lora_keys': n_lora,
           'n_decoder_head_keys': sum(1 for k in got if k.startswith(('decoder.', 'head.'))),
           'non_lora_pfm_keys': non_lora, 'missing_keys': missing, 'unexpected_keys': unexpected,
           'bad_shapes': bad_shape}
    rec['ok'] = (len(got) == len(exp) == (EXPECTED_ADAPTER_KEY_COUNT if (expected_lora_blocks, expected_rank) == (24, 16)
                                          else len(exp))
                 and not non_lora and not missing and not unexpected and not bad_shape)
    if raise_on_fail and not rec['ok']:
        raise ValueError(f'adapter audit failed: {rec}')
    return rec


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def audit_adapter_weights(pt_path: Path, expected_lora_blocks: int = 24, expected_rank: int = 16) -> dict[str, Any]:
    """Load an adapter ``.pt`` (``weights_only=True``, CPU) and audit keys, shapes, finiteness, size and SHA-256."""
    import torch  # lazy
    pt_path = Path(pt_path)
    sd = torch.load(pt_path, map_location='cpu', weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f'{pt_path.name}: not a state_dict')
    rec = validate_adapter_state_dict_keys({k: tuple(v.shape) for k, v in sd.items()}, expected_lora_blocks,
                                           expected_rank)
    nonfinite = sorted(k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all()))
    rec.update({'file': pt_path.name, 'size_bytes': pt_path.stat().st_size, 'sha256': sha256_file(pt_path),
                'nonfinite_tensors': nonfinite, 'n_params': int(sum(v.numel() for v in sd.values())),
                'dtypes': sorted({str(v.dtype).replace('torch.', '') for v in sd.values()})})
    rec['ok'] = bool(rec['ok'] and not nonfinite)
    return rec


# ============================================================================================ geometry helpers ==
def resampled_shape(shape_hw: tuple[int, int], src_px_nm: float, dst_px_nm: float) -> tuple[int, int]:
    """Target grid of a pitch change: ``round(n * src / dst)`` per axis (at least the tile size is not enforced)."""
    f = float(src_px_nm) / float(dst_px_nm)
    return int(round(shape_hw[0] * f)), int(round(shape_hw[1] * f))


def tile_starts(n: int, patch: int = PATCH_PX, stride: int = STRIDE_PX) -> list[int]:
    """Tile origins along one axis: ``0, stride, ...`` plus a final tile flush with the far edge."""
    if n <= patch:
        return [0]
    s = list(range(0, n - patch + 1, stride))
    if s[-1] != n - patch:
        s.append(n - patch)
    return s


# =========================================================================================== torch components ==
_CLASSES: dict[str, Any] = {}


def _torch_classes() -> dict[str, Any]:
    """Define the nn.Module classes on first use (keeps torch out of module import)."""
    if _CLASSES:
        return _CLASSES
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class QKVLoRALinear(nn.Module):
        """``y = x W^T + b + (alpha / r) * (x A) B``: the frozen fused QKV projection plus a rank-r delta.

        ``weight`` / ``bias`` are the frozen base parameters (registered as non-trainable ``nn.Parameter`` so the
        model's ``named_parameters`` lists them as frozen); ``lora_a`` ``(in, r)`` and ``lora_b`` ``(r, out)`` are
        the trainable factors.
        """

        def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
            super().__init__()
            self.in_features, self.out_features = base.in_features, base.out_features
            self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
            self.bias = (nn.Parameter(base.bias.detach().clone(), requires_grad=False)
                         if base.bias is not None else None)
            self.lora_a = nn.Parameter(torch.zeros(self.in_features, rank))
            self.lora_b = nn.Parameter(torch.zeros(rank, self.out_features))
            self.scaling = float(alpha) / float(rank)

        def forward(self, x):
            y = F.linear(x, self.weight, self.bias)
            return y + (x @ self.lora_a @ self.lora_b) * self.scaling

    def conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    class UpBlock(nn.Module):
        def __init__(self, cin: int, cout: int, scale: float, align_corners: bool) -> None:
            super().__init__()
            self.scale, self.align_corners = float(scale), bool(align_corners)
            self.conv1 = conv_bn_relu(cin, cout)
            self.conv2 = conv_bn_relu(cout, cout)

        def up(self, x):
            return F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=self.align_corners)

        def forward(self, x):
            return self.conv2(self.conv1(self.up(x)))

    class TokenGridDecoder(nn.Module):
        """Skip-free progressive decoder on the ViT patch-token grid (no encoder skips: ``D0``)."""

        def __init__(self, scales=DECODER_SCALES, align_corners: bool = True) -> None:
            super().__init__()
            self.conv_more = conv_bn_relu(EMBED_DIM, DECODER_IN)
            chans = (DECODER_IN, *DECODER_WIDTHS)
            self.blocks = nn.ModuleList(UpBlock(chans[i], chans[i + 1], scales[i], align_corners)
                                        for i in range(len(DECODER_WIDTHS)))

        def forward(self, grid):
            x = self.conv_more(grid)
            for blk in self.blocks:
                x = blk(x)
            return x

    class EMDinoLoRASegmenter(nn.Module):
        """``pfm`` (omniem EMEncoder, frozen + LoRA on QKV) -> token grid -> ``decoder`` -> ``head`` -> tile logits."""

        def __init__(self, encoder: nn.Module, *, lora_blocks: int = N_VIT_BLOCKS, rank: int = LORA_RANK,
                     alpha: float = LORA_ALPHA, scales=DECODER_SCALES, align_corners: bool = True,
                     out_align_corners: bool = False, out_antialias: bool = False) -> None:
            super().__init__()
            self.pfm = encoder
            for p in self.pfm.parameters():
                p.requires_grad = False
            blocks = self.pfm.vit.blocks
            for i in range(len(blocks) - lora_blocks, len(blocks)):
                blocks[i].attn.qkv = QKVLoRALinear(blocks[i].attn.qkv, rank, alpha)
            self.decoder = TokenGridDecoder(scales, align_corners)
            self.head = nn.Sequential(nn.Conv2d(DECODER_WIDTHS[-1], N_CLASSES, 3, padding=1, bias=True))
            self.out_align_corners = bool(out_align_corners)
            self.out_antialias = bool(out_antialias)

        def features(self, x01):
            """``x01`` ``[B, 1, H, W]`` gray in ``[0, 1]`` -> final-norm patch tokens as a ``[B, D, H/14, W/14]`` grid."""
            from omniem.encoders.dinov2.forward import compute_encoder
            enc = self.pfm
            canon = (x01 - enc.mean) / enc.std                    # the arch's frozen pretraining normalisation
            out = compute_encoder(enc.vit, canon, return_cls=False, return_patch=True, squeeze='z')
            tok = out['patch']                                     # [B, N, D]
            b, n, d = tok.shape
            g = int(math.isqrt(n))
            return tok.transpose(1, 2).reshape(b, d, g, g)

        def forward(self, x01):
            h, w = x01.shape[-2:]
            y = self.head(self.decoder(self.features(x01)))
            if y.shape[-2:] != (h, w):
                y = F.interpolate(y.float(), size=(h, w), mode='bilinear', align_corners=self.out_align_corners,
                                  antialias=self.out_antialias)
            return y

    _CLASSES.update(QKVLoRALinear=QKVLoRALinear, TokenGridDecoder=TokenGridDecoder,
                    EMDinoLoRASegmenter=EMDinoLoRASegmenter)
    return _CLASSES


def build_emdino_lora_segmenter(base_weights_path: Path, adapter_path: Path | None = None, *,
                                verify_base_sha256: bool = True, lora_blocks: int = N_VIT_BLOCKS,
                                rank: int = LORA_RANK, alpha: float = LORA_ALPHA, cast_frozen_bf16: bool = False,
                                device: str = 'cpu', scales=DECODER_SCALES, align_corners: bool = True,
                                out_align_corners: bool = False, out_antialias: bool = False
                                ) -> tuple[Any, dict[str, Any]]:
    """Build the segmenter from the upstream EM-DINO weights (+ optional released adapter).

    The adapter is loaded with ``strict=False``; the load must report ``unexpected == []`` and ``missing`` equal to
    exactly the frozen backbone keys (so every trainable tensor came from the adapter). ``cast_frozen_bf16`` casts
    the frozen 2-D backbone matrices to bfloat16 (the training-time ``--low-memory`` setting); use it with
    ``use_autocast=True`` at inference.
    """
    import torch
    from omniem import EMEncoder
    base_weights_path = Path(base_weights_path)
    info: dict[str, Any] = {}
    if verify_base_sha256:
        got = sha256_file(base_weights_path)
        if got != EXPECTED_BACKBONE_SHA256:
            raise ValueError(f'backbone sha256 {got} != pinned {EXPECTED_BACKBONE_SHA256}')
        info['backbone_sha256'] = got
    enc = EMEncoder.load('emdinov1', str(base_weights_path), device='cpu')
    cls = _torch_classes()['EMDinoLoRASegmenter']
    model = cls(enc, lora_blocks=lora_blocks, rank=rank, alpha=alpha, scales=scales, align_corners=align_corners,
                out_align_corners=out_align_corners, out_antialias=out_antialias)
    if cast_frozen_bf16:
        for p in model.pfm.parameters():
            if not p.requires_grad and p.ndim == 2:
                p.data = p.data.to(torch.bfloat16)
    frozen = sorted(k for k, p in model.named_parameters() if not p.requires_grad)
    info['n_frozen_params'] = len(frozen)
    if adapter_path is not None:
        sd = torch.load(Path(adapter_path), map_location='cpu', weights_only=True)
        audit = validate_adapter_state_dict_keys({k: tuple(v.shape) for k, v in sd.items()}, lora_blocks, rank)
        if not audit['ok']:
            raise ValueError(f'adapter audit failed: {audit}')
        res = model.load_state_dict(sd, strict=False)
        if res.unexpected_keys:
            raise ValueError(f'unexpected adapter keys: {res.unexpected_keys[:5]}')
        if sorted(res.missing_keys) != frozen:
            extra = sorted(set(res.missing_keys) ^ set(frozen))
            raise ValueError(f'missing keys differ from the frozen backbone keys: {extra[:5]}')
        info.update({'adapter_n_keys': audit['n_keys'], 'missing_equals_frozen': True, 'unexpected': []})
    model.to(device).eval()
    return model, info


# ================================================================================================== inference ==
def _resample_u8(img_u8, shape_hw: tuple[int, int]):
    import numpy as np
    from PIL import Image
    if tuple(shape_hw) == tuple(img_u8.shape):
        return img_u8
    down = shape_hw[0] * shape_hw[1] < img_u8.shape[0] * img_u8.shape[1]
    filt = Image.LANCZOS if down else Image.BICUBIC
    return np.asarray(Image.fromarray(img_u8).resize((shape_hw[1], shape_hw[0]), filt))


def infer_full_logits_emdino(model, img_u8, src_px_nm: float, *, target_px_nm: float = EMDINO_TARGET_PX_NM_HELPER,
                             patch: int = PATCH_PX, stride: int = STRIDE_PX, device: str = 'cuda', batch: int = 8,
                             use_autocast: bool = False, map_back_align_corners: bool = False):
    """Full-frame float32 basement-membrane logit on the input's own grid.

    Resample ``img_u8`` to ``target_px_nm`` (``LANCZOS`` when shrinking, ``BICUBIC`` when enlarging, exact no-op
    when the grid is unchanged), slide ``patch`` tiles at ``stride`` (last tile flush with the edge), blend
    ``out[:, 1] - out[:, 0]`` with the outer product of ``np.hanning(patch + 2)[1:-1]`` (weighted mean with the
    denominator floored at ``BLEND_DEN_FLOOR``), then map
    the float32 logit back to ``img_u8.shape`` bilinearly when resampled.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    if img_u8.dtype != np.uint8 or img_u8.ndim != 2:
        raise ValueError('img_u8 must be a 2-D uint8 array')
    shp = resampled_shape(img_u8.shape, src_px_nm, target_px_nm)
    res = _resample_u8(img_u8, shp)
    H, W = res.shape
    pad_h, pad_w = max(0, patch - H), max(0, patch - W)
    if pad_h or pad_w:
        res = np.pad(res, ((0, pad_h), (0, pad_w)), mode='reflect')
    Hp, Wp = res.shape
    x01 = res.astype(np.float32) / 255.0
    w1 = np.hanning(patch + 2)[1:-1].astype(np.float64)
    win = np.outer(w1, w1)
    num = np.zeros((Hp, Wp), np.float64)
    den = np.zeros((Hp, Wp), np.float64)
    coords = [(r, c) for r in tile_starts(Hp, patch, stride) for c in tile_starts(Wp, patch, stride)]
    dev = torch.device(device)
    with torch.inference_mode():
        for i in range(0, len(coords), batch):
            cc = coords[i:i + batch]
            t = torch.from_numpy(np.stack([x01[r:r + patch, c:c + patch] for r, c in cc])[:, None]).to(dev)
            if use_autocast:
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                    out = model(t)
            else:
                out = model(t)
            lg = (out[:, 1] - out[:, 0]).float().cpu().numpy()
            for (r, c), z in zip(cc, lg):
                num[r:r + patch, c:c + patch] += win * z
                den[r:r + patch, c:c + patch] += win
    logit = (num / np.maximum(den, BLEND_DEN_FLOOR)).astype(np.float32)[:H, :W]
    if logit.shape != img_u8.shape:
        t = torch.from_numpy(logit)[None, None]
        logit = F.interpolate(t, size=tuple(img_u8.shape), mode='bilinear',
                              align_corners=map_back_align_corners)[0, 0].numpy().astype(np.float32)
    return logit
