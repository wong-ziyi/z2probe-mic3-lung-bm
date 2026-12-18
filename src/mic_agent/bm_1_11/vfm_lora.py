"""DEC-41a (RD-M2b): pure-PyTorch MIT LoRA + multi-scale CNN stem + 4-stage decoder on ``facebook/dinov2-base``.

Original code (MIT). The only third-party neural component is the ``Apache-2.0`` ``facebook/dinov2-base`` backbone at
the pinned revision, loaded offline only (from ``MIC_DINOV2_LOCAL_DIR`` or ``artifacts/weights/external/dinov2-base/``
after SHA-256 verification, else from the local Hugging Face cache with ``local_files_only=True``, ``HF_HUB_OFFLINE=1``,
``TRANSFORMERS_OFFLINE=1``; nothing is downloaded). No ``timm`` / ``peft`` / ``ultralytics`` / ``EM-DINO`` / ``PFM D0``
(L-2, DEC-41a item 2).

* ``LoRALinear`` wraps a frozen ``nn.Linear`` with ``B @ A`` (``A`` Kaiming-uniform, ``B`` zero, scale ``alpha / r``).
* ``inject_dinov2_lora`` freezes every backbone parameter and wraps the query / key / value projections of all 12
  blocks (36 adapters). transformers 5.x names them ``layer[i].attention.{q,k,v}_proj``; 4.x names them
  ``layer[i].attention.attention.{query,key,value}``. Both layouts are supported.
* ``Dinov2LoRASegmenter`` feeds channel 0 (MAD-normalised grey) to DINOv2 as ``clip(x / 6 + 0.5, 0, 1)`` replicated to
  RGB and ImageNet-normalised; patch tokens (CLS dropped, no register tokens) form a ``(768, H/14, W/14)`` map (a
  32 x 32 grid at 448 px, ~77 nm per token at 5.51 nm/px). A 3-scale CNN stem (strides 1, 2, 4) on the full input
  feeds fine 30-80 nm structure into a shape-exact 4-stage decoder (``H/8 -> H/4 -> H/2 -> H``), which returns
  float32 raw logits ``(B, 1, H, W)``.
* ``predict_logits_sliding_window_native`` resamples a native frame to ``TARGET_PX_NM`` (exact no-op within 1e-4),
  Hann-blends 448 tiles (stride 224) in float32 logit space and resamples the logits back to the native grid; metrics
  are never computed on the resampled grid. ``predict_native_logits_for_unet`` does the same for ``NativeResUNet2D``
  on the native grid (``bm_logits[:, 1] - bm_logits[:, 0]``).
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VFM_BASE_ID = 'facebook/dinov2-base'
VFM_BASE_REVISION = 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'
VFM_BASE_LICENCE = 'Apache-2.0'
VFM_BASE_SHA256 = {
    'model.safetensors': 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841',
    'config.json': 'f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70',
}
VFM_BASE_LOCAL_REL = Path('artifacts') / 'weights' / 'external' / 'dinov2-base'
TARGET_PX_NM = 5.510343
PATCH_PX = 448
VIT_PATCH_PX = 14
TOKEN_GRID = PATCH_PX // VIT_PATCH_PX            # 32
HIDDEN_DIM = 768
NUM_LAYERS = 12
LORA_R = 16
LORA_ALPHA = 16
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
QKV_NAMES = (('q_proj', 'k_proj', 'v_proj'), ('query', 'key', 'value'))


def vfm_provenance() -> dict[str, Any]:
    return {'model_id': VFM_BASE_ID, 'revision': VFM_BASE_REVISION, 'licence': VFM_BASE_LICENCE,
            'local_files_only': True, 'downloads': 0, 'hub_kernels_disabled': True, 'hidden_size': HIDDEN_DIM, 'patch_size': VIT_PATCH_PX,
            'num_hidden_layers': NUM_LAYERS, 'num_register_tokens': 0, 'lora': {'r': LORA_R, 'alpha': LORA_ALPHA,
                                                                                  'targets': 'q/k/v of all 12 blocks'},
            'target_px_nm': TARGET_PX_NM, 'patch_px': PATCH_PX, 'token_grid': [TOKEN_GRID, TOKEN_GRID]}


# ================================================================================================ backbone ==
def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _verify_local_dinov2_dir(folder: Path, *, required: bool) -> Path | None:
    if not folder.is_dir():
        if required:
            raise RuntimeError(f'MIC_DINOV2_LOCAL_DIR does not exist or is not a directory: {folder}')
        return None
    present = [name for name in VFM_BASE_SHA256 if (folder / name).is_file()]
    if not present:
        if required:
            raise RuntimeError(f'MIC_DINOV2_LOCAL_DIR is missing {sorted(VFM_BASE_SHA256)}: {folder}')
        return None
    missing = [name for name in VFM_BASE_SHA256 if not (folder / name).is_file()]
    if missing:
        raise RuntimeError(f'incomplete local dinov2-base directory {folder.name}: missing {missing}')
    for name, expected in VFM_BASE_SHA256.items():
        got = _sha256_path(folder / name)
        if got != expected:
            raise RuntimeError(f'local dinov2-base SHA-256 mismatch for {name}: got {got[:12]}..., '
                               f'expected {expected[:12]}... (re-run scripts/fetch_artifacts.py --tier eval)')
    return folder


def _resolve_local_dinov2_dir() -> Path | None:
    override = os.environ.get('MIC_DINOV2_LOCAL_DIR', '').strip()
    if override:
        return _verify_local_dinov2_dir(Path(override), required=True)
    seen: set[Path] = set()
    candidates = [Path.cwd() / VFM_BASE_LOCAL_REL]
    pkg_parents = Path(__file__).resolve().parents
    if len(pkg_parents) > 3:
        candidates.append(pkg_parents[3] / VFM_BASE_LOCAL_REL)
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        found = _verify_local_dinov2_dir(cand, required=False)
        if found is not None:
            return found
    return None


def load_dinov2_base():
    """Pinned ``facebook/dinov2-base`` loaded offline only (verified local ``artifacts/weights/external/dinov2-base/``
    or ``MIC_DINOV2_LOCAL_DIR`` first, else the local Hugging Face cache); raises if absent, hash-mismatched or if
    the architecture config differs."""
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['USE_HUB_KERNELS'] = '0'          # pure PyTorch ops only: no third-party Hub compute kernels (L-2)
    local_dir = _resolve_local_dinov2_dir()
    from transformers import AutoModel
    if local_dir is not None:
        model = AutoModel.from_pretrained(str(local_dir), local_files_only=True, use_safetensors=True)
        source = 'local_artifacts'
    else:
        model = AutoModel.from_pretrained(VFM_BASE_ID, revision=VFM_BASE_REVISION, local_files_only=True)
        source = 'hf_cache'
    cfg = model.config
    got = (cfg.hidden_size, cfg.patch_size, cfg.num_hidden_layers, getattr(cfg, 'num_register_tokens', 0) or 0)
    if got != (HIDDEN_DIM, VIT_PATCH_PX, NUM_LAYERS, 0):
        raise RuntimeError(f'unexpected dinov2-base config (hidden, patch, layers, registers) = {got}')
    model._mic_backbone_source = source
    return model


class LoRALinear(nn.Module):
    """Frozen ``base`` plus a trainable low-rank update ``scaling * B(A(x))`` (``B`` starts at zero)."""

    def __init__(self, base: nn.Linear, r: int = LORA_R, alpha: float = LORA_ALPHA) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError('LoRALinear wraps an nn.Linear')
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.r, self.alpha, self.scaling = r, alpha, alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scaling


def _qkv_parent(layer: nn.Module) -> tuple[nn.Module, tuple[str, str, str]]:
    att = layer.attention
    for names in QKV_NAMES:
        for parent in (att, getattr(att, 'attention', None)):
            if parent is not None and all(isinstance(getattr(parent, n, None), (nn.Linear, LoRALinear))
                                          for n in names):
                return parent, names
    raise RuntimeError('cannot find the q/k/v projections of a DINOv2 block')


def inject_dinov2_lora(backbone: nn.Module, r: int = LORA_R, alpha: float = LORA_ALPHA) -> int:
    """Freeze the backbone, wrap q/k/v of every encoder block with ``LoRALinear``; return the adapter count (36)."""
    for p in backbone.parameters():
        p.requires_grad_(False)
    n = 0
    for layer in backbone.encoder.layer:
        parent, names = _qkv_parent(layer)
        for name in names:
            lin = getattr(parent, name)
            if isinstance(lin, LoRALinear):
                raise RuntimeError('LoRA already injected')
            setattr(parent, name, LoRALinear(lin, r, alpha))
            n += 1
    n_mod = sum(isinstance(m, LoRALinear) for m in backbone.modules())
    base_trainable = [k for k, p in backbone.named_parameters() if p.requires_grad and '.lora_' not in k]
    if n != NUM_LAYERS * 3 or n_mod != n or base_trainable:
        raise RuntimeError(f'LoRA injection: {n} adapters ({n_mod} modules), trainable base {base_trainable[:3]}')
    return n


# ================================================================================================ segmenter ==
class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, stride: int = 1) -> None:
        super().__init__(nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class Dinov2LoRASegmenter(nn.Module):
    """DINOv2-base + LoRA tokens, 3-scale CNN stem (strides 1 / 2 / 4) and a shape-exact 4-stage decoder."""

    def __init__(self, model_id: str = VFM_BASE_ID, revision: str = VFM_BASE_REVISION, stem_in_channels: int = 1,
                 r: int = LORA_R, alpha: float = LORA_ALPHA, backbone: nn.Module | None = None) -> None:
        super().__init__()
        if (model_id, revision) != (VFM_BASE_ID, VFM_BASE_REVISION):
            raise ValueError('only the pinned facebook/dinov2-base revision is allowed (DEC-41a, L-2)')
        self.backbone = backbone if backbone is not None else load_dinov2_base()
        self.n_lora = inject_dinov2_lora(self.backbone, r, alpha)
        self.stem_in_channels = stem_in_channels
        self.register_buffer('rgb_mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('rgb_std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.stem_s1 = nn.Sequential(ConvBNReLU(stem_in_channels, 32), ConvBNReLU(32, 32))
        self.stem_s2 = nn.Sequential(ConvBNReLU(32, 64, stride=2), ConvBNReLU(64, 64))
        self.stem_s4 = nn.Sequential(ConvBNReLU(64, 128, stride=2), ConvBNReLU(128, 128))
        self.dec1 = ConvBNReLU(HIDDEN_DIM, 256)
        self.dec2_up = ConvBNReLU(256, 128)
        self.dec2_fuse = ConvBNReLU(256, 128)
        self.dec3_up = ConvBNReLU(128, 64)
        self.dec3_fuse = ConvBNReLU(128, 64)
        self.dec4_up = ConvBNReLU(64, 32)
        self.dec4_fuse = ConvBNReLU(64, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if h % VIT_PATCH_PX or w % VIT_PATCH_PX:
            raise ValueError(f'input {h}x{w} is not divisible by {VIT_PATCH_PX}')
        g01 = torch.clamp(x[:, :1].float() / 6.0 + 0.5, 0.0, 1.0)
        rgb = (g01.expand(-1, 3, -1, -1) - self.rgb_mean) / self.rgb_std
        out = self.backbone(pixel_values=rgb, **self._interp_kwargs())
        ht, wt = h // VIT_PATCH_PX, w // VIT_PATCH_PX
        tok = out.last_hidden_state[:, 1:, :]
        if tok.shape[1] != ht * wt:
            raise RuntimeError(f'{tok.shape[1]} patch tokens != {ht} x {wt} (register tokens present?)')
        return tok.reshape(b, ht, wt, HIDDEN_DIM).permute(0, 3, 1, 2)

    def _interp_kwargs(self) -> dict:
        """transformers 4.x needs ``interpolate_pos_encoding=True``; 5.x always interpolates and has no such flag."""
        if not hasattr(self, '_interp'):
            import inspect
            self._interp = 'interpolate_pos_encoding' in inspect.signature(self.backbone.forward).parameters
        return {'interpolate_pos_encoding': True} if self._interp else {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != self.stem_in_channels:
            raise ValueError(f'expected (B, {self.stem_in_channels}, H, W), got {tuple(x.shape)}')
        h, w = x.shape[-2:]
        t = self.tokens(x)
        s1 = self.stem_s1(x)
        s2 = self.stem_s2(s1)
        s4 = self.stem_s4(s2)
        y = self.dec1(F.interpolate(t, size=(h // 8, w // 8), mode='bilinear', align_corners=False))
        y = self.dec2_up(F.interpolate(y, size=(h // 4, w // 4), mode='bilinear', align_corners=False))
        y = self.dec2_fuse(torch.cat([y, _match(s4, y)], 1))
        y = self.dec3_up(F.interpolate(y, size=(h // 2, w // 2), mode='bilinear', align_corners=False))
        y = self.dec3_fuse(torch.cat([y, _match(s2, y)], 1))
        y = self.dec4_up(F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False))
        y = self.dec4_fuse(torch.cat([y, s1], 1))
        # 1x1 logit head in float32 outside autocast: raw logits are never bf16-quantised (float32 logit space).
        with torch.autocast(device_type=y.device.type, enabled=False):
            return self.head(y.float()).float()


def _match(skip: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Stem maps are ``ceil(H / s)``; the decoder is ``H // s``. Crop (or interpolate) the skip to the decoder size."""
    if skip.shape[-2:] == ref.shape[-2:]:
        return skip
    hh, ww = ref.shape[-2:]
    if skip.shape[-2] >= hh and skip.shape[-1] >= ww:
        return skip[..., :hh, :ww]
    return F.interpolate(skip, size=(hh, ww), mode='bilinear', align_corners=False)


# ================================================================================================ inference ==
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


def resampled_shape(shape_hw: tuple[int, int], px_nm: float, target_px_nm: float = TARGET_PX_NM) -> tuple[int, int]:
    if abs(px_nm - target_px_nm) < 1e-4:
        return int(shape_hw[0]), int(shape_hw[1])
    s = float(px_nm) / target_px_nm
    return max(1, int(round(shape_hw[0] * s))), max(1, int(round(shape_hw[1] * s)))


def resample_image(x_chw: np.ndarray, px_nm: float, target_px_nm: float = TARGET_PX_NM) -> np.ndarray:
    """Bilinear (anti-aliased when shrinking, half-pixel convention) resampling of ``(C, H, W)`` float32 to
    ``target_px_nm``; exact copy when ``|px_nm - target_px_nm| < 1e-4``."""
    x = np.asarray(x_chw, dtype=np.float32)
    size = resampled_shape(x.shape[-2:], px_nm, target_px_nm)
    if size == tuple(x.shape[-2:]):
        return x.copy()
    t = torch.from_numpy(np.ascontiguousarray(x))[None]
    y = F.interpolate(t, size=size, mode='bilinear', align_corners=False, antialias=size[0] < x.shape[-2])
    return y[0].numpy().astype(np.float32)


def resample_labels(lab_hw: np.ndarray, px_nm: float, target_px_nm: float = TARGET_PX_NM) -> np.ndarray:
    """Nearest-exact (half-pixel convention) resampling of an integer / boolean label map."""
    a = np.asarray(lab_hw)
    size = resampled_shape(a.shape, px_nm, target_px_nm)
    if size == a.shape:
        return a.copy()
    t = torch.from_numpy(np.ascontiguousarray(a.astype(np.float32)))[None, None]
    y = F.interpolate(t, size=size, mode='nearest-exact')[0, 0].numpy()
    return y.astype(a.dtype)


def logits_to_native(logits_hw: np.ndarray, native_hw: tuple[int, int]) -> np.ndarray:
    """Bilinear float32 resampling of a logit map back to the exact native ``(H0, W0)`` (half-pixel convention)."""
    z = np.asarray(logits_hw, dtype=np.float32)
    if z.shape == tuple(native_hw):
        return z.copy()
    t = torch.from_numpy(np.ascontiguousarray(z))[None, None]
    return F.interpolate(t, size=tuple(int(v) for v in native_hw), mode='bilinear',
                         align_corners=False)[0, 0].numpy().astype(np.float32)


@torch.no_grad()
def _hann_logits(model: nn.Module, x: np.ndarray, device, tile: int, stride: int, batch: int, amp: bool,
                 head) -> np.ndarray:
    c, h0, w0 = x.shape
    ph, pw = max(0, tile - h0), max(0, tile - w0)
    if ph or pw:
        x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode='reflect')
    _, h, w = x.shape
    win = hann2d(tile)
    acc = np.zeros((h, w), np.float64)
    wsum = np.zeros((h, w), np.float64)
    coords = [(r, q) for r in tile_starts(h, tile, stride) for q in tile_starts(w, tile, stride)]
    was = model.training
    model.eval()
    dev = torch.device(device)
    for i in range(0, len(coords), batch):
        cc = coords[i:i + batch]
        xb = torch.from_numpy(np.stack([x[:, r:r + tile, q:q + tile] for r, q in cc])).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp and dev.type == 'cuda'):
            out = model(xb)
        z = head(out).float().cpu().numpy()
        for j, (r, q) in enumerate(cc):
            acc[r:r + tile, q:q + tile] += z[j] * win
            wsum[r:r + tile, q:q + tile] += win
    if was:
        model.train()
    return (acc / wsum)[:h0, :w0].astype(np.float32)


def predict_logits_sliding_window_native(model: nn.Module, x_native_chw: np.ndarray, px_nm: float, device,
                                         tile_size: int = PATCH_PX, stride: int = PATCH_PX // 2, batch: int = 8,
                                         amp: bool = True) -> np.ndarray:
    """Native ``(C, H0, W0)`` input at ``px_nm`` -> float32 logits on the exact native ``(H0, W0)`` grid."""
    x = np.asarray(x_native_chw, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError('x_native_chw must be (C, H, W)')
    xr = resample_image(x, px_nm)
    z = _hann_logits(model, xr, device, tile_size, stride, batch, amp, lambda out: out[:, 0])
    return logits_to_native(z, x.shape[-2:])


def predict_native_logits_for_unet(model: nn.Module, features_chw: np.ndarray, device, tile_size: int = 512,
                                   stride: int = 256, batch: int = 8, amp: bool = True) -> np.ndarray:
    """``NativeResUNet2D`` on the native grid: Hann-blended float32 logit ``bm_logits[:, 1] - bm_logits[:, 0]``."""
    x = np.asarray(features_chw, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError('features_chw must be (C, H, W)')
    return _hann_logits(model, x, device, tile_size, stride, batch, amp,
                        lambda out: out['bm_logits'][:, 1].float() - out['bm_logits'][:, 0].float())
