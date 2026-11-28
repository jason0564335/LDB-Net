"""Controlled decoder ablations; backbone and training settings stay shared."""
import torch
from torch import nn
import torch.nn.functional as F
from src.ldbnet_model.ldbnet import (
    AdaptiveDeformableUnit, BypassStreamUnitLite, GatedCrossLevelFusion,
)

FUSIONS = ('addition', 'concat', 'se', 'cross_no_gate', 'full')
ADUS = ('standard', 'dcnv4', 'fixed', 'adaptive')
BRANCHES = ('both', 'adu_only', 'bsu_only')


class Fusion(GatedCrossLevelFusion):
    def __init__(self, channels, out_channels, mode):
        super().__init__(channels * 2, out_channels)
        self.mode = mode
        if mode != 'full':
            del self.gate
        if mode in ('addition', 'concat', 'se'):
            del self.attn, self.restore, self.alpha
        if mode == 'addition':
            del self.base_fusion
        if mode == 'se':
            hidden = max(1, channels // 4)
            self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, f1, f2):
        if f2.shape[2:] != f1.shape[2:]:
            f2 = F.interpolate(f2, size=f1.shape[2:], mode='bilinear', align_corners=False)
        f1, f2 = self.align_f1(f1), self.align_f2(f2)
        if self.mode == 'addition':
            return self.pred(f1 + f2)
        base = self.base_fusion(torch.cat((f1, f2), dim=1))
        if self.mode == 'concat':
            return self.pred(base)
        if self.mode == 'se':
            return self.pred(base * self.se(base))
        context = self.restore(self.attn(f1, f2), size=f1.shape[2:])
        gate = self.gate(torch.cat((base, context), dim=1)) if self.mode == 'full' else 1.0
        return self.pred(base + self.alpha * gate * context)


class AblationADU(AdaptiveDeformableUnit):
    def __init__(self, *args, mode='adaptive', fixed_scale=1.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode, self.fixed_scale = mode, fixed_scale
        if mode != 'adaptive':
            del self.scale_head
        if mode == 'standard':
            channels = self.conv.channels
            self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        if self.mode == 'standard':
            x = self.conv(x)
        else:
            scale = None
            if self.mode == 'adaptive':
                scale = self.min_offset_scale + (self.max_offset_scale - self.min_offset_scale) * self.scale_head(x)
            elif self.mode == 'fixed':
                scale = x.new_full((b, 1, h, w), self.fixed_scale)
            # Preserve spatial positions while converting NCHW to token layout.
            x = self.conv(x.flatten(2).transpose(1, 2).contiguous(), shape=(h, w), offset_scale_map=scale)
            x = x.transpose(1, 2).reshape(b, c, h, w)
        return torch.stack([self._process_chunk(t) for t in x.chunk(c // self.out_dim, dim=1)], dim=1).mean(dim=1)


class SingleBranch(nn.Module):
    """Single branch consumes ALL stage channels; preserves the fusion head."""
    def __init__(self, branch, fusion, out_dim, bypass=False):
        super().__init__()
        self.branch, self.fusion, self.out_dim = branch, fusion, out_dim
        self.bypass = bypass

    def forward(self, x):
        x = self.branch(x)
        pair = (torch.zeros_like(x), x) if self.bypass else (x, torch.zeros_like(x))
        return self.fusion(torch.cat(pair, dim=1))


def apply_ablation(model, options, model_options):
    fusion = options.get('fusion', 'full')
    adu = options.get('adu', 'adaptive')
    branches = options.get('branches', 'both')
    fixed = float(options.get('fixed_scale', 1.5))
    if fusion not in FUSIONS or adu not in ADUS or branches not in BRANCHES:
        raise ValueError(f'Invalid ablation options: {options}')
    if not 0 < fixed < float('inf'):
        raise ValueError('fixed_scale must be finite and positive')
    out = model.out_dim
    model.gcf = Fusion(out, model.out_channels, fusion)
    for name in ('dpb2', 'dpb3', 'dpb4'):
        block = getattr(model, name)
        channels = block.in_dim if branches != 'both' else block.in_dim // 2
        unit = AblationADU(in_dim=channels, out_dim=out,
            kernel_size=model_options.get('kernel_size', 3),
            mlp_ratio=model_options.get('mlp_ratio', 4), act=block.act,
            offset_scale=model_options.get('gla_os', (2.5, 1.0))[0],
            mode=adu, fixed_scale=fixed)
        if branches == 'both':
            block.adu = unit
        else:
            branch = unit if branches == 'adu_only' else BypassStreamUnitLite(channels, out, act=block.act)
            setattr(model, name, SingleBranch(branch, block.fusion, out, bypass=branches == 'bsu_only'))
    return model
