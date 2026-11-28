
from __future__ import annotations

import logging

import math

import os

import warnings

from dataclasses import dataclass, field

from enum import Enum, auto

from functools import partial

from pathlib import Path

from typing import (

    Any,

    Callable,

    Dict,

    List,

    Literal,

    Optional,

    Sequence,

    Tuple,

    Type,

    Union,

)

import torch

import torch.nn as nn

import torch.nn.functional as F

from torch import Tensor

from torch.cuda.amp import autocast

from timm.models.layers import DropPath, make_divisible, to_2tuple, trunc_normal_

from timm.models.registry import register_model

logger = logging.getLogger(__name__)

logger.setLevel(logging.INFO)

TensorPair = Tuple[Tensor, Tensor]

TensorQuad = Tuple[Tensor, Tensor, Tensor, Tensor]

FldbnureList = List[Tensor]

def _import_dcnv4() -> Type:

    try:

        from DCNv4_op.DCNv4.modules import DCNv4

        logger.debug("DCNv4 imported from local repository")

        return DCNv4

    except ImportError:

        pass

    try:

        from DCNv4.modules import DCNv4

        logger.debug("DCNv4 imported from installed package")

        return DCNv4

    except ImportError as e:

        raise ImportError(

            "DCNv4 is required but could not be imported. "

            "Please build/install it from DCNv4_op/ directory "

            "(see DCNv4_op/make.sh for instructions)."

        ) from e

def _import_flash_attention() -> Tuple[Optional[Callable], bool]:

    try:

        from flash_attn import flash_attn_func

        logger.info("Flash Attention is available and will be used for acceleration")

        return flash_attn_func, True

    except ImportError:

        logger.warning(

            "Flash Attention not available. Falling back to standard attention. "

            "Install flash-attn for improved performance: pip install flash-attn"

        )

        return None, False

DCNv4 = _import_dcnv4()

flash_attn_func, _FLASH_ATTN_AVAILABLE = _import_flash_attention()

class InitMethod(Enum):

    TRUNC_NORMAL = auto()

    XAVIER_UNIFORM = auto()

    KAIMING_NORMAL = auto()

    DEFAULT = auto()

@dataclass

class ModelConfig:

    in_channels: int = 3

    out_channels: int = 1

    dims: Tuple[int, ...] = (64, 128, 320, 512)

    out_dim: int = 32

    kernel_size: int = 3

    mlp_ratio: int = 4

    gla_os: Tuple[float, float] = (2.5, 1.0)

    l_fldbnure_v4: bool = True

    l_feature_os: float = 2.0

    pretrained_path: Optional[str] = "./pretrained/pvt_v2_b2.pth"

    drop_path_rate: float = 0.1

    use_checkpoint: bool = False

    def __post_init__(self) -> None:

        assert self.in_channels > 0, "in_channels must be positive"

        assert self.out_channels > 0, "out_channels must be positive"

        assert len(self.dims) == 4, "dims must have exactly 4 stages"

        assert all(d > 0 for d in self.dims), "all dims must be positive"

        assert self.out_dim > 0, "out_dim must be positive"

        assert self.kernel_size > 0 and self.kernel_size % 2 == 1, "kernel_size must be positive and odd"

        assert self.mlp_ratio > 0, "mlp_ratio must be positive"

        assert 0 <= self.drop_path_rate < 1, "drop_path_rate must be in [0, 1)"

@dataclass

class PVTConfig:

    img_size: int = 224

    patch_size: int = 4

    embed_dims: Tuple[int, ...] = (64, 128, 320, 512)

    num_heads: Tuple[int, ...] = (1, 2, 5, 8)

    mlp_ratios: Tuple[int, ...] = (8, 8, 4, 4)

    sr_ratios: Tuple[int, ...] = (8, 4, 2, 1)

    depths: Tuple[int, ...] = (3, 4, 6, 3)

    qkv_bias: bool = True

    drop_rate: float = 0.0

    attn_drop_rate: float = 0.0

    drop_path_rate: float = 0.1

def _init_weights_trunc_normal(module: nn.Module, std: float = 0.02) -> None:

    if isinstance(module, nn.Linear):

        trunc_normal_(module.weight, std=std)

        if module.bias is not None:

            nn.init.constant_(module.bias, 0)

    elif isinstance(module, nn.LayerNorm):

        nn.init.constant_(module.bias, 0)

        nn.init.constant_(module.weight, 1.0)

    elif isinstance(module, nn.Conv2d):

        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels

        fan_out //= module.groups

        module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))

        if module.bias is not None:

            module.bias.data.zero_()

def _init_weights_xavier(module: nn.Module) -> None:

    if isinstance(module, (nn.Linear, nn.Conv2d)):

        nn.init.xavier_uniform_(module.weight)

        if module.bias is not None:

            nn.init.constant_(module.bias, 0)

    elif isinstance(module, nn.LayerNorm):

        nn.init.constant_(module.weight, 1.0)

        nn.init.constant_(module.bias, 0)

class OverlapPatchEmbed(nn.Module):

    def __init__(

        self,

        img_size: int = 224,

        patch_size: int = 7,

        stride: int = 4,

        in_chans: int = 3,

        embed_dim: int = 768,

    ) -> None:

        super().__init__()

        img_size = to_2tuple(img_size)

        patch_size = to_2tuple(patch_size)

        self.img_size = img_size

        self.patch_size = patch_size

        self.H, self.W = img_size[0] // stride, img_size[1] // stride

        self.num_patches = self.H * self.W

        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(

            in_chans,

            embed_dim,

            kernel_size=patch_size,

            stride=stride,

            padding=(patch_size[0] // 2, patch_size[1] // 2),

        )

        self.norm = nn.LayerNorm(embed_dim)

        self.apply(partial(_init_weights_trunc_normal, std=0.02))

    def forward(self, x: Tensor) -> Tuple[Tensor, int, int]:

        x = self.proj(x)

        _, _, H, W = x.shape

        x = x.flatten(2).transpose(1, 2)

        x = self.norm(x)

        return x, H, W

class DWConv(nn.Module):

    def __init__(self, dim: int = 768) -> None:

        super().__init__()

        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x: Tensor, H: int, W: int) -> Tensor:

        B, N, C = x.shape

        x = x.transpose(1, 2).view(B, C, H, W)

        x = self.dwconv(x)

        x = x.flatten(2).transpose(1, 2)

        return x

class Attention(nn.Module):

    def __init__(

        self,

        dim: int,

        num_heads: int = 8,

        qkv_bias: bool = False,

        qk_scale: Optional[float] = None,

        attn_drop: float = 0.0,

        proj_drop: float = 0.0,

        sr_ratio: int = 1,

    ) -> None:

        super().__init__()

        if dim % num_heads != 0:

            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")

        self.dim = dim

        self.num_heads = num_heads

        self.head_dim = dim // num_heads

        self.scale = qk_scale or self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)

        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)

        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio

        if sr_ratio > 1:

            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)

            self.norm = nn.LayerNorm(dim)

        self.apply(partial(_init_weights_trunc_normal, std=0.02))

    def forward(self, x: Tensor, H: int, W: int) -> Tensor:

        B, N, C = x.shape

        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:

            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)

            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)

            x_ = self.norm(x_)

            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        else:

            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        k, v = kv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        attn = attn.softmax(dim=-1)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)

        x = self.proj_drop(x)

        return x

class FlashAttention(nn.Module):

    def __init__(

        self,

        dim: int,

        num_heads: int = 8,

        qkv_bias: bool = False,

        qk_scale: Optional[float] = None,

        attn_drop: float = 0.0,

        proj_drop: float = 0.0,

        sr_ratio: int = 1,

    ) -> None:

        super().__init__()

        if dim % num_heads != 0:

            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")

        self.dim = dim

        self.num_heads = num_heads

        self.head_dim = dim // num_heads

        self.scale = qk_scale or self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)

        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)

        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio

        if sr_ratio > 1:

            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)

            self.norm = nn.LayerNorm(dim)

        self.apply(_init_weights_xavier)

    def _standard_attention(

        self,

        q: Tensor,

        k: Tensor,

        v: Tensor,

    ) -> Tensor:

        attn = (q @ k.transpose(-2, -1)) * self.scale

        attn = attn.softmax(dim=-1)

        attn = self.attn_drop(attn)

        return attn @ v

    def forward(self, x: Tensor, H: int, W: int) -> Tensor:

        B, N, C = x.shape

        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:

            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)

            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)

            x_ = self.norm(x_)

            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        else:

            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        k, v = kv.unbind(0)

        if _FLASH_ATTN_AVAILABLE and flash_attn_func is not None:

            q_flash = q.transpose(1, 2).to(torch.bfloat16)

            k_flash = k.transpose(1, 2).to(torch.bfloat16)

            v_flash = v.transpose(1, 2).to(torch.bfloat16)

            attn_output = flash_attn_func(q_flash, k_flash, v_flash, softmax_scale=self.scale)

            attn_output = attn_output.reshape(B, N, self.dim).to(x.dtype)

        else:

            attn_output = self._standard_attention(q, k, v)

            attn_output = attn_output.transpose(1, 2).reshape(B, N, self.dim)

        attn_output = self.proj(attn_output)

        attn_output = self.proj_drop(attn_output)

        return attn_output

class Mlp(nn.Module):

    def __init__(

        self,

        in_features: int,

        hidden_features: Optional[int] = None,

        out_features: Optional[int] = None,

        act_layer: Type[nn.Module] = nn.GELU,

        drop: float = 0.0,

    ) -> None:

        super().__init__()

        out_features = out_features or in_features

        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)

        self.dwconv = DWConv(hidden_features)

        self.act = act_layer()

        self.fc2 = nn.Linear(hidden_features, out_features)

        self.drop = nn.Dropout(drop)

        self.apply(partial(_init_weights_trunc_normal, std=0.02))

    def forward(self, x: Tensor, H: int, W: int) -> Tensor:

        x = self.fc1(x)

        x = self.dwconv(x, H, W)

        x = self.act(x)

        x = self.drop(x)

        x = self.fc2(x)

        x = self.drop(x)

        return x

class Block(nn.Module):

    def __init__(

        self,

        dim: int,

        num_heads: int,

        mlp_ratio: float = 4.0,

        qkv_bias: bool = False,

        qk_scale: Optional[float] = None,

        drop: float = 0.0,

        attn_drop: float = 0.0,

        drop_path: float = 0.0,

        act_layer: Type[nn.Module] = nn.GELU,

        norm_layer: Type[nn.Module] = nn.LayerNorm,

        sr_ratio: int = 1,

        use_flash_attn: bool = True,

    ) -> None:

        super().__init__()

        self.norm1 = norm_layer(dim)

        attn_cls = FlashAttention if use_flash_attn else Attention

        self.attn = attn_cls(

            dim,

            num_heads=num_heads,

            qkv_bias=qkv_bias,

            qk_scale=qk_scale,

            attn_drop=attn_drop,

            proj_drop=drop,

            sr_ratio=sr_ratio,

        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)

        self.mlp = Mlp(

            in_features=dim,

            hidden_features=mlp_hidden_dim,

            act_layer=act_layer,

            drop=drop,

        )

        self.apply(partial(_init_weights_trunc_normal, std=0.02))

    def forward(self, x: Tensor, H: int, W: int) -> Tensor:

        x = x + self.drop_path(self.attn(self.norm1(x), H, W))

        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))

        return x

class PyramidVisionTransformerImpr(nn.Module):

    def __init__(

        self,

        img_size: int = 224,

        patch_size: int = 16,

        in_chans: int = 3,

        num_classes: int = 1000,

        embed_dims: Sequence[int] = (64, 128, 256, 512),

        num_heads: Sequence[int] = (1, 2, 4, 8),

        mlp_ratios: Sequence[int] = (4, 4, 4, 4),

        qkv_bias: bool = False,

        qk_scale: Optional[float] = None,

        drop_rate: float = 0.0,

        attn_drop_rate: float = 0.0,

        drop_path_rate: float = 0.0,

        norm_layer: Type[nn.Module] = nn.LayerNorm,

        depths: Sequence[int] = (3, 4, 6, 3),

        sr_ratios: Sequence[int] = (8, 4, 2, 1),

    ) -> None:

        super().__init__()

        self.num_classes = num_classes

        self.depths = list(depths)

        self.embed_dims = list(embed_dims)

        self.patch_embed1 = OverlapPatchEmbed(

            img_size=img_size,

            patch_size=7,

            stride=4,

            in_chans=in_chans,

            embed_dim=embed_dims[0],

        )

        self.patch_embed2 = OverlapPatchEmbed(

            img_size=img_size // 4,

            patch_size=3,

            stride=2,

            in_chans=embed_dims[0],

            embed_dim=embed_dims[1],

        )

        self.patch_embed3 = OverlapPatchEmbed(

            img_size=img_size // 8,

            patch_size=3,

            stride=2,

            in_chans=embed_dims[1],

            embed_dim=embed_dims[2],

        )

        self.patch_embed4 = OverlapPatchEmbed(

            img_size=img_size // 16,

            patch_size=3,

            stride=2,

            in_chans=embed_dims[2],

            embed_dim=embed_dims[3],

        )

        total_depth = sum(depths)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]

        cur = 0

        self.block1 = nn.ModuleList([

            Block(

                dim=embed_dims[0],

                num_heads=num_heads[0],

                mlp_ratio=mlp_ratios[0],

                qkv_bias=qkv_bias,

                qk_scale=qk_scale,

                drop=drop_rate,

                attn_drop=attn_drop_rate,

                drop_path=dpr[cur + i],

                norm_layer=norm_layer,

                sr_ratio=sr_ratios[0],

            )

            for i in range(depths[0])

        ])

        self.norm1 = norm_layer(embed_dims[0])

        cur += depths[0]

        self.block2 = nn.ModuleList([

            Block(

                dim=embed_dims[1],

                num_heads=num_heads[1],

                mlp_ratio=mlp_ratios[1],

                qkv_bias=qkv_bias,

                qk_scale=qk_scale,

                drop=drop_rate,

                attn_drop=attn_drop_rate,

                drop_path=dpr[cur + i],

                norm_layer=norm_layer,

                sr_ratio=sr_ratios[1],

            )

            for i in range(depths[1])

        ])

        self.norm2 = norm_layer(embed_dims[1])

        cur += depths[1]

        self.block3 = nn.ModuleList([

            Block(

                dim=embed_dims[2],

                num_heads=num_heads[2],

                mlp_ratio=mlp_ratios[2],

                qkv_bias=qkv_bias,

                qk_scale=qk_scale,

                drop=drop_rate,

                attn_drop=attn_drop_rate,

                drop_path=dpr[cur + i],

                norm_layer=norm_layer,

                sr_ratio=sr_ratios[2],

            )

            for i in range(depths[2])

        ])

        self.norm3 = norm_layer(embed_dims[2])

        cur += depths[2]

        self.block4 = nn.ModuleList([

            Block(

                dim=embed_dims[3],

                num_heads=num_heads[3],

                mlp_ratio=mlp_ratios[3],

                qkv_bias=qkv_bias,

                qk_scale=qk_scale,

                drop=drop_rate,

                attn_drop=attn_drop_rate,

                drop_path=dpr[cur + i],

                norm_layer=norm_layer,

                sr_ratio=sr_ratios[3],

            )

            for i in range(depths[3])

        ])

        self.norm4 = norm_layer(embed_dims[3])

        self.apply(partial(_init_weights_trunc_normal, std=0.02))

    def reset_drop_path(self, drop_path_rate: float) -> None:

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]

        cur = 0

        for i in range(self.depths[0]):

            self.block1[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[0]

        for i in range(self.depths[1]):

            self.block2[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[1]

        for i in range(self.depths[2]):

            self.block3[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[2]

        for i in range(self.depths[3]):

            self.block4[i].drop_path.drop_prob = dpr[cur + i]

    def freeze_patch_emb(self) -> None:

        self.patch_embed1.requires_grad_(False)

    @torch.jit.ignore

    def no_weight_decay(self) -> set:

        return {'pos_embed1', 'pos_embed2', 'pos_embed3', 'pos_embed4', 'cls_token'}

    def forward_features(self, x: Tensor) -> FeatureList:

        B = x.shape[0]

        outs = []

        x, H, W = self.patch_embed1(x)

        for blk in self.block1:

            x = blk(x, H, W)

        x = self.norm1(x)

        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        outs.append(x)

        x, H, W = self.patch_embed2(x)

        for blk in self.block2:

            x = blk(x, H, W)

        x = self.norm2(x)

        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        outs.append(x)

        x, H, W = self.patch_embed3(x)

        for blk in self.block3:

            x = blk(x, H, W)

        x = self.norm3(x)

        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        outs.append(x)

        x, H, W = self.patch_embed4(x)

        for blk in self.block4:

            x = blk(x, H, W)

        x = self.norm4(x)

        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        outs.append(x)

        return outs

    def forward(self, x: Tensor) -> FeatureList:

        return self.forward_features(x)

@register_model

class pvt_v2_b2(PyramidVisionTransformerImpr):

    def __init__(

        self,

        in_chans: int = 3,

        embed_dims: Sequence[int] = (64, 128, 320, 512),

        **kwargs: Any,

    ) -> None:

        super().__init__(

            in_chans=in_chans,

            patch_size=4,

            embed_dims=list(embed_dims),

            num_heads=[1, 2, 5, 8],

            mlp_ratios=[8, 8, 4, 4],

            qkv_bias=True,

            norm_layer=partial(nn.LayerNorm, eps=1e-6),

            depths=[3, 4, 6, 3],

            sr_ratios=[8, 4, 2, 1],

            drop_rate=0.0,

            drop_path_rate=0.1,

        )

class SwishImplementation(torch.autograd.Function):

    @staticmethod

    def forward(ctx: Any, x: Tensor) -> Tensor:

        ctx.save_for_backward(x)

        return x * torch.sigmoid(x)

    @staticmethod

    def backward(ctx: Any, grad_output: Tensor) -> Tensor:

        x = ctx.saved_tensors[0]

        sigmoid_x = torch.sigmoid(x)

        return grad_output * (sigmoid_x * (1 + x * (1 - sigmoid_x)))

class Swish(nn.Module):

    def forward(self, x: Tensor) -> Tensor:

        return SwishImplementation.apply(x)

class MLP(nn.Module):

    def __init__(

        self,

        dim: int,

        mlp_ratio: int,

        act: nn.Module,

    ) -> None:

        super().__init__()

        self.line_conv_0 = nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1, bias=False)

        self.act = act

        self.line_conv_1 = nn.Conv2d(dim * mlp_ratio, dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:

        x = self.line_conv_0(x)

        x = self.act(x)

        x = self.line_conv_1(x)

        return x

class BasicConv2d(nn.Module):

    def __init__(

        self,

        in_planes: int,

        out_planes: int,

        kernel_size: int,

        stride: int = 1,

        padding: int = 0,

        dilation: int = 1,

        act: nn.Module = nn.ReLU(inplace=True),

    ) -> None:

        super().__init__()

        self.conv = nn.Conv2d(

            in_planes,

            out_planes,

            kernel_size=kernel_size,

            stride=stride,

            padding=padding,

            dilation=dilation,

            bias=False,

        )

        self.bn = nn.BatchNorm2d(out_planes)

        self.act = act

    def forward(self, x: Tensor) -> Tensor:

        return self.act(self.bn(self.conv(x)))

class DFConv(nn.Module):

    def __init__(

        self,

        in_planes: int,

        out_planes: int,

        kernel_size: int,

        stride: int = 1,

        padding: int = 0,

        dilation: int = 1,

        act: nn.Module = nn.ReLU(inplace=True),

        offset_scale: float = 2.0,

    ) -> None:

        super().__init__()

        self.conv = DCNv4(

            in_planes,

            kernel_size=3,

            stride=1,

            pad=1,

            group=in_planes // out_planes,

            offset_scale=offset_scale,

            bias=False,

            layer_scale=1.0,

            dw_kernel_size=3,

            mlp_ratio=4.0,

            drop_path_rate=0.4,

            norm_layer='LN',

        )

        self.bn = nn.BatchNorm2d(out_planes)

        self.act = act

    def forward(self, x: Tensor) -> Tensor:

        B, C, H, W = x.shape

        x = x.flatten(2).transpose(1, 2).contiguous()

        x = self.conv(x)

        x = x.transpose(1, 2).reshape(B, C, H, W)

        x1, x2 = torch.chunk(x, 2, dim=1)

        x = (x1 + x2) * 0.5

        return self.act(self.bn(x))

class SEModule(nn.Module):

    def __init__(

        self,

        channels: int,

        rd_ratio: float = 1.0 / 16,

        rd_channels: Optional[int] = None,

        rd_divisor: int = 8,

        add_maxpool: bool = False,

        bias: bool = True,

        act: nn.Module = nn.GELU(),

        norm_layer: Optional[Type[nn.Module]] = None,

        gate_layer: Type[nn.Module] = nn.Sigmoid,

    ) -> None:

        super().__init__()

        self.add_maxpool = add_maxpool

        if rd_channels is None:

            rd_channels = make_divisible(

                channels * rd_ratio,

                rd_divisor,

                round_limit=0.0,

            )

        self.fc1 = nn.Conv2d(channels, rd_channels, kernel_size=1, bias=bias)

        self.bn = norm_layer(rd_channels) if norm_layer else nn.Identity()

        self.act = act

        self.fc2 = nn.Conv2d(rd_channels, channels, kernel_size=1, bias=bias)

        self.gate = gate_layer()

    def forward(self, x: Tensor) -> Tensor:

        x_se = x.mean((2, 3), keepdim=True)

        if self.add_maxpool:

            x_se = 0.5 * x_se + 0.5 * x.amax((2, 3), keepdim=True)

        x_se = self.fc1(x_se)

        x_se = self.act(self.bn(x_se))

        x_se = self.fc2(x_se)

        return x * self.gate(x_se)

class AdaptiveDeformableUnitLite(nn.Module):

    def __init__(

        self,

        in_dim: int = 1,

        out_dim: int = 32,

        kernel_size: int = 3,

        mlp_ratio: int = 4,

        act: nn.Module = nn.GELU(),

    ) -> None:

        super().__init__()

        self.conv = nn.Conv2d(in_dim, out_dim, 3, 1, 1)

        self.norm = nn.GroupNorm(out_dim // 2, out_dim)

        self.act = act

        self.base_conv = nn.Conv2d(

            out_dim,

            out_dim,

            kernel_size,

            1,

            (kernel_size - 1) // 2,

            1,

            out_dim,

            bias=False,

        )

        self.base_norm = nn.BatchNorm2d(out_dim)

        self.add_conv = nn.Conv2d(out_dim, out_dim, 1, 1, 0, 1, out_dim, bias=False)

        self.add_norm = nn.BatchNorm2d(out_dim)

        self.mlp = MLP(out_dim, mlp_ratio, act=self.act)

    def forward(self, x: Tensor) -> Tensor:

        x = self.act(self.norm(self.conv(x)))

        identity = x

        x = self.base_norm(self.base_conv(x)) + self.add_norm(self.add_conv(x)) + x

        x = self.mlp(x)

        return x + identity

class BypassStreamUnitLite(nn.Module):

    def __init__(

        self,

        in_dim: int = 32,

        out_dim: int = 32,

        act: nn.Module = nn.GELU(),

    ) -> None:

        super().__init__()

        mid_dim = max(in_dim, out_dim)

        self.pointwise_conv_0 = BasicConv2d(

            in_dim,

            mid_dim,

            kernel_size=1,

            act=act,

        )

        self.conv_block = BasicConv2d(

            mid_dim,

            mid_dim,

            kernel_size=3,

            padding=1,

            act=act,

        )

        self.pointwise_conv_1 = nn.Conv2d(mid_dim, out_dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:

        x = self.pointwise_conv_0(x)

        x = self.conv_block(x)

        x = self.pointwise_conv_1(x)

        return x

class AdaptiveDeformableUnit(nn.Module):

    def __init__(

        self,

        in_dim: int = 1,

        out_dim: int = 32,

        kernel_size: int = 3,

        mlp_ratio: int = 4,

        act: nn.Module = nn.GELU(),

        offset_scale: float = 2.5,

        min_offset_scale: float = 0.5,

    ) -> None:

        super().__init__()

        self.out_dim = out_dim

        self.min_offset_scale = min_offset_scale

        self.max_offset_scale = offset_scale

        scale_hidden_dim = max(out_dim, in_dim // 4)

        self.scale_head = nn.Sequential(

            nn.Conv2d(in_dim, scale_hidden_dim, kernel_size=1, bias=False),

            nn.BatchNorm2d(scale_hidden_dim),

            act,

            nn.Conv2d(scale_hidden_dim, scale_hidden_dim, kernel_size=3, padding=1, bias=False),

            nn.BatchNorm2d(scale_hidden_dim),

            act,

            nn.Conv2d(scale_hidden_dim, 1, kernel_size=1),

            nn.Sigmoid(),

        )

        self.conv = DCNv4(

            in_dim,

            kernel_size=3,

            stride=1,

            pad=1,

            group=in_dim // out_dim,

            offset_scale=offset_scale,

            bias=False,

            layer_scale=1.0,

            dw_kernel_size=3,

            mlp_ratio=4.0,

            drop_path_rate=0.4,

            norm_layer='LN',

        )

        self.norm = nn.GroupNorm(out_dim // 2, out_dim)

        self.act = act

        self.base_conv = nn.Conv2d(

            out_dim, out_dim,

            kernel_size, 1,

            (kernel_size - 1) // 2, 1,

            out_dim,

            bias=False,

        )

        self.base_norm = nn.BatchNorm2d(out_dim)

        self.add_conv = nn.Conv2d(out_dim, out_dim, 1, 1, 0, 1, out_dim, bias=False)

        self.add_norm = nn.BatchNorm2d(out_dim)

        self.mlp = MLP(out_dim, mlp_ratio, act=self.act)

    def _process_chunk(self, x: Tensor) -> Tensor:

        x = self.act(self.norm(x))

        identity = x

        x = self.base_norm(self.base_conv(x)) + self.add_norm(self.add_conv(x)) + x

        x = self.mlp(x)

        return x + identity

    def forward(self, x: Tensor) -> Tensor:

        B, C, H, W = x.shape

        scale_map = self.scale_head(x)

        scale_map = self.min_offset_scale + (

            self.max_offset_scale - self.min_offset_scale

        ) * scale_map

        x = x.flatten(2).transpose(1, 2).contiguous()

        x = self.conv(x, shape=(H, W), offset_scale_map=scale_map)

        x = x.transpose(1, 2).reshape(B, C, H, W)

        chunks = torch.chunk(x, C // self.out_dim, dim=1)

        processed = [self._process_chunk(chunk) for chunk in chunks]

        return torch.stack(processed, dim=1).mean(dim=1)

    @torch.no_grad()

    def fuse(self) -> nn.Conv2d:

        raise NotImplementedError(

            "Fusion requires DCNv4's fuse method. "

            "Implement based on your specific DCNv4 version."

        )

class BypassStreamUnit(nn.Module):

    def __init__(

        self,

        in_dim: int = 32,

        out_dim: int = 32,

        offset_scale: float = 1.0,

    ) -> None:

        super().__init__()

        self.bn1 = nn.BatchNorm2d(in_dim)

        self.pointwise_conv_0 = nn.Conv2d(in_dim, in_dim, kernel_size=1, bias=False)

        self.conv = DCNv4(

            in_dim,

            kernel_size=3,

            stride=1,

            pad=1,

            group=in_dim // out_dim,

            offset_scale=offset_scale,

            bias=False,

        )

        self.bn2 = nn.BatchNorm2d(in_dim)

        self.pointwise_conv_1 = nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:

        x = self.bn1(x)

        x = self.pointwise_conv_0(x)

        B, C, H, W = x.shape

        x = x.flatten(2).transpose(1, 2).contiguous()

        x = self.conv(x)

        x = x.transpose(1, 2).reshape(B, C, H, W)

        x = self.bn2(x)

        x = self.pointwise_conv_1(x)

        return x

class DualBranchPerceptionBlock(nn.Module):

    def __init__(

        self,

        in_dim: int = 3,

        out_dim: int = 32,

        kernel_size: int = 3,

        mlp_ratio: int = 4,

        shallow: bool = True,

        gla_os: Tuple[float, float] = (2.5, 1.0),

    ) -> None:

        super().__init__()

        if in_dim % 2 != 0:

            raise ValueError(f"DPB expects an even channel count, got {in_dim}")

        self.in_dim = in_dim

        self.out_dim = out_dim

        self.act = nn.GELU() if shallow else Swish()

        stream_dim = in_dim // 2

        self.adu = AdaptiveDeformableUnit(

            in_dim=stream_dim,

            out_dim=out_dim,

            kernel_size=kernel_size,

            mlp_ratio=mlp_ratio,

            act=self.act,

            offset_scale=gla_os[0],

        )

        self.bypass = BypassStreamUnitLite(

            in_dim=stream_dim,

            out_dim=out_dim,

            act=self.act,

        )

        self.fusion = nn.Sequential(

            BasicConv2d(out_dim * 2, out_dim, kernel_size=1, act=self.act),

            BasicConv2d(out_dim, out_dim, kernel_size=3, padding=1, act=self.act),

        )

    def forward(self, x: Tensor) -> Tensor:

        main_stream, bypass_stream = x.chunk(2, dim=1)

        main_stream = self.adu(main_stream)

        bypass_stream = self.bypass(bypass_stream)

        return self.fusion(torch.cat([main_stream, bypass_stream], dim=1))

class GCFCrossAttention(nn.Module):

    def __init__(self, channels: int, r: int, heads: int) -> None:

        super().__init__()

        if channels % heads != 0:

            raise ValueError(

                f"GCF cross-attention expects channels divisible by heads, "

                f"got channels={channels}, heads={heads}"

            )

        self.head_dim = channels // heads

        self.scale = self.head_dim ** -0.5

        self.num_heads = heads

        self.sparse_sampler = nn.AvgPool2d(kernel_size=1, stride=r)

        self.q = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.k = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.v = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, query_feature: Tensor, context_feature: Tensor) -> Tensor:

        query_feature = self.sparse_sampler(query_feature)

        context_feature = self.sparse_sampler(context_feature)

        B, C, H, W = query_feature.shape

        q = self.q(query_feature).view(B, self.num_heads, self.head_dim, H * W)

        k = self.k(context_feature).view(B, self.num_heads, self.head_dim, H * W)

        v = self.v(context_feature).view(B, self.num_heads, self.head_dim, H * W)

        attn = ((q.transpose(-2, -1) @ k) * self.scale).softmax(dim=-1)

        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W)

        return x

class GCFContextRestore(nn.Module):

    def __init__(self, channels: int) -> None:

        super().__init__()

        self.pointwise_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.norm = nn.GroupNorm(num_groups=1, num_channels=channels)

    def forward(self, x: Tensor, size: Tuple[int, int]) -> Tensor:

        x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)

        x = self.pointwise_conv(x)

        x = self.norm(x)

        return x

class GatedCrossLevelFusion(nn.Module):

    def __init__(

        self,

        in_channels: int,

        out_channels: int,

        r: int = 4,

        heads: int = 2,

    ) -> None:

        super().__init__()

        if in_channels % 2 != 0:

            raise ValueError(f"GCF expects concatenated pair channels, got {in_channels}")

        aligned_channels = in_channels // 2

        self.align_f1 = nn.Conv2d(aligned_channels, aligned_channels, kernel_size=1, bias=False)

        self.align_f2 = nn.Conv2d(aligned_channels, aligned_channels, kernel_size=1, bias=False)

        self.attn = GCFCrossAttention(aligned_channels, r=r, heads=heads)

        self.restore = GCFContextRestore(aligned_channels)

        self.base_fusion = BasicConv2d(

            aligned_channels * 2,

            aligned_channels,

            kernel_size=3,

            padding=1,

        )

        self.gate = nn.Sequential(

            nn.Conv2d(aligned_channels * 2, aligned_channels, kernel_size=1, bias=True),

            nn.Sigmoid(),

        )

        self.alpha = nn.Parameter(torch.tensor(0.1))

        self.pred = nn.Conv2d(aligned_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, f1: Tensor, f2: Tensor) -> Tensor:

        target_size = f1.shape[2:]

        if f2.shape[2:] != target_size:

            f2 = F.interpolate(f2, size=target_size, mode='bilinear', align_corners=False)

        f1 = self.align_f1(f1)

        f2 = self.align_f2(f2)

        cross_context = self.attn(f1, f2)

        cross_context = self.restore(cross_context, size=target_size)

        base_feature = self.base_fusion(torch.cat([f1, f2], dim=1))

        gate = self.gate(torch.cat([base_feature, cross_context], dim=1))

        out = base_feature + self.alpha * gate * cross_context

        return self.pred(out)

class LDBNet(nn.Module):

    def __init__(

        self,

        in_channels: int = 3,

        out_channels: int = 1,

        dims: Sequence[int] = (64, 128, 320, 512),

        out_dim: int = 32,

        kernel_size: int = 3,

        mlp_ratio: int = 4,

        gla_os: Tuple[float, float] = (2.5, 1.0),

        L_feature_v4: bool = True,

        L_feature_os: float = 2.0,

        model_dir: Optional[str] = './pretrained/pvt_v2_b2.pth',

    ) -> None:

        super().__init__()

        if len(dims) != 4:

            raise ValueError(f"dims must have exactly 4 stages, got {len(dims)}")

        self.in_channels = in_channels

        self.out_channels = out_channels

        self.dims = tuple(dims)

        self.out_dim = out_dim

        self.backbone = pvt_v2_b2(in_chans=in_channels, embed_dims=list(dims))

        self._load_pretrained_weights(model_dir)

        c1_in, c2_in, c3_in, c4_in = dims

        self.dpb2 = DualBranchPerceptionBlock(

            in_dim=c2_in,

            out_dim=out_dim,

            kernel_size=kernel_size,

            mlp_ratio=mlp_ratio,

            shallow=True,

            gla_os=gla_os,

        )

        self.dpb3 = DualBranchPerceptionBlock(

            in_dim=c3_in,

            out_dim=out_dim,

            kernel_size=kernel_size,

            mlp_ratio=mlp_ratio,

            shallow=False,

            gla_os=gla_os,

        )

        self.dpb4 = DualBranchPerceptionBlock(

            in_dim=c4_in,

            out_dim=out_dim,

            kernel_size=kernel_size,

            mlp_ratio=mlp_ratio,

            shallow=False,

            gla_os=gla_os,

        )

        self.fuse2 = nn.Sequential(

            BasicConv2d(out_dim * 2, out_dim, 1, 1),

            nn.Conv2d(out_dim, out_channels, kernel_size=1, bias=False),

        )

        if L_feature_v4:

            self.dfconv = DFConv(c1_in, out_dim, 3, 1, 1, offset_scale=L_feature_os)

        else:

            self.dfconv = BasicConv2d(c1_in, out_dim, 3, 1, 1)

        self.gcf = GatedCrossLevelFusion(

            in_channels=out_dim * 2,

            out_channels=out_channels,

            r=4,

            heads=2,

        )

        self.fuse = BasicConv2d(out_dim, out_dim, 1)

        logger.info(

            f"LDB-Net model initialized with {self.count_parameters() / 1e6:.2f}M parameters"

        )

    def _load_pretrained_weights(self, model_dir: Optional[str]) -> None:

        if model_dir is None:

            logger.info("No pretrained weights specified, training from scratch")

            return

        model_path = Path(model_dir)

        if not model_path.is_file():

            logger.warning(

                f"Pretrained weights not found at {model_dir!r}. "

                f"Continuing without loading pretrained weights."

            )

            return

        try:

            checkpoint = torch.load(model_dir, map_location='cpu')

            model_dict = self.backbone.state_dict()

            pretrained_dict = {

                k: v for k, v in checkpoint.items()

                if k in model_dict and v.shape == model_dict[k].shape

            }

            model_dict.update(pretrained_dict)

            self.backbone.load_state_dict(model_dict)

            logger.info(

                f"Loaded {len(pretrained_dict)}/{len(model_dict)} "

                f"pretrained weights from {model_dir}"

            )

        except Exception as e:

            logger.warning(f"Failed to load pretrained weights: {e}")

    def count_parameters(self, trainable_only: bool = True) -> int:

        if trainable_only:

            return sum(p.numel() for p in self.parameters() if p.requires_grad)

        return sum(p.numel() for p in self.parameters())

    @staticmethod

    def _upsample(

        x: Tensor,

        size: Tuple[int, int],

        align_corners: bool = False,

    ) -> Tensor:

        return F.interpolate(x, size=size, mode='bilinear', align_corners=align_corners)

    def forward(self, x: Tensor) -> Tensor:

        c1, c2, c3, c4 = self.backbone(x)

        _c4 = self.dpb4(c4)

        _c4 = self._upsample(_c4, c3.shape[2:])

        _c3 = self.dpb3(c3)

        _c2 = self.dpb2(c2)

        high_level_fused = torch.cat([

            self._upsample(_c4, c2.shape[2:]),

            self._upsample(_c3, c2.shape[2:]),

        ], dim=1)

        output = self.fuse2(high_level_fused)

        L_feature = self.dfconv(c1)

        H_feature = self.fuse(_c2)

        H_feature = self._upsample(H_feature, L_feature.shape[2:])

        output2 = self.gcf(H_feature, L_feature)

        output = F.interpolate(output, scale_factor=8, mode='bilinear')

        output2 = F.interpolate(output2, scale_factor=4, mode='bilinear')

        return output + output2

    @classmethod

    def from_config(cls, config: ModelConfig) -> 'LDBNet':

        return cls(

            in_channels=config.in_channels,

            out_channels=config.out_channels,

            dims=config.dims,

            out_dim=config.out_dim,

            kernel_size=config.kernel_size,

            mlp_ratio=config.mlp_ratio,

            gla_os=config.gla_os,

            L_feature_v4=config.l_feature_v4,

            L_feature_os=config.l_feature_os,

            model_dir=config.pretrained_path,

        )

_MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {

    'ldbnet': LDBNet,

    'ldbnet_base': LDBNet,

}

def register_ldbnet_model(name: str) -> Callable:

    def decorator(cls: Type[nn.Module]) -> Type[nn.Module]:

        _MODEL_REGISTRY[name] = cls

        return cls

    return decorator

def build_model(

    model_name: str,

    **kwargs: Any,

) -> nn.Module:

    if model_name not in _MODEL_REGISTRY:

        available = list(_MODEL_REGISTRY.keys())

        raise ValueError(

            f"Unknown model: {model_name}. Available models: {available}"

        )

    return _MODEL_REGISTRY[model_name](**kwargs)

def get_model_complexity(

    model: nn.Module,

    input_size: Tuple[int, int, int, int] = (1, 3, 352, 352),

) -> Dict[str, Any]:

    from torch.profiler import profile, ProfilerActivity

    device = next(model.parameters()).device

    dummy_input = torch.randn(input_size, device=device)

    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:

        _ = model(dummy_input)

    flops = sum(event.flops for event in prof.key_averages() if event.flops is not None)

    return {

        'total_params': total_params,

        'trainable_params': trainable_params,

        'total_params_m': total_params / 1e6,

        'trainable_params_m': trainable_params / 1e6,

        'flops': flops,

        'gflops': flops / 1e9,

    }

if __name__ == '__main__':

    import time

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    batch_size = 1

    input_size = (batch_size, 3, 352, 352)

    print(f"Testing LDB-Net model on device: {device}")

    print(f"Input size: {input_size}")

    print("-" * 50)

    model = LDBNet(in_channels=3, out_channels=2).to(device)

    model.eval()

    print(f"Total parameters: {model.count_parameters(trainable_only=False) / 1e6:.2f}M")

    print(f"Trainable parameters: {model.count_parameters(trainable_only=True) / 1e6:.2f}M")

    print("-" * 50)

    x = torch.randn(input_size, device=device)

    with torch.no_grad():

        _ = model(x)

    if device.type == 'cuda':

        torch.cuda.synchronize()

    start_time = time.time()

    num_iterations = 10

    with torch.no_grad():

        for _ in range(num_iterations):

            output = model(x)

    if device.type == 'cuda':

        torch.cuda.synchronize()

    elapsed_time = (time.time() - start_time) / num_iterations * 1000

    print(f"Output shape: {output.shape}")

    print(f"Average inference time: {elapsed_time:.2f} ms")

    print(f"Throughput: {1000 / elapsed_time:.2f} FPS")

    print("-" * 50)

    print("Testing model creation from config...")

    config = ModelConfig(

        in_channels=3,

        out_channels=1,

        dims=(64, 128, 320, 512),

        out_dim=32,

    )

    model_from_config = LDBNet.from_config(config).to(device)

    print(f"Model from config created successfully!")

    print(f"Parameters: {model_from_config.count_parameters() / 1e6:.2f}M")

