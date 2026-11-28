"""
Level-aware Dual-Branch Network (LDB-Net) for polyp segmentation.

This package provides the LDB-Net model implementation. LDB-Net contains a
high-level semantic branch and a low-level detail branch, using Adaptive
Deformable Units (ADU), Dual-Branch Perception Blocks (DPB), and Gated
Cross-Level Fusion (GCF) to combine cross-level features.

Key Components:
    - PVT-v2 Backbone: Hierarchical multi-scale feature extraction
    - Adaptive Deformable Unit (ADU): Dynamic scale-map controlled DCNv4 sampling
    - Dual-Branch Perception Block (DPB): Main perception branch plus bypass convolution branch
    - Gated Cross-Level Fusion (GCF): Cross-attention and gate based high/low-level fusion

Example:
    >>> from ldbnet_model import LDBNet, ModelConfig, build_model
    >>> model = LDBNet(in_channels=3, out_channels=1)
    >>> config = ModelConfig(in_channels=3, out_channels=2)
    >>> model = LDBNet.from_config(config)
    >>> model = build_model('ldbnet', in_channels=3, out_channels=1)
"""

from .ldbnet import (

                

    LDBNet,

                   

    ModelConfig,

    PVTConfig,

                       

    build_model,

    register_ldbnet_model,

              

    PyramidVisionTransformerImpr,

    pvt_v2_b2,

                     

    Block,

    Attention,

    FlashAttention,

    Mlp,

    OverlapPatchEmbed,

                                    

    DualBranchPerceptionBlock,

    AdaptiveDeformableUnit,

    AdaptiveDeformableUnitLite,

    BypassStreamUnit,

    BypassStreamUnitLite,

                    

    GatedCrossLevelFusion,

    GCFCrossAttention,

    GCFContextRestore,

    SEModule,

               

    get_model_complexity,

)

__version__ = '1.0.0'

__author__ = 'LDB-Net Authors'

__all__ = [

                

    'LDBNet',

                   

    'ModelConfig',

    'PVTConfig',

                       

    'build_model',

    'register_ldbnet_model',

              

    'PyramidVisionTransformerImpr',

    'pvt_v2_b2',

                     

    'Block',

    'Attention',

    'FlashAttention',

    'Mlp',

    'OverlapPatchEmbed',

                                    

    'DualBranchPerceptionBlock',

    'AdaptiveDeformableUnit',

    'AdaptiveDeformableUnitLite',

    'BypassStreamUnit',

    'BypassStreamUnitLite',

                    

    'GatedCrossLevelFusion',

    'GCFCrossAttention',

    'GCFContextRestore',

    'SEModule',

               

    'get_model_complexity',

]

