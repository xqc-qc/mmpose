# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmpose.registry import MODELS


class LightweightCNNBlock(BaseModule):
    """Lightweight CNN block with depthwise separable convolution."""
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        # Depthwise convolution
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False)
        self.bn_depthwise = nn.BatchNorm2d(in_channels)
        # Pointwise convolution
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_pointwise = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.depthwise(x)
        out = self.bn_depthwise(out)
        out = self.relu(out)

        out = self.pointwise(out)
        out = self.bn_pointwise(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class EfficientTransformerBlock(BaseModule):
    """Efficient Transformer block with linear attention."""
    def __init__(self, dim, num_heads, mlp_ratio=2., qkv_bias=False, drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, bias=qkv_bias, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop)
        )

    def forward(self, x):
        # x shape: (B, C, H, W) -> (B, H*W, C)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)

        # Multi-head attention
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + self.drop(attn_out)

        # MLP
        norm_x = self.norm2(x)
        mlp_out = self.mlp(norm_x)
        x = x + self.drop(mlp_out)

        # Reshape back to (B, C, H, W)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return x


@MODELS.register_module()
class LightweightHybridBackbone(BaseBackbone):
    """Lightweight hybrid backbone combining CNN and Transformer for pose estimation.
    
    This backbone uses lightweight CNN blocks for local feature extraction
    and efficient Transformer blocks for global context modeling, making it
    suitable for real-time applications.
    """
    def __init__(self, 
                 in_channels=3,
                 cnn_channels=[32, 64, 128, 256],
                 transformer_dims=[256, 128],
                 num_heads=[4, 2],
                 num_cnn_blocks=2,
                 num_transformer_blocks=1,
                 out_indices=(3,),
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.out_indices = out_indices
        self.stages = nn.ModuleList()

        # CNN stages with lightweight blocks
        for i in range(len(cnn_channels)):
            if i == 0:
                stage_in_channels = in_channels
            else:
                stage_in_channels = cnn_channels[i-1]
            stage_out_channels = cnn_channels[i]
            
            # Downsample if needed
            if i > 0:
                downsample = nn.Sequential(
                    nn.Conv2d(stage_in_channels, stage_out_channels, kernel_size=1, stride=2, bias=False),
                    nn.BatchNorm2d(stage_out_channels)
                )
                stride = 2
            else:
                downsample = None
                stride = 1

            # Create lightweight CNN blocks
            cnn_blocks = []
            for j in range(num_cnn_blocks):
                if j == 0:
                    cnn_blocks.append(LightweightCNNBlock(stage_in_channels, stage_out_channels, stride, downsample))
                else:
                    cnn_blocks.append(LightweightCNNBlock(stage_out_channels, stage_out_channels))

            self.stages.append(nn.Sequential(*cnn_blocks))

        # Transformer stages with efficient blocks
        for i in range(len(transformer_dims)):
            dim = transformer_dims[i]
            heads = num_heads[i]
            
            # Create Efficient Transformer blocks
            transformer_blocks = []
            for j in range(num_transformer_blocks):
                transformer_blocks.append(EfficientTransformerBlock(dim, heads))

            self.stages.append(nn.Sequential(*transformer_blocks))

    def forward(self, x):
        """Forward function."""
        outputs = []
        
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.out_indices:
                outputs.append(x)

        if len(outputs) == 1:
            return outputs[0]
        else:
            return tuple(outputs)