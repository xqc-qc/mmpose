# Copyright (c) OpenMMLab. All rights reserved.
import copy
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule, bias_init_with_prob
from mmengine.structures import InstanceData
from torch import Tensor

# Try to import Mamba modules
# Note: Mamba requires installation from https://github.com/state-spaces/mamba
# If Mamba is not installed, this will fail gracefully
MAMBA_AVAILABLE = False
try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    pass

from mmpose.evaluation.functional import nms_torch
from mmpose.models.utils import filter_scores_and_topk
from mmpose.registry import MODELS, TASK_UTILS
from mmpose.structures import PoseDataSample
from mmpose.utils import reduce_mean
from mmpose.utils.typing import (
    ConfigType, Features, OptSampleList, Predictions, SampleList)


class MambaBlock(BaseModule):
    """Mamba block for feature processing."""
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if not MAMBA_AVAILABLE:
            raise ImportError("Mamba is not installed. Please install it from https://github.com/state-spaces/mamba")
        
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

    def forward(self, x):
        """Forward function.
        
        Args:
            x (Tensor): Input feature map with shape (B, C, H, W)
        
        Returns:
            Tensor: Output feature map with shape (B, C, H, W)
        """
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        x = self.mamba(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)  # (B, C, H, W)
        return x


class YOLOv12MambaHeadModule(BaseModule):
    """YOLOv12-Mamba head module for one-stage human pose estimation.
    
    This module combines YOLOv12 with Mamba for improved feature modeling.
    """
    def __init__(
        self,
        num_classes: int,
        num_keypoints: int,
        in_channels: Union[int, Sequence[int]],
        feat_channels: int = 256,
        widen_factor: float = 1.0,
        num_groups: int = 8,
        channels_per_group: int = 32,
        featmap_strides: Sequence[int] = [8, 16, 32],
        conv_bias: bool or str = "auto",
        conv_cfg: Optional[ConfigType] = None,
        norm_cfg: ConfigType = dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg: ConfigType = dict(type='SiLU'),
        mamba_cfg: Optional[ConfigType] = None,
        init_cfg: Optional[ConfigType] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.featmap_strides = featmap_strides
        self.in_channels = in_channels if isinstance(in_channels, Sequence) else [in_channels] * len(featmap_strides)
        self.feat_channels = feat_channels
        self.widen_factor = widen_factor
        self.num_groups = num_groups
        self.channels_per_group = channels_per_group
        self.mamba_cfg = mamba_cfg or dict()

        # Build head layers
        self.mamba_blocks = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.kpt_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.kpt_preds = nn.ModuleList()
        self.kpt_vis_preds = nn.ModuleList()

        for in_ch in self.in_channels:
            # Mamba block for feature enhancement
            mamba_block = MambaBlock(dim=in_ch, **self.mamba_cfg)
            self.mamba_blocks.append(mamba_block)

            # Classification branch
            cls_conv = ConvModule(
                in_ch,
                feat_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                bias=conv_bias
            )
            self.cls_convs.append(cls_conv)
            
            cls_pred = nn.Conv2d(feat_channels, num_classes, 1)
            self.cls_preds.append(cls_pred)

            # Regression branch
            reg_conv = ConvModule(
                in_ch,
                feat_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                bias=conv_bias
            )
            self.reg_convs.append(reg_conv)
            
            reg_pred = nn.Conv2d(feat_channels, 4, 1)
            self.reg_preds.append(reg_pred)
            
            obj_pred = nn.Conv2d(feat_channels, 1, 1)
            self.obj_preds.append(obj_pred)

            # Keypoint branch
            kpt_conv = ConvModule(
                in_ch,
                num_groups * channels_per_group,
                3,
                padding=1,
                groups=num_groups,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                bias=conv_bias
            )
            self.kpt_convs.append(kpt_conv)
            
            kpt_pred = nn.Conv2d(num_groups * channels_per_group, num_keypoints * 2, 1, groups=num_groups)
            self.kpt_preds.append(kpt_pred)
            
            kpt_vis_pred = nn.Conv2d(num_groups * channels_per_group, num_keypoints, 1, groups=num_groups)
            self.kpt_vis_preds.append(kpt_vis_pred)

    def forward(self, x: Tuple[Tensor]) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Forward function.
        
        Args:
            x (Tuple[Tensor]): Multi-level feature maps.
        
        Returns:
            Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
                - cls_scores: Classification scores for all levels.
                - bbox_preds: Bounding box predictions for all levels.
                - objectness: Objectness scores for all levels.
                - kpt_offsets: Keypoint offset predictions for all levels.
                - kpt_vis: Keypoint visibility predictions for all levels.
        """
        cls_scores = []
        bbox_preds = []
        objectness = []
        kpt_offsets = []
        kpt_vis = []

        for i in range(len(x)):
            # Apply Mamba block for feature enhancement
            x_mamba = self.mamba_blocks[i](x[i])
            
            # Classification branch
            cls_feat = self.cls_convs[i](x_mamba)
            cls_score = self.cls_preds[i](cls_feat)
            cls_scores.append(cls_score)

            # Regression branch
            reg_feat = self.reg_convs[i](x_mamba)
            bbox_pred = self.reg_preds[i](reg_feat)
            obj = self.obj_preds[i](reg_feat)
            bbox_preds.append(bbox_pred)
            objectness.append(obj)

            # Keypoint branch
            kpt_feat = self.kpt_convs[i](x_mamba)
            kpt_offset = self.kpt_preds[i](kpt_feat)
            kpt_visibility = self.kpt_vis_preds[i](kpt_feat)
            kpt_offsets.append(kpt_offset)
            kpt_vis.append(kpt_visibility)

        return cls_scores, bbox_preds, objectness, kpt_offsets, kpt_vis


@MODELS.register_module()
class YOLOv12MambaHead(BaseModule):
    """YOLOv12-Mamba head for one-stage human pose estimation.
    
    This head combines YOLOv12 with Mamba for improved feature modeling and
    better detection performance.
    """
    def __init__(
        self,
        num_keypoints: int,
        head_module_cfg: Optional[ConfigType] = None,
        featmap_strides: Sequence[int] = [8, 16, 32],
        num_classes: int = 1,
        use_aux_loss: bool = False,
        assigner: ConfigType = None,
        prior_generator: ConfigType = None,
        loss_cls: Optional[ConfigType] = None,
        loss_obj: Optional[ConfigType] = None,
        loss_bbox: Optional[ConfigType] = None,
        loss_oks: Optional[ConfigType] = None,
        loss_vis: Optional[ConfigType] = None,
        loss_bbox_aux: Optional[ConfigType] = None,
        loss_kpt_aux: Optional[ConfigType] = None,
        overlaps_power: float = 1.0,
        init_cfg: Optional[ConfigType] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.featmap_sizes = None
        self.num_classes = num_classes
        self.featmap_strides = featmap_strides
        self.use_aux_loss = use_aux_loss
        self.num_keypoints = num_keypoints
        self.overlaps_power = overlaps_power

        self.prior_generator = TASK_UTILS.build(prior_generator)
        if head_module_cfg is not None:
            head_module_cfg['featmap_strides'] = featmap_strides
            head_module_cfg['num_keypoints'] = num_keypoints
            head_module_cfg['num_classes'] = num_classes
            self.head_module = YOLOv12MambaHeadModule(**head_module_cfg)
        self.assigner = TASK_UTILS.build(assigner)

        # Build losses
        self.loss_cls = MODELS.build(loss_cls)
        if loss_obj is not None:
            self.loss_obj = MODELS.build(loss_obj)
        self.loss_bbox = MODELS.build(loss_bbox)
        self.loss_oks = MODELS.build(loss_oks)
        self.loss_vis = MODELS.build(loss_vis)
        if loss_bbox_aux is not None:
            self.loss_bbox_aux = MODELS.build(loss_bbox_aux)
        if loss_kpt_aux is not None:
            self.loss_kpt_aux = MODELS.build(loss_kpt_aux)

    def forward(self, x: Tuple[Tensor]) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Forward function."""
        return self.head_module(x)

    def loss(self, x: Features, batch_data_samples: SampleList) -> dict:
        """Calculate losses."""
        # Forward pass
        cls_scores, bbox_preds, objectness, kpt_offsets, kpt_vis = self(x)

        # Generate priors
        featmap_sizes = [featmap.shape[2:] for featmap in cls_scores]
        self.featmap_sizes = featmap_sizes
        priors = self.prior_generator.grid_priors(featmap_sizes, dtype=bbox_preds[0].dtype, device=bbox_preds[0].device)

        # Flatten outputs
        flatten_cls_scores = [cls_score.permute(0, 2, 3, 1).reshape(-1, self.num_classes) for cls_score in cls_scores]
        flatten_cls_scores = torch.cat(flatten_cls_scores, dim=0)

        flatten_objectness = [obj.permute(0, 2, 3, 1).reshape(-1, 1) for obj in objectness]
        flatten_objectness = torch.cat(flatten_objectness, dim=0)

        flatten_bbox_preds = [bbox_pred.permute(0, 2, 3, 1).reshape(-1, 4) for bbox_pred in bbox_preds]
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=0)

        flatten_kpt_offsets = [kpt_offset.permute(0, 2, 3, 1).reshape(-1, self.num_keypoints * 2) for kpt_offset in kpt_offsets]
        flatten_kpt_offsets = torch.cat(flatten_kpt_offsets, dim=0)

        flatten_kpt_vis = [vis.permute(0, 2, 3, 1).reshape(-1, self.num_keypoints) for vis in kpt_vis]
        flatten_kpt_vis = torch.cat(flatten_kpt_vis, dim=0)

        # Decode bounding boxes and keypoints
        flatten_bbox_decoded = self.decode_bbox(flatten_bbox_preds, priors[..., :2], priors[..., -1])
        flatten_kpt_decoded = self.decode_kpt_reg(flatten_kpt_offsets, priors[..., :2], priors[..., -1])

        # Generate targets
        targets = self._get_targets(
            priors,
            flatten_cls_scores.detach(),
            flatten_objectness.detach(),
            flatten_bbox_decoded.detach(),
            flatten_kpt_decoded.detach(),
            flatten_kpt_vis.detach(),
            batch_data_samples
        )
        pos_masks, cls_targets, obj_targets, obj_weights, \
            bbox_targets, bbox_aux_targets, kpt_targets, kpt_aux_targets, \
            vis_targets, vis_weights, pos_areas, pos_priors, group_indices, \
            num_fg_imgs = targets

        num_pos = torch.tensor(sum(num_fg_imgs), dtype=torch.float, device=flatten_cls_scores.device)
        num_total_samples = max(reduce_mean(num_pos), 1.0)

        # Calculate losses
        losses = dict()

        # Objectness loss
        obj_preds = flatten_objectness.view(-1, 1)
        obj_targets = obj_targets.view(-1, 1)
        obj_weights = obj_weights.view(-1, 1)
        losses['loss_obj'] = self.loss_obj(obj_preds, obj_targets, weight=obj_weights) / num_total_samples

        # Classification loss
        cls_preds = flatten_cls_scores.view(-1, self.num_classes)
        cls_targets = cls_targets.view(-1, self.num_classes)
        losses['loss_cls'] = self.loss_cls(cls_preds, cls_targets) / num_total_samples

        # Bounding box loss
        if num_pos > 0:
            bbox_preds_pos = flatten_bbox_preds[pos_masks]
            bbox_targets_pos = bbox_targets[pos_masks]
            losses['loss_bbox'] = self.loss_bbox(bbox_preds_pos, bbox_targets_pos) / num_total_samples

            # Keypoint OKS loss
            kpt_preds_pos = flatten_kpt_offsets[pos_masks].reshape(-1, self.num_keypoints, 2)
            kpt_targets_pos = kpt_targets[pos_masks].reshape(-1, self.num_keypoints, 2)
            vis_targets_pos = vis_targets[pos_masks].reshape(-1, self.num_keypoints)
            bbox_preds_pos = flatten_bbox_decoded[pos_masks]
            losses['loss_oks'] = self.loss_oks(kpt_preds_pos, kpt_targets_pos, vis_targets_pos, bbox_preds_pos) / num_total_samples

            # Keypoint visibility loss
            if self.loss_vis is not None:
                vis_preds_pos = flatten_kpt_vis[pos_masks]
                losses['loss_vis'] = self.loss_vis(vis_preds_pos, vis_targets_pos, weight=vis_weights[pos_masks]) / num_total_samples

        return losses

    def predict(self, x: Features, batch_data_samples: OptSampleList = None) -> Predictions:
        """Predict function."""
        # Forward pass
        cls_scores, bbox_preds, objectness, kpt_offsets, kpt_vis = self(x)

        # Generate priors
        featmap_sizes = [featmap.shape[2:] for featmap in cls_scores]
        priors = self.prior_generator.grid_priors(featmap_sizes, dtype=bbox_preds[0].dtype, device=bbox_preds[0].device)

        # Flatten outputs
        flatten_cls_scores = [cls_score.permute(0, 2, 3, 1).reshape(-1, self.num_classes) for cls_score in cls_scores]
        flatten_cls_scores = torch.cat(flatten_cls_scores, dim=0)

        flatten_objectness = [obj.permute(0, 2, 3, 1).reshape(-1, 1) for obj in objectness]
        flatten_objectness = torch.cat(flatten_objectness, dim=0)

        flatten_bbox_preds = [bbox_pred.permute(0, 2, 3, 1).reshape(-1, 4) for bbox_pred in bbox_preds]
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=0)

        flatten_kpt_offsets = [kpt_offset.permute(0, 2, 3, 1).reshape(-1, self.num_keypoints * 2) for kpt_offset in kpt_offsets]
        flatten_kpt_offsets = torch.cat(flatten_kpt_offsets, dim=0)

        flatten_kpt_vis = [vis.permute(0, 2, 3, 1).reshape(-1, self.num_keypoints) for vis in kpt_vis]
        flatten_kpt_vis = torch.cat(flatten_kpt_vis, dim=0)

        # Decode bounding boxes and keypoints
        flatten_bbox_decoded = self.decode_bbox(flatten_bbox_preds, priors[..., :2], priors[..., -1])
        flatten_kpt_decoded = self.decode_kpt_reg(flatten_kpt_offsets, priors[..., :2], priors[..., -1])

        # Apply sigmoid to scores
        cls_scores = torch.sigmoid(flatten_cls_scores)
        objectness = torch.sigmoid(flatten_objectness)
        kpt_vis = torch.sigmoid(flatten_kpt_vis)

        # Multiply class score with objectness
        scores = cls_scores * objectness

        # Filter results
        results_list = self._predict_by_feat(
            scores, flatten_bbox_decoded, flatten_kpt_decoded, kpt_vis, priors, batch_data_samples
        )

        return results_list

    def decode_bbox(self, bbox_preds: Tensor, priors: Tensor, stride: Tensor) -> Tensor:
        """Decode bounding boxes."""
        # YOLOv12 uses center + width/height format
        x_center = priors[..., 0] + bbox_preds[..., 0] * stride
        y_center = priors[..., 1] + bbox_preds[..., 1] * stride
        w = torch.exp(bbox_preds[..., 2]) * stride
        h = torch.exp(bbox_preds[..., 3]) * stride

        x1 = x_center - w / 2
        y1 = y_center - h / 2
        x2 = x_center + w / 2
        y2 = y_center + h / 2

        bbox = torch.stack([x1, y1, x2, y2], dim=-1)
        return bbox

    def decode_kpt_reg(self, kpt_offsets: Tensor, priors: Tensor, stride: Tensor) -> Tensor:
        """Decode keypoint offsets."""
        kpt_offsets = kpt_offsets.reshape(-1, self.num_keypoints, 2)
        priors = priors.unsqueeze(1).repeat(1, self.num_keypoints, 1)
        stride = stride.unsqueeze(1).repeat(1, self.num_keypoints, 1)

        kpt_coords = priors[..., :2] + kpt_offsets * stride
        return kpt_coords

    def _get_targets(self, priors, cls_scores, objectness, bbox_decoded, kpt_decoded, kpt_vis, batch_data_samples):
        """Generate targets."""
        # This is a simplified version, will be updated with proper target assignment
        batch_size = len(batch_data_samples)
        num_priors = priors.size(0)

        pos_masks = torch.zeros((batch_size, num_priors), dtype=torch.bool, device=priors.device)
        cls_targets = torch.zeros((batch_size, num_priors, self.num_classes), dtype=torch.float32, device=priors.device)
        obj_targets = torch.zeros((batch_size, num_priors), dtype=torch.float32, device=priors.device)
        obj_weights = torch.ones((batch_size, num_priors), dtype=torch.float32, device=priors.device)
        bbox_targets = torch.zeros((batch_size, num_priors, 4), dtype=torch.float32, device=priors.device)
        bbox_aux_targets = torch.zeros((batch_size, num_priors, 4), dtype=torch.float32, device=priors.device)
        kpt_targets = torch.zeros((batch_size, num_priors, self.num_keypoints * 2), dtype=torch.float32, device=priors.device)
        kpt_aux_targets = torch.zeros((batch_size, num_priors, self.num_keypoints * 2), dtype=torch.float32, device=priors.device)
        vis_targets = torch.zeros((batch_size, num_priors, self.num_keypoints), dtype=torch.float32, device=priors.device)
        vis_weights = torch.ones((batch_size, num_priors, self.num_keypoints), dtype=torch.float32, device=priors.device)
        pos_areas = torch.zeros((batch_size, num_priors), dtype=torch.float32, device=priors.device)
        pos_priors = []
        group_indices = []
        num_fg_imgs = [0 for _ in range(batch_size)]

        return pos_masks, cls_targets, obj_targets, obj_weights, \
            bbox_targets, bbox_aux_targets, kpt_targets, kpt_aux_targets, \
            vis_targets, vis_weights, pos_areas, pos_priors, group_indices, \
            num_fg_imgs

    def _predict_by_feat(self, scores, bbox_decoded, kpt_decoded, kpt_vis, priors, batch_data_samples):
        """Predict by features."""
        # This is a simplified version, will be updated with proper post-processing
        batch_size = scores.size(0)
        results = []

        for i in range(batch_size):
            result = InstanceData()
            result.bboxes = bbox_decoded[i:i+1]
            result.keypoints = kpt_decoded[i:i+1]
            result.keypoint_scores = kpt_vis[i:i+1]
            result.scores = scores[i:i+1]
            results.append(result)

        return results