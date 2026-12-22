from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss
import torch.nn as nn
import torch

from .losses import MSGradientLoss, MVDepthLoss, NormalsLoss, ScaleInvariantLoss
import torch.nn.functional as F

from PIL import Image, ImageFont, ImageDraw
import numpy as np
import matplotlib as mpl
import matplotlib.cm as cm
import mmcv
import os

from .utils.geometry_utils import NormalGenerator

def convert_array_to_pil(depth_map):

    mask = depth_map!=0
    disp_map = 1/depth_map
    vmax = np.percentile(disp_map[mask], 95)
    vmin = np.percentile(disp_map[mask], 5)
    normalizer = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    mapper = cm.ScalarMappable(norm=normalizer, cmap='magma')
    mask_ = np.repeat(np.expand_dims(mask,-1), 3, -1)
    colormapped_im = (mapper.to_rgba(disp_map)[:, :, :3] * 255).astype(np.uint8)
    colormapped_im[~mask_] = 255
    min_depth, max_depth = depth_map[mask].min(), depth_map[mask].max()
    image = Image.fromarray(colormapped_im)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 40)
    draw.text((20,20), '[%.2f, %.2f]'%(min_depth, max_depth), (255,255,255), font=font)
    colormapped_im = image

    return colormapped_im

@dataclass
class LossDSCfg:
    weight: float
    grad: bool = False
    mvd: bool = False
    ms: bool = False
    use_confidence: bool = False
    alpha: float = 0.2

@dataclass
class LossDSCfgWrapper:
    ds: LossDSCfg

class LossDS(Loss[LossDSCfg, LossDSCfgWrapper]):

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        encoder_results: dict,
        global_step: int,
        dr_prediction: DecoderOutput | None = None,
    ) -> Float[Tensor, ""]:

        depth_loss = 0

        s = 0
        depth_pred = encoder_results[f'depth_num0_s{s}_b1hw']
        depth_gt = encoder_results[f'depth_num0_s{s}_raw_b1hw']
        mask = (depth_gt > 1e-3) * (depth_gt < 10)

        if not self.cfg.use_confidence:
            now_loss = nn.L1Loss(reduction='none')(torch.log(depth_pred[mask]+1e-8), torch.log(depth_gt[mask]))
        else:
            now_loss = nn.L1Loss(reduction='none')(torch.log(depth_pred[mask]+1e-8), torch.log(depth_gt[mask]))
            confidence = (1 + torch.exp(encoder_results[f'weight_num0_s{s}_b1hw'][mask])).clip(1, 100)

            now_loss = now_loss * confidence - self.cfg.alpha * torch.log(confidence)

        depth_loss += now_loss.mean() * self.cfg.weight

        if self.cfg.grad:
            depth_loss += MSGradientLoss()(encoder_results[f'depth_num0_s-1_raw_b1hw'],
                                        encoder_results[f'depth_num0_s-1_b1hw']) * self.cfg.weight

        if self.cfg.mvd:
            mv_depth_loss = MVDepthLoss(
                                batch['context']['image_shape'][0] // 2,
                                batch['context']['image_shape'][1] // 2,
                            )
            depth_loss += mv_depth_loss(
                            depth_pred_b1hw=depth_pred,
                            cur_depth_b1hw=depth_gt,
                            src_depth_bk1hw=src_data["depth_b1hw"],
                            cur_invK_b44=encoder_results['cur_invK'],
                            src_K_bk44=encoder_results['src_K'],
                            cur_world_T_cam_b44=encoder_results['cur_wtc'],
                            src_cam_T_world_bk44=encoder_results['src_ctw'],
                        ) * self.cfg.weight

        return depth_loss
