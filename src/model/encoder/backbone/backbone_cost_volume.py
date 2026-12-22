import torch
from einops import rearrange

from .unimatch.backbone import CNNEncoder
from .multiview_transformer import MultiViewFeatureTransformer
from .unimatch.utils import split_feature, merge_splits
from .unimatch.position import PositionEmbeddingSine

from ..costvolume.conversions import depth_to_relative_disparity
from ....geometry.epipolar_lines import get_depth
from dataclasses import dataclass
from typing import Literal
from .backbone import Backbone

@dataclass
class BackboneMVSCfg:
    name: Literal["cost_volume"]
    model: Literal["cost_volume"]
    d_out: int
    resnet_name: Literal["resnet", "resunet"]
    use_depth: bool = False

def feature_add_position_list(features_list, attn_splits, feature_channels):
    pos_enc = PositionEmbeddingSine(num_pos_feats=feature_channels // 2)

    if attn_splits > 1:
        features_splits = [
            split_feature(x, num_splits=attn_splits) for x in features_list
        ]

        position = pos_enc(features_splits[0])
        features_splits = [x + position for x in features_splits]

        out_features_list = [
            merge_splits(x, num_splits=attn_splits) for x in features_splits
        ]

    else:
        position = pos_enc(features_list[0])

        out_features_list = [x + position for x in features_list]

    return out_features_list

class BackboneMultiview(torch.nn.Module):

    def __init__(
        self,
        feature_channels=128,
        num_transformer_layers=6,
        ffn_dim_expansion=4,
        no_self_attn=False,
        no_cross_attn=False,
        num_head=1,
        no_split_still_shift=False,
        no_ffn=False,
        global_attn_fast=True,
        downscale_factor=8,
        use_epipolar_trans=False,
        limit=3,
    ):
        super(BackboneMultiview, self).__init__()
        self.feature_channels = feature_channels

        self.no_cross_attn = no_cross_attn

        self.use_epipolar_trans = use_epipolar_trans

        self.backbone = CNNEncoder(
            output_dim=feature_channels,
            num_output_scales=1 if downscale_factor == 8 else 0,
        )

        self.transformer = MultiViewFeatureTransformer(
            num_layers=num_transformer_layers,
            d_model=feature_channels,
            nhead=num_head,
            ffn_dim_expansion=ffn_dim_expansion,
            no_cross_attn=no_cross_attn,
            limit=limit,
        )

    def normalize_images(self, images):

        shape = [*[1]*(images.dim() - 3), 3, 1, 1]
        mean = torch.tensor([0.485, 0.456, 0.406]).reshape(
            *shape).to(images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).reshape(
            *shape).to(images.device)

        return (images - mean) / std

    def extract_feature(self, images):
        b, v = images.shape[:2]
        concat = rearrange(images, "b v c h w -> (b v) c h w")

        features = self.backbone(concat)
        if not isinstance(features, list):
            features = [features]

        features = features[::-1]

        features_list = [[] for _ in range(v)]
        for feature in features:
            feature = rearrange(feature, "(b v) c h w -> b v c h w", b=b, v=v)
            for idx in range(v):
                features_list[idx].append(feature[:, idx])

        return features_list

    def forward(
        self,
        images,
        attn_splits=2,
        return_cnn_features=False,
        epipolar_kwargs=None,
    ):

        features_list = self.extract_feature(
            self.normalize_images(images))

        cur_features_list = [x[0] for x in features_list]

        if return_cnn_features:
            cnn_features = torch.stack(cur_features_list, dim=1)

        if self.use_epipolar_trans:

            assert (
                epipolar_kwargs is not None
            ), "must provide camera params to apply epipolar transformer"
            assert len(cur_features_list) == 2, "only use 2 views input for Epipolar Transformer ablation"
            feature0, feature1 = cur_features_list
            epipolar_sampler = epipolar_kwargs["epipolar_sampler"]
            depth_encoding = epipolar_kwargs["depth_encoding"]

            features = torch.stack((feature0, feature1), dim=1)
            extrinsics = epipolar_kwargs["extrinsics"]
            intrinsics = epipolar_kwargs["intrinsics"]
            near = epipolar_kwargs["near"]
            far = epipolar_kwargs["far"]

            sampling = epipolar_sampler.forward(
                features, extrinsics, intrinsics, near, far
            )

            collect = epipolar_sampler.collect
            depths = get_depth(
                rearrange(sampling.origins, "b v r xyz -> b v () r () xyz"),
                rearrange(sampling.directions, "b v r xyz -> b v () r () xyz"),
                sampling.xy_sample,
                rearrange(collect(extrinsics), "b v ov i j -> b v ov () () i j"),
                rearrange(collect(intrinsics), "b v ov i j -> b v ov () () i j"),
            )

            depths = depths.maximum(near[..., None, None, None])
            depths = depths.minimum(far[..., None, None, None])
            depths = depth_to_relative_disparity(
                depths,
                rearrange(near, "b v -> b v () () ()"),
                rearrange(far, "b v -> b v () () ()"),
            )
            depths = depth_encoding(depths[..., None])
            target = sampling.features + depths
            source = features

            features = self.transformer((source, target), attn_type="epipolar")
        else:

            cur_features_list = feature_add_position_list(
                cur_features_list, attn_splits, self.feature_channels)

            cur_features_list = self.transformer(
                cur_features_list, attn_num_splits=attn_splits)

            features = torch.stack(cur_features_list, dim=1)

        if return_cnn_features:
            out_lists = [features, cnn_features]
        else:
            out_lists = [features, None]

        return out_lists
