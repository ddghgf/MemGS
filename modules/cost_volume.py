import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from modules.networks import MLP
from sr_utils.generic_utils import combine_dims, tensor_B_to_bM, tensor_bM_to_B
from sr_utils.geometry_utils import (BackprojectDepth, Project3D, get_camera_rays,
                                  pose_distance)

from src.model.encoder.attention.transformer import LocalFeatureTransformer

from einops import *

class CostVolumeManager(nn.Module):

    def __init__(
            self,
            matching_height,
            matching_width,
            num_depth_bins=64,
            matching_dim_size=None,
            num_source_views=None,
            log_plane=False,
        ):

        super().__init__()

        self.num_depth_bins = num_depth_bins
        self.matching_height = matching_height
        self.matching_width = matching_width
        self.log_plane = log_plane

        self.initialise_for_projection()

    def initialise_for_projection(self):

        linear_ramp = torch.linspace(0, 1,
                        self.num_depth_bins).view(1, self.num_depth_bins, 1, 1)
        self.register_buffer("linear_ramp_1d11", linear_ramp)

        self.backprojector = BackprojectDepth(height=self.matching_height,
                                                    width=self.matching_width)
        self.projector = Project3D()

    def get_mask(self, pix_coords_bk2hw):

        mask = torch.logical_and(
                    torch.logical_and(pix_coords_bk2hw[:, :, 0] > 2,
                        pix_coords_bk2hw[:, :, 0] < self.matching_width - 2),
                    torch.logical_and(pix_coords_bk2hw[:, :, 1] > 2,
                        pix_coords_bk2hw[:, :, 1] < self.matching_height - 2)
                )

        return mask

    def generate_depth_planes(self, batch_size: int,
                                min_depth: Tensor, max_depth: Tensor) -> Tensor:

        linear_ramp_bd11 = self.linear_ramp_1d11.expand(
                                                batch_size,
                                                self.num_depth_bins,
                                                1,
                                                1,
                                            )

        if self.log_plane:
            log_depth_planes_bd11 = (torch.log(min_depth) +
                                        torch.log(max_depth / min_depth)
                                            * linear_ramp_bd11)
            depth_planes_bd11 = torch.exp(log_depth_planes_bd11)

        else:
            min_depth_inverse, max_depth_inverse = 1 / min_depth, 1 / max_depth
            inverse_depth_planes_bd11 = (min_depth_inverse +
                                        (max_depth_inverse - min_depth_inverse)* linear_ramp_bd11)
            depth_planes_bd11 = 1 / inverse_depth_planes_bd11

        depth_planes_bdhw = depth_planes_bd11.expand(
                                    batch_size,
                                    self.num_depth_bins,
                                    self.matching_height,
                                    self.matching_width
                                )

        self.depth_planes_bdhw = depth_planes_bdhw
        return depth_planes_bdhw

    def warp_features(
                    self,
                    src_feats,
                    src_extrinsics,
                    src_Ks,
                    cur_invK,
                    depth_plane_b1hw,
                    batch_size,
                    num_src_frames,
                    num_feat_channels,
                    uv_scale,
                ):

        world_points_b4N = self.backprojector(depth_plane_b1hw, cur_invK)
        world_points_B4N = world_points_b4N.repeat_interleave(num_src_frames,
                                                                        dim=0)

        cam_points_B3N = self.projector(
                                    world_points_B4N,
                                    src_Ks.view(-1, 4, 4),
                                    src_extrinsics.view(-1, 4, 4)
                                )

        cam_points_B3hw = cam_points_B3N.view(-1, 3, self.matching_height,
                                                            self.matching_width)
        pix_coords_B2hw = cam_points_B3hw[:, :2]
        depths = cam_points_B3hw[:, 2:]

        uv_coords = 2 * pix_coords_B2hw.permute(0, 2, 3, 1) * uv_scale - 1

        src_feat_warped = F.grid_sample(
                                    input=src_feats.view(
                                        -1,
                                        num_feat_channels,
                                        self.matching_height,
                                        self.matching_width
                                    ),
                                    grid=uv_coords.type_as(src_feats),
                                    padding_mode='zeros',
                                    mode='bilinear',
                                    align_corners=False,
                                )

        src_feat_warped = src_feat_warped.view(
                                            batch_size,
                                            num_src_frames,
                                            num_feat_channels,
                                            self.matching_height,
                                            self.matching_width,
                                        )

        depths = depths.view(
                        batch_size,
                        num_src_frames,
                        self.matching_height,
                        self.matching_width,
                    )

        mask_b = depths > 0
        mask = mask_b.type_as(src_feat_warped)

        return world_points_B4N, depths, src_feat_warped, mask, uv_coords

    def build_cost_volume(
                        self,
                        cur_feats: Tensor,
                        src_feats: Tensor,
                        src_extrinsics: Tensor,
                        src_poses: Tensor,
                        src_Ks: Tensor,
                        cur_invK: Tensor,
                        min_depth: Tensor,
                        max_depth: Tensor,
                        depth_planes_bdhw: Tensor = None,
                        return_mask: bool = False,
                    ):

        del src_poses, return_mask

        batch_size, num_src_frames, num_feat_channels, _, _ = src_feats.shape

        uv_scale = torch.tensor(
                                [1 / self.matching_width,
                                1 / self.matching_height],
                                dtype=src_extrinsics.dtype,
                                device=src_extrinsics.device
                            ).view(1, 1, 1, 2)

        if depth_planes_bdhw is None:
            depth_planes_bdhw = self.generate_depth_planes(batch_size,
                                                        min_depth, max_depth)

        all_dps = []
        coords = []
        src_feats_warped = []
        dot_results = []

        for depth_id in range(self.num_depth_bins):

            depth_plane_b1hw = depth_planes_bdhw[:, depth_id].unsqueeze(1)
            _, _, src_feat_warped, mask, uv_coords = self.warp_features(
                                                        src_feats,
                                                        src_extrinsics,
                                                        src_Ks,
                                                        cur_invK,
                                                        depth_plane_b1hw,
                                                        batch_size,
                                                        num_src_frames,
                                                        num_feat_channels,
                                                        uv_scale,
                                                    )

            dot_product_bkhw = torch.cosine_similarity(
                                        src_feat_warped,
                                        cur_feats.unsqueeze(1),
                                        dim=2,
                                ) * mask
            dot_results.append(dot_product_bkhw)

            dot_product_b1hw = dot_product_bkhw.sum(dim=1, keepdim=True) / (torch.sum((dot_product_bkhw!=0), dim=1, keepdim=True)+1e-8)

            all_dps.append(dot_product_b1hw)
            coords.append(uv_coords)
            src_feats_warped.append(src_feat_warped)

        coords = torch.stack(coords, dim=1)[0]

        cost_volume = torch.cat(all_dps, dim=1)

        return cost_volume, depth_planes_bdhw, 0

    def indices_to_disparity(self, indices, depth_planes_bdhw):

        depth = torch.gather(depth_planes_bdhw, dim=1,
                                        index=indices.unsqueeze(1)).squeeze(1)
        return depth

    def forward(
            self,
            cur_feats,
            src_feats,
            src_extrinsics,
            src_poses,
            src_Ks,
            cur_invK,
            min_depth,
            max_depth,
            depth_planes_bdhw=None,
            return_mask=False,
        ):

        cost_volume, depth_planes_bdhw, overall_mask_bhw = \
                        self.build_cost_volume(
                                        cur_feats=cur_feats,
                                        src_feats=src_feats,
                                        src_extrinsics=src_extrinsics,
                                        src_Ks=src_Ks,
                                        cur_invK=cur_invK,
                                        src_poses=src_poses,
                                        min_depth=min_depth,
                                        max_depth=max_depth,
                                        depth_planes_bdhw=depth_planes_bdhw,
                                        return_mask = return_mask,
                                    )

        return cost_volume

class ViewTokenNetwork(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_parameter('view_token', nn.Parameter(torch.randn([1,dim])))

    def forward(self, x):
        return torch.ones([len(x), 1]).type_as(x) * self.view_token

class AttentionVolumeManager(CostVolumeManager):

    def __init__(
            self,
            matching_height,
            matching_width,
            num_depth_bins=64,
            matching_dim_size=None,
            num_source_views=None,
        ):

        super().__init__(matching_height, matching_width, num_depth_bins)

        self.num_depth_bins = num_depth_bins
        self.matching_height = matching_height
        self.matching_width = matching_width

        self.initialise_for_projection()

        self.transformer = LocalFeatureTransformer(d_model=16, nhead=4, layer_names=['self'], attention='linear')

        self.mlp = MLP(channel_list=[1+16,64,64,1], disable_final_activation=True)

    def build_cost_volume(
                        self,
                        cur_feats: Tensor,
                        src_feats: Tensor,
                        src_extrinsics: Tensor,
                        src_poses: Tensor,
                        src_Ks: Tensor,
                        cur_invK: Tensor,
                        min_depth: Tensor,
                        max_depth: Tensor,
                        depth_planes_bdhw: Tensor = None,
                        return_mask: bool = False
                    ):

        del src_poses, return_mask

        batch_size, num_src_frames, num_feat_channels, _, _ = src_feats.shape

        uv_scale = torch.tensor(
                                [1 / self.matching_width,
                                1 / self.matching_height],
                                dtype=src_extrinsics.dtype,
                                device=src_extrinsics.device
                            ).view(1, 1, 1, 2)

        if depth_planes_bdhw is None:
            depth_planes_bdhw = self.generate_depth_planes(batch_size,
                                                        min_depth, max_depth)

        all_dps = []
        coords = []
        src_feats_warped = []
        dot_results = []

        for depth_id in range(self.num_depth_bins):

            depth_plane_b1hw = depth_planes_bdhw[:, depth_id].unsqueeze(1)
            _, _, src_feat_warped, mask, uv_coords = self.warp_features(
                                                        src_feats,
                                                        src_extrinsics,
                                                        src_Ks,
                                                        cur_invK,
                                                        depth_plane_b1hw,
                                                        batch_size,
                                                        num_src_frames,
                                                        num_feat_channels,
                                                        uv_scale,
                                                    )

            dot_product_bkhw = torch.cosine_similarity(
                                        src_feat_warped,
                                        cur_feats.unsqueeze(1),
                                        dim=2,
                                ) * mask
            dot_results.append(dot_product_bkhw)

            dot_product_b1hw = dot_product_bkhw.sum(dim=1, keepdim=True) / (torch.sum((dot_product_bkhw!=0), dim=1, keepdim=True)+1e-8)

            x = torch.cat([cur_feats.unsqueeze(1), src_feat_warped], axis=1)
            B, V, C, H, W = x.shape
            x = rearrange(x, "B V C H W -> (B H W) V C")
            x = self.transformer(x)
            x1 = rearrange(x, "(B H W) V C -> B V C H W", B=B, H=H, W=W)
            x = x1[:,0]

            dot_product_b1hw = rearrange(torch.cat([dot_product_b1hw, x], axis=1), "B C H W -> B H W C")

            dot_product_b1hw = self.mlp(dot_product_b1hw)
            dot_product_b1hw = rearrange(dot_product_b1hw, "B H W C -> B C H W")

            all_dps.append(dot_product_b1hw)
            coords.append(uv_coords)
            src_feats_warped.append(src_feat_warped)

        cost_volume = torch.cat(all_dps, dim=1)

        return cost_volume, depth_planes_bdhw, 0

class AVGFeatureVolumeManager(CostVolumeManager):

    def __init__(self,
                matching_height,
                matching_width,
                num_depth_bins=64,
                mlp_channels=[202,32,32,1],
                matching_dim_size = 16,
                num_source_views = 7,
                log_plane = False,):

        print('+'*20+'log_cv:', log_plane)
        super().__init__(matching_height, matching_width, num_depth_bins, log_plane=log_plane)

        num_visual_channels = matching_dim_size

        mlp_channels[0] = num_visual_channels + 1

        self.mlp = MLP(channel_list=mlp_channels, disable_final_activation=True)

        print(f"".center(80, "#"))
        print(f" Using FeatureVolumeManager ".center(80, "#"))
        print(f" Number of source views: ".ljust(30, " ") +
                f"{num_source_views}  ")
        print(f" Using all metadata.  ")
        print(f" Number of channels: ".ljust(30, " ") + f"{mlp_channels}  ")
        print(f"".center(80, "#"))
        print("")

    def build_cost_volume(self,
                        cur_feats: Tensor,
                        src_feats: Tensor,
                        src_extrinsics: Tensor,
                        src_poses: Tensor,
                        src_Ks: Tensor,
                        cur_invK: Tensor,
                        min_depth: Tensor,
                        max_depth: Tensor,
                        depth_planes_bdhw: Tensor = None,
                        return_mask: bool = False,
                    ):

        (batch_size, num_src_frames, num_feat_channels,
                            src_feat_height, src_feat_width) = src_feats.shape

        uv_scale = torch.tensor(
                        [1 / self.matching_width, 1 / self.matching_height],
                        dtype=src_extrinsics.dtype,
                        device=src_extrinsics.device,
                    ).view(1, 1, 1, 2)

        if depth_planes_bdhw is None:
            depth_planes_bdhw = self.generate_depth_planes(batch_size,
                                                        min_depth, max_depth)

        frame_pose_dist_B, r_measure_B, t_measure_B = pose_distance(
                                                tensor_bM_to_B(src_poses)
                                            )

        frame_pose_dist_bkhw = tensor_B_to_bM(
                                    frame_pose_dist_B,
                                    batch_size=batch_size,
                                    num_views=num_src_frames,
                                )[:,:,None,None].expand(
                                                        batch_size,
                                                        num_src_frames,
                                                        src_feat_height,
                                                        src_feat_width,
                                                    )

        r_measure_bkhw = tensor_B_to_bM(
                                r_measure_B,
                                batch_size=batch_size,
                                num_views=num_src_frames
                            )[:,:,None,None].expand(frame_pose_dist_bkhw.shape)

        t_measure_bkhw = tensor_B_to_bM(
                                t_measure_B,
                                batch_size=batch_size,
                                num_views=num_src_frames,
                            )[:,:,None,None].expand(frame_pose_dist_bkhw.shape)

        overall_mask_bhw = None
        if return_mask:
            overall_mask_bhw = torch.zeros(
                        (batch_size, self.matching_height, self.matching_width),
                        device=src_feats.device,
                        dtype=torch.bool,
                    )

        all_dps = []

        for depth_id in range(self.num_depth_bins):

            depth_plane_b1hw = depth_planes_bdhw[:, depth_id].unsqueeze(1)

            world_points_b4N = self.backprojector(depth_plane_b1hw, cur_invK)
            world_points_B4N = world_points_b4N.repeat_interleave(
                                                        num_src_frames, dim=0)

            cam_points_B3N = self.projector(
                                        world_points_B4N,
                                        src_Ks.view(-1, 4, 4),
                                        src_extrinsics.view(-1, 4, 4)
                                    )

            cam_points_B3hw = cam_points_B3N.view(
                                            -1,
                                            3,
                                            self.matching_height,
                                            self.matching_width,
                                        )

            pix_coords_B2hw = cam_points_B3hw[:, :2]
            depths = cam_points_B3hw[:, 2:]

            uv_coords = 2 * pix_coords_B2hw.permute(0, 2, 3, 1) * uv_scale - 1

            src_feat_warped = F.grid_sample(
                                            input=src_feats.view(
                                                        -1,
                                                        num_feat_channels,
                                                        self.matching_height,
                                                        self.matching_width
                                                    ),
                                            grid=uv_coords.type_as(src_feats),
                                            padding_mode='zeros',
                                            mode='bilinear',
                                            align_corners=False,
                                        )

            src_feat_warped = src_feat_warped.view(
                                                batch_size,
                                                num_src_frames,
                                                num_feat_channels,
                                                self.matching_height,
                                                self.matching_width,
                                            )

            depths = depths.view(
                            batch_size,
                            num_src_frames,
                            self.matching_height,
                            self.matching_width,
                        )

            mask_b = depths > 0
            mask = mask_b.type_as(src_feat_warped)

            if return_mask:

                depth_mask = torch.any(mask_b, dim=1)
                pix_coords_bk2hw = pix_coords_B2hw.view(
                                                    batch_size,
                                                    num_src_frames,
                                                    2,
                                                    self.matching_height,
                                                    self.matching_width,
                                                )
                bounds_mask = torch.any(self.get_mask(pix_coords_bk2hw), dim=1)
                overall_mask_bhw = torch.logical_and(depth_mask, bounds_mask)

            dot_product_bkhw = torch.sum(
                                        src_feat_warped *
                                            cur_feats.unsqueeze(1),
                                        dim=2,
                                    ) * mask

            dot_product_b1hw = dot_product_bkhw.sum(dim=1, keepdim=True) / (torch.sum((dot_product_bkhw!=0), dim=1, keepdim=True)+1e-8)

            combined_visual_features_bchw = (src_feat_warped * (dot_product_bkhw!=0).unsqueeze(2)).sum(dim=1) \
                                            / (torch.sum((dot_product_bkhw!=0), dim=1, keepdim=True)+1e-8)

            mlp_input_features_bchw = torch.cat(
                                        [
                                            combined_visual_features_bchw,
                                            dot_product_b1hw,
                                        ],
                                        dim=1,
                                    )

            mlp_input_features_bhwc = mlp_input_features_bchw.permute(0,2,3,1)

            feature_b1hw = self.mlp(
                                mlp_input_features_bhwc
                            ).squeeze(-1).unsqueeze(1)

            all_dps.append(feature_b1hw)

        feature_volume = torch.cat(all_dps, dim=1)

        return feature_volume, depth_planes_bdhw, overall_mask_bhw

    def to_fast(self) -> 'FastFeatureVolumeManager':
        manager = FastFeatureVolumeManager(
            self.matching_height,
            self.matching_width,
            num_depth_bins=self.num_depth_bins,
        )
        manager.mlp = self.mlp
        return manager

class FeatureVolumeManager(CostVolumeManager):

    def __init__(self,
                matching_height,
                matching_width,
                num_depth_bins=64,
                mlp_channels=[202,128,128,1],
                matching_dim_size = 16,
                num_source_views = 7,
                log_plane = False,):

        super().__init__(matching_height, matching_width, num_depth_bins)

        num_visual_channels = matching_dim_size * (1 + num_source_views)
        num_depth_channels = 1 + num_source_views
        num_ray_channels = 3 * (1 + num_source_views)
        num_ray_angle_channels = num_source_views
        num_mask_channels = num_source_views
        num_num_dot_channels = num_source_views
        num_pose_penalty_channels = 3 * (num_source_views)

        mlp_channels[0] = (num_visual_channels
                        + num_depth_channels
                        + num_ray_channels
                        + num_ray_angle_channels
                        + num_mask_channels
                        + num_num_dot_channels
                        + num_pose_penalty_channels)

        self.mlp = MLP(channel_list=mlp_channels, disable_final_activation=True)

        print(f"".center(80, "#"))
        print(f" Using FeatureVolumeManager ".center(80, "#"))
        print(f" Number of source views: ".ljust(30, " ") +
                f"{num_source_views}  ")
        print(f" Using all metadata.  ")
        print(f" Number of channels: ".ljust(30, " ") + f"{mlp_channels}  ")
        print(f"".center(80, "#"))
        print("")

    def build_cost_volume(self,
                        cur_feats: Tensor,
                        src_feats: Tensor,
                        src_extrinsics: Tensor,
                        src_poses: Tensor,
                        src_Ks: Tensor,
                        cur_invK: Tensor,
                        min_depth: Tensor,
                        max_depth: Tensor,
                        depth_planes_bdhw: Tensor = None,
                        return_mask: bool = False,
                    ):

        (batch_size, num_src_frames, num_feat_channels,
                            src_feat_height, src_feat_width) = src_feats.shape

        uv_scale = torch.tensor(
                        [1 / self.matching_width, 1 / self.matching_height],
                        dtype=src_extrinsics.dtype,
                        device=src_extrinsics.device,
                    ).view(1, 1, 1, 2)

        if depth_planes_bdhw is None:
            depth_planes_bdhw = self.generate_depth_planes(batch_size,
                                                        min_depth, max_depth)

        frame_pose_dist_B, r_measure_B, t_measure_B = pose_distance(
                                                tensor_bM_to_B(src_poses)
                                            )

        frame_pose_dist_bkhw = tensor_B_to_bM(
                                    frame_pose_dist_B,
                                    batch_size=batch_size,
                                    num_views=num_src_frames,
                                )[:,:,None,None].expand(
                                                        batch_size,
                                                        num_src_frames,
                                                        src_feat_height,
                                                        src_feat_width,
                                                    )

        r_measure_bkhw = tensor_B_to_bM(
                                r_measure_B,
                                batch_size=batch_size,
                                num_views=num_src_frames
                            )[:,:,None,None].expand(frame_pose_dist_bkhw.shape)

        t_measure_bkhw = tensor_B_to_bM(
                                t_measure_B,
                                batch_size=batch_size,
                                num_views=num_src_frames,
                            )[:,:,None,None].expand(frame_pose_dist_bkhw.shape)

        overall_mask_bhw = None
        if return_mask:
            overall_mask_bhw = torch.zeros(
                        (batch_size, self.matching_height, self.matching_width),
                        device=src_feats.device,
                        dtype=torch.bool,
                    )

        all_dps = []

        for depth_id in range(self.num_depth_bins):

            depth_plane_b1hw = depth_planes_bdhw[:, depth_id].unsqueeze(1)

            world_points_b4N = self.backprojector(depth_plane_b1hw, cur_invK)
            world_points_B4N = world_points_b4N.repeat_interleave(
                                                        num_src_frames, dim=0)

            cam_points_B3N = self.projector(
                                        world_points_B4N,
                                        src_Ks.view(-1, 4, 4),
                                        src_extrinsics.view(-1, 4, 4)
                                    )

            cam_points_B3hw = cam_points_B3N.view(
                                            -1,
                                            3,
                                            self.matching_height,
                                            self.matching_width,
                                        )

            pix_coords_B2hw = cam_points_B3hw[:, :2]
            depths = cam_points_B3hw[:, 2:]

            uv_coords = 2 * pix_coords_B2hw.permute(0, 2, 3, 1) * uv_scale - 1

            src_feat_warped = F.grid_sample(
                                            input=src_feats.view(
                                                        -1,
                                                        num_feat_channels,
                                                        self.matching_height,
                                                        self.matching_width
                                                    ),
                                            grid=uv_coords.type_as(src_feats),
                                            padding_mode='zeros',
                                            mode='bilinear',
                                            align_corners=False,
                                        )

            src_feat_warped = src_feat_warped.view(
                                                batch_size,
                                                num_src_frames,
                                                num_feat_channels,
                                                self.matching_height,
                                                self.matching_width,
                                            )

            depths = depths.view(
                            batch_size,
                            num_src_frames,
                            self.matching_height,
                            self.matching_width,
                        )

            mask_b = depths > 0
            mask = mask_b.type_as(src_feat_warped)

            if return_mask:

                depth_mask = torch.any(mask_b, dim=1)
                pix_coords_bk2hw = pix_coords_B2hw.view(
                                                    batch_size,
                                                    num_src_frames,
                                                    2,
                                                    self.matching_height,
                                                    self.matching_width,
                                                )
                bounds_mask = torch.any(self.get_mask(pix_coords_bk2hw), dim=1)
                overall_mask_bhw = torch.logical_and(depth_mask, bounds_mask)

            cur_points_rays_B3hw = F.normalize(
                                            world_points_B4N[:,:3,:],
                                            dim=1
                                        ).view(-1,
                                                3,
                                                self.matching_height,
                                                self.matching_width,
                                            )

            cur_points_rays_bk3hw = tensor_B_to_bM(cur_points_rays_B3hw,
                                batch_size=batch_size, num_views=num_src_frames)

            src_poses_B44 = tensor_bM_to_B(src_poses)
            src_points_rays_B3hw = get_camera_rays(
                                                src_poses_B44,
                                                world_points_B4N[:,:3,:],
                                                in_camera_frame=False
                                            ).view(-1,
                                                    3,
                                                    self.matching_height,
                                                    self.matching_width,
                                                )

            src_points_rays_bk3hw = tensor_B_to_bM(
                                                src_points_rays_B3hw,
                                                batch_size=batch_size,
                                                num_views=num_src_frames,
                                            )

            all_rays_bchw = combine_dims(
                        torch.cat(
                                [cur_points_rays_bk3hw[:,0,:,:,:][:,None,:,:,:],
                                    src_points_rays_bk3hw],
                                dim=1,
                        ),
                        1,
                        3,
                    )

            ray_angle_bkhw = F.cosine_similarity(
                                            cur_points_rays_bk3hw,
                                            src_points_rays_bk3hw,
                                            dim=2,
                                            eps=1e-5
                                        )

            dot_product_bkhw = torch.sum(
                                        src_feat_warped *
                                            cur_feats.unsqueeze(1),
                                        dim=2,
                                    ) * mask

            combined_visual_features_bchw = combine_dims(
                                        torch.cat(
                                            [src_feat_warped,
                                                cur_feats.unsqueeze(1)],
                                            dim=1,
                                        ),
                                        1,
                                        3,
                                    )

            mlp_input_features_bchw = torch.cat(
                                        [
                                            combined_visual_features_bchw,
                                            mask,
                                            depths,
                                            depth_plane_b1hw,
                                            dot_product_bkhw,
                                            ray_angle_bkhw,
                                            all_rays_bchw,
                                            frame_pose_dist_bkhw,
                                            r_measure_bkhw,
                                            t_measure_bkhw
                                        ],
                                        dim=1,
                                    )

            mlp_input_features_bhwc = mlp_input_features_bchw.permute(0,2,3,1)

            feature_b1hw = self.mlp(
                                mlp_input_features_bhwc
                            ).squeeze(-1).unsqueeze(1)

            all_dps.append(feature_b1hw)

        feature_volume = torch.cat(all_dps, dim=1)

        return feature_volume, depth_planes_bdhw, overall_mask_bhw

    def to_fast(self) -> 'FastFeatureVolumeManager':
        manager = FastFeatureVolumeManager(
            self.matching_height,
            self.matching_width,
            num_depth_bins=self.num_depth_bins,
        )
        manager.mlp = self.mlp
        return manager

class FastFeatureVolumeManager(FeatureVolumeManager):

    def __init__(self,
                matching_height,
                matching_width,
                num_depth_bins=64,
                mlp_channels=[202,128,128,1],
                matching_dim_size = 16,
                num_source_views = 7):

        super().__init__(matching_height, matching_width, num_depth_bins)

        num_visual_channels = matching_dim_size * (1 + num_source_views)
        num_depth_channels = 1 + num_source_views
        num_ray_channels = 3 * (1 + num_source_views)
        num_ray_angle_channels = num_source_views
        num_mask_channels = num_source_views
        num_num_dot_channels = num_source_views
        num_pose_penalty_channels = 3 * (num_source_views)

        mlp_channels[0] = (num_visual_channels
                        + num_depth_channels
                        + num_ray_channels
                        + num_ray_angle_channels
                        + num_mask_channels
                        + num_num_dot_channels
                        + num_pose_penalty_channels)

        self.mlp = MLP(channel_list=mlp_channels, disable_final_activation=True)

        print(f"".center(80, "#"))
        print(f" Using FastFeatureVolumeManager ".center(80, "#"))
        print(f" Number of source views: ".ljust(30, " ") +
                f"{num_source_views}  ")
        print(f" Using all metadata.  ")
        print(f" Number of channels: ".ljust(30, " ") + f"{mlp_channels}  ")
        print(f"".center(80, "#"))
        print("")

    def warp_features(
                    self,
                    src_feats,
                    src_extrinsics,
                    src_Ks,
                    cur_invK,
                    depth_plane_bdhw,
                    batch_size,
                    num_src_frames,
                    num_feat_channels,
                    uv_scale
                ):

        num_depth_planes = depth_plane_bdhw.shape[1]
        depth_plane_B1hw = einops.rearrange(depth_plane_bdhw, 'b d h w -> (b d) 1 h w')

        world_points_B4N = self.backprojector(
                                depth_plane_B1hw,
                                einops.repeat(cur_invK, 'b i j -> (b d) i j',
                                d=num_depth_planes),
                            )

        world_points_B4N = einops.repeat(
                                    world_points_B4N,
                                    '(b d) i N -> (b k d) i N',
                                    k=num_src_frames,
                                    d=num_depth_planes,
                                )

        cam_points_B3N = self.projector(
                                    world_points_B4N,
                                    einops.repeat(
                                                src_Ks,
                                                'b k i j -> (b k d) i j',
                                                k=num_src_frames,
                                                d=num_depth_planes,
                                            ),
                                    einops.repeat(
                                                src_extrinsics,
                                                'b k i j -> (b k d) i j',
                                                k=num_src_frames,
                                                d=num_depth_planes,
                                            ),
                                )

        cam_points_B3hw = einops.rearrange(
                                        cam_points_B3N,
                                        'B i (h w) -> B i h w',
                                        h=self.matching_height,
                                        w=self.matching_width,
                                    )
        pix_coords_B2hw = cam_points_B3hw[:, :2]
        pix_coords_bkd2hw = einops.rearrange(
                                        pix_coords_B2hw,
                                        '(b k d) i h w -> b k d i h w',
                                        k=num_src_frames,
                                        d=num_depth_planes,
                                        b=batch_size,
                                        i=2,
                                    )
        depths_B1hw = cam_points_B3hw[:, 2:]

        uv_coords = 2 * einops.rearrange(
                                pix_coords_B2hw,
                                'B i h w -> B h w i'
                            ) * uv_scale - 1

        src_feats_Bchw = einops.repeat(
                                src_feats,
                                'b k f h w -> (b k d) f h w',
                                d=num_depth_planes,
                            )

        src_feat_warped_Bfhw = F.grid_sample(
                                        input=src_feats_Bchw,
                                        grid=uv_coords.type_as(src_feats_Bchw),
                                        padding_mode='zeros',
                                        mode='bilinear',
                                        align_corners=False,
                                    )

        src_feat_warped_bkdfhw = einops.rearrange(
                                            src_feat_warped_Bfhw,
                                            '(b k d) f h w -> b k d f h w',
                                            b=batch_size,
                                            k=num_src_frames,
                                            d=num_depth_planes,
                                            f=num_feat_channels,
                                            h=self.matching_height,
                                            w=self.matching_width,
                                        )

        depths_bkdhw = einops.rearrange(
                                    depths_B1hw,
                                    '(b k d) i h w -> b k (d i) h w',
                                    b=batch_size,
                                    k=num_src_frames,
                                    d=num_depth_planes,
                                    i=1,
                                )

        mask_b = depths_bkdhw > 0
        mask_bkdhw = mask_b.type_as(src_feat_warped_bkdfhw)

        world_points_bkd4hw = einops.rearrange(
                                        world_points_B4N,
                                        '(b k d) i (h w) -> b k d i h w',
                                        b=batch_size,
                                        k=num_src_frames,
                                        d=num_depth_planes,
                                        h=self.matching_height,
                                        w=self.matching_width,
                                    )

        return world_points_bkd4hw, depths_bkdhw, src_feat_warped_bkdfhw, mask_bkdhw, pix_coords_bkd2hw

    def build_cost_volume(
                    self,
                    cur_feats: Tensor,
                    src_feats: Tensor,
                    src_extrinsics: Tensor,
                    src_poses: Tensor,
                    src_Ks: Tensor,
                    cur_invK: Tensor,
                    min_depth: Tensor,
                    max_depth: Tensor,
                    depth_planes_bdhw: Tensor = None,
                    return_mask: bool = False,
                ):

        batch_size, num_src_frames, num_feat_channels, src_feat_height, src_feat_width = src_feats.shape

        uv_scale = torch.tensor(
                            [1 / self.matching_width, 1 / self.matching_height],
                            dtype=src_extrinsics.dtype,
                            device=src_extrinsics.device,
                        ).view(1, 1, 1, 2)

        if depth_planes_bdhw is None:
            depth_planes_bdhw = self.generate_depth_planes(batch_size,
                                                        min_depth, max_depth)

        num_depth_planes = depth_planes_bdhw.shape[1]

        frame_penalty_B, r_measure_B, t_measure_B = pose_distance(
                                                tensor_bM_to_B(src_poses)
                                            )

        frame_penalty_bkdhw = einops.repeat(
                                    frame_penalty_B,
                                    '(b k) -> b k d h w',
                                    b=batch_size,
                                    k=num_src_frames,
                                    d=num_depth_planes,
                                    h=src_feat_height,
                                    w=src_feat_width,
                                )
        r_measure_bkdhw = einops.repeat(
                                    r_measure_B,
                                    '(b k) -> b k d h w',
                                    b=batch_size,
                                    k=num_src_frames,
                                    d=num_depth_planes,
                                    h=src_feat_height,
                                    w=src_feat_width,
                                )
        t_measure_bkdhw = einops.repeat(
                                    t_measure_B,
                                    '(b k) -> b k d h w',
                                    b=batch_size,
                                    k=num_src_frames,
                                    d=num_depth_planes,
                                    h=src_feat_height,
                                    w=src_feat_width,
                                )

        world_points_bkd4hw, depths_bkdhw, src_feat_warped_bkdchw, mask_bkdhw, pix_coords_bkd2hw = self.warp_features(
            src_feats,
            src_extrinsics,
            src_Ks,
            cur_invK,
            depth_planes_bdhw,
            batch_size,
            num_src_frames,
            num_feat_channels,
            uv_scale
        )

        overall_mask_bhw = None
        if return_mask:
            depth_mask = torch.any(mask_bkdhw[:, :, -1], dim=1)
            bounds_mask = torch.any(self.get_mask(pix_coords_bkd2hw[:, :, -1]), dim=1)
            overall_mask_bhw = torch.logical_and(depth_mask, bounds_mask)

        combined_visual_features_bdchw = torch.cat(
            [
                einops.rearrange(
                    src_feat_warped_bkdchw,
                    'b k d c h w -> b d (k c) h w',
                ),
                einops.repeat(
                    cur_feats,
                    'b c h w -> b d c h w',
                    d=num_depth_planes,
                ),
            ],
            dim=2,
        )

        cur_points_rays_bkd3hw = F.normalize(world_points_bkd4hw[:, :, :, :3], dim=3)

        src_points_rays_bkd3hw = F.normalize(
            world_points_bkd4hw[:, :, :, :3] -
                einops.repeat(
                            src_poses[:, :, :3, 3],
                            'b k i -> b k d i h w',
                            d=num_depth_planes,
                            h=self.matching_height,
                            w=self.matching_width, i=3
                        ),
            dim=3,
        )

        all_rays_bdchw = einops.rearrange(
                torch.cat(
                    [cur_points_rays_bkd3hw[:, 0:1], src_points_rays_bkd3hw],
                    dim=1,
                ),
                'b k d i h w -> b d (k i) h w',
            )

        ray_angle_bkdhw = F.cosine_similarity(cur_points_rays_bkd3hw,
                                        src_points_rays_bkd3hw, dim=3, eps=1e-5)

        dot_product_bkdhw = torch.einsum('bkdchw,bchw->bkdhw',
                                src_feat_warped_bkdchw, cur_feats) * mask_bkdhw

        mlp_input_features_Bhwc = einops.rearrange(
                        torch.cat(
                            [
                                combined_visual_features_bdchw.transpose(1, 2),
                                mask_bkdhw,
                                depths_bkdhw,
                                depth_planes_bdhw.unsqueeze(1),
                                dot_product_bkdhw,
                                ray_angle_bkdhw,
                                all_rays_bdchw.transpose(1, 2),
                                frame_penalty_bkdhw,
                                r_measure_bkdhw,
                                t_measure_bkdhw
                            ],
                            dim=1
                        ),
                        'b c d h w -> (b d) h w c',
                    )

        feature_volume_bdhw = einops.rearrange(
                                        self.mlp(mlp_input_features_Bhwc),
                                        '(b d) h w i -> b (d i) h w',
                                        b=batch_size,
                                        d=num_depth_planes,
                                        i=1,
                                    )

        return feature_volume_bdhw, depth_planes_bdhw, overall_mask_bhw
