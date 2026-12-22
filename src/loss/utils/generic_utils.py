import logging
import os
import pickle
from pathlib import Path

import kornia
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch import nn
import numpy as np

logger = logging.getLogger(__name__)

def copy_code_state(path):

    Path(os.path.join(path)).mkdir(parents=True, exist_ok=True)

    if os.path.exists("./.gitignore"):

        rsync_command = (
            f"rsync -art --exclude-from='./.gitignore' --exclude '.git' . {path}"
        )
    else:
        print("WARNING: no .gitignore found so can't use that to exlcude large "
            "files when making a back up of files in copy_code_state.")
        rsync_command = (
            f"rsync -art --exclude '.git' . {path}"
        )
    os.system(rsync_command)

def readlines(filepath):

    with open(filepath, 'r') as f:
        lines = f.read().splitlines()
    return lines

def normalize_depth_single(depth_11hw, mask_11hw, robust=False):

    if mask_11hw is not None:
        valid_depth_vals_N = depth_11hw.masked_select(mask_11hw)
    else:
        valid_depth_vals_N = torch.flatten(depth_11hw)

    num_valid_pix = valid_depth_vals_N.nelement()
    num_percentile_pix = num_valid_pix // 10

    if num_valid_pix == 0:
        return depth_11hw

    sorted_depth_vals_N = torch.sort(valid_depth_vals_N)[0]
    depth_flat_N = sorted_depth_vals_N[num_percentile_pix:-num_percentile_pix]

    if depth_flat_N.nelement() == 0:
        depth_flat_N = valid_depth_vals_N

    if robust:
        depth_shift = depth_flat_N.median()
        depth_scale = torch.mean(torch.abs(depth_flat_N - depth_shift))
    else:
        depth_shift = depth_flat_N.mean()
        depth_scale = depth_flat_N.std()

    depth_norm = (depth_11hw - depth_shift) / depth_scale

    return depth_norm

def normalize_depth(depth_b1hw: torch.Tensor,
                mask_b1hw: torch.Tensor = None,
                robust: bool = False):

    depths_11hw = torch.split(depth_b1hw, 1, 0)
    masks_11hw = ([None] * len(depths_11hw) if mask_b1hw is None
                                            else torch.split(mask_b1hw, 1, 0))

    depths_norm_11hw = [normalize_depth_single(d, m, robust)
                                    for d, m in zip(depths_11hw, masks_11hw)]

    return torch.cat(depths_norm_11hw, dim=0)

def pyrdown(input_tensor: torch.Tensor, num_scales: int = 4):

    output = [input_tensor]
    for _ in range(num_scales - 1):
        down = kornia.filters.blur_pool2d(output[-1], 3)
        output.append(down)
    return output

def upsample(x):

    return nn.functional.interpolate(
                                x,
                                scale_factor=2,
                                mode="bilinear",
                                align_corners=False,
                            )

def batched_trace(mat_bNN):
    return mat_bNN.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1)

def tensor_B_to_bM(tensor_BS, batch_size, num_views):

    tensor_bMS = tensor_BS.view([batch_size, num_views] + list(tensor_BS.shape[1:]))

    return tensor_bMS

def tensor_bM_to_B(tensor_bMS):

    num_views = tensor_bMS.shape[1]
    num_batches = tensor_bMS.shape[0]

    tensor_BS = tensor_bMS.view([num_views * num_batches] + list(tensor_bMS.shape[2:]))

    return tensor_BS

def combine_dims(x, dim_begin, dim_end):

    combined_shape = list(x.shape[:dim_begin]) + [-1] + list(x.shape[dim_end:])
    return x.view(combined_shape)

def to_gpu(input_dict, key_ignores=[]):

    for k, v in input_dict.items():
        if k not in key_ignores:
            input_dict[k] = v.cuda().float()
    return input_dict

def imagenet_normalize(image):

    image = TF.normalize(tensor=image,
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    return image

def reverse_imagenet_normalize(image):

    image = TF.normalize(tensor=image,
        mean=(-2.11790393, -2.03571429, -1.80444444),
        std=(4.36681223, 4.46428571, 4.44444444))
    return image

def read_image_file(filepath,
                    height=None,
                    width=None,
                    value_scale_factor=1.0,
                    resampling_mode=Image.BILINEAR,
                    disable_warning=False,
                    target_aspect_ratio=None):

    img = Image.open(filepath)

    if target_aspect_ratio:
        crop_image_to_target_ratio(img, target_aspect_ratio)

    if height is not None and width is not None:
        img_width, img_height = img.size

        if (img_width, img_height) != (width, height):

            if ((width > img_width or height > img_height) and
                    not disable_warning):
                logger.warning(
                    f"WARNING: target size ({width}, {height}) has a "
                    f"dimension larger than input size ({img_width}, "
                    f"{img_height}).")
            img = img.resize((width, height), resample=resampling_mode)

    img = TF.to_tensor(img).float() * value_scale_factor

    return img

def crop_image_to_target_ratio(image, target_aspect_ratio=4.0/3.0):

    actual_aspect_ratio = image.width/image.height

    if actual_aspect_ratio > target_aspect_ratio:

        new_width = image.height * target_aspect_ratio

        left = (image.width - new_width)/2
        top = 0
        right = (image.width + new_width)/2
        bottom = image.height

        image = image.crop((left, top, right, bottom))

    elif actual_aspect_ratio < target_aspect_ratio:

        new_height = image.width/target_aspect_ratio

        left = 0
        top = (image.height - new_height)/2
        right = image.width
        bottom = (image.height + new_height)/2

        image = image.crop((left, top, right, bottom))

    return image

def cache_model_outputs(
                output_path,
                outputs,
                cur_data,
                src_data,
                batch_ind,
                batch_size,
            ):

    for elem_ind in range(outputs["depth_pred_s0_b1hw"].shape[0]):
        if "frame_id_string" in cur_data:
            frame_id = cur_data["frame_id_string"][elem_ind]
        else:
            frame_id = (batch_ind * batch_size) + elem_ind
            frame_id = f"{str(frame_id):6d}"

        elem_filepath = os.path.join(output_path, f"{frame_id}.pickle")

        elem_output_dict = {}

        for key in outputs:
            if outputs[key] is not None:
                elem_output_dict[key] = outputs[key][elem_ind].unsqueeze(0)
            else:
                elem_output_dict[key] = None

        np.save(os.path.join(output_path, f"{frame_id}.npy"), \
                elem_output_dict['depth_pred_s0_b1hw'].squeeze().detach().cpu().numpy())

