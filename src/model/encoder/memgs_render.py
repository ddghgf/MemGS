from functools import lru_cache
from pathlib import Path
import tempfile
import torch

@lru_cache(None)
def _extension():
    from torch.utils.cpp_extension import load
    build=Path(tempfile.gettempdir())/'memgs_contribution_build'
    build.mkdir(exist_ok=True)
    return load(name='memgs_contributions', sources=[str(Path(__file__).with_name('cuda')/'memgs_contributions.cu')],
                build_directory=str(build), extra_cuda_cflags=['-O3'], verbose=False)

def _fields(buffer, specs):

    offset=0; result=[]
    for dtype,shape in specs:
        offset=(offset+127)//128*128
        count=1
        for n in shape:count*=n
        size=torch.empty((),dtype=dtype).element_size()*count
        if offset+size>buffer.numel():raise RuntimeError('Unsupported native Gaussian buffer layout')
        result.append(buffer[offset:offset+size].view(dtype).reshape(shape))
        offset+=size
    return result

@torch.no_grad()
def render_observations(means, cov, opacity, settings):

    from diff_gaussian_rasterization import _C, GaussianRasterizationSettings
    n=len(means);h=settings.image_height;w=settings.image_width
    if not n:return means.new_zeros(h*w),torch.full((0,),-1,device=means.device,dtype=torch.long)
    view=settings.viewmatrix.T
    z=means@view[2,:3]+view[2,3]
    color=torch.stack((z,torch.ones_like(z),torch.zeros_like(z)),1).contiguous()
    row,col=torch.triu_indices(3,3,device=means.device)
    empty=means.new_empty(0)
    args=(settings.bg,means.contiguous(),color,opacity.reshape(n,1).contiguous(),empty,empty,
          settings.scale_modifier,cov[:,row,col].contiguous(),settings.viewmatrix,settings.projmatrix,
          settings.tanfovx,settings.tanfovy,h,w,empty,settings.sh_degree,settings.campos,settings.prefiltered)
    if 'debug' in GaussianRasterizationSettings._fields:args+= (settings.debug,)
    output=_C.rasterize_gaussians(*args)
    if len(output) not in (6,7):raise RuntimeError('Unsupported native Gaussian rasterizer interface')
    rendered,image,radii,geom,binning,img=output[:6]
    if not rendered:return means.new_zeros(h*w),torch.full((n,),-1,device=means.device,dtype=torch.long)
    _,_,_,xy,_,conic=_fields(geom,[(torch.float32,(n,)),(torch.bool,(n,3)),(torch.int32,(n,)),
                                        (torch.float32,(n,2)),(torch.float32,(n,6)),(torch.float32,(n,4))])
    ids=_fields(binning,[(torch.int32,(rendered,))])[0]
    _,_,ranges=_fields(img,[(torch.float32,(h*w,)),(torch.int32,(h*w,)),(torch.int32,(h*w,2))])
    tile_ranges=ranges[:((h+15)//16)*((w+15)//16)]
    if bool(((ids<0)|(ids>=n)).any()) or bool(((tile_ranges<0)|(tile_ranges>rendered)).any()) or bool((tile_ranges[:,0]>tile_ranges[:,1]).any()):
        raise RuntimeError('Unsupported native Gaussian binning buffer layout')
    best,alpha=_extension().maxima(xy,conic,ids,ranges,h,w)
    native_alpha=image[1].reshape(-1)
    if not torch.allclose(alpha,native_alpha,atol=2e-5,rtol=2e-5):
        raise RuntimeError('Native compositor replay mismatch. Check rasterizer buffer layout and tile constants.')
    pixel=(0xffffffff-(best & 0xffffffff)).long()
    pixel[best==0]=-1
    depth=image[0].reshape(-1)/native_alpha.clamp_min(1e-8)
    depth=torch.where((native_alpha>1e-8)&torch.isfinite(depth)&(depth>0),depth,torch.zeros_like(depth))
    return depth,pixel
