from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

@dataclass
class MemGSParams:
    tau_core: float = .2
    sigma_d: float = .05
    tau_obs: float = 8.
    tau_map: float = 8.
    tau_low: float = .2
    tau_novel: float = .6
    tau_rep: float = .1
    rho_h: float = .95
    memory_slots: int = 6
    tau_u: float = .05
    tau_v: float = .2
    tau_e: float = .75
    tau_n: int = 2
    beta: float = 1.
    neighborhood_size: int = 3
    map_radius_m: float = .05
    eps: float = 1e-8

    def __post_init__(self):
        if not (0 <= self.tau_core <= 1 and 0 <= self.tau_low < self.tau_novel <= 1 and 0 <= self.tau_v < self.tau_e <= 1):
            raise ValueError('Invalid MemGS threshold ordering')
        if not (0 < self.rho_h <= 1 and self.sigma_d > 0 and self.tau_obs > 0 and self.tau_map > 0 and self.map_radius_m > 0 and self.eps > 0):
            raise ValueError('Invalid MemGS support/depth parameters')
        if self.memory_slots < 1 or self.neighborhood_size < 1 or self.neighborhood_size % 2 != 1 or self.tau_rep < 0 or self.beta < 0 or self.tau_u < 0 or self.tau_n < 1:
            raise ValueError('Invalid memory, neighborhood or ga_admission parameters')

def sc_mask_core(mask, p):
    from scipy.ndimage import distance_transform_edt
    mask=mask.bool()
    if not bool(mask.any()): return mask

    distance=distance_transform_edt(np.pad(mask.detach().cpu().numpy(),1))[1:-1,1:-1]
    norm=torch.as_tensor(distance/distance.max(),device=mask.device,dtype=torch.float32)
    core=mask & (norm >= p.tau_core)
    return core if bool(core.any()) else mask

def sc_core_coherence(dense, core, eps):

    if dense.ndim!=3: raise ValueError('Dense semantic features must be C,H,W')
    y,x=torch.where(core);h,w=core.shape
    if len(x)==0:return dense.new_tensor(0.)
    total=torch.zeros(dense.shape[0],device=dense.device,dtype=torch.float32)
    for start in range(0,len(x),8192):
        grid=torch.stack((2*(x[start:start+8192].float()+.5)/w-1,2*(y[start:start+8192].float()+.5)/h-1),-1)[None,None]
        values=F.grid_sample(dense.float()[None],grid,mode='bilinear',padding_mode='border',align_corners=False)[0,:,0]
        total+=F.normalize(values,dim=0,eps=eps).sum(-1)
    return ((1+(total/len(x)).norm())*.5).clamp(0,1)

def sc_write_gate(idx, code, score, p):
    valid=code>=0;occupied=(idx>=0).any(-1);existing=idx.eq(code[:,None]).any(-1)
    return valid & torch.isfinite(score) & (score>=p.tau_low) & (~occupied | existing | (score>=p.tau_novel))

def sc_merge_memory(idx, support, code, score, p, decay=True):
    if idx.ndim!=2 or support.shape!=idx.shape or code.numel()!=len(idx) or score.numel()!=len(idx):
        raise ValueError('MemGS memory update shape mismatch')
    idx=idx.clone().long();support=support.clone().float();code=code.reshape(-1).long();score=score.reshape(-1).float()
    accepted=sc_write_gate(idx,code,score,p)
    if not decay:

        valid=(code>=0)&torch.isfinite(score)&(score>=0)
        idx.fill_(-1);support.zero_()
        idx[valid,0]=code[valid];support[valid,0]=score[valid]
        weights=torch.zeros_like(support);weights[valid,0]=1.
        return idx,support,weights,valid
    support*=p.rho_h
    support.masked_fill_(idx<0,0)
    for existing in [True,False]:
        matches=idx.eq(code[:,None]);present=matches.any(-1);rows=torch.where(accepted & (present if existing else ~present))[0]
        if not len(rows):continue
        if existing:
            cols=matches[rows].long().argmax(-1);support[rows,cols]+=score[rows]
        else:
            empty=idx[rows]<0;has_empty=empty.any(-1);weak=support[rows].argmin(-1)
            cols=torch.where(has_empty,empty.long().argmax(-1),weak)
            replace=has_empty | (score[rows] > support[rows,cols]+p.tau_rep)
            rows=rows[replace];cols=cols[replace];idx[rows,cols]=code[rows];support[rows,cols]=score[rows]
    order=support.argsort(dim=-1,descending=True,stable=True);idx=idx.gather(1,order);support=support.gather(1,order)
    weights=support/(support.sum(-1,keepdim=True)+p.eps)
    return idx,support,weights,accepted

def sc_depth_score(observed, rendered, p):
    valid=torch.isfinite(observed)&(observed>0)&torch.isfinite(rendered)&(rendered>0)
    result=torch.zeros_like(observed)

    scale=(p.sigma_d*observed[valid]).clamp_min(.10).clamp_min(1e-6)
    residual=((observed[valid]-rendered[valid]).abs()/scale).clamp_max(6.)
    result[valid]=torch.exp(-residual)
    return result

def sc_image_support(codes, alpha, shape, p):
    mask=((codes>=0)&torch.isfinite(alpha)&(alpha>=p.tau_low)).float().reshape(1,1,*shape)
    k=p.neighborhood_size
    return F.conv2d(mask,mask.new_ones(1,1,k,k),padding=k//2).reshape(-1)

def sc_map_support(visible_centers, queries, p):
    from scipy.spatial import cKDTree
    if len(queries)==0:return queries.new_empty(0)
    if len(visible_centers)==0:return queries.new_zeros(len(queries))
    tree=cKDTree(visible_centers.detach().cpu().float().numpy())
    counts=tree.query_ball_point(queries.detach().cpu().float().numpy(),p.map_radius_m,return_length=True,workers=1)
    return torch.as_tensor(counts,device=queries.device,dtype=torch.float32)

def ga_candidate_mask(observed, rendered, associated, p):
    valid=torch.isfinite(observed)&(observed>0)
    valid_map=torch.isfinite(rendered)&(rendered>0)
    residual=torch.full_like(observed,float('inf'))
    both=valid&valid_map;residual[both]=(observed[both]-rendered[both]).abs()/(observed[both]+p.eps)
    return valid & (~associated | (residual>p.tau_u))

def ga_admission(candidate, depth, codes, alpha, shape, p):
    h,w=shape;depth=depth.reshape(h,w);candidate=candidate.reshape(h,w).bool()
    valid=torch.isfinite(depth)&(depth>0);candidate=candidate&valid
    k=p.neighborhood_size
    count=F.conv2d(candidate.float()[None,None],depth.new_ones(1,1,k,k),padding=k//2)[0,0]
    variation=torch.zeros_like(depth);neighbors=torch.zeros_like(valid)
    for axis in [0,1]:
        src=(slice(None,-1),slice(None)) if axis==0 else (slice(None),slice(None,-1))
        dst=(slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
        pair=valid[src]&valid[dst];delta=torch.zeros_like(depth[src]);delta[pair]=(depth[dst][pair]-depth[src][pair]).abs()/(depth[src][pair]+p.eps)
        variation[src]+=delta;neighbors[src]|=pair
    selected=candidate&neighbors
    depth_ok=torch.zeros_like(valid)
    if bool(selected.any()):
        values=variation[selected];median=torch.quantile(values,.5);mad=torch.quantile((values-median).abs(),.5)
        depth_ok=neighbors&(variation <= median+p.beta*1.4826*mad)
    codes=codes.reshape(h,w);alpha=alpha.reshape(h,w);semantic=(codes>=0)&torch.isfinite(alpha)
    strong=semantic&(alpha>=p.tau_e);moderate=semantic&(alpha>=p.tau_v)
    conditional=(moderate|(count>=p.tau_n))&depth_ok&~strong
    return (candidate&(strong|conditional)).reshape(-1)
