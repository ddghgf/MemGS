import ast,sys,unittest
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src/model/encoder'))
import memgs_rules as m

class Rules(unittest.TestCase):
 def setUp(self):self.p=m.MemGSParams()
 def test_gate_initial_existing_novel(self):
  idx=torch.tensor([[-1,-1],[0,-1],[0,-1],[0,-1],[0,-1]])
  mask=m.sc_write_gate(idx,torch.tensor([0,0,4,4,-1]),torch.tensor([.2,.2,.59,.6,1.]),self.p)
  self.assertEqual(mask.tolist(),[True,True,False,True,False])
 def test_rejected_observation_decays_and_does_not_replace(self):
  i,s,w,a=m.sc_merge_memory(torch.tensor([[0,1]]),torch.tensor([[10.,2.]]),torch.tensor([3]),torch.tensor([.18]),self.p)
  torch.testing.assert_close(s,torch.tensor([[9.5,1.9]]));self.assertEqual(i.tolist(),[[0,1]]);self.assertFalse(bool(a[0]));torch.testing.assert_close(w.sum(-1),torch.ones(1))
 def test_replacement_strict_margin(self):
  p=m.MemGSParams(rho_h=1)
  i,s,_,_=m.sc_merge_memory(torch.tensor([[0,1],[0,1]]),torch.tensor([[2.,.5],[2.,.5]]),torch.tensor([3,3]),torch.tensor([.6,.61]),p)
  self.assertEqual(i[0].tolist(),[0,1]);self.assertEqual(i[1].tolist(),[0,3])
 def test_existing_reinforces_and_normalizes_all_slots(self):
  i,s,w,_=m.sc_merge_memory(torch.tensor([[0,1]]),torch.tensor([[1.,2.]]),torch.tensor([0]),torch.tensor([.2]),self.p)
  torch.testing.assert_close(s,torch.tensor([[1.9,1.15]]));self.assertEqual(i.tolist(),[[1,0]]);torch.testing.assert_close(w,s/(s.sum(-1,keepdim=True)+self.p.eps))
 def test_birth_valid_code_uses_reliability_without_write_gate(self):
  i,s,w,a=m.sc_merge_memory(torch.tensor([[-1,-1]]),torch.zeros(1,2),torch.tensor([0]),torch.tensor([.19]),self.p,decay=False)
  self.assertEqual(i.tolist(),[[0,-1]]);torch.testing.assert_close(s,torch.tensor([[.19,0.]]));self.assertEqual(w.tolist(),[[1.,0.]])
 def test_depth_implementation_floor_and_residual_cap(self):
  obs=torch.tensor([.1,1.,3.,.1,0.,1.]);render=torch.tensor([.2,1.1,3.,10.,1.,float('nan')]);v=m.sc_depth_score(obs,render,self.p)
  expected=torch.exp(-((obs[:4]-render[:4]).abs()/(.05*obs[:4]).clamp_min(.1)).clamp_max(6.))
  torch.testing.assert_close(v[:4],expected);self.assertEqual(v[4:].tolist(),[0,0])
 def test_core_normalized_distance(self):
  mask=torch.ones(5,5,dtype=torch.bool);p=m.MemGSParams(tau_core=.9);core=m.sc_mask_core(mask,p);self.assertEqual(int(core.sum()),1);self.assertTrue(bool(core[2,2]))
 def test_core_small_objects_not_arbitrarily_dropped(self):
  mask=torch.tensor([[False,True,False]]);self.assertTrue(torch.equal(m.sc_mask_core(mask,self.p),mask))
 def test_coherence_matches_direct_dense_definition(self):
  dense=torch.tensor([[[1.,1.],[1.,-1.]],[[0.,0.],[0.,0.]]]);mask=torch.ones(2,2,dtype=torch.bool)
  self.assertAlmostEqual(float(m.sc_core_coherence(dense,mask,self.p.eps)),.75)
 def test_coherence_upsampling_matches_grid(self):
  torch.manual_seed(2);dense=torch.randn(5,3,4);core=torch.ones(7,9,dtype=torch.bool);pixel=F.normalize(F.interpolate(dense[None],size=(7,9),mode='bilinear',align_corners=False)[0],dim=0);proto=F.normalize(pixel.mean((1,2)),dim=0)
  expected=((1+(pixel*proto[:,None,None]).sum(0))/2).mean();torch.testing.assert_close(m.sc_core_coherence(dense,core,self.p.eps),expected)
 def test_candidate_invalid_and_residual(self):
  v=m.ga_candidate_mask(torch.tensor([1.,1.,0.,1.]),torch.tensor([1.,1.1,0.,0.]),torch.tensor([True,True,False,True]),self.p)
  self.assertEqual(v.tolist(),[False,True,False,True])
 def test_strong_bypasses_depth_but_not_invalid_input(self):
  d=torch.tensor([1.,float('nan')]);v=m.ga_admission(torch.ones(2,dtype=torch.bool),d,torch.tensor([0,0]),torch.tensor([.75,.9]),(1,2),self.p);self.assertEqual(v.tolist(),[True,False])
 def test_no_neighbor_and_no_fallback(self):
  v=m.ga_admission(torch.tensor([True]),torch.tensor([1.]),torch.tensor([0]),torch.tensor([.74]),(1,1),self.p);self.assertEqual(v.tolist(),[False])
 def test_relative_depth_scale_invariant(self):
  depth=torch.tensor([[1.,1.01,2.],[1.,1.,2.],[1.,1.,2.]]);cand=torch.ones(9,dtype=torch.bool);codes=torch.full((9,),-1);alpha=torch.zeros(9)
  a=m.ga_admission(cand,depth,codes,alpha,(3,3),self.p);b=m.ga_admission(cand,depth*10,codes,alpha,(3,3),self.p);self.assertTrue(torch.equal(a,b))
 def test_zero_mad_rejects_tail_without_epsilon_relaxation(self):
  d=torch.tensor([[1.,1.,1.],[1.,1.,2.],[1.,1.,1.]]);v=m.ga_admission(torch.ones(9,dtype=torch.bool),d,torch.full((9,),-1),torch.zeros(9),(3,3),self.p).reshape(3,3);self.assertFalse(bool(v[1,1]));self.assertTrue(bool(v[0,0]))
 def test_even_candidate_median_uses_middle_pair(self):
  p=m.MemGSParams(beta=.5,tau_n=1)
  depth=torch.tensor([1.,2.,6.,24.,120.])

  v=m.ga_admission(torch.tensor([True,True,True,True,False]),depth,torch.full((5,),-1),torch.zeros(5),(1,5),p)
  self.assertEqual(v.tolist(),[True,True,True,False,False])
 def test_birth_unknown_and_zero_reliability(self):
  i,s,w,a=m.sc_merge_memory(torch.full((2,2),-1),torch.zeros(2,2),torch.tensor([-1,0]),torch.tensor([0.,0.]),self.p,decay=False)
  self.assertEqual(i.tolist(),[[-1,-1],[0,-1]]);self.assertEqual(w.tolist(),[[0.,0.],[1.,0.]])
 def test_local_support_counts_true_pixels(self):
  s=m.sc_image_support(torch.tensor([0,-1,1,2]),torch.tensor([.2,1.,.1,.6]),(2,2),self.p);self.assertEqual(s.tolist(),[2,2,2,2])
 def test_map_support_is_metric_radius_count(self):
  pts=torch.tensor([[0.,0,0],[.04,0,0],[.2,0,0]]);v=m.sc_map_support(pts,pts[:1],self.p);self.assertEqual(v.tolist(),[2])
 def test_actual_cache_does_not_block_geometry_and_refinement(self):
  source=ROOT/'src/model/encoder/memgs_encoder.py';tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MemGSGaussians');scope=dict(torch=torch,memgs=m)
  exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(source),'exec'),scope)
  gs=scope['MemGSGaussians'](initial_capacity=4,feat_dim=4,device='cpu',domain='2d',memgs_params=self.p)
  def append(code,score,mean,mask=None,features=True):
   gs.append(means=torch.full((1,1,3),float(mean)),covariances=torch.eye(3)[None,None],harmonics=torch.zeros(1,1,3,9),opacities=torch.ones(1,1),features=torch.zeros(1,1,4) if features else None,clip_features_3d=None,coords=torch.ones(1,1,3),densities=torch.ones(1,1,1,1),weights=torch.ones(1,1,1,1),extrinsics=torch.eye(4)[None,None],depths=torch.ones(1,1),codebooks_idx=torch.tensor([[code]]),codebooks_weights=torch.tensor([[score]]),mask=mask,fuse=mask is not None)
  append(0,1.,1);append(9,.18,2,torch.tensor([True]));self.assertEqual(float(gs.means[0,gs.valid[0]][0,0]),2.);self.assertEqual(gs.clip_features_2d['idx'][0,gs.valid[0]][0,0],0)
  before=gs.clip_features_2d['support'][0,gs.valid[0]].clone();append(-1,0,3,torch.tensor([True]),features=False);torch.testing.assert_close(gs.clip_features_2d['support'][0,gs.valid[0]],before)
  append(2,1.,4);gs.valid[0,0]=False;preserved=gs.clip_features_2d['idx'][0,gs.valid[0]].clone();append(-1,0,5,torch.tensor([True]),features=False);torch.testing.assert_close(gs.clip_features_2d['idx'][0,gs.valid[0]],preserved)
 def test_actual_raster_overlap_uses_reliability_not_mask_area(self):
  from types import SimpleNamespace
  source=ROOT/'src/model/encoder/memgs_encoder.py';tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MemGSEncoder')
  names=['_to_bool_mask','_sc_core_mask','_sc_mask_reliability','_rasterize_instance_semantics'];methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
  node=ast.ClassDef(name='Semantics',bases=[],keywords=[],body=methods,decorator_list=[]);scope=dict(torch=torch,np=np,F=F,memgs=m)
  exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(source),'exec'),scope)
  obj=scope['Semantics']();obj.device='cpu';obj.memgs=m.MemGSParams(tau_core=0);obj.cfg=SimpleNamespace(openvocab_domain='2d')
  large=torch.ones(3,3,dtype=torch.bool);small=torch.zeros_like(large);small[1,1]=True;dense=torch.ones(2,3,3);features=torch.eye(2)
  _,code,alpha=obj._rasterize_instance_semantics([large,small],features,(3,3),0,torch.tensor([.9,.2]),dense_features=dense)
  self.assertEqual(float(code[1,1]),0);self.assertAlmostEqual(float(alpha[1,1]),.9,places=6)
  _,code,_=obj._rasterize_instance_semantics([large,small],features,(3,3),0,torch.tensor([.2,.9]),dense_features=dense);self.assertEqual(float(code[1,1]),1)
 def test_first_frame_uses_admission_and_birth_rules(self):
  from types import SimpleNamespace
  from einops import rearrange,repeat
  source=ROOT/'src/model/encoder/memgs_encoder.py';tree=ast.parse(source.read_text())
  cache=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MemGSGaussians')
  enc=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MemGSEncoder')
  names=['fuse_gaussians','_ga_admission_mask']
  node=ast.ClassDef(name='Encoder',bases=[],keywords=[],body=[n for n in enc.body if isinstance(n,ast.FunctionDef) and n.name in names],decorator_list=[])
  scope=dict(torch=torch,memgs=m,nn=torch.nn,rearrange=rearrange,repeat=repeat)
  exec(compile(ast.fix_missing_locations(ast.Module(body=[cache,node],type_ignores=[])),str(source),'exec'),scope)
  obj=scope['Encoder']();obj.device='cpu';obj.memgs=self.p
  obj.cfg=SimpleNamespace(unet_3d=False,openvocab_domain='2d',num_surfaces=1,load_depth=False)
  obj.to_gaussians=lambda x:x
  def adapt(*args,**kw):
   means=kw['coords'];n=means.shape[2]
   return SimpleNamespace(means=means,covariances=torch.eye(3).reshape(1,1,1,1,1,3,3).expand(1,1,n,1,1,3,3),harmonics=torch.zeros(1,1,n,1,1,3,9),opacities=torch.ones(1,1,n,1,1))
  obj.gaussian_adapter=SimpleNamespace(forward=adapt)
  obj._memgs_render_depth=lambda gs,pose,intr,shape,return_pixels=False:(torch.zeros(shape[0]*shape[1]),torch.empty(0,dtype=torch.long))
  for shape,depth,score,expected in [((1,1),[1.],.1,0),((1,1),[1.],.8,1),((1,1),[0.],.8,0),((2,2),[1.,1.,1.,1.],.1,3)]:
   h,w=shape;n=h*w;gs=scope['MemGSGaussians'](initial_capacity=4,feat_dim=4,device='cpu',domain='2d',memgs_params=self.p)
   obj.fuse_gaussians(gaussians=torch.zeros(1,1,n,4),clip_gaussians_3d=None,codebook_caches=torch.zeros(1,1,n),codebook_weights=torch.full((1,1,n),score),coords=torch.zeros(1,1,n,1,1,3),densities=torch.ones(1,1,n,1,1),weight_emb=torch.ones(1,1,n,1,1),depths=torch.tensor(depth).reshape(1,1,h,w),extrinsics=torch.eye(4)[None,None],intrinsics=torch.eye(3)[None,None],image_shape=shape,globals=gs)
   self.assertEqual(int(gs.valid.sum()),expected)
   if expected:
    state=gs.clip_features_2d
    torch.testing.assert_close(state['support'][0,gs.valid[0],0],torch.full((expected,),score))
    torch.testing.assert_close(state['weight'][0,gs.valid[0],0],torch.ones(expected))
 def test_config_validation(self):
  with self.assertRaises(ValueError):m.MemGSParams(tau_low=.8,tau_novel=.6)

if __name__=='__main__':unittest.main(verbosity=2)
