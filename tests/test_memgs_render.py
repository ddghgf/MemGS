import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/model/encoder'))
import memgs_render as mr

@unittest.skipUnless(torch.cuda.is_available(),'CUDA device required')
class Rendering(unittest.TestCase):
 def test_maximum_contribution_includes_occlusion(self):
  from diff_gaussian_rasterization import GaussianRasterizationSettings,GaussianRasterizer
  device='cuda';h=w=32

  view=torch.eye(4,device=device)
  proj=torch.zeros(4,4,device=device);proj[0,0]=proj[1,1]=1.;proj[2,2]=1.;proj[2,3]=1.;proj[3,2]=-.01
  settings=GaussianRasterizationSettings(image_height=h,image_width=w,tanfovx=1.,tanfovy=1.,bg=torch.zeros(3,device=device),scale_modifier=1.,viewmatrix=view,projmatrix=proj,sh_degree=0,campos=torch.zeros(3,device=device),prefiltered=False)
  means=torch.tensor([[0.,0.,2.],[0.,0.,2.5],[.4,0,3.],[0,0,-1.]],device=device)
  cov=torch.eye(3,device=device)[None].repeat(4,1,1)*.035
  opacity=torch.tensor([.98,.7,.5,.9],device=device)
  depth,pixels=mr.render_observations(means,cov,opacity,settings)
  self.assertEqual(int(pixels[-1]),-1)
  alpha=[];row,col=torch.triu_indices(3,3,device=device)
  for i in range(len(means)):
   color=means.new_ones(1,3)
   image=GaussianRasterizer(settings)(means3D=means[i:i+1],means2D=torch.zeros_like(means[i:i+1]),colors_precomp=color,opacities=opacity[i:i+1,None],cov3D_precomp=cov[i:i+1,row,col].contiguous())[0]
   alpha.append(image[0].reshape(-1))
  T=torch.ones(h*w,device=device);done=torch.zeros(h*w,device=device,dtype=torch.bool);contributions=[];expected_depth=torch.zeros_like(T)
  for i,a in enumerate(alpha):
   nextT=T*(1-a);done|=nextT<.0001
   weight=torch.where(done,0.,a*T);contributions.append(weight)
   expected_depth+=weight*means[i,2];T=torch.where(done,T,nextT)
  expected_depth/= (1-T).clamp_min(1e-8)
  torch.testing.assert_close(depth,expected_depth,atol=2e-5,rtol=2e-5)
  for i,weight in enumerate(contributions):
   if weight.max()==0:self.assertEqual(int(pixels[i]),-1)
   else:torch.testing.assert_close(weight[pixels[i]],weight.max(),atol=2e-6,rtol=2e-5)
  self.assertNotEqual(int(pixels[0]),int(pixels[1]))
 def test_empty_map(self):
  from types import SimpleNamespace
  d,p=mr.render_observations(torch.empty(0,3,device='cuda'),None,None,SimpleNamespace(image_height=3,image_width=4))
  self.assertEqual(d.numel(),12);self.assertEqual(p.numel(),0)

if __name__=='__main__':unittest.main(verbosity=2)
