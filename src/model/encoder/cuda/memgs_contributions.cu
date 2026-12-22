#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__global__ void contributions(const float2* xy, const float4* conic,
    const int* ids, const int2* ranges, int W, int H,
    unsigned long long* best, float* alpha_out) {
  int x=blockIdx.x*16+threadIdx.x, y=blockIdx.y*16+threadIdx.y;
  if(x>=W || y>=H) return;
  int pixel=y*W+x;
  int2 range=ranges[blockIdx.y*gridDim.x+blockIdx.x];
  float T=1.f;
  for(int k=range.x;k<range.y;++k) {
    int id=ids[k]; float2 m=xy[id]; float4 c=conic[id];
    float dx=m.x-x,dy=m.y-y;
    float power=-.5f*(c.x*dx*dx+c.z*dy*dy)-c.y*dx*dy;
    if(power>0.f) continue;
    float a=fminf(.99f,c.w*expf(power));
    if(a<1.f/255.f) continue;
    float next=T*(1-a);
    if(next<.0001f) break;
    float weight=a*T;
    unsigned long long key=((unsigned long long)__float_as_uint(weight)<<32)
      | (0xffffffffu-(unsigned int)pixel);
    atomicMax(best+id,key);
    T=next;
  }
  alpha_out[pixel]=1-T;
}
std::vector<torch::Tensor> maxima(torch::Tensor xy, torch::Tensor conic,
    torch::Tensor ids, torch::Tensor ranges, int64_t H, int64_t W) {
  TORCH_CHECK(xy.is_cuda() && conic.is_cuda() && ids.is_cuda() && ranges.is_cuda(),"CUDA tensors required");
  TORCH_CHECK(xy.is_contiguous() && conic.is_contiguous() && ids.is_contiguous() && ranges.is_contiguous(),"Contiguous tensors required");
  TORCH_CHECK(xy.scalar_type()==torch::kFloat32 && conic.scalar_type()==torch::kFloat32 && ids.scalar_type()==torch::kInt32 && ranges.scalar_type()==torch::kInt32,"Invalid compositor buffer types");
  TORCH_CHECK(xy.size(1)==2 && conic.size(1)==4 && xy.size(0)==conic.size(0) && ranges.numel()>=((W+15)/16)*((H+15)/16)*2,"Invalid compositor buffer shapes");
  c10::cuda::CUDAGuard guard(xy.device());
  auto best=torch::zeros({xy.size(0)},xy.options().dtype(torch::kInt64));
  auto alpha=torch::zeros({H*W},xy.options());
  contributions<<<dim3((W+15)/16,(H+15)/16),dim3(16,16),0,at::cuda::getCurrentCUDAStream()>>>(
    (float2*)xy.data_ptr<float>(),(float4*)conic.data_ptr<float>(),ids.data_ptr<int>(),
    (int2*)ranges.data_ptr<int>(),W,H,(unsigned long long*)best.data_ptr<int64_t>(),alpha.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {best,alpha};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("maxima",&maxima);}
