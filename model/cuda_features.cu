#include <cuda_runtime.h>
#include <stdio.h>

__global__ void laplace(const unsigned char *p, int w, int h, float *out) {
  int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>0 && y>0 && x<w-1 && y<h-1) { int i=y*w+x; out[i]=fabsf(4*p[i]-p[i-1]-p[i+1]-p[i-w]-p[i+w]); }
}

float cuda_laplacian_energy(const unsigned char *pixels, int w, int h) {
  size_t n=(size_t)w*h, bytes=n*sizeof(unsigned char); unsigned char *d_in; float *d_out, *host=(float*)calloc(n,sizeof(float));
  if(!host || cudaMalloc(&d_in,bytes)!=cudaSuccess || cudaMalloc(&d_out,n*sizeof(float))!=cudaSuccess) { free(host); return 0; }
  cudaMemcpy(d_in,pixels,bytes,cudaMemcpyHostToDevice); dim3 b(16,16), g((w+15)/16,(h+15)/16); laplace<<<g,b>>>(d_in,w,h,d_out);
  cudaMemcpy(host,d_out,n*sizeof(float),cudaMemcpyDeviceToHost); double sum=0; for(size_t i=0;i<n;i++)sum+=host[i]; free(host); cudaFree(d_in); cudaFree(d_out); return (float)(sum/n);
}
