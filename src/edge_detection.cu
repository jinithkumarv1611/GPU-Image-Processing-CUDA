
#include <cuda.h>
#include "image_processing.h"


__global__
void edgeKernel(
unsigned char* input,
unsigned char* output,
int width,
int height)
{

int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;


if(x > 0 && y > 0 && x < width-1 && y < height-1)
{

int idx = y * width + x;


int gx =
- input[(y-1)*width+(x-1)]
- 2*input[y*width+(x-1)]
- input[(y+1)*width+(x-1)]
+
input[(y-1)*width+(x+1)]
+ 2*input[y*width+(x+1)]
+ input[(y+1)*width+(x+1)];


int gy =
- input[(y-1)*width+(x-1)]
- 2*input[(y-1)*width+x]
- input[(y-1)*width+(x+1)]
+
input[(y+1)*width+(x-1)]
+ 2*input[(y+1)*width+x]
+ input[(y+1)*width+(x+1)];


int magnitude = abs(gx)+abs(gy);


if(magnitude > 255)
magnitude=255;


output[idx]=magnitude;

}

}


void runEdgeGPU(
unsigned char* input,
unsigned char* output,
int width,
int height)
{


unsigned char *d_input;
unsigned char *d_output;


int size = width*height;


cudaMalloc(
&d_input,
size);


cudaMalloc(
&d_output,
size);



cudaMemcpy(
d_input,
input,
size,
cudaMemcpyHostToDevice);



dim3 threads(16,16);


dim3 blocks(
(width+15)/16,
(height+15)/16
);



edgeKernel<<<blocks,threads>>>(
d_input,
d_output,
width,
height
);



cudaDeviceSynchronize();



cudaMemcpy(
output,
d_output,
size,
cudaMemcpyDeviceToHost);



cudaFree(d_input);
cudaFree(d_output);

}
