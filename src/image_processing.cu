
#include <cuda.h>
#include <stdio.h>

#include "image_processing.h"


__global__
void grayscaleKernel(
unsigned char *input,
unsigned char *output,
int width,
int height)
{

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;


    if(x < width && y < height)
    {

        int index = (y * width + x) * 3;


        unsigned char r = input[index];
        unsigned char g = input[index+1];
        unsigned char b = input[index+2];


        unsigned char gray =
        0.299*r +
        0.587*g +
        0.114*b;


        output[y*width+x] = gray;

    }

}



void runGrayscaleGPU(
unsigned char* input,
unsigned char* output,
int width,
int height)
{


    unsigned char *d_input;
    unsigned char *d_output;


    int inputSize = width * height * 3;
    int outputSize = width * height;



    cudaMalloc(
        &d_input,
        inputSize
    );


    cudaMalloc(
        &d_output,
        outputSize
    );



    cudaMemcpy(
        d_input,
        input,
        inputSize,
        cudaMemcpyHostToDevice
    );



    dim3 threads(16,16);


    dim3 blocks(
        (width+15)/16,
        (height+15)/16
    );



    grayscaleKernel<<<blocks,threads>>>(
        d_input,
        d_output,
        width,
        height
    );



    cudaDeviceSynchronize();



    cudaMemcpy(
        output,
        d_output,
        outputSize,
        cudaMemcpyDeviceToHost
    );



    cudaFree(d_input);
    cudaFree(d_output);

}
