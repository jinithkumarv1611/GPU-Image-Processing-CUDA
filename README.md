# GPU Accelerated Image Processing Pipeline using CUDA


## Project Overview

This project implements a GPU accelerated image processing pipeline using NVIDIA CUDA.

The objective is to demonstrate how image processing operations can be parallelized using thousands of GPU threads.

The project performs:

1. CUDA based grayscale conversion
2. CUDA based edge detection
3. CPU vs GPU performance comparison


## Hardware Used

GPU:
NVIDIA Tesla T4

CUDA Version:
13.0


## Technologies Used

- CUDA C++
- OpenCV
- NVIDIA GPU
- Google Colab


## Project Workflow


Input Image

↓

GPU Grayscale Kernel

↓

Grayscale Image

↓

GPU Edge Detection Kernel

↓

Edge Image


## CUDA Implementation

Each image pixel is processed independently using CUDA threads.

Thread mapping:

- One CUDA thread handles one pixel
- Multiple blocks execute thousands of threads simultaneously


## Performance Analysis

Image Size:

4000 x 3000 pixels


CPU Processing Time:

490.343 ms


GPU Processing Time:

336.212 ms


Speedup:

1.46x


## How to Run


Compile:


nvcc src/main.cu src/image_processing.cu 
-I/usr/include/opencv4 
-lopencv_core 
-lopencv_imgcodecs 
-lopencv_imgproc 
-o gpu_image_processor


Run:


./gpu_image_processor


For edge detection:


nvcc src/edge_main.cu src/edge_detection.cu src/image_processing.cu 
-I/usr/include/opencv4 
-lopencv_core 
-lopencv_imgcodecs 
-lopencv_imgproc 
-o edge_processor


Run:


./edge_processor


## Results

The project successfully demonstrates GPU accelerated image processing using CUDA kernels.

The implementation shows how GPU parallelism improves performance for large image workloads.
