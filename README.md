# GPU Accelerated Image Processing Pipeline using CUDA

## Project Information

**Project Title:** GPU Accelerated Image Processing Pipeline using CUDA for Grayscale Conversion and Edge Detection

**Developed By:** Jinith Kumar V  

**Register No:** 212225040157

**Department:** Computer Science and Engineering (CSE)  

---

# Project Overview

This project implements a GPU accelerated image processing pipeline using **NVIDIA CUDA** and **OpenCV**.

The main objective of this project is to explore how image processing algorithms can be optimized using GPU parallel computing. Unlike traditional CPU-based processing, where operations are performed sequentially, CUDA enables thousands of GPU threads to process multiple image pixels simultaneously.

The project demonstrates practical applications of GPU computing through:

1. CUDA based grayscale image conversion
2. CUDA based edge detection
3. CPU vs GPU performance comparison
4. GPU execution analysis using NVIDIA hardware

---

# Motivation

Image processing applications such as computer vision, medical imaging, surveillance systems, and autonomous systems require processing large amounts of visual data.

Traditional CPU processing becomes slower when handling high-resolution images because each pixel is processed sequentially.

This project explores how CUDA parallel programming can accelerate image processing by distributing pixel operations across multiple GPU threads.

---

# Hardware and Software Environment

## Hardware

**GPU:** NVIDIA Tesla T4  
**GPU Memory:** 15 GB  
**CUDA Version:** 13.0  


## Software

- CUDA C++
- OpenCV
- NVIDIA CUDA Toolkit
- Google Colab
- Linux Environment

---

# Technologies Used

| Technology | Purpose |
|------------|---------|
| CUDA C++ | GPU kernel programming |
| OpenCV | Image reading and writing |
| NVIDIA GPU | Parallel image processing |
| Google Colab | Development and execution environment |

---

# Project Workflow

```
                Input Image
                    |
                    |
                    v
        CUDA Grayscale Conversion Kernel
                    |
                    |
                    v
            Grayscale Image
                    |
                    |
                    v
        CUDA Edge Detection Kernel
                    |
                    |
                    v
              Edge Image
```

---

# CUDA Implementation

The project uses custom CUDA kernels for image processing.

## Grayscale Conversion Kernel

The grayscale conversion operation converts RGB images into grayscale images.

Each CUDA thread processes one pixel independently.

Formula used:

```
Gray = 0.299R + 0.587G + 0.114B
```

Thread mapping:

- One CUDA thread handles one image pixel
- Multiple threads are grouped into blocks
- Multiple blocks execute simultaneously on GPU Streaming Multiprocessors

---

## Edge Detection Kernel

The edge detection algorithm identifies object boundaries by calculating image intensity changes.

The CUDA kernel uses gradient-based edge detection where each GPU thread processes one pixel and calculates edge magnitude using neighboring pixels.

---

# CPU vs GPU Performance Analysis

The performance comparison was performed using a high-resolution image.

## Test Image

```
Image Resolution:
4000 x 3000 pixels

Total Pixels:
12,000,000
```

## Results

| Processing Method | Execution Time |
|------------------|---------------|
| CPU Processing | 490.343 ms |
| CUDA GPU Processing | 336.212 ms |

## Speedup

```
Speedup = CPU Time / GPU Time

Speedup = 490.343 / 336.212

Speedup = 1.46x
```

The experiment shows that GPU acceleration provides better performance for large workloads because thousands of CUDA threads can process pixels in parallel.

---

# Project Structure

```
GPU-Image-Processing-CUDA

│
├── README.md
├── Makefile
├── run.sh
│
├── src
│   ├── main.cu
│   ├── image_processing.cu
│   ├── image_processing.h
│   ├── edge_detection.cu
│   ├── edge_main.cu
│   └── benchmark.cpp
│
├── images
│   └── input.jpg
│
├── output
│   ├── grayscale.jpg
│   └── edge.jpg
│
└── results
    ├── execution_log.txt
    └── performance.csv
```

---

# How to Run

## 1. Compile Grayscale Processing

```bash
nvcc src/main.cu src/image_processing.cu \
-I/usr/include/opencv4 \
-lopencv_core \
-lopencv_imgcodecs \
-lopencv_imgproc \
-o gpu_image_processor
```

## Run

```bash
./gpu_image_processor
```

---

## 2. Compile Edge Detection

```bash
nvcc src/edge_main.cu src/edge_detection.cu src/image_processing.cu \
-I/usr/include/opencv4 \
-lopencv_core \
-lopencv_imgcodecs \
-lopencv_imgproc \
-o edge_processor
```

## Run

```bash
./edge_processor
```

---

# Results

The project successfully demonstrates GPU accelerated image processing using CUDA kernels.

The implementation performs:

- GPU based grayscale conversion
- GPU based edge detection
- Performance comparison between CPU and GPU

The results show that CUDA parallel programming can improve processing efficiency for large image workloads.

---

# Challenges Faced

During development, the following challenges were handled:

- Understanding CUDA thread and block execution
- Managing CPU-GPU memory transfer
- Debugging CUDA compilation and linking errors
- Comparing GPU performance against CPU execution
- Handling GPU execution overhead for small images

---

# Learning Outcomes

Through this project, I gained practical experience in:

- CUDA kernel programming
- GPU memory management
- Parallel algorithm design
- OpenCV integration with CUDA
- Performance benchmarking
- Real-world GPU application development

---

# Future Improvements

Future enhancements planned:

- Implement CUDA based image filtering operations
- Add real-time video processing support
- Optimize memory transfer using CUDA streams
- Compare performance on different GPU architectures
- Add more computer vision algorithms

---

## GitHub:

https://github.com/jinithkumarv1611
---

# Conclusion

This project demonstrates the practical use of CUDA parallel computing for image processing applications.

By utilizing thousands of GPU threads, image processing operations can be accelerated compared to traditional CPU-based execution. The project provides hands-on experience in GPU programming and highlights the importance of parallel computing in modern applications.
