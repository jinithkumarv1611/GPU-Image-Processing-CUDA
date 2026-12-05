#!/bin/bash

echo "Building CUDA Image Processing Project"

make

echo "Running Grayscale Processing"

./gpu_image_processor

echo "Building Edge Detection"

make edge

echo "Running Edge Detection"

./edge_processor
