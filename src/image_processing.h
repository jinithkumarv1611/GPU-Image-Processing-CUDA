
#ifndef IMAGE_PROCESSING_H
#define IMAGE_PROCESSING_H


void runGrayscaleGPU(
unsigned char* input,
unsigned char* output,
int width,
int height);


void runEdgeGPU(
unsigned char* input,
unsigned char* output,
int width,
int height);


#endif
