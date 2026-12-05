CUDA=nvcc

OPENCV=-I/usr/include/opencv4 \
-lopencv_core \
-lopencv_imgcodecs \
-lopencv_imgproc


all:
	$(CUDA) src/main.cu src/image_processing.cu $(OPENCV) -o gpu_image_processor


edge:
	$(CUDA) src/edge_main.cu src/edge_detection.cu src/image_processing.cu $(OPENCV) -o edge_processor


clean:
	rm -f gpu_image_processor edge_processor
