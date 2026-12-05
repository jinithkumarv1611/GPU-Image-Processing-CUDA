
#include <opencv2/opencv.hpp>
#include <iostream>
#include <cuda.h>
#include <chrono>

#include "image_processing.h"

using namespace cv;
using namespace std;


int main()
{

string inputFile = "images/input.jpg";
string outputFile = "output/grayscale.jpg";


Mat image = imread(inputFile);


if(image.empty())
{
    cout << "Image not found!" << endl;
    return -1;
}


int width = image.cols;
int height = image.rows;


cout << "Image Size: "
     << width << " x "
     << height << endl;



Mat gray(height,width,CV_8UC1);



auto start = chrono::high_resolution_clock::now();


runGrayscaleGPU(
image.data,
gray.data,
width,
height
);



auto end = chrono::high_resolution_clock::now();


double time =
chrono::duration<double,milli>
(end-start).count();



imwrite(outputFile,gray);



cout<<"GPU Processing Completed"<<endl;

cout<<"GPU Execution Time: "
    <<time
    <<" ms"<<endl;


cout<<"Output saved: "
    <<outputFile
    <<endl;


return 0;

}
