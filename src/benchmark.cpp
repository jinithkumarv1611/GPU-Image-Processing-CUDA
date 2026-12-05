#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>

using namespace cv;
using namespace std;


void grayscaleCPU(
Mat &image,
Mat &output)
{

for(int y=0;y<image.rows;y++)
{

for(int x=0;x<image.cols;x++)
{

Vec3b pixel=image.at<Vec3b>(y,x);


output.at<unsigned char>(y,x)=
0.299*pixel[2]+
0.587*pixel[1]+
0.114*pixel[0];

}

}

}


int main()
{

Mat image =
imread("images/input.jpg");


Mat gray(
image.rows,
image.cols,
CV_8UC1);



auto start =
chrono::high_resolution_clock::now();


grayscaleCPU(image,gray);


auto end =
chrono::high_resolution_clock::now();



double time =
chrono::duration<double,milli>
(end-start).count();



cout<<"CPU Execution Time: "
<<time<<" ms"<<endl;


return 0;

}
