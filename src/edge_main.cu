
#include <opencv2/opencv.hpp>
#include <iostream>

#include "image_processing.h"

using namespace cv;
using namespace std;


int main()
{

Mat image =
imread("output/grayscale.jpg",
IMREAD_GRAYSCALE);


if(image.empty())
{
    cout<<"Image not found"<<endl;
    return -1;
}


Mat edge(
image.rows,
image.cols,
CV_8UC1
);



runEdgeGPU(
image.data,
edge.data,
image.cols,
image.rows
);



imwrite(
"output/edge.jpg",
edge
);



cout<<"Edge Detection Completed"<<endl;

cout<<"Saved: output/edge.jpg"<<endl;


return 0;

}
