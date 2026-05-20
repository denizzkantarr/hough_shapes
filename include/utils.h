#ifndef UTILS_H
#define UTILS_H

#include <opencv2/opencv.hpp>

// Converts an image to a binary edge map for Hough.
cv::Mat preprocessImage(const cv::Mat& input, bool verbose = false);

#endif // UTILS_H