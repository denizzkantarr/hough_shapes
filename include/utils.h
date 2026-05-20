#ifndef UTILS_H
#define UTILS_H

#include <opencv2/opencv.hpp>

// Renkli/gri bir görüntüyü Hough'a hazır binary edge map'e çevirir.
// Adımlar: grayscale -> blur -> threshold -> Canny
cv::Mat preprocessImage(const cv::Mat& input, bool verbose = false);

#endif // UTILS_H