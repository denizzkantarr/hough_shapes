#include "utils.h"
#include <iostream>

cv::Mat preprocessImage(const cv::Mat& input, bool verbose) {
    cv::Mat gray, blurred, edges;

    // Convert to grayscale if needed.
    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = input.clone();
    }

    // Light denoising before edge detection.
    cv::medianBlur(gray, blurred, 3);

    // Canny thresholds: low=50, high=150.
    cv::Canny(blurred, edges, 50, 150);

    if (verbose) {
        int edge_count = cv::countNonZero(edges);
        std::cout << "Preprocessing: " << edge_count
                  << " edge pixels found" << std::endl;
    }

    return edges;
}