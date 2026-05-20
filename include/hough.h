#ifndef HOUGH_H
#define HOUGH_H

#include <opencv2/opencv.hpp>
#include <vector>

// Line in Hessian normal form: x*cos(theta) + y*sin(theta) = rho.
struct HoughLine {
    double rho;     // Distance from origin (pixels).
    double theta;   // Angle in radians.
    int votes;      // Accumulator votes.
};

// Hough transform parameters.
struct HoughParams {
    double theta_step_deg = 1.0;
    double rho_step = 1.0;
    int threshold = 80;               // Fixed threshold (or adaptive upper bound).
    int nms_neighborhood = 10;
    bool use_adaptive = true;
    double adaptive_ratio = 0.4;      // Fraction of max votes.
    int adaptive_min_threshold = 20;  // Adaptive lower bound.
};

// Builds the Hough accumulator from edge pixels.
cv::Mat computeAccumulator(const cv::Mat& edges, const HoughParams& params,
                           int& rho_max);

// Extracts line peaks using threshold + NMS.
std::vector<HoughLine> extractPeaks(const cv::Mat& accumulator,
                                    const HoughParams& params, int rho_max);

// Full Hough pipeline: edges -> lines.
std::vector<HoughLine> houghTransform(const cv::Mat& edges,
                                      const HoughParams& params);

// Draws detected lines on an image.
void drawLines(cv::Mat& image, const std::vector<HoughLine>& lines,
               const cv::Scalar& color = cv::Scalar(0, 0, 255));

#endif // HOUGH_H