#ifndef HOUGH_H
#define HOUGH_H

#include <opencv2/opencv.hpp>
#include <vector>

struct HoughLine {
    double rho;
    double theta;
    int votes;
};

struct HoughParams {
    double theta_step_deg = 1.0;
    double rho_step = 1.0;
    int threshold = 80;
    int nms_neighborhood = 10;
    bool use_adaptive = true;
    double adaptive_ratio = 0.4;
    int adaptive_min_threshold = 20;
};

cv::Mat computeAccumulator(const cv::Mat &edges, const HoughParams &params,
                           int &rho_max);

std::vector<HoughLine> extractPeaks(const cv::Mat &accumulator,
                                    const HoughParams &params, int rho_max);

std::vector<HoughLine> houghTransform(const cv::Mat &edges,
                                      const HoughParams &params);

void drawLines(cv::Mat &image, const std::vector<HoughLine> &lines,
               const cv::Scalar &color = cv::Scalar(0, 0, 255));

#endif // HOUGH_H