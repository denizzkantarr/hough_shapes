#include "hough.h"
#include <cmath>

cv::Mat computeAccumulator(const cv::Mat &edges, const HoughParams &params,
                           int &rho_max)
{
    int H = edges.rows;
    int W = edges.cols;
    rho_max = cvRound(std::sqrt(H * H + W * W));

    int num_theta = cvRound(180.0 / params.theta_step_deg);
    int num_rho = 2 * rho_max + 1;

    cv::Mat accumulator = cv::Mat::zeros(num_rho, num_theta, CV_32S);

    std::vector<double> cos_t(num_theta), sin_t(num_theta);
    for (int t = 0; t < num_theta; t++)
    {
        double theta_rad = t * params.theta_step_deg * CV_PI / 180.0;
        cos_t[t] = std::cos(theta_rad);
        sin_t[t] = std::sin(theta_rad);
    }

    for (int y = 0; y < H; y++)
    {
        for (int x = 0; x < W; x++)
        {
            if (edges.at<uchar>(y, x) == 0)
                continue;
            for (int t = 0; t < num_theta; t++)
            {
                double rho = x * cos_t[t] + y * sin_t[t];
                int rho_idx = cvRound(rho) + rho_max;
                if (rho_idx >= 0 && rho_idx < num_rho)
                {
                    accumulator.at<int>(rho_idx, t)++;
                }
            }
        }
    }
    return accumulator;
}

std::vector<HoughLine> extractPeaks(const cv::Mat &accumulator,
                                    const HoughParams &params, int rho_max)
{
    std::vector<HoughLine> lines;
    int num_rho = accumulator.rows;
    int num_theta = accumulator.cols;
    int nbh = params.nms_neighborhood;

    int effective_threshold = params.threshold;
    if (params.use_adaptive)
    {
        double max_val;
        cv::minMaxLoc(accumulator, nullptr, &max_val); // en yüksek oyu bul
        int adaptive = cvRound(max_val * params.adaptive_ratio);
        // Çok düşük olmasın diye bir taban koy (gürültüye karşı)
        effective_threshold = std::max(adaptive, 20);
    }
    std::cout << "[DEBUG] effective_threshold = " << effective_threshold
              << " (adaptive=" << params.use_adaptive << ")" << std::endl;

    for (int r = 0; r < num_rho; r++)
    {
        for (int t = 0; t < num_theta; t++)
        {
            int votes = accumulator.at<int>(r, t);
            if (votes < params.threshold)
                continue;

            bool is_local_max = true;
            for (int dr = -nbh; dr <= nbh && is_local_max; dr++)
            {
                for (int dt = -nbh; dt <= nbh; dt++)
                {
                    int rr = r + dr;
                    int tt = t + dt;
                    if (rr < 0 || rr >= num_rho || tt < 0 || tt >= num_theta)
                        continue;
                    if (accumulator.at<int>(rr, tt) > votes)
                    {
                        is_local_max = false;
                        break;
                    }
                }
            }
            if (!is_local_max)
                continue;

            HoughLine line;
            line.rho = (r - rho_max) * params.rho_step;
            line.theta = t * params.theta_step_deg * CV_PI / 180.0;
            line.votes = votes;
            lines.push_back(line);
        }
    }
    return lines;
}

std::vector<HoughLine> houghTransform(const cv::Mat &edges,
                                      const HoughParams &params)
{
    int rho_max;
    cv::Mat accumulator = computeAccumulator(edges, params, rho_max);
    return extractPeaks(accumulator, params, rho_max);
}

void drawLines(cv::Mat &image, const std::vector<HoughLine> &lines,
               const cv::Scalar &color)
{
    for (const auto &line : lines)
    {
        double a = std::cos(line.theta);
        double b = std::sin(line.theta);
        double x0 = a * line.rho;
        double y0 = b * line.rho;
        cv::Point pt1(cvRound(x0 + 1000 * (-b)), cvRound(y0 + 1000 * (a)));
        cv::Point pt2(cvRound(x0 - 1000 * (-b)), cvRound(y0 - 1000 * (a)));
        cv::line(image, pt1, pt2, color, 1, cv::LINE_AA);
    }
}