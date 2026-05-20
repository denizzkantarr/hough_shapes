#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <map>
#include <vector>
#include <algorithm>
#include <random>
#include <iomanip>
#include "shape_detect.h"

namespace fs = std::filesystem;

static cv::Mat addSaltPepperNoise(const cv::Mat &input, double noise_ratio, std::mt19937 &rng)
{
    cv::Mat noisy = input.clone();
    std::uniform_real_distribution<double> dist01(0.0, 1.0);

    for (int y = 0; y < noisy.rows; y++)
    {
        for (int x = 0; x < noisy.cols; x++)
        {
            if (dist01(rng) < noise_ratio)
            {
                // Flip binary pixel value.
                if (noisy.channels() == 1)
                {
                    uchar &p = noisy.at<uchar>(y, x);
                    p = 255 - p;
                }
                else
                {
                    cv::Vec3b &p = noisy.at<cv::Vec3b>(y, x);
                    p[0] = 255 - p[0];
                    p[1] = 255 - p[1];
                    p[2] = 255 - p[2];
                }
            }
        }
    }
    return noisy;
}

int main()
{
    std::cout << "=== SHAPE DETECTION BATCH EVAL ===" << std::endl;

    const std::string base = "data/shapes-dataset/2D_Geometric_Shapes_Dataset/";

    // Class folder -> expected label.
    const std::map<std::string, std::string> classes = {
        {"triangle", "Triangle"},
        {"square", "Square"},
        {"rectangle", "Rectangle"}};

    const int max_per_class = 100;
    const double noise_ratio = 0.01;

    std::mt19937 rng(42); // Reproducible random seed.

    for (bool noisy_eval : {false, true})
    {
        std::cout << "\n=== MODE: " << (noisy_eval ? "NOISY" : "CLEAN") << " ===" << std::endl;

        int total = 0, correct = 0;
        std::map<std::string, std::map<std::string, int>> confusion_matrix;

        for (const auto &[folder, expected] : classes)
        {
            std::string dir = base + folder;
            int class_total = 0, class_correct = 0;
            std::map<std::string, int> class_confusion;

            if (!fs::exists(dir))
            {
                std::cerr << "Folder not found: " << dir << std::endl;
                continue;
            }

            std::vector<fs::path> png_files;
            for (const auto &entry : fs::directory_iterator(dir))
            {
                if (entry.path().extension() == ".png")
                {
                    png_files.push_back(entry.path());
                }
            }
            std::sort(png_files.begin(), png_files.end());

            for (const auto &img_path : png_files)
            {
                if (class_total >= max_per_class)
                    break;

                cv::Mat input = cv::imread(img_path.string());
                if (input.empty())
                    continue;
                if (noisy_eval)
                    input = addSaltPepperNoise(input, noise_ratio, rng);

                DetectedShape result = detectShapeFromMat(input, false);
                std::string pred = result.type;

                class_confusion[pred]++;
                confusion_matrix[expected][pred]++;

                class_total++;
                total++;
                if (pred == expected)
                {
                    class_correct++;
                    correct++;
                }
            }

            double acc = class_total > 0 ? 100.0 * class_correct / class_total : 0.0;
            std::cout << "[" << expected << "] accuracy: "
                      << class_correct << "/" << class_total
                      << " (" << std::fixed << std::setprecision(2) << acc << "%)\n";
            std::cout << "  Predictions: ";
            for (const auto &[pred, count] : class_confusion)
            {
                std::cout << pred << "=" << count << "  ";
            }
            std::cout << std::endl;
        }

        double overall = total > 0 ? 100.0 * correct / total : 0.0;
        std::cout << "\nOVERALL: " << correct << "/" << total
                  << " (" << std::fixed << std::setprecision(2) << overall << "%)\n";

        std::cout << "Confusion Matrix (rows=true, cols=pred):" << std::endl;
        for (const auto &[expected, row] : confusion_matrix)
        {
            std::cout << "  " << expected << " -> ";
            for (const auto &[pred, c] : row)
            {
                std::cout << pred << ":" << c << " ";
            }
            std::cout << std::endl;
        }
    }

    return 0;
}