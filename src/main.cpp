#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <map>
#include "shape_detect.h"

namespace fs = std::filesystem;

int main()
{
    std::cout << "=== BATCH EVALUATION ===" << std::endl;

    std::string base = "data/shapes-dataset/2D_Geometric_Shapes_Dataset/";

    // Test edilecek sınıflar: klasör adı -> beklenen şekil tipi
    std::map<std::string, std::string> classes = {
        {"triangle", "Triangle"},
        {"square", "Square"},
        {"rectangle", "Rectangle"}};

    int max_per_class = 2;

    int total = 0, correct = 0;

    for (const auto &[folder, expected] : classes)
    {
        std::string dir = base + folder;
        int class_total = 0, class_correct = 0;

        // Confusion: bu sınıf neye karışıyor?
        std::map<std::string, int> confusion;

        if (!fs::exists(dir))
        {
            std::cerr << "Folder not found: " << dir << std::endl;
            continue;
        }

        for (const auto &entry : fs::directory_iterator(dir))
        {
            if (entry.path().extension() != ".png")
                continue;
            if (class_total >= max_per_class)
                break;

            DetectedShape result = detectShapeFromImage(entry.path().string(), false);
            confusion[result.type]++;

            class_total++;
            total++;
            if (result.type == expected)
            {
                class_correct++;
                correct++;
            }
        }

        // Sınıf raporu
        double acc = class_total > 0 ? 100.0 * class_correct / class_total : 0;
        std::cout << "\n[" << expected << "] accuracy: "
                  << class_correct << "/" << class_total
                  << " (" << acc << "%)" << std::endl;
        std::cout << "  Predictions: ";
        for (const auto &[pred, count] : confusion)
        {
            std::cout << pred << "=" << count << "  ";
        }
        std::cout << std::endl;
    }

    // Genel rapor
    double overall = total > 0 ? 100.0 * correct / total : 0;
    std::cout << "\n=== OVERALL: " << correct << "/" << total
              << " (" << overall << "%) ===" << std::endl;

    return 0;
}