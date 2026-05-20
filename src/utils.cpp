#include "utils.h"
#include <iostream>

cv::Mat preprocessImage(const cv::Mat& input, bool verbose) {
    cv::Mat gray, blurred, edges;

    // 1. Grayscale'e çevir (zaten gri ise dokunma)
    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = input.clone();
    }

    // 2. Hafif blur: anti-aliasing pürüzlerini azaltır (median noise'a iyi)
    cv::medianBlur(gray, blurred, 3);

    // 3. Canny edge detection: içi dolu şekli kenar çizgisine indirger
    //    Eşikler: düşük=50, yüksek=150 (standart başlangıç)
    cv::Canny(blurred, edges, 50, 150);

    if (verbose) {
        int edge_count = cv::countNonZero(edges);
        std::cout << "Preprocessing: " << edge_count
                  << " edge pixels found" << std::endl;
    }

    return edges;
}