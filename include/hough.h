#ifndef HOUGH_H
#define HOUGH_H

#include <opencv2/opencv.hpp>
#include <vector>

// Bir çizgiyi Hessian Normal Form'da temsil eder: x*cos(theta) + y*sin(theta) = rho
struct HoughLine {
    double rho;     // orijinden uzaklık (piksel)
    double theta;   // radyan cinsinden açı
    int votes;      // accumulator'da aldığı oy sayısı
};

// Hough Transform parametrelerini tutan yapı
struct HoughParams {
    double theta_step_deg = 1.0;
    double rho_step = 1.0;
    int threshold = 80;            // sabit eşik (adaptive kapalıysa kullanılır)
    int nms_neighborhood = 10;
    bool use_adaptive = true;      // YENİ: adaptive threshold aç/kapa
    double adaptive_ratio = 0.4;   // YENİ: max oyun %40'ı eşik olur
};

// ---- Ana fonksiyonlar (hough.cpp içinde implemente edilecek) ----

// 1. Edge görüntüsünden accumulator array oluşturur (voting)
cv::Mat computeAccumulator(const cv::Mat& edges, const HoughParams& params,
                           int& rho_max);

// 2. Accumulator'dan peak'leri (çizgileri) çıkarır (threshold + NMS)
std::vector<HoughLine> extractPeaks(const cv::Mat& accumulator,
                                    const HoughParams& params, int rho_max);

// 3. Tüm pipeline: edges -> lines
std::vector<HoughLine> houghTransform(const cv::Mat& edges,
                                      const HoughParams& params);

// 4. Bulunan çizgileri görüntü üzerine çizer (görselleştirme)
void drawLines(cv::Mat& image, const std::vector<HoughLine>& lines,
               const cv::Scalar& color = cv::Scalar(0, 0, 255));

#endif // HOUGH_H