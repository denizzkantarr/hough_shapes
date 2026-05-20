#ifndef LINE_OPS_H
#define LINE_OPS_H

#include "hough.h"
#include <vector>

// Yakın çizgileri birleştirmek için eşik değerleri
struct MergeParams {
    double rho_threshold = 20.0;        // piksel: bu kadar yakınsa aynı çizgi
    double theta_threshold_deg = 10.0;  // derece: bu kadar yakınsa aynı açı
};

// Yakın (rho, theta) çizgilerini tek temsilciye indirir
std::vector<HoughLine> mergeLines(const std::vector<HoughLine>& lines,
                                  const MergeParams& params);

                                  // Bir köşe noktası (iki çizginin kesişimi)
struct Vertex {
    double x, y;
};

// İki çizginin kesişim noktasını hesaplar.
// Paralel iseler false döner.
bool computeIntersection(const HoughLine& l1, const HoughLine& l2,
                         Vertex& out);

// Tüm çizgi çiftlerinin geçerli kesişimlerini bulur.
// Görüntü sınırları içindeki kesişimleri döndürür (küçük bir marj ile).
std::vector<Vertex> findIntersections(const std::vector<HoughLine>& lines,
                                      int img_width, int img_height,
                                      double margin = 5.0);
#endif // LINE_OPS_H