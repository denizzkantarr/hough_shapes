#include "line_ops.h"
#include <cmath>
#include <algorithm>

// İki açı arasındaki dairesel farkı hesaplar (0-180 derece sisteminde).
// 0° ve 180° aynı yöndür (fark ~0). Ama 0° ve 90° FARKLIDIR (fark 90°).
static double angleDiff(double t1, double t2) {
    double diff = std::fabs(t1 - t2);
    // Sadece 180° (pi) civarı atlamayı düzelt: 179° ile 1° → 2° fark
    if (diff > CV_PI / 2.0) {
        diff = CV_PI - diff;
    }
    return diff;
}

// İki çizgi aynı kümeye ait mi?
static bool isSameLine(const HoughLine& a, const HoughLine& b,
                       const MergeParams& params) {
    double theta_thresh_rad = params.theta_threshold_deg * CV_PI / 180.0;

    double dtheta = angleDiff(a.theta, b.theta);
    if (dtheta > theta_thresh_rad) return false;

    // Açılar yakınsa rho farkına bak.
    // Not: theta'lar 0/180 sınırında ise rho işareti ters olabilir,
    // bu yüzden hem dogrudan hem işaret-çevrilmiş farka bakıyoruz.
    double drho_direct = std::abs(a.rho - b.rho);
    double drho_flipped = std::abs(a.rho + b.rho);
    double drho = std::min(drho_direct, drho_flipped);

    return drho < params.rho_threshold;
}

std::vector<HoughLine> mergeLines(const std::vector<HoughLine>& lines,
                                  const MergeParams& params) {
    if (lines.empty()) return {};

    // 1. Oy sayısına göre büyükten küçüğe sırala
    std::vector<HoughLine> sorted = lines;
    std::sort(sorted.begin(), sorted.end(),
              [](const HoughLine& a, const HoughLine& b) {
                  return a.votes > b.votes;
              });

    // 2. Her çizgiyi bir kümeye ata
    std::vector<bool> used(sorted.size(), false);
    std::vector<HoughLine> merged;

    for (size_t i = 0; i < sorted.size(); i++) {
        if (used[i]) continue;

        // Yeni küme: i'inci çizgiyi merkez al
        double sum_rho = 0, sum_theta = 0;
        int sum_votes = 0;
        int count = 0;

        // theta ortalaması için referans (dairesel sorunları azaltır)
        double ref_theta = sorted[i].theta;

        for (size_t j = i; j < sorted.size(); j++) {
            if (used[j]) continue;
            if (isSameLine(sorted[i], sorted[j], params)) {
                used[j] = true;

                double rho_j = sorted[j].rho;
                double theta_j = sorted[j].theta;

                // --- Dairesel duzeltme ---
                // Eğer theta_j referanstan ~180° uzaksa, theta'yı pi kaydır
                // ve rho işaretini çevir (aynı çizgiyi temsil eder)
                if (std::fabs(theta_j - ref_theta) > CV_PI / 2.0) {
                    if (theta_j > ref_theta) {
                        theta_j -= CV_PI;
                    } else {
                        theta_j += CV_PI;
                    }
                    rho_j = -rho_j;  // theta pi kayınca rho işareti döner
                }

                sum_rho   += rho_j   * sorted[j].votes;
                sum_theta += theta_j * sorted[j].votes;
                sum_votes += sorted[j].votes;
                count++;
            }
        }

        // 3. Oy ağırlıklı ortalama → temsilci çizgi
        HoughLine rep;
        rep.rho = sum_rho / sum_votes;
        rep.theta = sum_theta / sum_votes;
        rep.votes = sum_votes;
        merged.push_back(rep);
    }

    return merged;
}
bool computeIntersection(const HoughLine& l1, const HoughLine& l2,
                         Vertex& out) {
    double c1 = std::cos(l1.theta), s1 = std::sin(l1.theta);
    double c2 = std::cos(l2.theta), s2 = std::sin(l2.theta);

    double det = c1 * s2 - s1 * c2;

    // det ~0 ise paralel cizgiler, kesisim yok
    if (std::fabs(det) < 1e-9) return false;

    out.x = (l1.rho * s2 - l2.rho * s1) / det;
    out.y = (l2.rho * c1 - l1.rho * c2) / det;
    return true;
}

std::vector<Vertex> findIntersections(const std::vector<HoughLine>& lines,
                                      int img_width, int img_height,
                                      double margin) {
    std::vector<Vertex> vertices;

    // Tum cizgi ciftlerini dene
    for (size_t i = 0; i < lines.size(); i++) {
        for (size_t j = i + 1; j < lines.size(); j++) {
            Vertex v;
            if (!computeIntersection(lines[i], lines[j], v)) continue;

            // Kesisim goruntu sinirlari icinde mi? (kucuk marj ile)
            if (v.x >= -margin && v.x <= img_width + margin &&
                v.y >= -margin && v.y <= img_height + margin) {
                vertices.push_back(v);
            }
        }
    }

    return vertices;
}