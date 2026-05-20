#ifndef LINE_OPS_H
#define LINE_OPS_H

#include "hough.h"
#include <vector>

// Thresholds for line merging.
struct MergeParams {
    double rho_threshold = 20.0;       // Pixels.
    double theta_threshold_deg = 10.0; // Degrees.
};

// Merges nearby (rho, theta) lines.
std::vector<HoughLine> mergeLines(const std::vector<HoughLine>& lines,
                                  const MergeParams& params);

// Vertex from two-line intersection.
struct Vertex {
    double x, y;
};

// Returns false for parallel lines.
bool computeIntersection(const HoughLine& l1, const HoughLine& l2,
                         Vertex& out);

// Finds intersections inside image bounds (with margin).
std::vector<Vertex> findIntersections(const std::vector<HoughLine>& lines,
                                      int img_width, int img_height,
                                      double margin = 5.0);
#endif // LINE_OPS_H