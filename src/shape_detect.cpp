#include "shape_detect.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include "hough.h"
#include "utils.h"
#include <iostream>

// Euclidean distance.
static double dist(const Vertex& a, const Vertex& b) {
    return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

std::vector<Vertex> sortVerticesClockwise(const std::vector<Vertex>& vertices) {
    if (vertices.size() < 3) return vertices;

    double cx = 0, cy = 0;
    for (const auto& v : vertices) { cx += v.x; cy += v.y; }
    cx /= vertices.size();
    cy /= vertices.size();

    std::vector<Vertex> sorted = vertices;
    std::sort(sorted.begin(), sorted.end(),
              [cx, cy](const Vertex& a, const Vertex& b) {
                  double angA = std::atan2(a.y - cy, a.x - cx);
                  double angB = std::atan2(b.y - cy, b.x - cx);
                  return angA < angB;
              });

    return sorted;
}

DetectedShape classifyShape(const std::vector<Vertex>& raw_vertices) {
    DetectedShape shape;
    shape.vertices = sortVerticesClockwise(raw_vertices);
    int n = shape.vertices.size();

    if (n == 3) {
        shape.type = "Triangle";
        return shape;
    }

    if (n == 4) {
        std::vector<double> sides(4);
        for (int i = 0; i < 4; i++) {
            sides[i] = dist(shape.vertices[i], shape.vertices[(i + 1) % 4]);
        }

        std::vector<double> angles(4);
        for (int i = 0; i < 4; i++) {
            const Vertex& prev = shape.vertices[(i + 3) % 4];
            const Vertex& curr = shape.vertices[i];
            const Vertex& next = shape.vertices[(i + 1) % 4];

            double v1x = prev.x - curr.x, v1y = prev.y - curr.y;
            double v2x = next.x - curr.x, v2y = next.y - curr.y;

            double dot = v1x * v2x + v1y * v2y;
            double mag1 = std::sqrt(v1x * v1x + v1y * v1y);
            double mag2 = std::sqrt(v2x * v2x + v2y * v2y);
            double cos_angle = dot / (mag1 * mag2);
            // Numeric safety for acos.
            cos_angle = std::max(-1.0, std::min(1.0, cos_angle));
            angles[i] = std::acos(cos_angle) * 180.0 / CV_PI;
        }

        // Check near-right angles.
        bool all_right = std::all_of(angles.begin(), angles.end(),
                                     [](double a) { return std::fabs(a - 90.0) < 15.0; });

        if (all_right) {
            double min_side = *std::min_element(sides.begin(), sides.end());
            double max_side = *std::max_element(sides.begin(), sides.end());
            double ratio = max_side / min_side;

            if (ratio < 1.2) {
                shape.type = "Square";
            } else {
                shape.type = "Rectangle";
            }
        } else {
            shape.type = "Quadrilateral";
        }
        return shape;
    }

    shape.type = "Unknown (" + std::to_string(n) + " vertices)";
    return shape;
}
DetectedShape detectShapeFromMat(const cv::Mat& input, bool verbose) {
    DetectedShape empty;
    empty.type = "Unknown";

    if (input.empty()) {
        if (verbose) std::cerr << "Could not load image matrix." << std::endl;
        return empty;
    }

    cv::Mat edges = preprocessImage(input, false);

    HoughParams params;
    params.threshold = 30;
    params.nms_neighborhood = 10;
    params.use_adaptive = true;
    params.adaptive_ratio = 0.30;
    params.adaptive_min_threshold = 15;
    std::vector<HoughLine> lines = houghTransform(edges, params);

    MergeParams merge_params;
    merge_params.rho_threshold = 20.0;
    merge_params.theta_threshold_deg = 10.0;
    std::vector<HoughLine> merged = mergeLines(lines, merge_params);

    std::vector<Vertex> vertices = findIntersections(merged, edges.cols, edges.rows);

    DetectedShape shape = classifyShape(vertices);

    if (verbose) {
        std::cout << "Detected: " << shape.type
                  << " (" << merged.size() << " merged lines, "
                  << vertices.size() << " vertices)" << std::endl;
    }

    return shape;
}

DetectedShape detectShapeFromImage(const std::string& image_path, bool verbose) {
    cv::Mat input = cv::imread(image_path);
    if (input.empty()) {
        DetectedShape empty;
        empty.type = "Unknown";
        if (verbose) std::cerr << "Could not load: " << image_path << std::endl;
        return empty;
    }
    return detectShapeFromMat(input, verbose);
}