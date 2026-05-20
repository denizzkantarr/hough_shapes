#ifndef SHAPE_DETECT_H
#define SHAPE_DETECT_H

#include "line_ops.h"
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

// Shape detection result.
struct DetectedShape {
    std::string type;             // Triangle, Square, Rectangle, Quadrilateral, Unknown.
    std::vector<Vertex> vertices; // Ordered vertices.
};

// Sorts vertices clockwise around centroid.
std::vector<Vertex> sortVerticesClockwise(const std::vector<Vertex>& vertices);

// Classifies a shape from ordered vertices.
DetectedShape classifyShape(const std::vector<Vertex>& vertices);


// Runs the full pipeline from image path.
DetectedShape detectShapeFromImage(const std::string& image_path,
                                   bool verbose = false);

// Runs the full pipeline from an image matrix.
DetectedShape detectShapeFromMat(const cv::Mat& input, bool verbose = false);
#endif // SHAPE_DETECT_H