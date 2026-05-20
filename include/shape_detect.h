#ifndef SHAPE_DETECT_H
#define SHAPE_DETECT_H

#include "line_ops.h"
#include <vector>
#include <string>

// Tespit edilen bir şekil
struct DetectedShape {
    std::string type;             // "Triangle", "Square", "Rectangle", "Quadrilateral", "Unknown"
    std::vector<Vertex> vertices; // sıralı köşeler
};

// Köşeleri centroid etrafında saat yönünde sıralar
std::vector<Vertex> sortVerticesClockwise(const std::vector<Vertex>& vertices);

// Sıralı köşelerden şekli sınıflandırır
DetectedShape classifyShape(const std::vector<Vertex>& vertices);


// Tüm pipeline'ı tek çağrıda çalıştırır: görüntü yolu -> tespit edilen şekil.
// verbose=true ise ara adımları yazdırır.
DetectedShape detectShapeFromImage(const std::string& image_path,
                                   bool verbose = false);
#endif // SHAPE_DETECT_H