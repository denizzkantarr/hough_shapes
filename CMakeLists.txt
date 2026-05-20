cmake_minimum_required(VERSION 3.10)
project(HoughShapes)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${CMAKE_SOURCE_DIR}/include)

# Dosyalari acikca listele (yeni dosya ekleyince buraya ekle)
add_executable(hough_shapes
    src/main.cpp
    src/hough.cpp
    src/line_ops.cpp
    src/utils.cpp
    src/shape_detect.cpp
)

target_link_libraries(hough_shapes ${OpenCV_LIBS})