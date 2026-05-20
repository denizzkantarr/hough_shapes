# Geometric Shape Detection Using the Hough Transform

A C++/OpenCV implementation of a complete geometric shape detection
pipeline based **only on line detection via the Hough Transform**.
The system takes a binary or grayscale image as input and classifies the
dominant shape as **Triangle**, **Square**, **Rectangle**,
**Quadrilateral**, or **Unknown**.

This project is the submission for the graduate assignment
*“Geometric Shape Detection Using Hough Transform”* (CENG 503).
It implements every stage of the pipeline from scratch (including the
Hough accumulator, peak detection, line merging, intersection, vertex
filtering, and classification) without relying on any high-level shape
or contour API from OpenCV.

---

## 1. Problem Statement

Given a binary image of a 2D geometric shape, the goal is to:

1. Detect straight lines using the Hough Transform.
2. Use **only** those detected lines to infer and classify the shape.

The assignment explicitly forbids:

- Connected component labeling
- Contour-based methods (e.g. `cv::findContours`)
- Region growing / segmentation-based extraction

Allowed preprocessing:

- Noise removal (median filter)
- Morphological operations
- Edge detection (Canny)

This implementation respects all of these constraints. OpenCV is used
only for I/O, basic preprocessing (grayscale, blur, Canny), drawing,
and matrix containers — **never** for shape extraction.

---

## 2. Algorithm Pipeline

The full pipeline is implemented in `detectShapeFromMat()` inside
`src/shape_detect.cpp`. Each stage corresponds to one module of the
codebase:

```
Input image
   │
   ▼
[1] Preprocessing         (src/utils.cpp)
   │      grayscale → median blur → Canny
   ▼
Binary edge map
   │
   ▼
[2] Hough Transform       (src/hough.cpp)
   │      accumulator voting in (rho, theta)
   ▼
Accumulator
   │
   ▼
[3] Peak Detection        (src/hough.cpp)
   │      adaptive threshold + non-maximum suppression
   ▼
Raw lines
   │
   ▼
[4] Line Merging          (src/line_ops.cpp)
   │      vote-weighted clustering in (rho, theta) with wrap handling
   ▼
Merged lines
   │
   ▼
[5] Intersections         (src/line_ops.cpp)
   │      pairwise solve, keep vertices near image bounds
   ▼
Candidate vertices
   │
   ▼
[6] Vertex Filtering &    (src/shape_detect.cpp)
    Sorting                clockwise ordering around centroid
   │
   ▼
[7] Shape Classification  (src/shape_detect.cpp)
          n=3   → Triangle
          n=4   → Square / Rectangle / Quadrilateral
          other → Unknown
```

### 2.1 Preprocessing

`preprocessImage()` converts the input to grayscale, applies a
`medianBlur(3×3)` to suppress salt-and-pepper noise, and runs
`Canny(50, 150)` to produce a thin binary edge map. The Canny step is
crucial because filled shapes would otherwise vote for many redundant
lines through their interior.

### 2.2 Hough Transform (custom)

A line is represented in **Hessian normal form**:

```
x · cos(θ) + y · sin(θ) = ρ
```

For each edge pixel `(x, y)` and each `θ ∈ [0°, 180°)`, the
corresponding `ρ` is computed and a vote is cast into a 2D accumulator
`A[ρ, θ]`. `theta_step_deg = 1.0` and `rho_step = 1.0` are used by
default.

This is implemented manually in `computeAccumulator()` — no
`cv::HoughLines` call.

### 2.3 Peak Detection with Adaptive Threshold

`extractPeaks()` walks the accumulator and keeps cells that are:

1. Above an **effective threshold**.
2. A **local maximum** within an `nms_neighborhood × nms_neighborhood`
   window (Non-Maximum Suppression).

The effective threshold is **adaptive**:

```
adaptive    = round(max_votes × adaptive_ratio)
effective   = clamp(adaptive, adaptive_min_threshold, threshold)
```

Why adaptive?
A fixed vote threshold either misses small shapes (too high) or
explodes the number of false lines on large shapes (too low). Scaling
with the maximum accumulator value automatically adapts to each
image’s scale, while the lower/upper clamps prevent the threshold from
collapsing to noise or saturating on dense edges.

### 2.4 Line Merging

The raw peaks usually contain several near-duplicate lines per real
edge (because of pixel-wise voting and a thick Canny response).
`mergeLines()` clusters lines that are close in both `ρ` and `θ`, and
replaces each cluster with a **vote-weighted average** representative.

Two technical details worth noting:

- **Wrap handling on `θ`:** `θ = 179°` and `θ = 1°` represent almost
  the same direction, so the angular distance is computed circularly.
- **Sign ambiguity on `ρ`:** when `θ` jumps by ~180°, `ρ` flips sign
  for the same physical line. Both `|ρ_a − ρ_b|` and `|ρ_a + ρ_b|` are
  considered when comparing two lines.

### 2.5 Intersection Detection

Every pair of merged lines is intersected analytically by solving the
2×2 system

```
[cos θ₁   sin θ₁] [x]   [ρ₁]
[cos θ₂   sin θ₂] [y] = [ρ₂]
```

Parallel lines (zero determinant) are rejected. Only intersections
that fall **inside the image (plus a small margin)** are kept — this
discards vertices at infinity that arise from nearly-parallel sides.

### 2.6 Vertex Sorting and Shape Classification

Surviving vertices are ordered clockwise around their centroid using
`atan2`, so that consecutive vertices form actual polygon edges.
`classifyShape()` then applies geometric rules:

- `n == 3` → **Triangle**
- `n == 4` → compute the four interior angles and side lengths
  - All angles ≈ 90° (±15° tolerance):
    - `max_side / min_side < 1.2` → **Square**
    - otherwise → **Rectangle**
  - Otherwise → **Quadrilateral**
- Any other count → `Unknown (N vertices)`

This rule set is intentionally simple but robust: it relies only on
geometric invariants (angles and side ratios), not on training data.

---

## 3. Project Structure

```
hough_shapes/
├── CMakeLists.txt
├── include/
│   ├── hough.h           # Hough transform API & parameters
│   ├── line_ops.h        # Line merging & intersection API
│   ├── shape_detect.h    # Shape classification & end-to-end pipeline
│   └── utils.h           # Preprocessing helper
├── src/
│   ├── hough.cpp         # Accumulator + adaptive-threshold peaks + NMS
│   ├── line_ops.cpp      # Merging (cluster + weighted avg) + intersection
│   ├── shape_detect.cpp  # Vertex sorting, classifier, pipeline glue
│   ├── utils.cpp         # Grayscale + median blur + Canny
│   └── main.cpp          # Batch evaluation (clean + noisy modes)
└── data/
    └── shapes-dataset/   # External dataset (see Section 6)
```

---

## 4. Build Instructions

### Requirements

- C++17 compiler (Clang or GCC)
- CMake ≥ 3.10
- OpenCV ≥ 4.x (tested with the system OpenCV via `find_package`)

### Build

```bash
cmake -S . -B build
cmake --build build
```

### Run

```bash
./build/hough_shapes
```

By default the executable runs the batch evaluator (see Section 5) on
the dataset located at
`data/shapes-dataset/2D_Geometric_Shapes_Dataset/`.

---

## 5. Batch Evaluation

`src/main.cpp` is configured as a self-contained evaluator that:

1. Iterates the dataset classes (`triangle`, `square`, `rectangle`).
2. Runs the full pipeline on the first `max_per_class = 100` images of
   each class.
3. Repeats the evaluation in two modes:
   - **CLEAN** — original images.
   - **NOISY** — same images with 1% per-pixel salt-and-pepper noise
     applied (random seed fixed for reproducibility).
4. Reports per-class accuracy, overall accuracy, and a confusion matrix
   (true label → predicted distribution).

Example output:

```
=== SHAPE DETECTION BATCH EVAL ===

=== MODE: CLEAN ===
[Rectangle] accuracy: 91/100 (91.00%)
  Predictions: Rectangle=91  Unknown (2 vertices)=9
[Square]    accuracy: 100/100 (100.00%)
  Predictions: Square=100
[Triangle]  accuracy: 99/100 (99.00%)
  Predictions: Triangle=99  Unknown (6 vertices)=1

OVERALL: 290/300 (96.67%)

=== MODE: NOISY ===
[Rectangle] accuracy: 91/100 (91.00%)
[Square]    accuracy: 100/100 (100.00%)
[Triangle]  accuracy: 100/100 (100.00%)

OVERALL: 291/300 (97.00%)
```

### Summary of results

| Mode  | Triangle | Square | Rectangle | Overall |
|-------|----------|--------|-----------|---------|
| Clean | 99 %     | 100 %  | 91 %      | **96.67 %** |
| Noisy | 100 %    | 100 %  | 91 %      | **97.00 %** |

Key observations:

- Triangles and squares are detected almost perfectly.
- Rectangles are the weakest class: in 9/100 cases the pipeline
  recovers only 2 valid vertices (typically when two of the four sides
  share very similar angles, so the merger collapses them into a
  single line).
- Performance is **stable under 1% salt-and-pepper noise**, which
  confirms that the median blur + Canny + adaptive threshold
  combination is robust to mild pixel-level corruption.

---

## 6. Dataset

The 2D Geometric Shapes Dataset by Khalid1G is used:

- Source: <https://github.com/Khalid1G/shapes-dataset>
- Each class contains thousands of binary PNG images (triangles,
  squares, rectangles, plus many others).

The dataset is **not** committed to this repository (it lives under
`data/shapes-dataset/` and is ignored by `.gitignore`). To reproduce
the evaluation, clone it manually:

```bash
git clone https://github.com/Khalid1G/shapes-dataset.git data/shapes-dataset
```

---

## 7. Configuration

All tunable parameters live in two structs:

`HoughParams` (in `include/hough.h`):

| Parameter                  | Default | Meaning |
|----------------------------|---------|---------|
| `theta_step_deg`           | 1.0     | Angular resolution of the accumulator (deg). |
| `rho_step`                 | 1.0     | Distance resolution of the accumulator (pixels). |
| `threshold`                | 30 (in pipeline) | Fixed vote threshold / adaptive upper bound. |
| `nms_neighborhood`         | 10      | Half-window size for non-maximum suppression. |
| `use_adaptive`             | true    | Enable adaptive thresholding. |
| `adaptive_ratio`           | 0.30    | Fraction of `max(accumulator)` used as candidate threshold. |
| `adaptive_min_threshold`   | 15      | Lower bound for the adaptive threshold. |

`MergeParams` (in `include/line_ops.h`):

| Parameter              | Default | Meaning |
|------------------------|---------|---------|
| `rho_threshold`        | 20.0    | Pixel tolerance for merging lines. |
| `theta_threshold_deg`  | 10.0    | Angular tolerance for merging lines (deg). |

---

## 8. Strengths and Limitations

**Strengths**

- Pure Hough-based pipeline; no contours, no CCL, no region growing.
- Adaptive vote threshold makes the system scale-aware: it works on
  both small and large shapes without manual retuning.
- Robust to 1% pixel-level noise (median blur + clamped adaptive
  threshold + line clustering all help).
- Classification rule is based on **geometric invariants** (interior
  angles, side ratio), not on a trained model — fully explainable.

**Limitations**

- Rectangle recall drops when two adjacent sides have nearly identical
  Hough parameters and are merged into one. A class-adaptive merging
  tolerance (smaller for elongated shapes) would help.
- Only one shape per image is assumed. Multi-shape grouping is left
  as future work (the assignment’s optional “other polygons” item).
- The square/rectangle decision uses a fixed ratio threshold (1.2);
  borderline cases (e.g. ratio ≈ 1.18) can flip depending on edge
  detection jitter.

---

## 9. Future Work

- Vertex completion for the “2-vertex rectangle” failure mode: when
  fewer than 4 vertices survive, infer the missing corners from
  parallel-line pairs.
- Class-adaptive merging tolerances.
- Multi-shape vertex grouping for images containing more than one
  polygon (optional requirement of the assignment).
- Quantitative noise sweep (e.g. 1 %, 3 %, 5 %, 10 % salt-and-pepper)
  for a richer robustness analysis.

---

## 10. License and Attribution

- Source code: original work for CENG 503, free to use for academic
  purposes.
- Dataset: see <https://github.com/Khalid1G/shapes-dataset> for the
  license of the underlying images.
