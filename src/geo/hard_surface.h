#pragma once

#include "core/math.h"
#include "geo/ref_mesh.h"

#include <cstdint>
#include <vector>

namespace tf {

// Parallel dihedral-angle hard-surface feature edge & corner extractor
void detectHardSurfaceFeatures(
    const std::vector<Vec3f>& positions,
    const std::vector<uint32_t>& indices,
    float dihedralThresholdDeg,
    std::vector<FeatureEdge>& outEdges,
    std::vector<Vec3f>& outCorners,
    std::vector<uint8_t>& outVertexMask);

struct FeatureSnapResult {
    bool snapped = false;
    bool isCorner = false;
    Vec3f position{};
    float distance = std::numeric_limits<float>::infinity();
};

// Snaps a world-space point onto the nearest detected hard-surface corner or feature ridge
// within `maxDist` using double-precision segment projection.
FeatureSnapResult snapToHardSurfaceFeature(
    const RefMesh& refMesh,
    const Vec3f& point,
    float maxDist);

// Double-precision PCA best-fit plane for a set of 3D points (Jacobi 3x3 eigensolver)
Planed fitBestPlanePCA(const std::vector<Vec3f>& points);

struct Lined {
    Vec3d point{0.0, 0.0, 0.0};
    Vec3d dir{1.0, 0.0, 0.0};
};

// Double-precision PCA best-fit 3D line (largest eigenvector of covariance matrix)
Lined fitBestLinePCA(const std::vector<Vec3f>& points);

} // namespace tf
