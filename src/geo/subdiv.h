#pragma once

#include "core/math.h"
#include "geo/retopo_mesh.h"
#include "geo/ref_mesh.h"

#include <cstdint>
#include <vector>

namespace tf {

struct DynamicSubdivSettings {
    bool enabled = false;        // Non-destructive toggle (Tab) — never mutates control cage!
    int levels = 2;              // 1..4 dynamic Catmull-Clark iterations
    bool shrinkwrapPreview = false; // Non-destructively project preview vertices onto RefMesh
    bool computeDeviation = false;  // Compute distance from dynamic SubD surface to RefMesh
    float deviationMaxScale = 0.03f; // Distance corresponding to red (1.0) in heatmap
};

struct SubdivOutput {
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<float> deviation;    // normalized [0..1] surface error per vertex
    std::vector<uint32_t> triIndices; // triangulated faces for GPU rendering
    std::vector<std::array<uint32_t, 4>> quads; // exact quad topology (available when level >= 1)

    float maxDeviation = 0.0f;
    float rmsDeviation = 0.0f;
    double evalMs = 0.0;
};

// Non-destructive dynamic Catmull-Clark evaluator with OpenSubdiv-compatible semi-sharp creases.
// Reads `cage` as const and NEVER mutates or bakes the control cage.
SubdivOutput evaluateDynamicSubdiv(
    const RetopoMesh& cage,
    const DynamicSubdivSettings& settings,
    const RefMesh* refMesh = nullptr);

} // namespace tf
