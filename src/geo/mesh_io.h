#pragma once

#include "core/math.h"
#include <cstdint>
#include <string>
#include <vector>

namespace tf {

struct RawTriMesh {
    std::vector<Vec3f> positions;
    std::vector<uint32_t> indices;
    std::string error;
    bool ok() const { return error.empty() && !indices.empty(); }
};

struct ExportLayerMesh {
    std::string name;
    std::vector<Vec3f> positions;
    std::vector<std::vector<uint32_t>> faces; // quads / tris / ngons
};

// Fast loader supporting .obj, .stl (binary + ascii), .ply (binary_little_endian + ascii)
RawTriMesh loadReferenceMeshFile(const std::string& path);

// Export one or multiple layers to Wavefront OBJ with named objects/groups
bool exportLayersToObj(const std::string& path, const std::vector<ExportLayerMesh>& layers, std::string& outError);

} // namespace tf
