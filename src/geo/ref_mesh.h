#pragma once

#include "core/math.h"
#include "geo/bvh.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tf {

struct FeatureEdge {
    uint32_t v0 = 0;
    uint32_t v1 = 0;
    float dihedralDeg = 0.0f;
};

struct MeshChunk {
    uint32_t indexOffset = 0; // in indices (multiple of 3)
    uint32_t indexCount = 0;
    AABBf bounds;
};

// Compact 20-byte GPU vertex for massive reference meshes
struct RefGpuVertex {
    float px, py, pz;
    uint32_t packedNormal; // Octahedral 2x16-bit signed normal
    uint32_t flags;        // low 16 bits: feature/curvature weight [0..65535]
};

class RefMesh {
public:
    void setMesh(std::vector<Vec3f> positions, std::vector<uint32_t> indices, const std::string& name);
    void clear();

    bool empty() const { return m_indices.empty(); }
    uint32_t vertexCount() const { return static_cast<uint32_t>(m_positions.size()); }
    uint32_t triangleCount() const { return static_cast<uint32_t>(m_indices.size() / 3); }
    const std::string& name() const { return m_name; }
    AABBf bounds() const { return m_bounds; }
    float boundingRadius() const { return m_bounds.valid() ? m_bounds.extent().length() * 0.5f : 1.0f; }

    const std::vector<Vec3f>& positions() const { return m_positions; }
    const std::vector<uint32_t>& indices() const { return m_indices; }
    const std::vector<Vec3f>& vertexNormals() const { return m_vertexNormals; }
    const std::vector<MeshChunk>& chunks() const { return m_chunks; }
    const std::vector<uint32_t>& chunkIndices() const { return m_chunkIndices; }
    const std::vector<RefGpuVertex>& gpuVertices() const { return m_gpuVertices; }
    const BVH& bvh() const { return m_bvh; }

    // Hard-surface detected features
    void rebuildFeatureEdges(float dihedralThresholdDeg);
    const std::vector<FeatureEdge>& featureEdges() const { return m_featureEdges; }
    const std::vector<Vec3f>& featureCorners() const { return m_featureCorners; }
    float featureAngleThresholdDeg() const { return m_featureThresholdDeg; }

    // Spatial queries
    RayHit raycast(const Rayf& ray, float maxT = std::numeric_limits<float>::infinity()) const;
    ClosestPointHit closestPoint(const Vec3f& p, float maxDist = std::numeric_limits<float>::infinity()) const;
    Vec3f interpolatedNormal(uint32_t triIndex, float u, float v) const;

    // Performance stats (milliseconds)
    double bvhBuildMs() const { return m_bvhBuildMs; }
    double featureDetectMs() const { return m_featureDetectMs; }

private:
    void computeNormalsAndGpuBuffers();
    void buildSpatialChunks();

    std::string m_name;
    std::vector<Vec3f> m_positions;
    std::vector<uint32_t> m_indices;
    std::vector<Vec3f> m_vertexNormals;
    std::vector<RefGpuVertex> m_gpuVertices;

    // Spatially reordered triangle index buffer split into 64K-tri frustum-cullable chunks
    std::vector<uint32_t> m_chunkIndices;
    std::vector<MeshChunk> m_chunks;

    BVH m_bvh;
    AABBf m_bounds;

    float m_featureThresholdDeg = 32.0f;
    std::vector<FeatureEdge> m_featureEdges;
    std::vector<Vec3f> m_featureCorners;

    double m_bvhBuildMs = 0.0;
    double m_featureDetectMs = 0.0;
};

} // namespace tf
