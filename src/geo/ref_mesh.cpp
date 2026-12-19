#include "geo/ref_mesh.h"
#include "geo/hard_surface.h"
#include "core/thread_pool.h"

#include <chrono>

namespace tf {

void RefMesh::clear() {
    m_name.clear();
    m_positions.clear();
    m_indices.clear();
    m_vertexNormals.clear();
    m_gpuVertices.clear();
    m_chunkIndices.clear();
    m_chunks.clear();
    m_bvh.clear();
    m_featureEdges.clear();
    m_featureCorners.clear();
    m_bounds = {};
    m_bvhBuildMs = 0.0;
    m_featureDetectMs = 0.0;
}

void RefMesh::setMesh(std::vector<Vec3f> positions, std::vector<uint32_t> indices, const std::string& name) {
    clear();
    m_positions = std::move(positions);
    m_indices = std::move(indices);
    m_name = name;

    if (m_positions.empty() || m_indices.size() < 3) return;

    // Normalize/center scale check? Keep exact CAD coordinates (hard-surface accuracy!)
    for (const Vec3f& p : m_positions) m_bounds.expand(p);

    auto t0 = std::chrono::steady_clock::now();
    m_bvh.build(m_positions, m_indices);
    auto t1 = std::chrono::steady_clock::now();
    m_bvhBuildMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    buildSpatialChunks();
    computeNormalsAndGpuBuffers();
    rebuildFeatureEdges(m_featureThresholdDeg);
}

void RefMesh::buildSpatialChunks() {
    m_chunks.clear();
    const auto& order = m_bvh.triOrder();
    const uint32_t totalTris = static_cast<uint32_t>(order.size());
    m_chunkIndices.resize(static_cast<size_t>(totalTris) * 3);

    // 65,536 triangles per spatial chunk for ultra-fast frustum culling on massive meshes
    constexpr uint32_t kTrisPerChunk = 65536;
    const uint32_t chunkCount = (totalTris + kTrisPerChunk - 1) / kTrisPerChunk;
    m_chunks.resize(chunkCount);

    parallelFor(chunkCount, 1, [&](size_t cBegin, size_t cEnd) {
        for (size_t c = cBegin; c < cEnd; ++c) {
            uint32_t startTri = static_cast<uint32_t>(c) * kTrisPerChunk;
            uint32_t count = std::min(kTrisPerChunk, totalTris - startTri);
            AABBf box;
            for (uint32_t k = 0; k < count; ++k) {
                uint32_t origTri = order[startTri + k];
                uint32_t i0 = m_indices[origTri * 3 + 0];
                uint32_t i1 = m_indices[origTri * 3 + 1];
                uint32_t i2 = m_indices[origTri * 3 + 2];
                size_t dst = static_cast<size_t>(startTri + k) * 3;
                m_chunkIndices[dst + 0] = i0;
                m_chunkIndices[dst + 1] = i1;
                m_chunkIndices[dst + 2] = i2;
                box.expand(m_positions[i0]);
                box.expand(m_positions[i1]);
                box.expand(m_positions[i2]);
            }
            m_chunks[c] = MeshChunk{startTri * 3, count * 3, box};
        }
    });
}

void RefMesh::computeNormalsAndGpuBuffers() {
    const size_t vCount = m_positions.size();
    const size_t triCount = m_indices.size() / 3;
    m_vertexNormals.assign(vCount, Vec3f{0.0f, 0.0f, 0.0f});

    // Area-weighted face normal accumulation
    for (size_t t = 0; t < triCount; ++t) {
        uint32_t i0 = m_indices[t * 3 + 0];
        uint32_t i1 = m_indices[t * 3 + 1];
        uint32_t i2 = m_indices[t * 3 + 2];
        Vec3f fn = cross(m_positions[i1] - m_positions[i0], m_positions[i2] - m_positions[i0]);
        m_vertexNormals[i0] += fn;
        m_vertexNormals[i1] += fn;
        m_vertexNormals[i2] += fn;
    }

    m_gpuVertices.resize(vCount);
    parallelFor(vCount, 8192, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            Vec3f n = normalize(m_vertexNormals[i]);
            m_vertexNormals[i] = n;
            const Vec3f& p = m_positions[i];
            m_gpuVertices[i] = RefGpuVertex{p.x, p.y, p.z, packNormalOct(n), 0u};
        }
    });
}

void RefMesh::rebuildFeatureEdges(float dihedralThresholdDeg) {
    m_featureThresholdDeg = dihedralThresholdDeg;
    if (m_positions.empty() || m_indices.size() < 3) return;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> vertexFeatureMask;
    detectHardSurfaceFeatures(m_positions, m_indices, dihedralThresholdDeg,
                              m_featureEdges, m_featureCorners, vertexFeatureMask);
    auto t1 = std::chrono::steady_clock::now();
    m_featureDetectMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (vertexFeatureMask.size() == m_gpuVertices.size()) {
        for (size_t i = 0; i < m_gpuVertices.size(); ++i) {
            m_gpuVertices[i].flags = static_cast<uint32_t>(vertexFeatureMask[i]) * 257u;
        }
    }
}

RayHit RefMesh::raycast(const Rayf& ray, float maxT) const {
    RayHit hit = m_bvh.raycast(ray, m_positions, m_indices, maxT);
    if (hit.hit) {
        hit.normal = interpolatedNormal(hit.triIndex, hit.u, hit.v);
    }
    return hit;
}

ClosestPointHit RefMesh::closestPoint(const Vec3f& p, float maxDist) const {
    ClosestPointHit hit = m_bvh.closestPoint(p, m_positions, m_indices, maxDist);
    if (hit.valid) {
        hit.normal = interpolatedNormal(hit.triIndex, hit.u, hit.v);
    }
    return hit;
}

Vec3f RefMesh::interpolatedNormal(uint32_t triIndex, float u, float v) const {
    uint32_t i0 = m_indices[triIndex * 3 + 0];
    uint32_t i1 = m_indices[triIndex * 3 + 1];
    uint32_t i2 = m_indices[triIndex * 3 + 2];
    float w = 1.0f - u - v;
    return normalize(m_vertexNormals[i0] * w + m_vertexNormals[i1] * u + m_vertexNormals[i2] * v);
}

} // namespace tf
