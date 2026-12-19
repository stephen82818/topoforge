#pragma once

#include "core/math.h"
#include <cstdint>
#include <vector>

namespace tf {

struct alignas(32) BVHNode {
    AABBf bounds;
    uint32_t leftFirst = 0; // if triCount > 0: index into triIndices; else: left child node index (right = left + 1)
    uint32_t triCount = 0;

    bool isLeaf() const { return triCount > 0; }
};

struct RayHit {
    bool hit = false;
    float t = std::numeric_limits<float>::infinity();
    uint32_t triIndex = 0; // original triangle index
    float u = 0.0f, v = 0.0f;
    Vec3f point{};
    Vec3f normal{};
};

struct ClosestPointHit {
    bool valid = false;
    float distSq = std::numeric_limits<float>::infinity();
    uint32_t triIndex = 0;
    float u = 0.0f, v = 0.0f;
    Vec3f point{};
    Vec3f normal{};
};

class BVH {
public:
    void build(const std::vector<Vec3f>& positions, const std::vector<uint32_t>& indices);
    void clear();

    bool empty() const { return m_nodes.empty(); }
    const std::vector<BVHNode>& nodes() const { return m_nodes; }
    const std::vector<uint32_t>& triOrder() const { return m_triOrder; }
    AABBf rootBounds() const { return m_nodes.empty() ? AABBf{} : m_nodes[0].bounds; }

    RayHit raycast(const Rayf& ray, const std::vector<Vec3f>& positions,
                   const std::vector<uint32_t>& indices,
                   float maxT = std::numeric_limits<float>::infinity()) const;

    ClosestPointHit closestPoint(const Vec3f& query, const std::vector<Vec3f>& positions,
                                 const std::vector<uint32_t>& indices,
                                 float maxDist = std::numeric_limits<float>::infinity()) const;

private:
    struct BuildContext {
        const std::vector<Vec3f>* positions = nullptr;
        const std::vector<uint32_t>* indices = nullptr;
        std::vector<AABBf> triBounds;
        std::vector<Vec3f> triCentroids;
    };

    void subdivide(uint32_t nodeIdx, const BuildContext& ctx, int depth);

    std::vector<BVHNode> m_nodes;
    std::vector<uint32_t> m_triOrder;
};

} // namespace tf
