#include "geo/bvh.h"
#include "core/thread_pool.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace tf {

namespace {

constexpr uint32_t kMaxLeafTris = 4;
constexpr int kSahBins = 12;

struct Bin {
    AABBf bounds;
    uint32_t count = 0;
};

} // namespace

void BVH::clear() {
    m_nodes.clear();
    m_triOrder.clear();
}

void BVH::build(const std::vector<Vec3f>& positions, const std::vector<uint32_t>& indices) {
    clear();
    const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3);
    if (triCount == 0 || positions.empty()) return;

    BuildContext ctx;
    ctx.positions = &positions;
    ctx.indices = &indices;
    ctx.triBounds.resize(triCount);
    ctx.triCentroids.resize(triCount);
    m_triOrder.resize(triCount);

    // Compute per-triangle bounds and centroids in parallel
    parallelFor(triCount, 4096, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t) {
            uint32_t i0 = indices[t * 3 + 0];
            uint32_t i1 = indices[t * 3 + 1];
            uint32_t i2 = indices[t * 3 + 2];
            const Vec3f& v0 = positions[i0];
            const Vec3f& v1 = positions[i1];
            const Vec3f& v2 = positions[i2];
            AABBf b;
            b.minP = minVec(minVec(v0, v1), v2);
            b.maxP = maxVec(maxVec(v0, v1), v2);
            ctx.triBounds[t] = b;
            ctx.triCentroids[t] = (v0 + v1 + v2) * (1.0f / 3.0f);
            m_triOrder[t] = static_cast<uint32_t>(t);
        }
    });

    m_nodes.reserve(triCount * 2);
    BVHNode root{};
    root.leftFirst = 0;
    root.triCount = triCount;
    for (uint32_t t = 0; t < triCount; ++t) {
        root.bounds.expand(ctx.triBounds[t]);
    }
    m_nodes.push_back(root);

    subdivide(0, ctx, 0);
}

void BVH::subdivide(uint32_t nodeIdx, const BuildContext& ctx, int depth) {
    BVHNode& node = m_nodes[nodeIdx];
    if (node.triCount <= kMaxLeafTris || depth >= 48) return;

    const uint32_t first = node.leftFirst;
    const uint32_t count = node.triCount;

    // Centroid bounds
    AABBf centroidBounds;
    for (uint32_t i = 0; i < count; ++i) {
        centroidBounds.expand(ctx.triCentroids[m_triOrder[first + i]]);
    }

    int bestAxis = -1;
    float bestSplitPos = 0.0f;
    float bestCost = node.bounds.surfaceArea() * static_cast<float>(count); // leaf cost

    // Binned SAH across all 3 axes
    for (int axis = 0; axis < 3; ++axis) {
        float cMin = centroidBounds.minP[axis];
        float cMax = centroidBounds.maxP[axis];
        float span = cMax - cMin;
        if (span < 1e-7f) continue;

        std::array<Bin, kSahBins> bins{};
        float scale = static_cast<float>(kSahBins) / span;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t t = m_triOrder[first + i];
            int bIdx = static_cast<int>((ctx.triCentroids[t][axis] - cMin) * scale);
            bIdx = std::clamp(bIdx, 0, kSahBins - 1);
            bins[bIdx].count++;
            bins[bIdx].bounds.expand(ctx.triBounds[t]);
        }

        std::array<float, kSahBins - 1> leftArea{};
        std::array<uint32_t, kSahBins - 1> leftCount{};
        AABBf lBox;
        uint32_t lSum = 0;
        for (int i = 0; i < kSahBins - 1; ++i) {
            lSum += bins[i].count;
            if (bins[i].count > 0) lBox.expand(bins[i].bounds);
            leftCount[i] = lSum;
            leftArea[i] = lSum > 0 ? lBox.surfaceArea() : 0.0f;
        }

        AABBf rBox;
        uint32_t rSum = 0;
        for (int i = kSahBins - 1; i > 0; --i) {
            rSum += bins[i].count;
            if (bins[i].count > 0) rBox.expand(bins[i].bounds);
            float rArea = rSum > 0 ? rBox.surfaceArea() : 0.0f;
            if (leftCount[i - 1] > 0 && rSum > 0) {
                float cost = 0.125f * node.bounds.surfaceArea()
                           + leftArea[i - 1] * static_cast<float>(leftCount[i - 1])
                           + rArea * static_cast<float>(rSum);
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = axis;
                    bestSplitPos = cMin + span * (static_cast<float>(i) / static_cast<float>(kSahBins));
                }
            }
        }
    }

    uint32_t mid = first;
    if (bestAxis >= 0) {
        auto it = std::partition(m_triOrder.begin() + first, m_triOrder.begin() + first + count,
            [&](uint32_t t) { return ctx.triCentroids[t][bestAxis] < bestSplitPos; });
        mid = static_cast<uint32_t>(it - m_triOrder.begin());
    }

    uint32_t leftCount = mid - first;
    if (leftCount == 0 || leftCount == count) {
        // Fallback median split along largest centroid extent if still large
        if (count <= kMaxLeafTris * 2) return;
        Vec3f ext = centroidBounds.extent();
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;
        mid = first + count / 2;
        std::nth_element(m_triOrder.begin() + first, m_triOrder.begin() + mid, m_triOrder.begin() + first + count,
            [&](uint32_t a, uint32_t b) { return ctx.triCentroids[a][axis] < ctx.triCentroids[b][axis]; });
        leftCount = mid - first;
    }

    uint32_t leftIdx = static_cast<uint32_t>(m_nodes.size());
    uint32_t rightIdx = leftIdx + 1;
    m_nodes.emplace_back();
    m_nodes.emplace_back();

    // Update parent (re-fetch reference after emplace_back)
    m_nodes[nodeIdx].leftFirst = leftIdx;
    m_nodes[nodeIdx].triCount = 0;

    BVHNode& leftNode = m_nodes[leftIdx];
    leftNode.leftFirst = first;
    leftNode.triCount = leftCount;
    for (uint32_t i = 0; i < leftCount; ++i) {
        leftNode.bounds.expand(ctx.triBounds[m_triOrder[first + i]]);
    }

    BVHNode& rightNode = m_nodes[rightIdx];
    rightNode.leftFirst = mid;
    rightNode.triCount = count - leftCount;
    for (uint32_t i = 0; i < rightNode.triCount; ++i) {
        rightNode.bounds.expand(ctx.triBounds[m_triOrder[mid + i]]);
    }

    subdivide(leftIdx, ctx, depth + 1);
    subdivide(rightIdx, ctx, depth + 1);
}

RayHit BVH::raycast(const Rayf& ray, const std::vector<Vec3f>& positions,
                    const std::vector<uint32_t>& indices, float maxT) const {
    RayHit best;
    best.t = maxT;
    if (m_nodes.empty()) return best;

    if (intersectRayAABB(ray, m_nodes[0].bounds, best.t) >= best.t) return best;

    uint32_t stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        const BVHNode& node = m_nodes[stack[--sp]];
        if (node.isLeaf()) {
            for (uint32_t i = 0; i < node.triCount; ++i) {
                uint32_t tIdx = m_triOrder[node.leftFirst + i];
                const Vec3f& v0 = positions[indices[tIdx * 3 + 0]];
                const Vec3f& v1 = positions[indices[tIdx * 3 + 1]];
                const Vec3f& v2 = positions[indices[tIdx * 3 + 2]];
                float t, u, v;
                if (intersectRayTriangle(ray, v0, v1, v2, best.t, t, u, v)) {
                    best.hit = true;
                    best.t = t;
                    best.triIndex = tIdx;
                    best.u = u;
                    best.v = v;
                    best.point = ray.origin + ray.dir * t;
                    best.normal = normalize(cross(v1 - v0, v2 - v0));
                }
            }
        } else {
            uint32_t c0 = node.leftFirst;
            uint32_t c1 = c0 + 1;
            float d0 = intersectRayAABB(ray, m_nodes[c0].bounds, best.t);
            float d1 = intersectRayAABB(ray, m_nodes[c1].bounds, best.t);
            if (d0 > d1) {
                std::swap(c0, c1);
                std::swap(d0, d1);
            }
            if (d1 < best.t && sp < 64) stack[sp++] = c1;
            if (d0 < best.t && sp < 64) stack[sp++] = c0;
        }
    }
    return best;
}

ClosestPointHit BVH::closestPoint(const Vec3f& query, const std::vector<Vec3f>& positions,
                                  const std::vector<uint32_t>& indices, float maxDist) const {
    ClosestPointHit best;
    best.distSq = std::isinf(maxDist) ? std::numeric_limits<float>::infinity() : maxDist * maxDist;
    if (m_nodes.empty()) return best;

    if (m_nodes[0].bounds.distSqToPoint(query) >= best.distSq) return best;

    struct StackItem {
        uint32_t nodeIdx;
        float distSq;
    };
    StackItem stack[64];
    int sp = 0;
    stack[sp++] = {0, m_nodes[0].bounds.distSqToPoint(query)};

    while (sp > 0) {
        StackItem item = stack[--sp];
        if (item.distSq >= best.distSq) continue;

        const BVHNode& node = m_nodes[item.nodeIdx];
        if (node.isLeaf()) {
            for (uint32_t i = 0; i < node.triCount; ++i) {
                uint32_t tIdx = m_triOrder[node.leftFirst + i];
                const Vec3f& v0 = positions[indices[tIdx * 3 + 0]];
                const Vec3f& v1 = positions[indices[tIdx * 3 + 1]];
                const Vec3f& v2 = positions[indices[tIdx * 3 + 2]];
                float u, v;
                Vec3f cp = closestPointOnTriangle(query, v0, v1, v2, u, v);
                float dSq = (cp - query).lengthSq();
                if (dSq < best.distSq) {
                    best.valid = true;
                    best.distSq = dSq;
                    best.triIndex = tIdx;
                    best.u = u;
                    best.v = v;
                    best.point = cp;
                    best.normal = normalize(cross(v1 - v0, v2 - v0));
                }
            }
        } else {
            uint32_t c0 = node.leftFirst;
            uint32_t c1 = c0 + 1;
            float d0 = m_nodes[c0].bounds.distSqToPoint(query);
            float d1 = m_nodes[c1].bounds.distSqToPoint(query);
            if (d0 > d1) {
                std::swap(c0, c1);
                std::swap(d0, d1);
            }
            if (d1 < best.distSq && sp < 64) stack[sp++] = {c1, d1};
            if (d0 < best.distSq && sp < 64) stack[sp++] = {c0, d0};
        }
    }
    return best;
}

} // namespace tf
