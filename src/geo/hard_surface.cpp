#include "geo/hard_surface.h"
#include "core/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace tf {

namespace {

inline uint64_t makeUndirectedEdgeKey(uint32_t a, uint32_t b) {
    uint32_t lo = std::min(a, b);
    uint32_t hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

struct EdgeAdj {
    uint32_t tri0 = UINT32_MAX;
    uint32_t tri1 = UINT32_MAX;
    uint8_t count = 0;
};

} // namespace

void detectHardSurfaceFeatures(
    const std::vector<Vec3f>& positions,
    const std::vector<uint32_t>& indices,
    float dihedralThresholdDeg,
    std::vector<FeatureEdge>& outEdges,
    std::vector<Vec3f>& outCorners,
    std::vector<uint8_t>& outVertexMask)
{
    outEdges.clear();
    outCorners.clear();
    outVertexMask.assign(positions.size(), 0);

    const size_t triCount = indices.size() / 3;
    if (triCount == 0 || positions.empty()) return;

    // 1. Compute unit face normals in parallel
    std::vector<Vec3f> faceNormals(triCount);
    parallelFor(triCount, 4096, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t) {
            const Vec3f& v0 = positions[indices[t * 3 + 0]];
            const Vec3f& v1 = positions[indices[t * 3 + 1]];
            const Vec3f& v2 = positions[indices[t * 3 + 2]];
            faceNormals[t] = normalize(cross(v1 - v0, v2 - v0));
        }
    });

    // 2. Build sorted edge-triangle table (much faster and lower memory than unordered_map on 1M+ tris!)
    struct HalfEdgeRec {
        uint64_t key;
        uint32_t tri;
    };
    std::vector<HalfEdgeRec> recs(triCount * 3);
    parallelFor(triCount, 4096, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t) {
            uint32_t i0 = indices[t * 3 + 0];
            uint32_t i1 = indices[t * 3 + 1];
            uint32_t i2 = indices[t * 3 + 2];
            recs[t * 3 + 0] = {makeUndirectedEdgeKey(i0, i1), static_cast<uint32_t>(t)};
            recs[t * 3 + 1] = {makeUndirectedEdgeKey(i1, i2), static_cast<uint32_t>(t)};
            recs[t * 3 + 2] = {makeUndirectedEdgeKey(i2, i0), static_cast<uint32_t>(t)};
        }
    });

    std::sort(recs.begin(), recs.end(), [](const HalfEdgeRec& a, const HalfEdgeRec& b) {
        return a.key < b.key;
    });

    const float cosThresh = std::cos(dihedralThresholdDeg * DEG2RAD_F);
    std::vector<uint16_t> featureValence(positions.size(), 0);

    // 3. Scan runs of identical undirected edges
    const size_t n = recs.size();
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && recs[j].key == recs[i].key) ++j;
        size_t run = j - i;

        uint32_t v0 = static_cast<uint32_t>(recs[i].key >> 32);
        uint32_t v1 = static_cast<uint32_t>(recs[i].key & 0xFFFFFFFFu);

        bool isSharp = false;
        float angleDeg = 0.0f;
        if (run == 1) {
            // Open mesh boundary is always a crisp feature edge
            isSharp = true;
            angleDeg = 90.0f;
        } else if (run == 2) {
            float d = std::clamp(dot(faceNormals[recs[i].tri], faceNormals[recs[i + 1].tri]), -1.0f, 1.0f);
            if (d < cosThresh) {
                isSharp = true;
                angleDeg = std::acos(d) * RAD2DEG_F;
            }
        } else {
            // Non-manifold edge
            isSharp = true;
            angleDeg = 90.0f;
        }

        if (isSharp) {
            outEdges.push_back(FeatureEdge{v0, v1, angleDeg});
            outVertexMask[v0] = 255;
            outVertexMask[v1] = 255;
            if (featureValence[v0] < 65535) featureValence[v0]++;
            if (featureValence[v1] < 65535) featureValence[v1]++;
        }
        i = j;
    }

    // 4. Identify hard-surface corners (vertices where >= 3 sharp ridges meet or 2 ridges bend sharply)
    std::vector<std::pair<uint32_t, uint32_t>> valence2Neighbors(positions.size(), {UINT32_MAX, UINT32_MAX});
    for (const auto& e : outEdges) {
        auto addN = [&](uint32_t v, uint32_t other) {
            if (featureValence[v] != 2) return;
            if (valence2Neighbors[v].first == UINT32_MAX) valence2Neighbors[v].first = other;
            else valence2Neighbors[v].second = other;
        };
        addN(e.v0, e.v1);
        addN(e.v1, e.v0);
    }

    const float cornerCos = std::cos(35.0f * DEG2RAD_F);
    for (size_t v = 0; v < positions.size(); ++v) {
        if (featureValence[v] >= 3) {
            outCorners.push_back(positions[v]);
        } else if (featureValence[v] == 2) {
            uint32_t a = valence2Neighbors[v].first;
            uint32_t b = valence2Neighbors[v].second;
            if (a != UINT32_MAX && b != UINT32_MAX) {
                Vec3f d1 = normalize(positions[v] - positions[a]);
                Vec3f d2 = normalize(positions[b] - positions[v]);
                if (dot(d1, d2) < cornerCos) {
                    outCorners.push_back(positions[v]);
                }
            }
        }
    }
}

FeatureSnapResult snapToHardSurfaceFeature(
    const RefMesh& refMesh,
    const Vec3f& point,
    float maxDist)
{
    FeatureSnapResult res;
    if (refMesh.empty() || maxDist <= 0.0f) return res;

    const double maxDistSq = static_cast<double>(maxDist) * static_cast<double>(maxDist);
    const Vec3d pd(point);

    // Priority 1: Snap to exact hard-surface corners (1.35x capture bias for crisp corner locking)
    double cornerMaxSq = maxDistSq * 1.8225;
    double bestCornerDistSq = cornerMaxSq;
    Vec3d bestCorner{};
    bool foundCorner = false;

    for (const Vec3f& c : refMesh.featureCorners()) {
        Vec3d cd(c);
        double dSq = (cd - pd).lengthSq();
        if (dSq < bestCornerDistSq) {
            bestCornerDistSq = dSq;
            bestCorner = cd;
            foundCorner = true;
        }
    }

    if (foundCorner) {
        res.snapped = true;
        res.isCorner = true;
        res.position = bestCorner.toFloat();
        res.distance = static_cast<float>(std::sqrt(bestCornerDistSq));
        return res;
    }

    // Priority 2: Snap to exact feature ridge line segment
    const auto& pos = refMesh.positions();
    double bestEdgeDistSq = maxDistSq;
    Vec3d bestEdgePt{};
    bool foundEdge = false;

    for (const FeatureEdge& e : refMesh.featureEdges()) {
        Vec3d a(pos[e.v0]);
        Vec3d b(pos[e.v1]);
        // Fast AABB reject
        if (pd.x < std::min(a.x, b.x) - maxDist || pd.x > std::max(a.x, b.x) + maxDist) continue;
        if (pd.y < std::min(a.y, b.y) - maxDist || pd.y > std::max(a.y, b.y) + maxDist) continue;
        if (pd.z < std::min(a.z, b.z) - maxDist || pd.z > std::max(a.z, b.z) + maxDist) continue;

        Vec3d cp = closestPointOnSegment(pd, a, b);
        double dSq = (cp - pd).lengthSq();
        if (dSq < bestEdgeDistSq) {
            bestEdgeDistSq = dSq;
            bestEdgePt = cp;
            foundEdge = true;
        }
    }

    if (foundEdge) {
        res.snapped = true;
        res.isCorner = false;
        res.position = bestEdgePt.toFloat();
        res.distance = static_cast<float>(std::sqrt(bestEdgeDistSq));
    }
    return res;
}

Planed fitBestPlanePCA(const std::vector<Vec3f>& points) {
    Planed plane;
    if (points.size() < 3) return plane;

    Vec3d centroid{0.0, 0.0, 0.0};
    for (const Vec3f& p : points) centroid += Vec3d(p);
    centroid = centroid / static_cast<double>(points.size());
    plane.point = centroid;

    // 3x3 symmetric covariance matrix
    double cov[3][3] = {};
    for (const Vec3f& pf : points) {
        Vec3d d = Vec3d(pf) - centroid;
        cov[0][0] += d.x * d.x; cov[0][1] += d.x * d.y; cov[0][2] += d.x * d.z;
        cov[1][1] += d.y * d.y; cov[1][2] += d.y * d.z;
        cov[2][2] += d.z * d.z;
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];

    // Jacobi eigenvalue decomposition (converges to machine precision in <= 20 sweeps)
    double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int iter = 0; iter < 30; ++iter) {
        int p = 0, q = 1;
        double maxOff = std::abs(cov[0][1]);
        if (std::abs(cov[0][2]) > maxOff) { p = 0; q = 2; maxOff = std::abs(cov[0][2]); }
        if (std::abs(cov[1][2]) > maxOff) { p = 1; q = 2; maxOff = std::abs(cov[1][2]); }
        if (maxOff < 1e-14) break;

        double app = cov[p][p], aqq = cov[q][q], apq = cov[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                                : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        cov[p][p] = app - t * apq;
        cov[q][q] = aqq + t * apq;
        cov[p][q] = cov[q][p] = 0.0;

        int r = 3 - p - q;
        double arp = cov[r][p], arq = cov[r][q];
        cov[r][p] = cov[p][r] = c * arp - s * arq;
        cov[r][q] = cov[q][r] = s * arp + c * arq;

        for (int k = 0; k < 3; ++k) {
            double vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }

    // Smallest eigenvalue gives the normal to the best-fit plane
    int minIdx = 0;
    if (cov[1][1] < cov[minIdx][minIdx]) minIdx = 1;
    if (cov[2][2] < cov[minIdx][minIdx]) minIdx = 2;

    plane.normal = normalize(Vec3d{V[0][minIdx], V[1][minIdx], V[2][minIdx]});
    return plane;
}

Lined fitBestLinePCA(const std::vector<Vec3f>& points) {
    Lined line;
    if (points.size() < 2) return line;

    Vec3d centroid{0.0, 0.0, 0.0};
    for (const Vec3f& p : points) centroid += Vec3d(p);
    centroid = centroid / static_cast<double>(points.size());
    line.point = centroid;

    double cov[3][3] = {};
    for (const Vec3f& pf : points) {
        Vec3d d = Vec3d(pf) - centroid;
        cov[0][0] += d.x * d.x; cov[0][1] += d.x * d.y; cov[0][2] += d.x * d.z;
        cov[1][1] += d.y * d.y; cov[1][2] += d.y * d.z;
        cov[2][2] += d.z * d.z;
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];

    double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int iter = 0; iter < 30; ++iter) {
        int p = 0, q = 1;
        double maxOff = std::abs(cov[0][1]);
        if (std::abs(cov[0][2]) > maxOff) { p = 0; q = 2; maxOff = std::abs(cov[0][2]); }
        if (std::abs(cov[1][2]) > maxOff) { p = 1; q = 2; maxOff = std::abs(cov[1][2]); }
        if (maxOff < 1e-14) break;

        double app = cov[p][p], aqq = cov[q][q], apq = cov[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                                : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        cov[p][p] = app - t * apq;
        cov[q][q] = aqq + t * apq;
        cov[p][q] = cov[q][p] = 0.0;

        int r = 3 - p - q;
        double arp = cov[r][p], arq = cov[r][q];
        cov[r][p] = cov[p][r] = c * arp - s * arq;
        cov[r][q] = cov[q][r] = s * arp + c * arq;

        for (int k = 0; k < 3; ++k) {
            double vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }

    // Largest eigenvalue gives the principal line direction
    int maxIdx = 0;
    if (cov[1][1] > cov[maxIdx][maxIdx]) maxIdx = 1;
    if (cov[2][2] > cov[maxIdx][maxIdx]) maxIdx = 2;

    line.dir = normalize(Vec3d{V[0][maxIdx], V[1][maxIdx], V[2][maxIdx]});
    return line;
}

} // namespace tf
