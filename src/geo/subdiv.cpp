#include "geo/subdiv.h"
#include "core/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace tf {

namespace {

struct PolyLevel {
    std::vector<Vec3f> positions;
    std::vector<std::vector<uint32_t>> faces;
    std::unordered_map<EdgeKey, float, EdgeKeyHash> creases;
};

PolyLevel extractControlCage(const RetopoMesh& cage) {
    PolyLevel lvl;
    const auto& verts = cage.vertices();
    std::vector<uint32_t> remap(verts.size(), UINT32_MAX);
    lvl.positions.reserve(verts.size());

    for (uint32_t i = 0; i < verts.size(); ++i) {
        if (!verts[i].alive) continue;
        remap[i] = static_cast<uint32_t>(lvl.positions.size());
        lvl.positions.push_back(verts[i].pos);
    }

    for (const auto& f : cage.faces()) {
        if (!f.alive || f.verts.size() < 3) continue;
        std::vector<uint32_t> fv;
        fv.reserve(f.verts.size());
        bool ok = true;
        for (uint32_t vi : f.verts) {
            if (vi >= remap.size() || remap[vi] == UINT32_MAX) { ok = false; break; }
            fv.push_back(remap[vi]);
        }
        if (ok) lvl.faces.push_back(std::move(fv));
    }

    for (const auto& [ek, w] : cage.creases()) {
        if (w <= 0.0f) continue;
        if (ek.a < remap.size() && ek.b < remap.size() &&
            remap[ek.a] != UINT32_MAX && remap[ek.b] != UINT32_MAX) {
            lvl.creases[EdgeKey(remap[ek.a], remap[ek.b])] = w;
        }
    }
    return lvl;
}

PolyLevel subdivideOnceCatmullClark(const PolyLevel& src) {
    PolyLevel dst;
    const size_t nVerts = src.positions.size();
    const size_t nFaces = src.faces.size();
    if (nVerts == 0 || nFaces == 0) return dst;

    // 1. Face points
    std::vector<Vec3f> facePts(nFaces, Vec3f{0.0f});
    for (size_t fi = 0; fi < nFaces; ++fi) {
        const auto& fv = src.faces[fi];
        Vec3f sum{0.0f};
        for (uint32_t vi : fv) sum += src.positions[vi];
        facePts[fi] = sum / static_cast<float>(fv.size());
    }

    // 2. Build edge table with adjacent faces and crease weights
    struct EdgeInfo {
        uint32_t a = 0, b = 0;
        uint32_t f0 = UINT32_MAX, f1 = UINT32_MAX;
        uint32_t adjCount = 0;
        float crease = 0.0f;
        uint32_t edgePointIdx = 0;
    };

    std::unordered_map<EdgeKey, uint32_t, EdgeKeyHash> edgeMap;
    edgeMap.reserve(nFaces * 2 + 16);
    std::vector<EdgeInfo> edges;
    edges.reserve(nFaces * 2 + 16);

    for (uint32_t fi = 0; fi < nFaces; ++fi) {
        const auto& fv = src.faces[fi];
        size_t fn = fv.size();
        for (size_t i = 0; i < fn; ++i) {
            uint32_t u = fv[i];
            uint32_t v = fv[(i + 1) % fn];
            EdgeKey ek(u, v);
            auto it = edgeMap.find(ek);
            if (it == edgeMap.end()) {
                uint32_t eIdx = static_cast<uint32_t>(edges.size());
                edgeMap.emplace(ek, eIdx);
                EdgeInfo ei;
                ei.a = ek.a;
                ei.b = ek.b;
                ei.f0 = fi;
                ei.adjCount = 1;
                auto cit = src.creases.find(ek);
                if (cit != src.creases.end()) ei.crease = cit->second;
                edges.push_back(ei);
            } else {
                EdgeInfo& ei = edges[it->second];
                if (ei.adjCount == 1) ei.f1 = fi;
                ei.adjCount++;
            }
        }
    }

    // 3. Allocate new vertex positions:
    //    [0 .. nVerts-1]: updated original vertices
    //    [nVerts .. nVerts+nFaces-1]: face points
    //    [nVerts+nFaces ..]: edge points
    dst.positions.resize(nVerts + nFaces + edges.size());

    for (size_t fi = 0; fi < nFaces; ++fi) {
        dst.positions[nVerts + fi] = facePts[fi];
    }

    // Edge points (OpenSubdiv semi-sharp crease interpolation)
    for (size_t ei = 0; ei < edges.size(); ++ei) {
        auto& e = edges[ei];
        e.edgePointIdx = static_cast<uint32_t>(nVerts + nFaces + ei);
        Vec3f mid = (src.positions[e.a] + src.positions[e.b]) * 0.5f;

        if (e.adjCount != 2 || e.crease >= 1.0f) {
            dst.positions[e.edgePointIdx] = mid;
        } else {
            Vec3f smooth = (src.positions[e.a] + src.positions[e.b] + facePts[e.f0] + facePts[e.f1]) * 0.25f;
            if (e.crease > 0.0f) {
                dst.positions[e.edgePointIdx] = lerp(smooth, mid, e.crease);
            } else {
                dst.positions[e.edgePointIdx] = smooth;
            }
        }
    }

    // 4. Vertex points (accumulate face-point average F, edge-midpoint average R, and sharp/boundary rules)
    std::vector<Vec3f> sumF(nVerts, Vec3f{0.0f});
    std::vector<uint32_t> countF(nVerts, 0);
    std::vector<Vec3f> sumR(nVerts, Vec3f{0.0f});
    std::vector<uint32_t> countE(nVerts, 0);

    // Track sharp/boundary incident edges per vertex for crease & corner rules
    std::vector<uint32_t> sharpCount(nVerts, 0);
    std::vector<uint32_t> boundCount(nVerts, 0);
    std::vector<Vec3f> sharpNeighborSum(nVerts, Vec3f{0.0f});
    std::vector<float> sharpCreaseSum(nVerts, 0.0f);

    for (size_t fi = 0; fi < nFaces; ++fi) {
        for (uint32_t vi : src.faces[fi]) {
            sumF[vi] += facePts[fi];
            countF[vi]++;
        }
    }

    for (const auto& e : edges) {
        Vec3f mid = (src.positions[e.a] + src.positions[e.b]) * 0.5f;
        sumR[e.a] += mid; countE[e.a]++;
        sumR[e.b] += mid; countE[e.b]++;

        bool isBoundary = (e.adjCount == 1);
        bool isSharp = isBoundary || (e.crease > 0.0f);
        if (isSharp) {
            float w = isBoundary ? 10.0f : e.crease;
            sharpCount[e.a]++;
            sharpNeighborSum[e.a] += src.positions[e.b];
            sharpCreaseSum[e.a] += std::min(w, 1.0f);

            sharpCount[e.b]++;
            sharpNeighborSum[e.b] += src.positions[e.a];
            sharpCreaseSum[e.b] += std::min(w, 1.0f);

            if (isBoundary) {
                boundCount[e.a]++;
                boundCount[e.b]++;
            }
        }
    }

    for (size_t vi = 0; vi < nVerts; ++vi) {
        const Vec3f& P = src.positions[vi];
        uint32_t n = countE[vi];
        if (n == 0 || countF[vi] == 0) {
            dst.positions[vi] = P;
            continue;
        }

        // Smooth Catmull-Clark rule
        Vec3f F = sumF[vi] / static_cast<float>(countF[vi]);
        Vec3f R = sumR[vi] / static_cast<float>(n);
        Vec3f smoothPos = (F + R * 2.0f + P * static_cast<float>(n - 3)) / static_cast<float>(n);

        // Hard-surface / boundary / crease corner rules
        if (boundCount[vi] >= 2 && countF[vi] == 1) {
            // Sharp boundary corner (e.g. corner of a quad panel) stays crisp
            dst.positions[vi] = P;
        } else if (sharpCount[vi] >= 3) {
            // Corner where 3+ creased/boundary edges meet
            float avgW = sharpCreaseSum[vi] / static_cast<float>(sharpCount[vi]);
            dst.positions[vi] = lerp(smoothPos, P, std::clamp(avgW, 0.0f, 1.0f));
        } else if (sharpCount[vi] == 2) {
            // Crease or boundary curve: Chaikin B-spline rule (1/8, 6/8, 1/8)
            Vec3f creasePos = (sharpNeighborSum[vi] + P * 6.0f) * 0.125f;
            float avgW = sharpCreaseSum[vi] * 0.5f;
            dst.positions[vi] = lerp(smoothPos, creasePos, std::clamp(avgW, 0.0f, 1.0f));
        } else {
            dst.positions[vi] = smoothPos;
        }
    }

    // 5. Build subdivided quads & propagate semi-sharp creases (w' = max(0, w - 1))
    dst.faces.reserve(nFaces * 4);
    for (uint32_t fi = 0; fi < nFaces; ++fi) {
        const auto& fv = src.faces[fi];
        size_t fn = fv.size();
        uint32_t fPt = static_cast<uint32_t>(nVerts + fi);

        for (size_t i = 0; i < fn; ++i) {
            uint32_t vCur = fv[i];
            uint32_t vNext = fv[(i + 1) % fn];
            uint32_t vPrev = fv[(i + fn - 1) % fn];

            uint32_t eNext = edges[edgeMap[EdgeKey(vCur, vNext)]].edgePointIdx;
            uint32_t ePrev = edges[edgeMap[EdgeKey(vPrev, vCur)]].edgePointIdx;

            dst.faces.push_back({vCur, eNext, fPt, ePrev});
        }
    }

    // Propagate remaining crease weights to child half-edges
    for (const auto& e : edges) {
        if (e.crease > 1.0f) {
            float childW = e.crease - 1.0f;
            dst.creases[EdgeKey(e.a, e.edgePointIdx)] = childW;
            dst.creases[EdgeKey(e.edgePointIdx, e.b)] = childW;
        }
    }

    return dst;
}

} // namespace

SubdivOutput evaluateDynamicSubdiv(
    const RetopoMesh& cage,
    const DynamicSubdivSettings& settings,
    const RefMesh* refMesh)
{
    auto t0 = std::chrono::steady_clock::now();
    SubdivOutput out;

    PolyLevel cur = extractControlCage(cage);
    if (cur.positions.empty() || cur.faces.empty()) return out;

    int iters = settings.enabled ? std::clamp(settings.levels, 1, 4) : 0;
    for (int l = 0; l < iters; ++l) {
        // Safety cap so accidental giant cages stay responsive in real-time preview
        if (cur.faces.size() > 250000) break;
        cur = subdivideOnceCatmullClark(cur);
    }

    out.positions = std::move(cur.positions);

    // Optional non-destructive shrinkwrap preview onto high-poly reference mesh
    if (settings.enabled && settings.shrinkwrapPreview && refMesh && !refMesh->empty()) {
        parallelFor(out.positions.size(), 512, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                auto hit = refMesh->closestPoint(out.positions[i]);
                if (hit.valid) out.positions[i] = hit.point;
            }
        });
    }

    // Triangulate output polygons + store quads
    out.triIndices.reserve(cur.faces.size() * 6);
    if (iters >= 1) out.quads.reserve(cur.faces.size());

    out.normals.assign(out.positions.size(), Vec3f{0.0f});
    for (const auto& fv : cur.faces) {
        if (fv.size() < 3) continue;
        if (fv.size() == 4) {
            out.quads.push_back({fv[0], fv[1], fv[2], fv[3]});
        }
        for (size_t i = 1; i + 1 < fv.size(); ++i) {
            uint32_t i0 = fv[0], i1 = fv[i], i2 = fv[i + 1];
            out.triIndices.push_back(i0);
            out.triIndices.push_back(i1);
            out.triIndices.push_back(i2);
            Vec3f fn = cross(out.positions[i1] - out.positions[i0], out.positions[i2] - out.positions[i0]);
            out.normals[i0] += fn;
            out.normals[i1] += fn;
            out.normals[i2] += fn;
        }
    }
    for (Vec3f& n : out.normals) n = normalize(n);

    // Optional live surface deviation heatmap vs. high-poly reference mesh
    out.deviation.assign(out.positions.size(), 0.0f);
    if (settings.computeDeviation && refMesh && !refMesh->empty()) {
        std::vector<float> rawDist(out.positions.size(), 0.0f);
        parallelFor(out.positions.size(), 512, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                auto hit = refMesh->closestPoint(out.positions[i]);
                if (hit.valid) rawDist[i] = std::sqrt(hit.distSq);
            }
        });

        double sumSq = 0.0;
        float maxD = 0.0f;
        float scale = std::max(settings.deviationMaxScale, 1e-5f);
        for (size_t i = 0; i < rawDist.size(); ++i) {
            float d = rawDist[i];
            maxD = std::max(maxD, d);
            sumSq += static_cast<double>(d) * static_cast<double>(d);
            out.deviation[i] = std::clamp(d / scale, 0.0f, 1.0f);
        }
        out.maxDeviation = maxD;
        out.rmsDeviation = rawDist.empty() ? 0.0f : static_cast<float>(std::sqrt(sumSq / rawDist.size()));
    }

    auto t1 = std::chrono::steady_clock::now();
    out.evalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

} // namespace tf
