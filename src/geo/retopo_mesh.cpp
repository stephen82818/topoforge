#include "geo/retopo_mesh.h"
#include "geo/hard_surface.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace tf {

// ============================================================================
// RetopoMesh
// ============================================================================

uint32_t RetopoMesh::addVertex(const Vec3f& pos) {
    RetopoVertex v;
    v.pos = pos;
    v.alive = true;
    m_vertices.push_back(v);
    bumpRevision();
    return static_cast<uint32_t>(m_vertices.size() - 1);
}

uint32_t RetopoMesh::addFace(const std::vector<uint32_t>& verts, const RefMesh* orientRef) {
    if (verts.size() < 3) return UINT32_MAX;
    // Reject duplicates in same face
    for (size_t i = 0; i < verts.size(); ++i) {
        if (!isVertexAlive(verts[i])) return UINT32_MAX;
        for (size_t j = i + 1; j < verts.size(); ++j) {
            if (verts[i] == verts[j]) return UINT32_MAX;
        }
    }

    // Check if an identical face (same vertex set) already exists
    std::vector<uint32_t> sortedNew = verts;
    std::sort(sortedNew.begin(), sortedNew.end());
    for (const auto& f : m_faces) {
        if (!f.alive || f.verts.size() != verts.size()) continue;
        std::vector<uint32_t> s = f.verts;
        std::sort(s.begin(), s.end());
        if (s == sortedNew) return UINT32_MAX;
    }

    RetopoFace face;
    face.verts = verts;
    face.alive = true;

    // Orient winding outward against reference surface normal if provided
    if (orientRef && !orientRef->empty()) {
        Vec3f center{0.0f};
        for (uint32_t vi : face.verts) center += m_vertices[vi].pos;
        center = center / static_cast<float>(face.verts.size());

        Vec3f fn{0.0f};
        for (size_t i = 1; i + 1 < face.verts.size(); ++i) {
            fn += cross(m_vertices[face.verts[i]].pos - m_vertices[face.verts[0]].pos,
                        m_vertices[face.verts[i + 1]].pos - m_vertices[face.verts[0]].pos);
        }
        auto hit = orientRef->closestPoint(center);
        if (hit.valid && dot(fn, hit.normal) < 0.0f) {
            std::reverse(face.verts.begin(), face.verts.end());
        }
    }

    m_faces.push_back(std::move(face));
    computeNormals();
    bumpRevision();
    return static_cast<uint32_t>(m_faces.size() - 1);
}

void RetopoMesh::deleteVertex(uint32_t vIdx) {
    if (!isVertexAlive(vIdx)) return;
    m_vertices[vIdx].alive = false;
    m_vertices[vIdx].selected = false;

    for (auto& f : m_faces) {
        if (!f.alive) continue;
        if (std::find(f.verts.begin(), f.verts.end(), vIdx) != f.verts.end()) {
            f.alive = false;
            f.selected = false;
        }
    }
    for (auto it = m_creases.begin(); it != m_creases.end(); ) {
        if (it->first.a == vIdx || it->first.b == vIdx) it = m_creases.erase(it);
        else ++it;
    }
    computeNormals();
    bumpRevision();
}

void RetopoMesh::deleteFace(uint32_t fIdx, bool removeOrphanVerts) {
    if (!isFaceAlive(fIdx)) return;
    std::vector<uint32_t> faceVerts = m_faces[fIdx].verts;
    m_faces[fIdx].alive = false;
    m_faces[fIdx].selected = false;

    if (removeOrphanVerts) {
        for (uint32_t vi : faceVerts) {
            if (isVertexAlive(vi) && getVertexFaces(vi).empty()) {
                m_vertices[vi].alive = false;
                m_vertices[vi].selected = false;
            }
        }
    }
    for (auto it = m_creases.begin(); it != m_creases.end(); ) {
        if (getEdgeFaces(it->first.a, it->first.b).empty()) it = m_creases.erase(it);
        else ++it;
    }
    computeNormals();
    bumpRevision();
}

void RetopoMesh::deleteEdge(uint32_t u, uint32_t v) {
    auto adj = getEdgeFaces(u, v);
    for (uint32_t fIdx : adj) m_faces[fIdx].alive = false;
    m_creases.erase(EdgeKey(u, v));
    computeNormals();
    bumpRevision();
}

bool RetopoMesh::mergeVertices(uint32_t keepV, uint32_t dropV) {
    if (keepV == dropV || !isVertexAlive(keepV) || !isVertexAlive(dropV)) return false;

    // Remap creases
    std::vector<std::pair<EdgeKey, float>> newCreases;
    for (auto it = m_creases.begin(); it != m_creases.end(); ) {
        if (it->first.a == dropV || it->first.b == dropV) {
            uint32_t other = (it->first.a == dropV) ? it->first.b : it->first.a;
            if (other != keepV) newCreases.emplace_back(EdgeKey(keepV, other), it->second);
            it = m_creases.erase(it);
        } else {
            ++it;
        }
    }
    for (const auto& [ek, w] : newCreases) {
        m_creases[ek] = std::max(m_creases[ek], w);
    }

    // Remap faces and clean degenerate consecutive duplicates
    for (auto& f : m_faces) {
        if (!f.alive) continue;
        bool touched = false;
        for (uint32_t& vi : f.verts) {
            if (vi == dropV) { vi = keepV; touched = true; }
        }
        if (touched) {
            std::vector<uint32_t> cleaned;
            for (uint32_t vi : f.verts) {
                if (cleaned.empty() || cleaned.back() != vi) cleaned.push_back(vi);
            }
            if (cleaned.size() >= 2 && cleaned.front() == cleaned.back()) cleaned.pop_back();
            // Check remaining duplicates
            bool hasDup = false;
            for (size_t i = 0; i < cleaned.size(); ++i)
                for (size_t j = i + 1; j < cleaned.size(); ++j)
                    if (cleaned[i] == cleaned[j]) hasDup = true;
            if (cleaned.size() < 3 || hasDup) {
                f.alive = false;
            } else {
                f.verts = std::move(cleaned);
            }
        }
    }

    m_vertices[dropV].alive = false;
    m_vertices[dropV].selected = false;
    computeNormals();
    bumpRevision();
    return true;
}

void RetopoMesh::setEdgeCrease(uint32_t u, uint32_t v, float weight) {
    EdgeKey k(u, v);
    if (weight <= 1e-4f) m_creases.erase(k);
    else m_creases[k] = std::clamp(weight, 0.0f, 10.0f);
    bumpRevision();
}

float RetopoMesh::getEdgeCrease(uint32_t u, uint32_t v) const {
    auto it = m_creases.find(EdgeKey(u, v));
    return it != m_creases.end() ? it->second : 0.0f;
}

void RetopoMesh::autoCreaseByAngle(float angleDeg, float weight) {
    computeNormals();
    float cosThresh = std::cos(angleDeg * DEG2RAD_F);
    auto edges = getAllUniqueEdges();
    for (const EdgeKey& ek : edges) {
        auto faces = getEdgeFaces(ek.a, ek.b);
        if (faces.size() == 2) {
            float d = std::clamp(dot(m_faces[faces[0]].normal, m_faces[faces[1]].normal), -1.0f, 1.0f);
            if (d < cosThresh) {
                m_creases[ek] = std::clamp(weight, 0.0f, 10.0f);
            }
        }
    }
    bumpRevision();
}

bool RetopoMesh::hasEdge(uint32_t u, uint32_t v) const {
    return !getEdgeFaces(u, v).empty();
}

std::vector<uint32_t> RetopoMesh::getEdgeFaces(uint32_t u, uint32_t v) const {
    std::vector<uint32_t> res;
    for (uint32_t fi = 0; fi < m_faces.size(); ++fi) {
        const auto& f = m_faces[fi];
        if (!f.alive) continue;
        size_t n = f.verts.size();
        for (size_t i = 0; i < n; ++i) {
            uint32_t a = f.verts[i];
            uint32_t b = f.verts[(i + 1) % n];
            if ((a == u && b == v) || (a == v && b == u)) {
                res.push_back(fi);
                break;
            }
        }
    }
    return res;
}

bool RetopoMesh::isBoundaryEdge(uint32_t u, uint32_t v) const {
    return getEdgeFaces(u, v).size() == 1;
}

bool RetopoMesh::isBoundaryVertex(uint32_t v) const {
    for (uint32_t nb : getVertexNeighbors(v)) {
        if (isBoundaryEdge(v, nb)) return true;
    }
    return false;
}

bool RetopoMesh::isCreasedVertex(uint32_t v) const {
    for (const auto& [ek, w] : m_creases) {
        if (w > 0.0f && (ek.a == v || ek.b == v)) return true;
    }
    return false;
}

std::vector<uint32_t> RetopoMesh::getVertexNeighbors(uint32_t v) const {
    std::vector<uint32_t> nbs;
    for (const auto& f : m_faces) {
        if (!f.alive) continue;
        size_t n = f.verts.size();
        for (size_t i = 0; i < n; ++i) {
            if (f.verts[i] == v) {
                uint32_t prev = f.verts[(i + n - 1) % n];
                uint32_t next = f.verts[(i + 1) % n];
                if (std::find(nbs.begin(), nbs.end(), prev) == nbs.end()) nbs.push_back(prev);
                if (std::find(nbs.begin(), nbs.end(), next) == nbs.end()) nbs.push_back(next);
            }
        }
    }
    return nbs;
}

std::vector<uint32_t> RetopoMesh::getVertexFaces(uint32_t v) const {
    std::vector<uint32_t> res;
    for (uint32_t fi = 0; fi < m_faces.size(); ++fi) {
        const auto& f = m_faces[fi];
        if (!f.alive) continue;
        if (std::find(f.verts.begin(), f.verts.end(), v) != f.verts.end()) res.push_back(fi);
    }
    return res;
}

std::vector<EdgeKey> RetopoMesh::getAllUniqueEdges() const {
    std::unordered_set<EdgeKey, EdgeKeyHash> set;
    for (const auto& f : m_faces) {
        if (!f.alive) continue;
        size_t n = f.verts.size();
        for (size_t i = 0; i < n; ++i) {
            set.emplace(f.verts[i], f.verts[(i + 1) % n]);
        }
    }
    return std::vector<EdgeKey>(set.begin(), set.end());
}

std::vector<std::pair<uint32_t, uint32_t>> RetopoMesh::getDirectedBoundaryEdges() const {
    std::unordered_map<EdgeKey, std::pair<int, std::pair<uint32_t, uint32_t>>, EdgeKeyHash> counts;
    for (const auto& f : m_faces) {
        if (!f.alive) continue;
        size_t n = f.verts.size();
        for (size_t i = 0; i < n; ++i) {
            uint32_t a = f.verts[i];
            uint32_t b = f.verts[(i + 1) % n];
            EdgeKey ek(a, b);
            auto& entry = counts[ek];
            entry.first++;
            entry.second = {a, b};
        }
    }
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (const auto& [ek, val] : counts) {
        if (val.first == 1) out.push_back(val.second);
    }
    return out;
}

EdgeLoopPreview RetopoMesh::computeEdgeLoopPreview(uint32_t startU, uint32_t startV, float t,
                                                   const RefMesh* refMesh, bool snapToSurface) const {
    EdgeLoopPreview preview;
    t = std::clamp(t, 0.05f, 0.95f);

    auto makeCut = [&](uint32_t u, uint32_t v, float param) -> EdgeLoopPreview::CutEdge {
        Vec3f p = lerp(m_vertices[u].pos, m_vertices[v].pos, param);
        if (snapToSurface && refMesh && !refMesh->empty()) {
            auto hit = refMesh->closestPoint(p);
            if (hit.valid) p = hit.point;
        }
        return {u, v, param, p};
    };

    auto startFaces = getEdgeFaces(startU, startV);
    if (startFaces.empty()) return preview;

    auto walkDirection = [&](uint32_t initialFace, uint32_t curU, uint32_t curV, float curT,
                             std::vector<EdgeLoopPreview::CutEdge>& outCuts,
                             std::vector<uint32_t>& outFaces,
                             std::unordered_set<uint32_t>& visitedFaces) -> bool {
        uint32_t fIdx = initialFace;
        while (fIdx != UINT32_MAX && !visitedFaces.count(fIdx)) {
            const auto& f = m_faces[fIdx];
            if (!f.alive || f.verts.size() != 4) break;
            visitedFaces.insert(fIdx);
            outFaces.push_back(fIdx);

            // Find edge (curU, curV) in quad
            int ePos = -1;
            bool reversed = false;
            for (int i = 0; i < 4; ++i) {
                uint32_t a = f.verts[i];
                uint32_t b = f.verts[(i + 1) % 4];
                if (a == curU && b == curV) { ePos = i; reversed = false; break; }
                if (a == curV && b == curU) { ePos = i; reversed = true; break; }
            }
            if (ePos < 0) break;

            // Opposite edge in quad: (ePos + 2) -> (ePos + 3)
            uint32_t oppA = f.verts[(ePos + 2) % 4];
            uint32_t oppB = f.verts[(ePos + 3) % 4];
            // Align opposite edge direction with (curU -> curV)
            uint32_t nextU = reversed ? oppA : oppB;
            uint32_t nextV = reversed ? oppB : oppA;

            if (EdgeKey(nextU, nextV) == EdgeKey(startU, startV)) {
                return true; // closed loop!
            }
            outCuts.push_back(makeCut(nextU, nextV, curT));

            // Advance to adjacent face across (nextU, nextV)
            auto adj = getEdgeFaces(nextU, nextV);
            uint32_t nextFace = UINT32_MAX;
            for (uint32_t af : adj) {
                if (af != fIdx) { nextFace = af; break; }
            }
            fIdx = nextFace;
            curU = nextU;
            curV = nextV;
        }
        return false;
    };

    std::unordered_set<uint32_t> visited;
    std::vector<EdgeLoopPreview::CutEdge> fwdCuts, bwdCuts;
    std::vector<uint32_t> fwdFaces, bwdFaces;

    bool closed = walkDirection(startFaces[0], startU, startV, t, fwdCuts, fwdFaces, visited);
    if (!closed && startFaces.size() >= 2) {
        walkDirection(startFaces[1], startU, startV, t, bwdCuts, bwdFaces, visited);
    }

    // Assemble ordered sequence: reverse(bwd) -> start -> fwd
    preview.closed = closed;
    for (auto it = bwdCuts.rbegin(); it != bwdCuts.rend(); ++it) preview.cuts.push_back(*it);
    preview.cuts.push_back(makeCut(startU, startV, t));
    for (const auto& c : fwdCuts) preview.cuts.push_back(c);

    for (auto it = bwdFaces.rbegin(); it != bwdFaces.rend(); ++it) preview.faces.push_back(*it);
    for (uint32_t f : fwdFaces) preview.faces.push_back(f);
    return preview;
}

bool RetopoMesh::insertEdgeLoop(const EdgeLoopPreview& preview, const RefMesh* refMesh, bool snapToSurface) {
    if (preview.cuts.empty() || preview.faces.empty()) return false;

    // 1. Create new vertex for each cut edge and preserve edge crease weight on both halves
    std::unordered_map<EdgeKey, uint32_t, EdgeKeyHash> edgeToNewVert;
    for (const auto& c : preview.cuts) {
        Vec3f p = c.pos;
        if (snapToSurface && refMesh && !refMesh->empty()) {
            auto hit = refMesh->closestPoint(p);
            if (hit.valid) p = hit.point;
        }
        uint32_t nv = addVertex(p);
        EdgeKey ek(c.u, c.v);
        edgeToNewVert[ek] = nv;

        float cw = getEdgeCrease(c.u, c.v);
        if (cw > 0.0f) {
            m_creases.erase(ek);
            m_creases[EdgeKey(c.u, nv)] = cw;
            m_creases[EdgeKey(nv, c.v)] = cw;
        }
    }

    // 2. Split each traversed quad into two clean quads
    for (uint32_t fi : preview.faces) {
        if (!isFaceAlive(fi) || m_faces[fi].verts.size() != 4) continue;
        auto v = m_faces[fi].verts;

        int cutEdge0 = -1, cutEdge1 = -1;
        uint32_t m0 = UINT32_MAX, m1 = UINT32_MAX;
        for (int i = 0; i < 4; ++i) {
            EdgeKey ek(v[i], v[(i + 1) % 4]);
            auto it = edgeToNewVert.find(ek);
            if (it != edgeToNewVert.end()) {
                if (cutEdge0 < 0) { cutEdge0 = i; m0 = it->second; }
                else { cutEdge1 = i; m1 = it->second; }
            }
        }
        if (cutEdge0 < 0 || cutEdge1 < 0 || cutEdge1 != cutEdge0 + 2) continue;

        uint32_t a = v[cutEdge0];
        uint32_t b = v[(cutEdge0 + 1) % 4];
        uint32_t c = v[(cutEdge0 + 2) % 4];
        uint32_t d = v[(cutEdge0 + 3) % 4];

        m_faces[fi].alive = false;
        RetopoFace f1, f2;
        f1.verts = {a, m0, m1, d};
        f2.verts = {m0, b, c, m1};
        m_faces.push_back(std::move(f1));
        m_faces.push_back(std::move(f2));
    }

    computeNormals();
    bumpRevision();
    return true;
}

std::vector<EdgeLoopPreview> RetopoMesh::computeMultiEdgeLoopPreview(
    uint32_t startU, uint32_t startV, float t, int cutCount, bool centerSnap,
    const RefMesh* refMesh, bool snapToSurface) const
{
    cutCount = std::clamp(cutCount, 1, 8);
    std::vector<EdgeLoopPreview> previews;
    previews.reserve(cutCount);
    if (cutCount == 1) {
        float param = centerSnap ? 0.5f : std::clamp(t, 0.05f, 0.95f);
        auto p = computeEdgeLoopPreview(startU, startV, param, refMesh, snapToSurface);
        if (!p.cuts.empty()) previews.push_back(std::move(p));
        return previews;
    }

    for (int k = 0; k < cutCount; ++k) {
        float param = static_cast<float>(k + 1) / static_cast<float>(cutCount + 1);
        auto p = computeEdgeLoopPreview(startU, startV, param, refMesh, snapToSurface);
        if (!p.cuts.empty()) previews.push_back(std::move(p));
    }
    return previews;
}

bool RetopoMesh::insertMultiEdgeLoop(uint32_t startU, uint32_t startV, float t, int cutCount,
                                     bool centerSnap, const RefMesh* refMesh, bool snapToSurface) {
    cutCount = std::clamp(cutCount, 1, 8);
    if (cutCount == 1) {
        float param = centerSnap ? 0.5f : std::clamp(t, 0.05f, 0.95f);
        auto prev = computeEdgeLoopPreview(startU, startV, param, refMesh, snapToSurface);
        return insertEdgeLoop(prev, refMesh, snapToSurface);
    }

    // Use the base ring traversal from t=0.5 to get consistent directed edges (c.u -> c.v) and face list
    auto base = computeEdgeLoopPreview(startU, startV, 0.5f, refMesh, false);
    if (base.cuts.empty() || base.faces.empty()) return false;

    // For each directed edge (u -> v), create `cutCount` evenly spaced vertices along u -> v
    struct SplitChain {
        uint32_t u = 0, v = 0;
        std::vector<uint32_t> mids; // size == cutCount, ordered from u toward v
    };
    std::unordered_map<EdgeKey, SplitChain, EdgeKeyHash> edgeChains;
    edgeChains.reserve(base.cuts.size() * 2);

    for (const auto& c : base.cuts) {
        SplitChain sc;
        sc.u = c.u;
        sc.v = c.v;
        sc.mids.resize(cutCount);

        float cw = getEdgeCrease(c.u, c.v);
        if (cw > 0.0f) m_creases.erase(EdgeKey(c.u, c.v));

        for (int k = 0; k < cutCount; ++k) {
            float param = static_cast<float>(k + 1) / static_cast<float>(cutCount + 1);
            Vec3f p = lerp(m_vertices[c.u].pos, m_vertices[c.v].pos, param);
            if (snapToSurface && refMesh && !refMesh->empty()) {
                if (auto h = refMesh->closestPoint(p); h.valid) p = h.point;
            }
            sc.mids[k] = addVertex(p);
        }

        if (cw > 0.0f) {
            m_creases[EdgeKey(c.u, sc.mids.front())] = cw;
            for (int k = 0; k + 1 < cutCount; ++k) {
                m_creases[EdgeKey(sc.mids[k], sc.mids[k + 1])] = cw;
            }
            m_creases[EdgeKey(sc.mids.back(), c.v)] = cw;
        }

        edgeChains[EdgeKey(c.u, c.v)] = std::move(sc);
    }

    // Helper: get vertices ordered from `fromV` to `toV` along a split edge
    auto getOrderedRail = [&](uint32_t fromV, uint32_t toV) -> std::vector<uint32_t> {
        auto it = edgeChains.find(EdgeKey(fromV, toV));
        if (it == edgeChains.end()) return {};
        const auto& sc = it->second;
        std::vector<uint32_t> rail;
        rail.reserve(cutCount + 2);
        rail.push_back(fromV);
        if (sc.u == fromV) {
            for (uint32_t mv : sc.mids) rail.push_back(mv);
        } else {
            for (auto rit = sc.mids.rbegin(); rit != sc.mids.rend(); ++rit) rail.push_back(*rit);
        }
        rail.push_back(toV);
        return rail;
    };

    // Split each quad into (cutCount + 1) parallel quads
    for (uint32_t fi : base.faces) {
        if (!isFaceAlive(fi) || m_faces[fi].verts.size() != 4) continue;
        auto v = m_faces[fi].verts;

        int cutEdge0 = -1;
        for (int i = 0; i < 4; ++i) {
            if (edgeChains.count(EdgeKey(v[i], v[(i + 1) % 4]))) {
                cutEdge0 = i;
                break;
            }
        }
        if (cutEdge0 < 0) continue;

        uint32_t a = v[cutEdge0];
        uint32_t b = v[(cutEdge0 + 1) % 4];
        uint32_t c = v[(cutEdge0 + 2) % 4];
        uint32_t d = v[(cutEdge0 + 3) % 4];

        auto railAB = getOrderedRail(a, b);
        auto railDC = getOrderedRail(d, c);
        if (railAB.size() != static_cast<size_t>(cutCount + 2) ||
            railDC.size() != static_cast<size_t>(cutCount + 2)) continue;

        m_faces[fi].alive = false;
        for (int k = 0; k <= cutCount; ++k) {
            RetopoFace nf;
            nf.verts = {railAB[k], railAB[k + 1], railDC[k + 1], railDC[k]};
            m_faces.push_back(std::move(nf));
        }
    }

    computeNormals();
    bumpRevision();
    return true;
}

EdgeLoopChain RetopoMesh::findEdgeLoopChain(uint32_t u, uint32_t v) const {
    EdgeLoopChain chain;
    if (!isVertexAlive(u) || !isVertexAlive(v) || !hasEdge(u, v)) return chain;

    const bool borderMode = isBoundaryEdge(u, v);
    chain.isBorder = borderMode;

    // Step from prev -> curr to find the next straight-ahead vertex in the loop
    auto nextLoopVertex = [&](uint32_t prev, uint32_t curr) -> uint32_t {
        auto nbs = getVertexNeighbors(curr);
        if (borderMode) {
            // Walk connected boundary edges
            uint32_t candidate = UINT32_MAX;
            int found = 0;
            for (uint32_t nb : nbs) {
                if (nb == prev) continue;
                if (isBoundaryEdge(curr, nb)) {
                    candidate = nb;
                    found++;
                }
            }
            return found == 1 ? candidate : UINT32_MAX;
        } else {
            // Interior quad loop: stop at poles (valence != 4) or boundaries
            if (nbs.size() != 4 || isBoundaryVertex(curr)) return UINT32_MAX;
            auto prevFaces = getEdgeFaces(prev, curr);
            if (prevFaces.size() != 2) return UINT32_MAX;

            // Opposite edge at valence-4 vertex shares ZERO faces with (prev, curr)
            for (uint32_t nb : nbs) {
                if (nb == prev) continue;
                auto nbFaces = getEdgeFaces(curr, nb);
                bool shares = false;
                for (uint32_t fA : prevFaces)
                    for (uint32_t fB : nbFaces)
                        if (fA == fB) shares = true;
                if (!shares) return nb;
            }
            return UINT32_MAX;
        }
    };

    // Walk forward from u -> v
    std::vector<uint32_t> fwd;
    std::unordered_set<uint32_t> visited;
    visited.insert(u);
    visited.insert(v);
    uint32_t prev = u, curr = v;
    bool closed = false;
    while (true) {
        uint32_t nxt = nextLoopVertex(prev, curr);
        if (nxt == UINT32_MAX) break;
        if (nxt == u) { closed = true; break; }
        if (visited.count(nxt)) break;
        visited.insert(nxt);
        fwd.push_back(nxt);
        prev = curr;
        curr = nxt;
    }

    // If not closed, also walk backward from v -> u
    std::vector<uint32_t> bwd;
    if (!closed) {
        prev = v; curr = u;
        while (true) {
            uint32_t nxt = nextLoopVertex(prev, curr);
            if (nxt == UINT32_MAX || visited.count(nxt)) break;
            visited.insert(nxt);
            bwd.push_back(nxt);
            prev = curr;
            curr = nxt;
        }
    }

    // Assemble ordered vertex list: reverse(bwd), u, v, fwd
    chain.closed = closed;
    for (auto it = bwd.rbegin(); it != bwd.rend(); ++it) chain.verts.push_back(*it);
    chain.verts.push_back(u);
    chain.verts.push_back(v);
    for (uint32_t fv : fwd) chain.verts.push_back(fv);

    for (size_t i = 0; i + 1 < chain.verts.size(); ++i) {
        chain.edges.emplace_back(chain.verts[i], chain.verts[i + 1]);
    }
    if (closed && chain.verts.size() >= 3) {
        chain.edges.emplace_back(chain.verts.back(), chain.verts.front());
    }
    return chain;
}

bool RetopoMesh::dissolveEdgeLoop(const EdgeLoopChain& loop) {
    if (loop.empty() || loop.isBorder) return false;

    // Validate every edge in the loop has exactly 2 adjacent quads
    struct MergePair {
        uint32_t f0, f1;
        uint32_t u, v;
        std::vector<uint32_t> mergedVerts;
    };
    std::vector<MergePair> merges;
    std::unordered_set<uint32_t> usedFaces;

    for (const EdgeKey& ek : loop.edges) {
        auto adj = getEdgeFaces(ek.a, ek.b);
        if (adj.size() != 2) return false;
        uint32_t f0 = adj[0], f1 = adj[1];
        if (usedFaces.count(f0) || usedFaces.count(f1)) return false;
        if (m_faces[f0].verts.size() != 4 || m_faces[f1].verts.size() != 4) return false;

        // Locate edge (u, v) in f0 so f0 has [..., u, v, a1, a0]
        const auto& v0 = m_faces[f0].verts;
        int e0 = -1;
        for (int i = 0; i < 4; ++i) {
            if (EdgeKey(v0[i], v0[(i + 1) % 4]) == ek) { e0 = i; break; }
        }
        if (e0 < 0) return false;

        uint32_t u = v0[e0];
        uint32_t v = v0[(e0 + 1) % 4];
        uint32_t a1 = v0[(e0 + 2) % 4];
        uint32_t a0 = v0[(e0 + 3) % 4];

        // Locate matching edge in f1 (opposite winding: v -> u, or same if flipped)
        const auto& v1 = m_faces[f1].verts;
        int e1 = -1;
        bool f1Rev = false;
        for (int i = 0; i < 4; ++i) {
            uint32_t x = v1[i], y = v1[(i + 1) % 4];
            if (x == v && y == u) { e1 = i; f1Rev = false; break; }
            if (x == u && y == v) { e1 = i; f1Rev = true; break; }
        }
        if (e1 < 0) return false;

        uint32_t b0 = f1Rev ? v1[(e1 + 3) % 4] : v1[(e1 + 2) % 4];
        uint32_t b1 = f1Rev ? v1[(e1 + 2) % 4] : v1[(e1 + 3) % 4];

        // Merged quad preserves f0's outward winding: (a0, b0, b1, a1)
        merges.push_back({f0, f1, u, v, {a0, b0, b1, a1}});
        usedFaces.insert(f0);
        usedFaces.insert(f1);
    }

    if (merges.empty()) return false;

    for (const auto& mp : merges) {
        // Preserve hard-surface creases across dissolved cross-edges (a0-u-b0 -> a0-b0, a1-v-b1 -> a1-b1)
        uint32_t a0 = mp.mergedVerts[0], b0 = mp.mergedVerts[1], b1 = mp.mergedVerts[2], a1 = mp.mergedVerts[3];
        float c0 = std::min(getEdgeCrease(a0, mp.u), getEdgeCrease(mp.u, b0));
        float c1 = std::min(getEdgeCrease(a1, mp.v), getEdgeCrease(mp.v, b1));

        m_faces[mp.f0].alive = false;
        m_faces[mp.f1].alive = false;
        m_creases.erase(EdgeKey(mp.u, mp.v));
        RetopoFace nf;
        nf.verts = mp.mergedVerts;
        m_faces.push_back(std::move(nf));

        if (c0 > 0.0f) m_creases[EdgeKey(a0, b0)] = std::max(getEdgeCrease(a0, b0), c0);
        if (c1 > 0.0f) m_creases[EdgeKey(a1, b1)] = std::max(getEdgeCrease(a1, b1), c1);
    }

    // Remove loop vertices that are no longer referenced by any alive face
    for (uint32_t vi : loop.verts) {
        if (getVertexFaces(vi).empty()) {
            m_vertices[vi].alive = false;
            m_vertices[vi].selected = false;
            for (auto it = m_creases.begin(); it != m_creases.end(); ) {
                if (it->first.a == vi || it->first.b == vi) it = m_creases.erase(it);
                else ++it;
            }
        }
    }

    computeNormals();
    bumpRevision();
    return true;
}

bool RetopoMesh::deleteQuadRing(uint32_t u, uint32_t v) {
    auto ring = computeEdgeLoopPreview(u, v, 0.5f, nullptr, false);
    if (ring.faces.empty()) return false;

    std::unordered_set<uint32_t> touchedVerts;
    for (uint32_t fi : ring.faces) {
        if (!isFaceAlive(fi)) continue;
        for (uint32_t vi : m_faces[fi].verts) touchedVerts.insert(vi);
        m_faces[fi].alive = false;
        m_faces[fi].selected = false;
    }

    // Clean up any vertices left with zero alive faces
    for (uint32_t vi : touchedVerts) {
        if (getVertexFaces(vi).empty()) {
            m_vertices[vi].alive = false;
            m_vertices[vi].selected = false;
            for (auto it = m_creases.begin(); it != m_creases.end(); ) {
                if (it->first.a == vi || it->first.b == vi) it = m_creases.erase(it);
                else ++it;
            }
        }
    }

    // Remove creases on edges that no longer belong to any alive face
    for (auto it = m_creases.begin(); it != m_creases.end(); ) {
        if (getEdgeFaces(it->first.a, it->first.b).empty()) it = m_creases.erase(it);
        else ++it;
    }

    computeNormals();
    bumpRevision();
    return true;
}

void RetopoMesh::evenSpaceLoop(const EdgeLoopChain& loop, const RefMesh* refMesh) {
    if (loop.verts.size() < 3) return;

    const size_t n = loop.verts.size();
    std::vector<Vec3f> pts;
    pts.reserve(n + (loop.closed ? 1 : 0));
    for (uint32_t vi : loop.verts) pts.push_back(m_vertices[vi].pos);
    if (loop.closed) pts.push_back(pts.front());

    std::vector<float> cumLen(pts.size(), 0.0f);
    for (size_t i = 1; i < pts.size(); ++i) {
        cumLen[i] = cumLen[i - 1] + (pts[i] - pts[i - 1]).length();
    }
    float totalLen = cumLen.back();
    if (totalLen < 1e-6f) return;

    size_t segCount = pts.size() - 1;
    size_t startIdx = 1;
    size_t endIdx = loop.closed ? n : (n - 1);

    for (size_t i = startIdx; i < endIdx; ++i) {
        float targetDist = totalLen * (static_cast<float>(i) / static_cast<float>(segCount));
        auto it = std::upper_bound(cumLen.begin(), cumLen.end(), targetDist);
        size_t seg = std::clamp<size_t>(it == cumLen.begin() ? 0 : static_cast<size_t>(it - cumLen.begin() - 1),
                                        0, segCount - 1);
        float segLen = std::max(cumLen[seg + 1] - cumLen[seg], 1e-6f);
        float localT = std::clamp((targetDist - cumLen[seg]) / segLen, 0.0f, 1.0f);
        Vec3f np = lerp(pts[seg], pts[seg + 1], localT);
        if (refMesh && !refMesh->empty()) {
            if (auto h = refMesh->closestPoint(np); h.valid) np = h.point;
        }
        m_vertices[loop.verts[i]].pos = np;
    }

    computeNormals();
    bumpRevision();
}

void RetopoMesh::setLoopCrease(const EdgeLoopChain& loop, float weight) {
    for (const EdgeKey& ek : loop.edges) {
        setEdgeCrease(ek.a, ek.b, weight);
    }
}

bool RetopoMesh::extrudeBorderLoop(const EdgeLoopChain& loop, float distance, const RefMesh* refMesh) {
    if (loop.empty() || !loop.isBorder || distance <= 1e-5f) return false;
    computeNormals();

    // Accumulate outward surface-tangent extrusion direction per loop vertex
    std::unordered_map<uint32_t, Vec3f> outDirSum;
    for (const EdgeKey& ek : loop.edges) {
        auto adj = getEdgeFaces(ek.a, ek.b);
        if (adj.size() != 1) continue;
        const auto& f = m_faces[adj[0]];
        Vec3f faceCenter{0.0f};
        for (uint32_t vi : f.verts) faceCenter += m_vertices[vi].pos;
        faceCenter = faceCenter / static_cast<float>(f.verts.size());

        Vec3f pA = m_vertices[ek.a].pos;
        Vec3f pB = m_vertices[ek.b].pos;
        Vec3f mid = (pA + pB) * 0.5f;
        Vec3f edgeDir = normalize(pB - pA);
        Vec3f fn = f.normal;
        if (refMesh && !refMesh->empty()) {
            if (auto h = refMesh->closestPoint(mid); h.valid) fn = h.normal;
        }
        Vec3f out = normalize(cross(edgeDir, fn));
        if (dot(out, mid - faceCenter) < 0.0f) out = -out;

        outDirSum[ek.a] += out;
        outDirSum[ek.b] += out;
    }

    std::unordered_map<uint32_t, uint32_t> oldToNew;
    for (uint32_t vi : loop.verts) {
        Vec3f dir = normalize(outDirSum[vi]);
        Vec3f np = m_vertices[vi].pos + dir * distance;
        if (refMesh && !refMesh->empty()) {
            if (auto h = refMesh->closestPoint(np); h.valid) np = h.point;
        }
        oldToNew[vi] = addVertex(np);
    }

    for (const EdgeKey& ek : loop.edges) {
        uint32_t nu = oldToNew[ek.a];
        uint32_t nv = oldToNew[ek.b];
        addFace({ek.a, ek.b, nv, nu}, refMesh);
    }
    return true;
}

bool RetopoMesh::bridgeEdges(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1,
                             int segments, const RefMesh* refMesh) {
    if (!isVertexAlive(a0) || !isVertexAlive(a1) || !isVertexAlive(b0) || !isVertexAlive(b1)) return false;
    if (EdgeKey(a0, a1) == EdgeKey(b0, b1)) return false;
    segments = std::clamp(segments, 1, 16);

    // Prevent twisted bridge by checking endpoint pairing distances
    Vec3f pa0 = m_vertices[a0].pos, pa1 = m_vertices[a1].pos;
    Vec3f pb0 = m_vertices[b0].pos, pb1 = m_vertices[b1].pos;
    float dStraight = (pa0 - pb0).length() + (pa1 - pb1).length();
    float dCross = (pa0 - pb1).length() + (pa1 - pb0).length();
    if (dCross < dStraight) std::swap(b0, b1);

    std::vector<uint32_t> rail0(segments + 1), rail1(segments + 1);
    rail0[0] = a0; rail0[segments] = b0;
    rail1[0] = a1; rail1[segments] = b1;

    for (int s = 1; s < segments; ++s) {
        float t = static_cast<float>(s) / static_cast<float>(segments);
        Vec3f p0 = lerp(m_vertices[a0].pos, m_vertices[b0].pos, t);
        Vec3f p1 = lerp(m_vertices[a1].pos, m_vertices[b1].pos, t);
        if (refMesh && !refMesh->empty()) {
            if (auto h0 = refMesh->closestPoint(p0); h0.valid) p0 = h0.point;
            if (auto h1 = refMesh->closestPoint(p1); h1.valid) p1 = h1.point;
        }
        rail0[s] = addVertex(p0);
        rail1[s] = addVertex(p1);
    }

    for (int s = 0; s < segments; ++s) {
        addFace({rail0[s], rail1[s], rail1[s + 1], rail0[s + 1]}, refMesh);
    }
    return true;
}

uint32_t RetopoMesh::splitEdge(uint32_t u, uint32_t v, const Vec3f& newPos) {
    auto adj = getEdgeFaces(u, v);
    uint32_t nv = addVertex(newPos);
    float cw = getEdgeCrease(u, v);
    if (cw > 0.0f) {
        m_creases.erase(EdgeKey(u, v));
        m_creases[EdgeKey(u, nv)] = cw;
        m_creases[EdgeKey(nv, v)] = cw;
    }

    for (uint32_t fi : adj) {
        auto& verts = m_faces[fi].verts;
        size_t n = verts.size();
        for (size_t i = 0; i < n; ++i) {
            uint32_t a = verts[i];
            uint32_t b = verts[(i + 1) % n];
            if ((a == u && b == v) || (a == v && b == u)) {
                verts.insert(verts.begin() + static_cast<ptrdiff_t>(i + 1), nv);
                break;
            }
        }
    }
    computeNormals();
    bumpRevision();
    return nv;
}

bool RetopoMesh::splitFaceBetweenVertices(uint32_t faceId, uint32_t vA, uint32_t vB) {
    if (!isFaceAlive(faceId) || vA == vB) return false;
    auto verts = m_faces[faceId].verts;
    int idxA = -1, idxB = -1;
    for (int i = 0; i < static_cast<int>(verts.size()); ++i) {
        if (verts[i] == vA) idxA = i;
        if (verts[i] == vB) idxB = i;
    }
    if (idxA < 0 || idxB < 0) return false;
    int n = static_cast<int>(verts.size());
    if ((idxA + 1) % n == idxB || (idxB + 1) % n == idxA) return false; // already adjacent edge

    std::vector<uint32_t> f1, f2;
    for (int i = idxA; ; i = (i + 1) % n) {
        f1.push_back(verts[i]);
        if (i == idxB) break;
    }
    for (int i = idxB; ; i = (i + 1) % n) {
        f2.push_back(verts[i]);
        if (i == idxA) break;
    }
    if (f1.size() < 3 || f2.size() < 3) return false;

    m_faces[faceId].alive = false;
    RetopoFace rf1, rf2;
    rf1.verts = std::move(f1);
    rf2.verts = std::move(f2);
    m_faces.push_back(std::move(rf1));
    m_faces.push_back(std::move(rf2));
    computeNormals();
    bumpRevision();
    return true;
}

void RetopoMesh::relaxVertices(const std::vector<uint32_t>& verts, const RefMesh* refMesh,
                               float strength, bool lockHardFeatures) {
    if (verts.empty()) return;
    strength = std::clamp(strength, 0.0f, 1.0f);

    std::vector<std::pair<uint32_t, Vec3f>> nextPositions;
    nextPositions.reserve(verts.size());

    for (uint32_t vi : verts) {
        if (!isVertexAlive(vi)) continue;
        auto nbs = getVertexNeighbors(vi);
        if (nbs.empty()) continue;

        Vec3f curPos = m_vertices[vi].pos;

        // Collect hard-feature neighbors (creased or boundary edges)
        std::vector<uint32_t> hardNbs;
        if (lockHardFeatures) {
            for (uint32_t nb : nbs) {
                if (isBoundaryEdge(vi, nb) || getEdgeCrease(vi, nb) > 0.0f) {
                    hardNbs.push_back(nb);
                }
            }
        }

        Vec3f target = curPos;
        if (lockHardFeatures && hardNbs.size() >= 3) {
            // Hard corner: pin completely so sharp corners never round off!
            continue;
        } else if (lockHardFeatures && hardNbs.size() == 2) {
            // Slide ONLY along the crease/boundary line between the 2 feature neighbors
            Vec3f mid = (m_vertices[hardNbs[0]].pos + m_vertices[hardNbs[1]].pos) * 0.5f;
            Vec3f tangent = normalize(m_vertices[hardNbs[1]].pos - m_vertices[hardNbs[0]].pos);
            Vec3f delta = tangent * dot(mid - curPos, tangent);
            target = curPos + delta * strength;
        } else if (lockHardFeatures && hardNbs.size() == 1) {
            continue; // open corner endpoint
        } else {
            // Smooth interior Laplacian average
            Vec3f avg{0.0f};
            for (uint32_t nb : nbs) avg += m_vertices[nb].pos;
            avg = avg / static_cast<float>(nbs.size());
            target = lerp(curPos, avg, strength);
        }

        if (refMesh && !refMesh->empty()) {
            auto hit = refMesh->closestPoint(target);
            if (hit.valid) target = hit.point;
        }
        nextPositions.emplace_back(vi, target);
    }

    for (const auto& [vi, p] : nextPositions) {
        m_vertices[vi].pos = p;
    }
    computeNormals();
    bumpRevision();
}

void RetopoMesh::smoothDeNoiseVertices(const std::vector<uint32_t>& verts, const RefMesh* refMesh,
                                       int iterations, float strength, bool lockHardFeatures) {
    if (verts.empty()) return;
    iterations = std::clamp(iterations, 1, 20);
    for (int it = 0; it < iterations; ++it) {
        relaxVertices(verts, refMesh, strength, lockHardFeatures);
    }
}

void RetopoMesh::alignVerticesToFlow(const std::vector<uint32_t>& verts, const RefMesh* refMesh,
                                     bool evenSpace, bool preserveCurve, bool snapToRef) {
    std::vector<uint32_t> alive;
    std::vector<Vec3f> pts;
    alive.reserve(verts.size());
    pts.reserve(verts.size());
    for (uint32_t vi : verts) {
        if (isVertexAlive(vi)) {
            alive.push_back(vi);
            pts.push_back(m_vertices[vi].pos);
        }
    }
    if (alive.size() < 2) return;

    Lined line = fitBestLinePCA(pts);

    // Compute average surface normal so curve-preserving straighten kills ONLY sideways wiggle
    Vec3d avgN{0.0, 0.0, 0.0};
    for (uint32_t vi : alive) {
        Vec3f n = m_vertices[vi].normal;
        if (refMesh && !refMesh->empty()) {
            if (auto h = refMesh->closestPoint(m_vertices[vi].pos); h.valid) n = h.normal;
        }
        avgN += Vec3d(n);
    }
    bool canCurvePlane = preserveCurve && avgN.lengthSq() > 1e-8;
    Vec3d sideNormal{0.0, 0.0, 0.0};
    if (canCurvePlane) {
        avgN = normalize(avgN);
        sideNormal = cross(line.dir, avgN);
        if (sideNormal.lengthSq() < 1e-8) canCurvePlane = false;
        else sideNormal = normalize(sideNormal);
    }

    // Order vertices along the principal line parameter t
    struct ParamVert {
        uint32_t vi;
        double t;
        Vec3d aligned;
    };
    std::vector<ParamVert> ordered;
    ordered.reserve(alive.size());

    for (uint32_t vi : alive) {
        Vec3d p(m_vertices[vi].pos);
        double t = dot(p - line.point, line.dir);
        Vec3d aligned = canCurvePlane
            ? (p - sideNormal * dot(p - line.point, sideNormal)) // Curve-preserving cutting plane
            : (line.point + line.dir * t);                       // Razor-straight 3D line
        if (snapToRef && refMesh && !refMesh->empty()) {
            if (auto h = refMesh->closestPoint(aligned.toFloat()); h.valid) {
                aligned = Vec3d(h.point);
            }
        }
        ordered.push_back({vi, t, aligned});
    }

    std::sort(ordered.begin(), ordered.end(), [](const ParamVert& a, const ParamVert& b) {
        return a.t < b.t;
    });

    // Optional even arc-length redistribution between the two endpoints
    if (evenSpace && ordered.size() >= 3) {
        std::vector<double> cum(ordered.size(), 0.0);
        for (size_t i = 1; i < ordered.size(); ++i) {
            cum[i] = cum[i - 1] + (ordered[i].aligned - ordered[i - 1].aligned).length();
        }
        double totalLen = cum.back();
        if (totalLen > 1e-8) {
            std::vector<Vec3d> origAligned(ordered.size());
            for (size_t i = 0; i < ordered.size(); ++i) origAligned[i] = ordered[i].aligned;

            for (size_t i = 1; i + 1 < ordered.size(); ++i) {
                double target = totalLen * (static_cast<double>(i) / static_cast<double>(ordered.size() - 1));
                auto it = std::upper_bound(cum.begin(), cum.end(), target);
                size_t seg = std::clamp<size_t>(it == cum.begin() ? 0 : static_cast<size_t>(it - cum.begin() - 1),
                                                0, ordered.size() - 2);
                double segLen = std::max(cum[seg + 1] - cum[seg], 1e-9);
                double u = std::clamp((target - cum[seg]) / segLen, 0.0, 1.0);
                Vec3d np = origAligned[seg] + (origAligned[seg + 1] - origAligned[seg]) * u;
                if (snapToRef && refMesh && !refMesh->empty()) {
                    if (auto h = refMesh->closestPoint(np.toFloat()); h.valid) np = Vec3d(h.point);
                }
                ordered[i].aligned = np;
            }
        }
    }

    for (const auto& pv : ordered) {
        m_vertices[pv.vi].pos = pv.aligned.toFloat();
    }
    computeNormals();
    bumpRevision();
}

void RetopoMesh::alignVerticesToAxis(const std::vector<uint32_t>& verts, int axis,
                                     const RefMesh* refMesh, bool snapToRef) {
    if (axis < 0 || axis > 2) return;
    std::vector<uint32_t> alive;
    double sum = 0.0;
    for (uint32_t vi : verts) {
        if (isVertexAlive(vi)) {
            alive.push_back(vi);
            sum += static_cast<double>(m_vertices[vi].pos[axis]);
        }
    }
    if (alive.size() < 2) return;

    float avgCoord = static_cast<float>(sum / static_cast<double>(alive.size()));
    for (uint32_t vi : alive) {
        Vec3f p = m_vertices[vi].pos;
        p[axis] = avgCoord;
        if (snapToRef && refMesh && !refMesh->empty()) {
            if (auto h = refMesh->closestPoint(p); h.valid) p = h.point;
        }
        m_vertices[vi].pos = p;
    }
    computeNormals();
    bumpRevision();
}

void RetopoMesh::flattenVerticesToBestPlane(const std::vector<uint32_t>& verts,
                                            const RefMesh* refMesh, bool snapBackToRef) {
    std::vector<Vec3f> pts;
    pts.reserve(verts.size());
    for (uint32_t vi : verts) {
        if (isVertexAlive(vi)) pts.push_back(m_vertices[vi].pos);
    }
    if (pts.size() < 3) return;

    Planed plane = fitBestPlanePCA(pts);
    for (uint32_t vi : verts) {
        if (!isVertexAlive(vi)) continue;
        Vec3f p = plane.project(Vec3d(m_vertices[vi].pos)).toFloat();
        if (snapBackToRef && refMesh && !refMesh->empty()) {
            auto hit = refMesh->closestPoint(p);
            if (hit.valid) p = hit.point;
        }
        m_vertices[vi].pos = p;
    }
    computeNormals();
    bumpRevision();
}

void RetopoMesh::projectAllToRef(const RefMesh& refMesh) {
    if (refMesh.empty()) return;
    for (auto& v : m_vertices) {
        if (!v.alive) continue;
        auto hit = refMesh.closestPoint(v.pos);
        if (hit.valid) v.pos = hit.point;
    }
    computeNormals();
    bumpRevision();
}

// ============================================================================
// Freeform PolyModeling Operators (reference-free hard-surface modeling!)
// ============================================================================

void RetopoMesh::translateVertices(const std::vector<uint32_t>& verts, const Vec3f& delta) {
    if (verts.empty()) return;
    for (uint32_t vi : verts) {
        if (isVertexAlive(vi)) m_vertices[vi].pos += delta;
    }
    computeNormals();
    bumpRevision();
}

void RetopoMesh::scaleVertices(const std::vector<uint32_t>& verts, const Vec3f& pivot, const Vec3f& scale) {
    if (verts.empty()) return;
    for (uint32_t vi : verts) {
        if (!isVertexAlive(vi)) continue;
        Vec3f d = m_vertices[vi].pos - pivot;
        m_vertices[vi].pos = {
            pivot.x + d.x * scale.x,
            pivot.y + d.y * scale.y,
            pivot.z + d.z * scale.z
        };
    }
    computeNormals();
    bumpRevision();
}

void RetopoMesh::pushVerticesAlongNormals(const std::vector<uint32_t>& verts, float amount) {
    if (verts.empty() || std::abs(amount) < 1e-7f) return;
    computeNormals();
    for (uint32_t vi : verts) {
        if (isVertexAlive(vi)) {
            m_vertices[vi].pos += m_vertices[vi].normal * amount;
        }
    }
    computeNormals();
    bumpRevision();
}

bool RetopoMesh::extrudeFaces(const std::vector<uint32_t>& faceIds, float distance, std::vector<uint32_t>* outNewFaces) {
    std::unordered_set<uint32_t> selSet;
    for (uint32_t fi : faceIds) {
        if (isFaceAlive(fi)) selSet.insert(fi);
    }
    if (selSet.empty()) return false;
    computeNormals();

    // 1. Collect all vertices in selected region and compute per-vertex region normal
    std::unordered_map<uint32_t, Vec3f> vertNormalSum;
    std::unordered_map<EdgeKey, std::pair<int, std::pair<uint32_t, uint32_t>>, EdgeKeyHash> edgeCount;
    for (uint32_t fi : selSet) {
        const auto& f = m_faces[fi];
        size_t n = f.verts.size();
        for (size_t i = 0; i < n; ++i) {
            uint32_t a = f.verts[i];
            uint32_t b = f.verts[(i + 1) % n];
            vertNormalSum[a] += f.normal;
            auto& ec = edgeCount[EdgeKey(a, b)];
            ec.first++;
            ec.second = {a, b};
        }
    }

    // 2. Duplicate all vertices in the selected region, offset by region normal * distance
    std::unordered_map<uint32_t, uint32_t> oldToNew;
    oldToNew.reserve(vertNormalSum.size());
    for (const auto& [vi, nSum] : vertNormalSum) {
        Vec3f n = normalize(nSum);
        uint32_t nv = addVertex(m_vertices[vi].pos + n * distance);
        oldToNew[vi] = nv;
    }

    // 3. Rewire selected faces to use the new extruded vertices (moving the cap outward)
    clearSelection();
    if (outNewFaces) outNewFaces->clear();

    for (uint32_t fi : selSet) {
        auto& f = m_faces[fi];
        for (uint32_t& vi : f.verts) {
            vi = oldToNew[vi];
            m_vertices[vi].selected = true;
        }
        f.selected = true;
        if (outNewFaces) outNewFaces->push_back(fi);
    }

    // 4. Bridge every perimeter edge of the selected region (count == 1) with a side wall quad!
    for (const auto& [ek, info] : edgeCount) {
        if (info.first != 1) continue;
        uint32_t a = info.second.first;
        uint32_t b = info.second.second;
        uint32_t na = oldToNew[a];
        uint32_t nb = oldToNew[b];
        RetopoFace side;
        side.verts = {a, b, nb, na};
        side.alive = true;
        m_faces.push_back(std::move(side));
    }

    // 5. Remove any original interior-only vertices that are no longer used by any face
    for (const auto& [oldV, _] : oldToNew) {
        if (getVertexFaces(oldV).empty()) {
            m_vertices[oldV].alive = false;
            m_vertices[oldV].selected = false;
        }
    }

    computeNormals();
    bumpRevision();
    return true;
}

bool RetopoMesh::insetFaces(const std::vector<uint32_t>& faceIds, float insetFraction, std::vector<uint32_t>* outInnerFaces) {
    insetFraction = std::clamp(insetFraction, 0.05f, 0.85f);
    std::vector<uint32_t> valid;
    for (uint32_t fi : faceIds) {
        if (isFaceAlive(fi) && m_faces[fi].verts.size() >= 3) valid.push_back(fi);
    }
    if (valid.empty()) return false;

    clearSelection();
    if (outInnerFaces) outInnerFaces->clear();

    for (uint32_t fi : valid) {
        std::vector<uint32_t> origVerts = m_faces[fi].verts;
        size_t n = origVerts.size();
        Vec3f center{0.0f};
        for (uint32_t vi : origVerts) center += m_vertices[vi].pos;
        center = center / static_cast<float>(n);

        // Create inset ring of inner vertices
        std::vector<uint32_t> innerVerts(n);
        for (size_t i = 0; i < n; ++i) {
            Vec3f p = lerp(m_vertices[origVerts[i]].pos, center, insetFraction);
            innerVerts[i] = addVertex(p);
            m_vertices[innerVerts[i]].selected = true;
        }

        // Replace original face with inner face
        m_faces[fi].verts = innerVerts;
        m_faces[fi].selected = true;
        if (outInnerFaces) outInnerFaces->push_back(fi);

        // Emit n clean quad border faces connecting outer ring -> inner ring
        for (size_t i = 0; i < n; ++i) {
            uint32_t o0 = origVerts[i];
            uint32_t o1 = origVerts[(i + 1) % n];
            uint32_t i1 = innerVerts[(i + 1) % n];
            uint32_t i0 = innerVerts[i];
            RetopoFace rim;
            rim.verts = {o0, o1, i1, i0};
            rim.alive = true;
            m_faces.push_back(std::move(rim));
        }
    }

    computeNormals();
    bumpRevision();
    return true;
}

bool RetopoMesh::solidifyMesh(float thickness) {
    if (std::abs(thickness) < 1e-6f || aliveFaceCount() == 0) return false;
    computeNormals();

    // Capture current alive faces and boundary edges before mutating
    std::vector<uint32_t> origFaces;
    for (uint32_t fi = 0; fi < m_faces.size(); ++fi) {
        if (m_faces[fi].alive && m_faces[fi].verts.size() >= 3) origFaces.push_back(fi);
    }
    auto boundaryEdges = getDirectedBoundaryEdges();

    // Create offset back-shell vertex for every alive vertex
    std::unordered_map<uint32_t, uint32_t> frontToBack;
    size_t origVertSize = m_vertices.size();
    for (uint32_t vi = 0; vi < origVertSize; ++vi) {
        if (!m_vertices[vi].alive) continue;
        Vec3f backPos = m_vertices[vi].pos - m_vertices[vi].normal * thickness;
        frontToBack[vi] = addVertex(backPos);
    }

    // Create reversed back-shell faces
    for (uint32_t fi : origFaces) {
        const auto& fv = m_faces[fi].verts;
        std::vector<uint32_t> backVerts;
        backVerts.reserve(fv.size());
        for (auto rit = fv.rbegin(); rit != fv.rend(); ++rit) {
            backVerts.push_back(frontToBack[*rit]);
        }
        RetopoFace bf;
        bf.verts = std::move(backVerts);
        bf.alive = true;
        m_faces.push_back(std::move(bf));
    }

    // Bridge every open boundary edge with a clean rim quad!
    for (const auto& [a, b] : boundaryEdges) {
        uint32_t ba = frontToBack[a];
        uint32_t bb = frontToBack[b];
        RetopoFace rim;
        rim.verts = {b, a, ba, bb};
        rim.alive = true;
        m_faces.push_back(std::move(rim));
    }

    computeNormals();
    bumpRevision();
    return true;
}

bool RetopoMesh::weldVerticesToCenter(const std::vector<uint32_t>& verts) {
    std::vector<uint32_t> alive;
    for (uint32_t vi : verts) {
        if (isVertexAlive(vi) && std::find(alive.begin(), alive.end(), vi) == alive.end()) {
            alive.push_back(vi);
        }
    }
    if (alive.size() < 2) return false;

    Vec3f center{0.0f};
    for (uint32_t vi : alive) center += m_vertices[vi].pos;
    center = center / static_cast<float>(alive.size());

    uint32_t keep = alive[0];
    m_vertices[keep].pos = center;
    for (size_t i = 1; i < alive.size(); ++i) {
        mergeVertices(keep, alive[i]);
    }
    m_vertices[keep].selected = true;
    computeNormals();
    bumpRevision();
    return true;
}

void RetopoMesh::clearSelection() {
    for (auto& v : m_vertices) v.selected = false;
    for (auto& f : m_faces) f.selected = false;
}

void RetopoMesh::selectAll() {
    for (auto& v : m_vertices) if (v.alive) v.selected = true;
    for (auto& f : m_faces) if (f.alive) f.selected = true;
}

void RetopoMesh::syncFaceSelectionFromVertices() {
    for (auto& f : m_faces) {
        if (!f.alive || f.verts.empty()) { f.selected = false; continue; }
        bool allSel = true;
        for (uint32_t vi : f.verts) {
            if (!isVertexAlive(vi) || !m_vertices[vi].selected) { allSel = false; break; }
        }
        f.selected = allSel;
    }
}

bool RetopoMesh::selectConnectedShell() {
    std::deque<uint32_t> q;
    std::unordered_set<uint32_t> visitedV;

    for (uint32_t i = 0; i < m_vertices.size(); ++i) {
        if (m_vertices[i].alive && m_vertices[i].selected) {
            q.push_back(i);
            visitedV.insert(i);
        }
    }
    for (const auto& f : m_faces) {
        if (!f.alive || !f.selected) continue;
        for (uint32_t vi : f.verts) {
            if (isVertexAlive(vi) && visitedV.insert(vi).second) q.push_back(vi);
        }
    }
    if (q.empty()) return false;

    // Build vertex -> face adjacency once for fast O(V+F) flood fill
    std::vector<std::vector<uint32_t>> vFaces(m_vertices.size());
    for (uint32_t fi = 0; fi < m_faces.size(); ++fi) {
        if (!m_faces[fi].alive) continue;
        for (uint32_t vi : m_faces[fi].verts) vFaces[vi].push_back(fi);
    }

    while (!q.empty()) {
        uint32_t v = q.front();
        q.pop_front();
        m_vertices[v].selected = true;
        for (uint32_t fi : vFaces[v]) {
            m_faces[fi].selected = true;
            for (uint32_t nb : m_faces[fi].verts) {
                if (isVertexAlive(nb) && visitedV.insert(nb).second) {
                    q.push_back(nb);
                }
            }
        }
    }
    return true;
}

std::vector<uint32_t> RetopoMesh::selectedVertices() const {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < m_vertices.size(); ++i) {
        if (m_vertices[i].alive && m_vertices[i].selected) out.push_back(i);
    }
    return out;
}

std::vector<uint32_t> RetopoMesh::selectedFaces() const {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < m_faces.size(); ++i) {
        if (m_faces[i].alive && m_faces[i].selected) out.push_back(i);
    }
    return out;
}

uint32_t RetopoMesh::findSymmetricVertex(const Vec3f& pos, float tolerance) const {
    Vec3f mirror{-pos.x, pos.y, pos.z};
    float bestSq = tolerance * tolerance;
    uint32_t bestIdx = UINT32_MAX;
    for (uint32_t i = 0; i < m_vertices.size(); ++i) {
        if (!m_vertices[i].alive) continue;
        float dSq = (m_vertices[i].pos - mirror).lengthSq();
        if (dSq < bestSq) {
            bestSq = dSq;
            bestIdx = i;
        }
    }
    return bestIdx;
}

void RetopoMesh::computeNormals() {
    for (auto& v : m_vertices) v.normal = {0.0f, 0.0f, 0.0f};

    for (auto& f : m_faces) {
        if (!f.alive || f.verts.size() < 3) continue;
        Vec3f fn{0.0f};
        for (size_t i = 1; i + 1 < f.verts.size(); ++i) {
            const Vec3f& a = m_vertices[f.verts[0]].pos;
            const Vec3f& b = m_vertices[f.verts[i]].pos;
            const Vec3f& c = m_vertices[f.verts[i + 1]].pos;
            fn += cross(b - a, c - a);
        }
        f.normal = normalize(fn);
        for (uint32_t vi : f.verts) m_vertices[vi].normal += fn;
    }

    for (auto& v : m_vertices) {
        if (v.alive) v.normal = normalize(v.normal);
    }
}

uint32_t RetopoMesh::aliveVertexCount() const {
    uint32_t c = 0;
    for (const auto& v : m_vertices) if (v.alive) ++c;
    return c;
}

uint32_t RetopoMesh::aliveFaceCount() const {
    uint32_t c = 0;
    for (const auto& f : m_faces) if (f.alive) ++c;
    return c;
}

uint32_t RetopoMesh::quadCount() const {
    uint32_t c = 0;
    for (const auto& f : m_faces) if (f.alive && f.verts.size() == 4) ++c;
    return c;
}

ExportLayerMesh RetopoMesh::toExportMesh(const std::string& layerName) const {
    ExportLayerMesh out;
    out.name = layerName;
    std::vector<uint32_t> remap(m_vertices.size(), UINT32_MAX);
    for (uint32_t i = 0; i < m_vertices.size(); ++i) {
        if (!m_vertices[i].alive) continue;
        remap[i] = static_cast<uint32_t>(out.positions.size());
        out.positions.push_back(m_vertices[i].pos);
    }
    for (const auto& f : m_faces) {
        if (!f.alive || f.verts.size() < 3) continue;
        std::vector<uint32_t> fv;
        fv.reserve(f.verts.size());
        bool ok = true;
        for (uint32_t vi : f.verts) {
            if (vi >= remap.size() || remap[vi] == UINT32_MAX) { ok = false; break; }
            fv.push_back(remap[vi]);
        }
        if (ok) out.faces.push_back(std::move(fv));
    }
    return out;
}

// ============================================================================
// RetopoDocument (Multi-Layer Section Isolation + Undo/Redo)
// ============================================================================

RetopoDocument::RetopoDocument() {
    reset();
}

Vec4f RetopoDocument::paletteColor(int index) {
    static const Vec4f kColors[] = {
        {0.22f, 0.72f, 0.98f, 1.0f}, // Cyan-Blue
        {0.98f, 0.58f, 0.20f, 1.0f}, // Amber-Orange
        {0.34f, 0.86f, 0.52f, 1.0f}, // Emerald
        {0.82f, 0.44f, 0.96f, 1.0f}, // Violet
        {0.96f, 0.36f, 0.48f, 1.0f}, // Coral-Red
        {0.96f, 0.84f, 0.28f, 1.0f}, // Gold
        {0.26f, 0.90f, 0.86f, 1.0f}, // Teal
        {0.98f, 0.52f, 0.78f, 1.0f}, // Rose-Pink
        {0.66f, 0.88f, 0.28f, 1.0f}, // Lime
        {0.52f, 0.58f, 0.98f, 1.0f}, // Periwinkle
    };
    return kColors[std::abs(index) % static_cast<int>(std::size(kColors))];
}

void RetopoDocument::reset() {
    m_layers.clear();
    m_undoStack.clear();
    m_redoStack.clear();
    soloActive = false;
    m_nextColorIndex = 1;

    RetopoLayer base;
    base.id = m_nextLayerId++;
    base.name = "Main_Chassis";
    base.color = paletteColor(0);
    m_layers.push_back(std::move(base));
    m_activeLayer = 0;
}

void RetopoDocument::setActiveLayer(int idx) {
    if (idx >= 0 && idx < static_cast<int>(m_layers.size())) {
        m_activeLayer = idx;
    }
}

bool RetopoDocument::isLayerEffectivelyVisible(int idx) const {
    if (idx < 0 || idx >= static_cast<int>(m_layers.size())) return false;
    if (soloActive) return idx == m_activeLayer;
    return m_layers[idx].visible;
}

bool RetopoDocument::canEditActiveLayer() const {
    if (m_activeLayer < 0 || m_activeLayer >= static_cast<int>(m_layers.size())) return false;
    const auto& l = m_layers[m_activeLayer];
    return !l.locked && isLayerEffectivelyVisible(m_activeLayer);
}

int RetopoDocument::addLayer(const std::string& name) {
    pushUndo("Add Layer");
    RetopoLayer layer;
    int idx = static_cast<int>(m_layers.size());
    layer.id = m_nextLayerId++;
    layer.name = name.empty() ? ("Section_" + std::to_string(m_nextColorIndex + 1)) : name;
    layer.color = paletteColor(m_nextColorIndex++);
    m_layers.push_back(std::move(layer));
    m_activeLayer = idx;
    return idx;
}

int RetopoDocument::duplicateActiveLayer() {
    if (m_layers.empty()) return -1;
    pushUndo("Duplicate Layer");
    RetopoLayer copy = m_layers[m_activeLayer];
    copy.id = m_nextLayerId++;
    copy.name += "_Copy";
    copy.color = paletteColor(m_nextColorIndex++);
    copy.mesh.bumpRevision();
    m_layers.insert(m_layers.begin() + m_activeLayer + 1, std::move(copy));
    m_activeLayer += 1;
    return m_activeLayer;
}

int RetopoDocument::splitSelectionToNewLayer(const std::string& name) {
    if (m_layers.empty()) return -1;
    auto& srcMesh = m_layers[m_activeLayer].mesh;

    // 1. Gather selected faces (explicitly selected OR faces whose vertices are all selected)
    std::vector<uint32_t> moveFaces = srcMesh.selectedFaces();
    if (moveFaces.empty()) {
        for (uint32_t fi = 0; fi < srcMesh.faces().size(); ++fi) {
            const auto& f = srcMesh.faces()[fi];
            if (!f.alive || f.verts.empty()) continue;
            bool allSel = true;
            for (uint32_t vi : f.verts) {
                if (!srcMesh.isVertexAlive(vi) || !srcMesh.vertices()[vi].selected) {
                    allSel = false;
                    break;
                }
            }
            if (allSel) moveFaces.push_back(fi);
        }
    }
    if (moveFaces.empty()) return -1;

    pushUndo("Split Selection to Layer");

    // Re-fetch source reference cleanly (pushUndo copied m_layers by value)
    RetopoLayer& srcLayer = m_layers[m_activeLayer];
    RetopoMesh& src = srcLayer.mesh;

    RetopoLayer newLayer;
    newLayer.id = m_nextLayerId++;
    newLayer.name = name.empty() ? (srcLayer.name + "_Part" + std::to_string(m_nextColorIndex + 1)) : name;
    newLayer.color = paletteColor(m_nextColorIndex++);
    newLayer.visible = true;
    newLayer.locked = false;

    // 2. Copy referenced vertices, faces, and creases into the new layer
    std::unordered_map<uint32_t, uint32_t> oldToNew;
    std::unordered_set<uint32_t> moveFaceSet(moveFaces.begin(), moveFaces.end());

    for (uint32_t fi : moveFaces) {
        const auto& f = src.faces()[fi];
        if (!f.alive || f.verts.size() < 3) continue;
        std::vector<uint32_t> nfVerts;
        nfVerts.reserve(f.verts.size());
        for (uint32_t vi : f.verts) {
            auto it = oldToNew.find(vi);
            if (it == oldToNew.end()) {
                uint32_t nv = newLayer.mesh.addVertex(src.vertices()[vi].pos);
                oldToNew.emplace(vi, nv);
                nfVerts.push_back(nv);
            } else {
                nfVerts.push_back(it->second);
            }
        }
        newLayer.mesh.addFace(nfVerts);
    }

    for (const auto& [ek, w] : src.creases()) {
        if (w <= 0.0f) continue;
        auto itA = oldToNew.find(ek.a);
        auto itB = oldToNew.find(ek.b);
        if (itA != oldToNew.end() && itB != oldToNew.end() &&
            newLayer.mesh.hasEdge(itA->second, itB->second)) {
            newLayer.mesh.setEdgeCrease(itA->second, itB->second, w);
        }
    }
    newLayer.mesh.computeNormals();
    newLayer.mesh.bumpRevision();

    // 3. Remove split faces from source layer & clean up orphaned vertices/creases
    for (uint32_t fi : moveFaces) {
        src.deleteFace(fi, true);
    }
    src.clearSelection();

    // 4. Insert new layer right above source layer and activate it!
    int insertIdx = m_activeLayer + 1;
    m_layers.insert(m_layers.begin() + insertIdx, std::move(newLayer));
    m_activeLayer = insertIdx;
    return insertIdx;
}

bool RetopoDocument::deleteLayer(int idx) {
    if (m_layers.size() <= 1 || idx < 0 || idx >= static_cast<int>(m_layers.size())) return false;
    pushUndo("Delete Layer");
    m_layers.erase(m_layers.begin() + idx);
    m_activeLayer = std::clamp(m_activeLayer, 0, static_cast<int>(m_layers.size()) - 1);
    return true;
}

bool RetopoDocument::mergeLayerDown(int idx) {
    if (idx <= 0 || idx >= static_cast<int>(m_layers.size())) return false;
    pushUndo("Merge Layer Down");

    RetopoLayer& src = m_layers[idx];
    RetopoLayer& dst = m_layers[idx - 1];

    // Copy all alive vertices, faces, and creases from src into dst
    std::vector<uint32_t> remap(src.mesh.vertices().size(), UINT32_MAX);
    for (uint32_t i = 0; i < src.mesh.vertices().size(); ++i) {
        if (!src.mesh.vertices()[i].alive) continue;
        remap[i] = dst.mesh.addVertex(src.mesh.vertices()[i].pos);
    }
    for (const auto& f : src.mesh.faces()) {
        if (!f.alive || f.verts.size() < 3) continue;
        std::vector<uint32_t> fv;
        fv.reserve(f.verts.size());
        for (uint32_t vi : f.verts) fv.push_back(remap[vi]);
        dst.mesh.addFace(fv);
    }
    for (const auto& [ek, w] : src.mesh.creases()) {
        if (ek.a < remap.size() && ek.b < remap.size() &&
            remap[ek.a] != UINT32_MAX && remap[ek.b] != UINT32_MAX) {
            dst.mesh.setEdgeCrease(remap[ek.a], remap[ek.b], w);
        }
    }

    m_layers.erase(m_layers.begin() + idx);
    m_activeLayer = idx - 1;
    return true;
}

bool RetopoDocument::moveLayer(int idx, int delta) {
    int target = idx + delta;
    if (idx < 0 || idx >= static_cast<int>(m_layers.size()) ||
        target < 0 || target >= static_cast<int>(m_layers.size())) return false;
    pushUndo("Reorder Layer");
    std::swap(m_layers[idx], m_layers[target]);
    if (m_activeLayer == idx) m_activeLayer = target;
    else if (m_activeLayer == target) m_activeLayer = idx;
    return true;
}

void RetopoDocument::pushUndo(const std::string& actionLabel) {
    Snapshot snap;
    snap.layers = m_layers;
    snap.activeLayer = m_activeLayer;
    snap.label = actionLabel;
    m_undoStack.push_back(std::move(snap));
    if (m_undoStack.size() > kMaxUndoDepth) m_undoStack.pop_front();
    m_redoStack.clear();
}

bool RetopoDocument::undo() {
    if (m_undoStack.empty()) return false;
    Snapshot cur{m_layers, m_activeLayer, "Redo"};
    m_redoStack.push_back(std::move(cur));

    Snapshot prev = std::move(m_undoStack.back());
    m_undoStack.pop_back();
    m_layers = std::move(prev.layers);
    m_activeLayer = std::clamp(prev.activeLayer, 0, static_cast<int>(m_layers.size()) - 1);
    for (auto& l : m_layers) l.mesh.bumpRevision();
    return true;
}

bool RetopoDocument::redo() {
    if (m_redoStack.empty()) return false;
    Snapshot cur{m_layers, m_activeLayer, "Undo"};
    m_undoStack.push_back(std::move(cur));

    Snapshot next = std::move(m_redoStack.back());
    m_redoStack.pop_back();
    m_layers = std::move(next.layers);
    m_activeLayer = std::clamp(next.activeLayer, 0, static_cast<int>(m_layers.size()) - 1);
    for (auto& l : m_layers) l.mesh.bumpRevision();
    return true;
}

uint64_t RetopoDocument::combinedRevision() const {
    uint64_t h = static_cast<uint64_t>(m_layers.size()) * 1469598103934665603ULL;
    for (const auto& l : m_layers) {
        h ^= l.mesh.revision() + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

std::vector<ExportLayerMesh> RetopoDocument::gatherExportLayers(bool onlyActiveLayer) const {
    std::vector<ExportLayerMesh> out;
    for (int i = 0; i < static_cast<int>(m_layers.size()); ++i) {
        if (onlyActiveLayer && i != m_activeLayer) continue;
        if (!onlyActiveLayer && !isLayerEffectivelyVisible(i)) continue;
        auto exp = m_layers[i].mesh.toExportMesh(m_layers[i].name);
        if (!exp.faces.empty()) out.push_back(std::move(exp));
    }
    return out;
}

} // namespace tf
