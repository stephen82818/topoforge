#include "tools/tool_system.h"
#include "geo/hard_surface.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace tf {

namespace {

constexpr int kSynthVertId = -1000000;

float distPointToSegment2D(const Vec2f& p, const Vec2f& a, const Vec2f& b, float& outT) {
    Vec2f ab = b - a;
    float lenSq = ab.lengthSq();
    float t = lenSq > 1e-6f ? std::clamp(((p.x - a.x) * ab.x + (p.y - a.y) * ab.y) / lenSq, 0.0f, 1.0f) : 0.0f;
    outT = t;
    Vec2f proj = a + ab * t;
    return (p - proj).length();
}

// Sort 4 3D points counter-clockwise around their centroid projected onto plane defined by `normal`
void orderFourPointsCCW(std::array<Vec3f, 4>& pts, std::array<int, 4>& ids, const Vec3f& normal) {
    Vec3f center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25f;
    Vec3f n = normalize(normal);
    Vec3f refAxis = std::abs(n.y) < 0.9f ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    Vec3f u = normalize(cross(refAxis, n));
    Vec3f v = cross(n, u);

    std::array<int, 4> perm = {0, 1, 2, 3};
    std::array<float, 4> angles{};
    for (int i = 0; i < 4; ++i) {
        Vec3f d = pts[i] - center;
        angles[i] = std::atan2(dot(d, v), dot(d, u));
    }
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return angles[a] < angles[b]; });

    std::array<Vec3f, 4> sortedPts;
    std::array<int, 4> sortedIds;
    for (int i = 0; i < 4; ++i) {
        sortedPts[i] = pts[perm[i]];
        sortedIds[i] = ids[perm[i]];
    }
    pts = sortedPts;
    ids = sortedIds;
}

} // namespace

void ToolSystem::cancelTransientState() {
    m_draggingVertex = false;
    m_dragVertIdx = UINT32_MAX;
    m_dragMirrorVertIdx = UINT32_MAX;
    m_relaxing = false;
    m_deletePreviewActive = false;
    m_deletePreviewFace = UINT32_MAX;
    m_hasCandidateQuad = false;
    m_showLoopPreview = false;
    m_loopPreviews.clear();
    m_drawingStrip = false;
    m_stripAnchoredStart = false;
    m_stripStartU = UINT32_MAX;
    m_stripStartV = UINT32_MAX;
    m_stripRawPoints.clear();
    m_stripRawNormals.clear();
    m_stripLeftRail.clear();
    m_stripRightRail.clear();
    m_extendingEdge = false;
    m_extSnapU = UINT32_MAX;
    m_extSnapV = UINT32_MAX;
    m_hasBridgeFirst = false;
    m_hasKnifeStart = false;
    m_boxSelecting = false;
    m_boxDragging = false;
    m_gizmoDragging = false;
    m_gizmoActiveAxis = GizmoAxis::None;
    m_moveBrushing = false;
    m_moveBrushVerts.clear();
}

void ToolSystem::calibrateToRefMesh(const RefMesh& refMesh) {
    if (refMesh.empty()) return;
    float r = std::max(refMesh.boundingRadius(), 1e-3f);
    settings.polyStripWidth = std::clamp(r * 0.08f, 1e-3f, r * 0.5f);
    settings.borderExtrudeDist = settings.polyStripWidth;
    settings.extrudeDistance = std::clamp(r * 0.04f, 1e-3f, r * 0.4f);
    settings.solidifyThickness = std::clamp(r * 0.025f, 1e-3f, r * 0.3f);
}

CursorSnap ToolSystem::evaluateSnap(float mx, float my, float vpW, float vpH,
                                    const Camera& camera, const RefMesh& refMesh,
                                    const RetopoDocument& doc, uint32_t ignoreVertex) const {
    CursorSnap snap;
    Rayf ray = camera.screenToRay(mx, my, vpW, vpH);
    Vec2f mousePt{mx, my};
    const auto& activeMesh = doc.activeLayer().mesh;

    // 1. Raycast high-poly reference mesh (only in Retopo mode!) + occlusion helper
    const bool isPolyModel = (settings.workMode == WorkMode::PolyModel);
    RayHit refHit = isPolyModel ? RayHit{} : refMesh.raycast(ray);
    const Vec3f camPos = camera.position();
    const Vec3f camFwd = camera.forward();
    auto isOccludedByRef = [&](const Vec3f& p) -> bool {
        if (isPolyModel || refMesh.empty()) return false;
        float occEps = std::max(camera.worldUnitsPerPixel(p, vpH) * 5.0f,
                                refMesh.boundingRadius() * 0.003f);
        if (camera.orthographic) {
            float span = camera.distance * 2.0f;
            return refMesh.raycast(Rayf(p - camFwd * span, camFwd), span - occEps).hit;
        }
        Vec3f toV = p - camPos;
        float dist = toV.length();
        if (dist <= occEps * 2.0f) return false;
        return refMesh.raycast(Rayf(camPos, toV / dist), dist - occEps).hit;
    };

    // 2. Check active-layer vertices (highest pick priority so dragging/welding feels effortless)
    float bestVertDistPx = settings.snapRadiusPx;
    for (uint32_t i = 0; i < activeMesh.vertices().size(); ++i) {
        if (i == ignoreVertex || !activeMesh.vertices()[i].alive) continue;
        const Vec3f& vp = activeMesh.vertices()[i].pos;
        Vec2f sp;
        if (!camera.worldToScreen(vp, vpW, vpH, sp)) continue;
        float d = (sp - mousePt).length();
        if (d >= bestVertDistPx) continue;
        if (isOccludedByRef(vp)) continue;
        bestVertDistPx = d;
        snap.valid = true;
        snap.kind = SnapKind::ActiveVertex;
        snap.worldPos = vp;
        snap.normal = activeMesh.vertices()[i].normal;
        snap.hoveredVertex = i;
    }

    // 3. Check active-layer edges (for Edge Loop, Edge Extend, Bridge, Crease, Knife)
    float bestEdgeDistPx = settings.snapRadiusPx * 0.9f;
    auto edges = activeMesh.getAllUniqueEdges();
    for (const EdgeKey& ek : edges) {
        const Vec3f& a = activeMesh.vertices()[ek.a].pos;
        const Vec3f& b = activeMesh.vertices()[ek.b].pos;
        Vec2f sa, sb;
        if (!camera.worldToScreen(a, vpW, vpH, sa) || !camera.worldToScreen(b, vpW, vpH, sb)) continue;
        float t = 0.5f;
        float d = distPointToSegment2D(mousePt, sa, sb, t);
        if (d >= bestEdgeDistPx) continue;
        Vec3f hitPt = lerp(a, b, t);
        if (isOccludedByRef(hitPt)) continue;
        bestEdgeDistPx = d;
        snap.hasHoveredEdge = true;
        snap.hoveredEdge = ek;
        snap.hoveredEdgeT = t;
    }

    // 4. Check hovered active-layer face (for delete / select / knife)
    float bestFaceT = std::numeric_limits<float>::infinity();
    for (uint32_t fi = 0; fi < activeMesh.faces().size(); ++fi) {
        const auto& f = activeMesh.faces()[fi];
        if (!f.alive || f.verts.size() < 3) continue;
        const Vec3f& v0 = activeMesh.vertices()[f.verts[0]].pos;
        for (size_t k = 1; k + 1 < f.verts.size(); ++k) {
            const Vec3f& v1 = activeMesh.vertices()[f.verts[k]].pos;
            const Vec3f& v2 = activeMesh.vertices()[f.verts[k + 1]].pos;
            float t, u, v;
            if (intersectRayTriangle(ray, v0, v1, v2, bestFaceT, t, u, v)) {
                bestFaceT = t;
                snap.hoveredFace = fi;
            }
        }
    }

    if (snap.kind == SnapKind::ActiveVertex) {
        return snap;
    }

    // 5. Cross-layer reference vertex snapping (align cleanly to locked/other visible layers!)
    if (settings.snapToOtherLayers) {
        float bestOtherPx = settings.snapRadiusPx * 0.85f;
        Vec3f bestOtherPos{};
        bool foundOther = false;
        for (int li = 0; li < doc.layerCount(); ++li) {
            if (li == doc.activeLayerIndex() || !doc.isLayerEffectivelyVisible(li)) continue;
            const auto& lm = doc.layers()[li].mesh;
            for (const auto& v : lm.vertices()) {
                if (!v.alive) continue;
                Vec2f sp;
                if (!camera.worldToScreen(v.pos, vpW, vpH, sp)) continue;
                float d = (sp - mousePt).length();
                if (d >= bestOtherPx) continue;
                if (isOccludedByRef(v.pos)) continue;
                bestOtherPx = d;
                bestOtherPos = v.pos;
                foundOther = true;
            }
        }
        if (foundOther) {
            snap.valid = true;
            snap.kind = SnapKind::CrossLayerVertex;
            snap.worldPos = bestOtherPos;
            snap.normal = refHit.hit ? refHit.normal : Vec3f{0.0f, 1.0f, 0.0f};
            return snap;
        }
    }

    // 6. Reference surface hit + Hard-Surface Magnetic Feature Corner / Ridge Snap + X=0 Symmetry Snap
    if (refHit.hit) {
        snap.valid = true;
        snap.kind = SnapKind::Surface;
        snap.worldPos = refHit.point;
        snap.normal = refHit.normal;

        float worldSnapRadius = camera.worldUnitsPerPixel(refHit.point, vpH) * settings.snapRadiusPx;

        // Symmetry centerline magnetic lock when X-symmetry is active
        if (doc.symmetryX && std::abs(snap.worldPos.x) < std::max(doc.symmetryWeldTol, worldSnapRadius * 0.7f)) {
            Vec3f symPos{0.0f, snap.worldPos.y, snap.worldPos.z};
            auto ch = refMesh.closestPoint(symPos);
            if (ch.valid) {
                snap.worldPos = {0.0f, ch.point.y, ch.point.z};
                snap.normal = ch.normal;
            } else {
                snap.worldPos.x = 0.0f;
            }
            snap.kind = SnapKind::SymmetryCenter;
            return snap;
        }

        // Hard-surface feature corner & sharp ridge magnetic snapping
        if (settings.snapToFeatureEdges) {
            auto fSnap = snapToHardSurfaceFeature(refMesh, snap.worldPos, worldSnapRadius);
            if (fSnap.snapped) {
                snap.worldPos = fSnap.position;
                snap.kind = fSnap.isCorner ? SnapKind::FeatureCorner : SnapKind::FeatureEdge;
            }
        }
    }

    return snap;
}

bool ToolSystem::findCandidateQuad(const Vec3f& cursorPos, const RetopoMesh& mesh,
                                   const RefMesh& refMesh,
                                   std::array<Vec3f, 4>& outPts,
                                   std::array<int, 4>& outVertIds,
                                   const Camera& camera) const {
    auto faceExistsWithVerts = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> bool {
        std::array<uint32_t, 4> s4 = {a, b, c, d};
        std::sort(s4.begin(), s4.end());
        for (const auto& f : mesh.faces()) {
            if (!f.alive || f.verts.size() != 4) continue;
            std::array<uint32_t, 4> sf = {f.verts[0], f.verts[1], f.verts[2], f.verts[3]};
            std::sort(sf.begin(), sf.end());
            if (sf == s4) return true;
        }
        return false;
    };

    // Gather all open boundary edges and vertex -> boundary-neighbor adjacency
    auto dirBounds = mesh.getDirectedBoundaryEdges();
    std::unordered_map<uint32_t, std::vector<uint32_t>> boundAdj;
    boundAdj.reserve(dirBounds.size() * 2 + 8);
    for (const auto& [u, v] : dirBounds) {
        boundAdj[u].push_back(v);
        boundAdj[v].push_back(u);
    }

    // Helper: outward open-side unit direction from a boundary edge (u, v) away from its existing adjacent face
    auto boundaryOutwardDir = [&](uint32_t u, uint32_t v, Vec3f& outMid, Vec3f& outDir) -> bool {
        auto adj = mesh.getEdgeFaces(u, v);
        if (adj.size() != 1) return false;
        const auto& f = mesh.faces()[adj[0]];
        Vec3f fc{0.0f};
        for (uint32_t vi : f.verts) fc += mesh.vertices()[vi].pos;
        fc = fc / static_cast<float>(f.verts.size());

        const Vec3f& pu = mesh.vertices()[u].pos;
        const Vec3f& pv = mesh.vertices()[v].pos;
        outMid = (pu + pv) * 0.5f;
        Vec3f eDir = normalize(pv - pu);
        Vec3f n = f.normal;
        if (n.lengthSq() < 1e-6f) n = normalize(camera.position() - outMid);
        outDir = normalize(cross(eDir, n));
        if (dot(outDir, fc - outMid) > 0.0f) outDir = -outDir;
        return true;
    };

    // Helper: check if cursorPos projects inside triangle (a, b, c) along its normal (works at any steep angle)
    auto pointInTri3D = [](const Vec3f& p, const Vec3f& a, const Vec3f& b, const Vec3f& c) -> bool {
        Vec3f n = cross(b - a, c - a);
        float areaSq = n.lengthSq();
        if (areaSq < 1e-10f) return false;
        Vec3f c0 = cross(b - a, p - a);
        Vec3f c1 = cross(c - b, p - b);
        Vec3f c2 = cross(a - c, p - c);
        return dot(c0, n) >= -1e-4f * areaSq && dot(c1, n) >= -1e-4f * areaSq && dot(c2, n) >= -1e-4f * areaSq;
    };

    // Helper: score a candidate quad (huge priority bonus if cursor is literally inside the quad!)
    auto scoreQuadCandidate = [&](const Vec3f& p0, const Vec3f& p1, const Vec3f& p2, const Vec3f& p3,
                                  float& outScore) -> bool {
        Vec3f center = (p0 + p1 + p2 + p3) * 0.25f;
        float avgEdge = ((p1 - p0).length() + (p2 - p1).length() + (p3 - p2).length() + (p0 - p3).length()) * 0.25f;
        if (avgEdge < 1e-5f) return false;
        bool inside = pointInTri3D(cursorPos, p0, p1, p2) || pointInTri3D(cursorPos, p0, p2, p3);
        float distC = (cursorPos - center).length();
        // Allow hovering anywhere inside steep/elongated quads; outside must be reasonably close
        if (!inside && distC > avgEdge * 1.45f) return false;
        outScore = distC / avgEdge;
        if (inside) outScore *= 0.22f; // Cursor literally inside open polygon always wins!
        return true;
    };

    // ------------------------------------------------------------------------
    // TIER 1: Exact Closed 4-Edge Boundary Hole (v0-v1-v2-v3-v0)
    // ------------------------------------------------------------------------
    bool foundClosedHole = false;
    float bestHoleScore = std::numeric_limits<float>::infinity();
    std::array<uint32_t, 4> bestHoleVerts{};

    for (const auto& [v1, v2] : dirBounds) {
        auto it1 = boundAdj.find(v1);
        auto it2 = boundAdj.find(v2);
        if (it1 == boundAdj.end() || it2 == boundAdj.end()) continue;

        for (uint32_t v0 : it1->second) {
            if (v0 == v2) continue;
            for (uint32_t v3 : it2->second) {
                if (v3 == v1 || v3 == v0) continue;
                if (!mesh.isBoundaryEdge(v3, v0)) continue;
                if (faceExistsWithVerts(v0, v1, v2, v3)) continue;

                const Vec3f& p0 = mesh.vertices()[v0].pos;
                const Vec3f& p1 = mesh.vertices()[v1].pos;
                const Vec3f& p2 = mesh.vertices()[v2].pos;
                const Vec3f& p3 = mesh.vertices()[v3].pos;
                float score = 0.0f;
                if (!scoreQuadCandidate(p0, p1, p2, p3, score)) continue;

                if (score < bestHoleScore) {
                    foundClosedHole = true;
                    bestHoleScore = score;
                    bestHoleVerts = {v0, v1, v2, v3};
                }
            }
        }
    }

    if (foundClosedHole) {
        for (int i = 0; i < 4; ++i) {
            outPts[i] = mesh.vertices()[bestHoleVerts[i]].pos;
            outVertIds[i] = static_cast<int>(bestHoleVerts[i]);
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // TIER 2: 2 Pending Dots + 1 Open Boundary Edge (A-B)
    //   When user explicitly places 2 green dots across from an open edge (even next
    //   to dense bevel vertices!), always connect those 2 dots cleanly to that edge!
    // ------------------------------------------------------------------------
    if (mesh.pendingDots.size() >= 2 && !dirBounds.empty()) {
        bool foundEdgeDots = false;
        float bestScore = std::numeric_limits<float>::infinity();
        std::array<Vec3f, 4> bestPts{};
        std::array<int, 4> bestIds{};

        for (const auto& [A, B] : dirBounds) {
            Vec3f midAB, outAB;
            if (!boundaryOutwardDir(A, B, midAB, outAB)) continue;
            // Cursor must be on the open side of edge (A, B)
            if (dot(cursorPos - midAB, outAB) < -1e-4f) continue;

            const Vec3f& pA = mesh.vertices()[A].pos;
            const Vec3f& pB = mesh.vertices()[B].pos;
            float edgeLen = (pB - pA).length();
            if (edgeLen < 1e-5f) continue;

            for (int i = 0; i < static_cast<int>(mesh.pendingDots.size()); ++i) {
                const Vec3f& d0 = mesh.pendingDots[i];
                if (dot(d0 - midAB, outAB) <= 0.0f) continue;

                for (int j = i + 1; j < static_cast<int>(mesh.pendingDots.size()); ++j) {
                    const Vec3f& d1 = mesh.pendingDots[j];
                    if (dot(d1 - midAB, outAB) <= 0.0f) continue;

                    // Pair (d0, d1) with (A, B) without crossing diagonals!
                    float straightCost = (pA - d0).length() + (pB - d1).length();
                    float crossCost    = (pA - d1).length() + (pB - d0).length();
                    Vec3f pNearA = straightCost <= crossCost ? d0 : d1;
                    Vec3f pNearB = straightCost <= crossCost ? d1 : d0;
                    int idNearA  = straightCost <= crossCost ? (-1 - i) : (-1 - j);
                    int idNearB  = straightCost <= crossCost ? (-1 - j) : (-1 - i);

                    // Reject wildly mismatched distant dots relative to edge span
                    float sideMax = std::max((pA - pNearA).length(), (pB - pNearB).length());
                    if (sideMax > std::max(edgeLen * 3.8f, (pNearB - pNearA).length() * 3.8f)) continue;

                    float score = 0.0f;
                    if (!scoreQuadCandidate(pA, pB, pNearB, pNearA, score)) continue;

                    if (score < bestScore) {
                        bestScore = score;
                        foundEdgeDots = true;
                        bestPts = {pA, pB, pNearB, pNearA};
                        bestIds = {static_cast<int>(A), static_cast<int>(B), idNearB, idNearA};
                    }
                }
            }
        }

        if (foundEdgeDots) {
            outPts = bestPts;
            outVertIds = bestIds;
            return true;
        }
    }

    // ------------------------------------------------------------------------
    // TIER 2b: 1 Pending Dot (P0) + 2 Connected Boundary Edges (A-B and B-C)
    //   When user explicitly drops a green dot across from an L / `<` corner
    //   (like continuing a bevel strip!), ALWAYS snap to that dot BEFORE trying
    //   0-dot 3-edge pockets!
    // ------------------------------------------------------------------------
    if (!mesh.pendingDots.empty() && !boundAdj.empty()) {
        bool foundDotCorner = false;
        float bestScore = std::numeric_limits<float>::infinity();
        std::array<Vec3f, 4> bestPts{};
        std::array<int, 4> bestIds{};

        for (const auto& [B, nbs] : boundAdj) {
            if (nbs.size() < 2) continue;
            const Vec3f& pB = mesh.vertices()[B].pos;

            for (size_t i = 0; i < nbs.size(); ++i) {
                for (size_t j = i + 1; j < nbs.size(); ++j) {
                    uint32_t A = nbs[i];
                    uint32_t C = nbs[j];
                    if (A == C) continue;

                    Vec3f midAB, outAB, midBC, outBC;
                    if (!boundaryOutwardDir(A, B, midAB, outAB)) continue;
                    if (!boundaryOutwardDir(B, C, midBC, outBC)) continue;

                    const Vec3f& pA = mesh.vertices()[A].pos;
                    const Vec3f& pC = mesh.vertices()[C].pos;

                    // Both edges must open toward EACH OTHER
                    if (dot(pC - pB, outAB) <= 1e-5f || dot(pA - pB, outBC) <= 1e-5f) continue;

                    // Cursor should be on the open side of both edges (with slight forgiveness near edge)
                    float edgeScale = ((pA - pB).length() + (pC - pB).length()) * 0.5f;
                    if (edgeScale < 1e-5f) continue;
                    if (dot(cursorPos - midAB, outAB) < -edgeScale * 0.1f ||
                        dot(cursorPos - midBC, outBC) < -edgeScale * 0.1f) continue;

                    Vec3f midAC = (pA + pC) * 0.5f;
                    Vec3f pExpected = pA + pC - pB;

                    for (int di = 0; di < static_cast<int>(mesh.pendingDots.size()); ++di) {
                        const Vec3f& dp = mesh.pendingDots[di];
                        // Dot must sit on the open side of both edges of the corner
                        if (dot(dp - midAB, outAB) <= 0.0f || dot(dp - midBC, outBC) <= 0.0f) continue;
                        if ((dp - midAC).length() > edgeScale * 2.2f &&
                            (dp - pExpected).length() > edgeScale * 1.6f) continue;

                        float score = 0.0f;
                        if (!scoreQuadCandidate(pA, pB, pC, dp, score)) continue;
                        if (score < bestScore) {
                            bestScore = score;
                            foundDotCorner = true;
                            bestPts = {pA, pB, pC, dp};
                            bestIds = {static_cast<int>(A), static_cast<int>(B), static_cast<int>(C), -1 - di};
                        }
                    }
                }
            }
        }

        if (foundDotCorner) {
            outPts = bestPts;
            outVertIds = bestIds;
            return true;
        }
    }

    // ------------------------------------------------------------------------
    // TIER 3: Genuine Open 3-Edge Boundary U-Pocket (v0-v1-v2-v3)
    //   Requires BOTH wing edges to genuinely fold inward (> ~20 deg) so a
    //   nearly straight bevel wall never falsely collapses into a sliver quad!
    // ------------------------------------------------------------------------
    bool foundPocket = false;
    float bestPocketScore = std::numeric_limits<float>::infinity();
    std::array<uint32_t, 4> bestPocketVerts{};

    for (const auto& [v1, v2] : dirBounds) {
        auto it1 = boundAdj.find(v1);
        auto it2 = boundAdj.find(v2);
        if (it1 == boundAdj.end() || it2 == boundAdj.end()) continue;

        Vec3f mid12, out12;
        if (!boundaryOutwardDir(v1, v2, mid12, out12)) continue;
        if (dot(cursorPos - mid12, out12) < -0.02f) continue;

        for (uint32_t v0 : it1->second) {
            if (v0 == v2) continue;
            for (uint32_t v3 : it2->second) {
                if (v3 == v1 || v3 == v0) continue;
                if (faceExistsWithVerts(v0, v1, v2, v3)) continue;

                const Vec3f& p0 = mesh.vertices()[v0].pos;
                const Vec3f& p1 = mesh.vertices()[v1].pos;
                const Vec3f& p2 = mesh.vertices()[v2].pos;
                const Vec3f& p3 = mesh.vertices()[v3].pos;

                // Both wings must genuinely turn into the open side (sin(20 deg) ~= 0.34)
                float wing0 = dot(normalize(p0 - p1), out12);
                float wing3 = dot(normalize(p3 - p2), out12);
                if (wing0 < 0.34f || wing3 < 0.34f) continue;

                float score = 0.0f;
                if (!scoreQuadCandidate(p0, p1, p2, p3, score)) continue;

                if (score < bestPocketScore) {
                    foundPocket = true;
                    bestPocketScore = score;
                    bestPocketVerts = {v0, v1, v2, v3};
                }
            }
        }
    }

    if (foundPocket) {
        for (int i = 0; i < 4; ++i) {
            outPts[i] = mesh.vertices()[bestPocketVerts[i]].pos;
            outVertIds[i] = static_cast<int>(bestPocketVerts[i]);
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // TIER 4: Open `<` / L-Corner (two boundary edges A-B and B-C meeting at B)
    //   Handles steep `<` overlaps cleanly:
    //   4a) Connects to ANY pending dot or boundary vertex on the open side of `<`
    //   4b) Or auto-completes the 4th corner D = snap(A + C - B) when corner is crisp (< 145 deg)
    // ------------------------------------------------------------------------
    bool foundCorner = false;
    float bestCornerScore = std::numeric_limits<float>::infinity();
    std::array<Vec3f, 4> bestCornerPts{};
    std::array<int, 4> bestCornerIds{};

    for (const auto& [B, nbs] : boundAdj) {
        if (nbs.size() < 2) continue;
        const Vec3f& pB = mesh.vertices()[B].pos;

        for (size_t i = 0; i < nbs.size(); ++i) {
            for (size_t j = i + 1; j < nbs.size(); ++j) {
                uint32_t A = nbs[i];
                uint32_t C = nbs[j];
                if (A == C) continue;

                Vec3f midAB, outAB, midBC, outBC;
                if (!boundaryOutwardDir(A, B, midAB, outAB)) continue;
                if (!boundaryOutwardDir(B, C, midBC, outBC)) continue;

                const Vec3f& pA = mesh.vertices()[A].pos;
                const Vec3f& pC = mesh.vertices()[C].pos;

                // Both edges must open toward EACH OTHER (true concave/open `<` notch, not convex back corner!)
                float openA = dot(pC - pB, outAB);
                float openC = dot(pA - pB, outBC);
                if (openA <= 1e-5f || openC <= 1e-5f) continue;

                // Cursor must lie on the open side of BOTH edges of the `<` notch
                if (dot(cursorPos - midAB, outAB) < -1e-4f || dot(cursorPos - midBC, outBC) < -1e-4f) continue;

                float edgeScale = ((pA - pB).length() + (pC - pB).length()) * 0.5f;
                if (edgeScale < 1e-5f) continue;

                // Corner interior angle check (cos > -0.82 => angle < 145 deg so straight walls don't auto-spawn)
                float cornerCos = dot(normalize(pA - pB), normalize(pC - pB));

                Vec3f midAC = (pA + pC) * 0.5f;
                Vec3f pExpected = pA + pC - pB;
                if (!refMesh.empty()) {
                    if (auto h = refMesh.closestPoint(pExpected); h.valid) pExpected = h.point;
                }

                auto tryCornerD = [&](const Vec3f& pD, int idD, float bonus) {
                    if (dot(pD - midAB, outAB) <= 0.0f || dot(pD - midBC, outBC) <= 0.0f) return;
                    if ((pD - midAC).length() > edgeScale * 1.45f && (pD - pExpected).length() > edgeScale * 0.85f) return;
                    float score = 0.0f;
                    if (!scoreQuadCandidate(pA, pB, pC, pD, score)) return;
                    score *= bonus;
                    if (score < bestCornerScore) {
                        bestCornerScore = score;
                        foundCorner = true;
                        bestCornerPts = {pA, pB, pC, pD};
                        bestCornerIds = {static_cast<int>(A), static_cast<int>(B), static_cast<int>(C), idD};
                    }
                };

                // 4a. Existing pending dots across the `<` opening (highest priority)
                bool hadExplicitD = false;
                for (int di = 0; di < static_cast<int>(mesh.pendingDots.size()); ++di) {
                    const Vec3f& dp = mesh.pendingDots[di];
                    if ((dp - midAC).length() <= edgeScale * 1.45f || (dp - pExpected).length() <= edgeScale * 0.85f) {
                        tryCornerD(dp, -1 - di, 0.55f);
                        hadExplicitD = true;
                    }
                }
                // 4b. Existing boundary vertices across the `<` opening (never enclosed interior vertices!)
                for (const auto& [bv, _] : boundAdj) {
                    if (bv == A || bv == B || bv == C) continue;
                    if (faceExistsWithVerts(A, B, C, bv)) continue;
                    const Vec3f& pbv = mesh.vertices()[bv].pos;
                    if ((pbv - midAC).length() <= edgeScale * 1.35f || (pbv - pExpected).length() <= edgeScale * 0.75f) {
                        tryCornerD(pbv, static_cast<int>(bv), 0.65f);
                        hadExplicitD = true;
                    }
                }
                // 4c. Auto-complete 4th corner for genuine `<` corners (< 145 deg) if no explicit point sits there
                if (!hadExplicitD && cornerCos > -0.82f) {
                    tryCornerD(pExpected, kSynthVertId, 1.0f);
                }
            }
        }
    }

    if (foundCorner) {
        outPts = bestCornerPts;
        outVertIds = bestCornerIds;
        return true;
    }

    // ------------------------------------------------------------------------
    // TIER 5: Fallback — Pending dots first, then open boundary vertices ONLY
    //   (Never drops explicit pending dots in favor of dense bevel vertices!)
    // ------------------------------------------------------------------------
    struct Cand {
        Vec3f pos;
        int id; // >=0 vertex index, <0 pendingDot index (-1 - idx)
        float distSq;
        bool isDot;
    };
    std::vector<Cand> dotsPool, vertsPool;
    dotsPool.reserve(mesh.pendingDots.size());
    vertsPool.reserve(boundAdj.size() + 16);

    for (int i = 0; i < static_cast<int>(mesh.pendingDots.size()); ++i) {
        float dSq = (mesh.pendingDots[i] - cursorPos).lengthSq();
        dotsPool.push_back({mesh.pendingDots[i], -1 - i, dSq, true});
    }
    for (uint32_t i = 0; i < mesh.vertices().size(); ++i) {
        if (!mesh.vertices()[i].alive) continue;
        bool isOpen = boundAdj.count(i) > 0 || mesh.getVertexFaces(i).empty();
        if (!isOpen) continue;
        float dSq = (mesh.vertices()[i].pos - cursorPos).lengthSq();
        vertsPool.push_back({mesh.vertices()[i].pos, static_cast<int>(i), dSq, false});
    }

    std::sort(dotsPool.begin(), dotsPool.end(), [](const Cand& a, const Cand& b) { return a.distSq < b.distSq; });
    std::sort(vertsPool.begin(), vertsPool.end(), [](const Cand& a, const Cand& b) { return a.distSq < b.distSq; });

    // Pick up to 4 nearest pending dots first, then fill remaining slots from open boundary vertices
    std::vector<Cand> chosen;
    chosen.reserve(4);
    for (const auto& c : dotsPool) {
        if (chosen.size() < 4) chosen.push_back(c);
    }
    for (const auto& c : vertsPool) {
        if (chosen.size() < 4) chosen.push_back(c);
    }

    if (chosen.size() < 4) return false;

    float maxDist = 0.0f, minDist = std::numeric_limits<float>::infinity();
    for (const auto& c : chosen) {
        float d = std::sqrt(c.distSq);
        maxDist = std::max(maxDist, d);
        minDist = std::min(minDist, d);
    }
    float maxAllowed = std::max(minDist * 6.0f, refMesh.boundingRadius() * 0.85f);
    if (maxDist > maxAllowed) return false;

    if (chosen[0].id >= 0 && chosen[1].id >= 0 && chosen[2].id >= 0 && chosen[3].id >= 0) {
        if (faceExistsWithVerts(static_cast<uint32_t>(chosen[0].id), static_cast<uint32_t>(chosen[1].id),
                                static_cast<uint32_t>(chosen[2].id), static_cast<uint32_t>(chosen[3].id))) {
            return false;
        }
    }

    for (int i = 0; i < 4; ++i) {
        outPts[i] = chosen[i].pos;
        outVertIds[i] = chosen[i].id;
    }

    Vec3f viewNormal = normalize(camera.position() - cursorPos);
    orderFourPointsCCW(outPts, outVertIds, viewNormal);
    return true;
}

void ToolSystem::tryCreateQuadWithSymmetry(RetopoDocument& doc, const RefMesh& refMesh,
                                           const std::array<Vec3f, 4>& pts,
                                           const std::array<int, 4>& ids) {
    auto& mesh = doc.activeLayer().mesh;
    std::vector<uint32_t> faceVerts(4);
    std::vector<int> dotsToRemove;

    for (int i = 0; i < 4; ++i) {
        if (ids[i] >= 0) {
            faceVerts[i] = static_cast<uint32_t>(ids[i]);
        } else if (ids[i] == kSynthVertId) {
            faceVerts[i] = mesh.addVertex(pts[i]);
        } else {
            int dotIdx = -1 - ids[i];
            faceVerts[i] = mesh.addVertex(pts[i]);
            dotsToRemove.push_back(dotIdx);
        }
    }

    mesh.addFace(faceVerts, &refMesh);

    // Remove consumed pending dots in reverse index order
    std::sort(dotsToRemove.rbegin(), dotsToRemove.rend());
    dotsToRemove.erase(std::unique(dotsToRemove.begin(), dotsToRemove.end()), dotsToRemove.end());
    for (int di : dotsToRemove) {
        if (di >= 0 && di < static_cast<int>(mesh.pendingDots.size())) {
            mesh.pendingDots.erase(mesh.pendingDots.begin() + di);
        }
    }

    // Live X-Symmetry mirror quad
    if (doc.symmetryX) {
        bool allOnCenter = true;
        for (const Vec3f& p : pts) if (std::abs(p.x) > doc.symmetryWeldTol) allOnCenter = false;
        if (!allOnCenter) {
            std::vector<uint32_t> mirrorFace(4);
            for (int i = 0; i < 4; ++i) {
                Vec3f p = mesh.vertices()[faceVerts[i]].pos;
                if (std::abs(p.x) <= doc.symmetryWeldTol) {
                    mirrorFace[i] = faceVerts[i];
                } else {
                    uint32_t mv = mesh.findSymmetricVertex(p, doc.symmetryWeldTol * 2.5f);
                    if (mv == UINT32_MAX) {
                        Vec3f mp{-p.x, p.y, p.z};
                        if (auto hit = refMesh.closestPoint(mp); hit.valid) mp = hit.point;
                        mv = mesh.addVertex(mp);
                    }
                    mirrorFace[i] = mv;
                }
            }
            // Reverse winding for mirrored side and orient against refMesh
            std::reverse(mirrorFace.begin(), mirrorFace.end());
            mesh.addFace(mirrorFace, &refMesh);
        }
    }
}

bool ToolSystem::isCursorOnOpenSpace(float mx, float my, float vpW, float vpH,
                                     const Camera& camera, const RefMesh& refMesh,
                                     const RetopoDocument& doc,
                                     bool showRefMesh,
                                     bool forLmb, bool shift) const {
    // 1. Preserve LMB Marquee Box Select & click-to-deselect from open space in Select tool
    if (forLmb && settings.activeTool == RetopoTool::Select) {
        return false;
    }

    // 2. Never treat PolyModel 3D Transform Gizmo handles (which often extend off-mesh) as open space
    if (doc.canEditActiveLayer()) {
        Vec3f gizPivot{}, gizNormal{};
        float gizLen = 0.0f;
        if (computeGizmoParams(vpW, vpH, camera, doc, gizPivot, gizNormal, gizLen)) {
            if (hitTestGizmo(mx, my, vpW, vpH, camera, gizPivot, gizNormal, gizLen) != GizmoAxis::None) {
                return false;
            }
        }
    }

    const bool isPolyModel = (settings.workMode == WorkMode::PolyModel);
    const bool checkRef = !isPolyModel && showRefMesh && !refMesh.empty();
    const Rayf ray = camera.screenToRay(mx, my, vpW, vpH);
    const Vec2f mousePt{mx, my};
    const Vec3f camPos = camera.position();
    const Vec3f camFwd = camera.forward();

    // 3. Reference mesh hit check (fast BVH raycast)
    if (checkRef && refMesh.raycast(ray).hit) {
        return false;
    }

    auto isOccludedByRef = [&](const Vec3f& p) -> bool {
        if (!checkRef) return false;
        float occEps = std::max(camera.worldUnitsPerPixel(p, vpH) * 5.0f,
                                refMesh.boundingRadius() * 0.003f);
        if (camera.orthographic) {
            float span = camera.distance * 2.0f;
            return refMesh.raycast(Rayf(p - camFwd * span, camFwd), span - occEps).hit;
        }
        Vec3f toV = p - camPos;
        float dist = toV.length();
        if (dist <= occEps * 2.0f) return false;
        return refMesh.raycast(Rayf(camPos, toV / dist), dist - occEps).hit;
    };

    // 4. All effectively visible retopo layers (vertices, pending dots, faces, and edges)
    for (int li = 0; li < doc.layerCount(); ++li) {
        if (!doc.isLayerEffectivelyVisible(li)) continue;
        const auto& lm = doc.layers()[li].mesh;
        const bool isActive = (li == doc.activeLayerIndex());
        const float vertRad = isActive ? settings.snapRadiusPx : (settings.snapRadiusPx * 0.85f);
        const float edgeRad = settings.snapRadiusPx * 0.9f;

        for (const auto& v : lm.vertices()) {
            if (!v.alive) continue;
            Vec2f sp;
            if (!camera.worldToScreen(v.pos, vpW, vpH, sp)) continue;
            if ((sp - mousePt).length() < vertRad && !isOccludedByRef(v.pos)) {
                return false;
            }
        }

        if (isActive) {
            for (const Vec3f& dp : lm.pendingDots) {
                Vec2f sp;
                if (!camera.worldToScreen(dp, vpW, vpH, sp)) continue;
                if ((sp - mousePt).length() < vertRad && !isOccludedByRef(dp)) {
                    return false;
                }
            }
        }

        for (const auto& f : lm.faces()) {
            if (!f.alive || f.verts.size() < 3) continue;

            // Face triangle intersection
            const Vec3f& v0 = lm.vertices()[f.verts[0]].pos;
            for (size_t k = 1; k + 1 < f.verts.size(); ++k) {
                const Vec3f& v1 = lm.vertices()[f.verts[k]].pos;
                const Vec3f& v2 = lm.vertices()[f.verts[k + 1]].pos;
                float t, u, v;
                if (intersectRayTriangle(ray, v0, v1, v2, std::numeric_limits<float>::infinity(), t, u, v)) {
                    return false;
                }
            }

            // Face edges within screen-space snap radius
            const size_t n = f.verts.size();
            for (size_t k = 0; k < n; ++k) {
                const Vec3f& a = lm.vertices()[f.verts[k]].pos;
                const Vec3f& b = lm.vertices()[f.verts[(k + 1) % n]].pos;
                Vec2f sa, sb;
                if (!camera.worldToScreen(a, vpW, vpH, sa) || !camera.worldToScreen(b, vpW, vpH, sb)) continue;
                float et = 0.5f;
                if (distPointToSegment2D(mousePt, sa, sb, et) < edgeRad) {
                    if (!isOccludedByRef(lerp(a, b, et))) {
                        return false;
                    }
                }
            }
        }
    }

    // 5. Preserve screen-space brush silhouette grabs from just outside the mesh on LMB
    if (forLmb && doc.canEditActiveLayer()) {
        const auto& activeMesh = doc.activeLayer().mesh;
        if (settings.activeTool == RetopoTool::MoveBrush) {
            const float rad = std::max(settings.moveBrushRadiusPx, 6.0f);
            const bool snapToRef = !isPolyModel && settings.moveBrushSnapToRefInRetopo && !refMesh.empty();
            for (const auto& v : activeMesh.vertices()) {
                if (!v.alive) continue;
                if (v.normal.lengthSq() > 0.25f) {
                    Vec3f toCam = camera.orthographic ? (-camFwd) : normalize(camPos - v.pos);
                    if (dot(v.normal, toCam) < -0.25f) continue;
                }
                Vec2f sp;
                if (!camera.worldToScreen(v.pos, vpW, vpH, sp)) continue;
                if ((sp - mousePt).length() > rad) continue;
                if (snapToRef && isOccludedByRef(v.pos)) continue;
                return false;
            }
        } else if (settings.activeTool == RetopoTool::QuadDraw && shift) {
            const float rad = std::max(settings.relaxBrushRadiusPx, 6.0f);
            for (const auto& v : activeMesh.vertices()) {
                if (!v.alive) continue;
                Vec2f sp;
                if (!camera.worldToScreen(v.pos, vpW, vpH, sp)) continue;
                if ((sp - mousePt).length() <= rad) {
                    return false;
                }
            }
        }
    }

    return true;
}

void ToolSystem::update(const MouseState& mouse,
                        float vpW, float vpH,
                        const Camera& camera,
                        const RefMesh& refMesh,
                        RetopoDocument& doc) {
    if (mouse.rmbPressed) {
        cancelTransientState();
        doc.activeLayer().mesh.pendingDots.clear();
        return;
    }

    uint32_t ignoreV = m_draggingVertex ? m_dragVertIdx : UINT32_MAX;
    m_snap = evaluateSnap(mouse.x, mouse.y, vpW, vpH, camera, refMesh, doc, ignoreV);

    if (!doc.canEditActiveLayer()) {
        m_hasCandidateQuad = false;
        m_showLoopPreview = false;
        m_gizmoVisible = false;
        return;
    }

    // In PolyModel mode, run interactive 3D Move/Normal Gizmo on selected elements first!
    updateGizmoState(mouse.x, mouse.y, vpW, vpH, camera, doc);
    if (m_gizmoVisible && handleGizmoInput(mouse, vpW, vpH, camera, doc)) {
        return;
    }

    switch (settings.activeTool) {
        case RetopoTool::QuadDraw:   handleQuadDraw(mouse, vpW, vpH, camera, refMesh, doc); break;
        case RetopoTool::PolyStrip:  handlePolyStrip(mouse, vpW, vpH, camera, refMesh, doc); break;
        case RetopoTool::EdgeExtend: handleEdgeExtend(mouse, vpW, vpH, camera, refMesh, doc); break;
        case RetopoTool::Bridge:     handleBridge(mouse, refMesh, doc); break;
        case RetopoTool::Crease:     handleCrease(mouse, doc); break;
        case RetopoTool::Knife:      handleKnife(mouse, refMesh, doc); break;
        case RetopoTool::Select:     handleSelect(mouse, vpW, vpH, camera, refMesh, doc); break;
        case RetopoTool::MoveBrush:  handleMoveBrush(mouse, vpW, vpH, camera, refMesh, doc); break;
    }
}

void ToolSystem::handleQuadDraw(const MouseState& mouse, float vpW, float vpH,
                                const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;
    m_hasCandidateQuad = false;
    m_showLoopPreview = false;
    m_deletePreviewActive = false;
    m_deletePreviewFace = UINT32_MAX;

    // 1. Ctrl+Shift -> Poly/Element Delete Mode (red highlight preview; LMB or Del deletes hovered poly!)
    if (mouse.ctrl && mouse.shift && !m_draggingVertex) {
        m_deletePreviewActive = true;
        m_deletePreviewFace = m_snap.hoveredFace;
        if (mouse.lmbPressed) {
            if (m_snap.hoveredFace != UINT32_MAX) {
                doc.pushUndo("Delete Poly");
                mesh.deleteFace(m_snap.hoveredFace, true);
                m_deletePreviewFace = UINT32_MAX;
            } else if (m_snap.hoveredVertex != UINT32_MAX) {
                doc.pushUndo("Delete Vertex");
                Vec3f vp = mesh.vertices()[m_snap.hoveredVertex].pos;
                mesh.deleteVertex(m_snap.hoveredVertex);
                if (doc.symmetryX && std::abs(vp.x) > doc.symmetryWeldTol) {
                    uint32_t mv = mesh.findSymmetricVertex(vp, doc.symmetryWeldTol * 2.5f);
                    if (mv != UINT32_MAX) mesh.deleteVertex(mv);
                }
            } else if (!mesh.pendingDots.empty()) {
                mesh.pendingDots.pop_back();
            }
        }
        return;
    }

    // 2. Ctrl+Hover / Ctrl+Click -> Multi-Cut Edge Loop Preview & Insert!
    const RefMesh* snapRef = (settings.workMode == WorkMode::PolyModel) ? nullptr : &refMesh;
    const bool doSurfaceSnap = (settings.workMode == WorkMode::Retopo) && settings.loopSnapToSurface;
    if (mouse.ctrl && !mouse.shift && !m_draggingVertex) {
        if (m_snap.hasHoveredEdge) {
            m_loopPreviews = mesh.computeMultiEdgeLoopPreview(
                m_snap.hoveredEdge.a, m_snap.hoveredEdge.b, m_snap.hoveredEdgeT,
                settings.loopCutCount, settings.loopCenterSnap,
                snapRef, doSurfaceSnap);
            m_showLoopPreview = !m_loopPreviews.empty();
            if (mouse.lmbPressed && m_showLoopPreview) {
                doc.pushUndo("Insert Edge Loop");
                mesh.insertMultiEdgeLoop(
                    m_snap.hoveredEdge.a, m_snap.hoveredEdge.b, m_snap.hoveredEdgeT,
                    settings.loopCutCount, settings.loopCenterSnap,
                    snapRef, doSurfaceSnap);
                m_selectedLoop = {};
            }
        }
        return;
    }

    // 3. Shift -> Quad Fill Preview (click) OR Surface Relax Brush (drag over vertices)
    if (mouse.shift && !mouse.ctrl && !m_draggingVertex) {
        if (m_snap.valid) {
            m_hasCandidateQuad = findCandidateQuad(m_snap.worldPos, mesh, refMesh, m_candidatePts, m_candidateIds, camera);
        }

        if (mouse.lmbPressed) {
            if (m_hasCandidateQuad) {
                doc.pushUndo("Fill Quad");
                tryCreateQuadWithSymmetry(doc, refMesh, m_candidatePts, m_candidateIds);
                m_hasCandidateQuad = false;
                return;
            } else {
                // Begin Relax brush stroke
                doc.pushUndo("Relax Surface");
                m_relaxing = true;
            }
        }

        if (m_relaxing && mouse.lmbDown) {
            std::vector<uint32_t> brushVerts;
            Vec2f mp{mouse.x, mouse.y};
            for (uint32_t i = 0; i < mesh.vertices().size(); ++i) {
                if (!mesh.vertices()[i].alive) continue;
                Vec2f sp;
                if (camera.worldToScreen(mesh.vertices()[i].pos, vpW, vpH, sp)) {
                    if ((sp - mp).length() <= settings.relaxBrushRadiusPx) {
                        brushVerts.push_back(i);
                    }
                }
            }
            if (!brushVerts.empty()) {
                mesh.relaxVertices(brushVerts, snapRef, settings.relaxStrength, settings.relaxLockHardFeatures);
            }
        }
        if (mouse.lmbReleased) m_relaxing = false;
        return;
    }
    m_relaxing = false;

    // 4. Dragging existing vertex (surface-snapped in Retopo mode, free view-plane in PolyModel mode!)
    if (m_draggingVertex) {
        if (mouse.lmbDown && mesh.isVertexAlive(m_dragVertIdx)) {
            Vec3f targetPos = mesh.vertices()[m_dragVertIdx].pos;
            bool moved = false;
            if (settings.workMode == WorkMode::PolyModel) {
                // Freeform move on camera view plane through vertex
                Vec3f camRight = camera.right();
                Vec3f camUp = camera.up();
                float wpp = camera.worldUnitsPerPixel(targetPos, vpH);
                targetPos += camRight * (mouse.dx * wpp) - camUp * (mouse.dy * wpp);
                moved = true;
            } else if (m_snap.valid) {
                targetPos = m_snap.worldPos;
                moved = true;
            }
            if (moved) {
                mesh.vertices()[m_dragVertIdx].pos = targetPos;
                if (doc.symmetryX && m_dragMirrorVertIdx != UINT32_MAX &&
                    m_dragMirrorVertIdx != m_dragVertIdx && mesh.isVertexAlive(m_dragMirrorVertIdx)) {
                    Vec3f mp{-targetPos.x, targetPos.y, targetPos.z};
                    if (snapRef && !snapRef->empty()) {
                        if (auto h = snapRef->closestPoint(mp); h.valid) mp = h.point;
                    }
                    mesh.vertices()[m_dragMirrorVertIdx].pos = mp;
                }
                mesh.computeNormals();
                mesh.bumpRevision();
            }
        }
        if (mouse.lmbReleased) {
            // Auto-weld if released directly onto another active-layer vertex!
            if (m_snap.kind == SnapKind::ActiveVertex &&
                m_snap.hoveredVertex != UINT32_MAX &&
                m_snap.hoveredVertex != m_dragVertIdx) {
                mesh.mergeVertices(m_snap.hoveredVertex, m_dragVertIdx);
            }
            m_draggingVertex = false;
            m_dragVertIdx = UINT32_MAX;
            m_dragMirrorVertIdx = UINT32_MAX;
        }
        return;
    }

    // 5. Left-Click on existing vertex -> start live surface tweak drag
    if (mouse.lmbPressed && m_snap.kind == SnapKind::ActiveVertex && m_snap.hoveredVertex != UINT32_MAX) {
        doc.pushUndo("Move Vertex");
        m_draggingVertex = true;
        m_dragVertIdx = m_snap.hoveredVertex;
        m_dragMirrorVertIdx = UINT32_MAX;
        if (doc.symmetryX) {
            Vec3f vp = mesh.vertices()[m_dragVertIdx].pos;
            if (std::abs(vp.x) > doc.symmetryWeldTol) {
                m_dragMirrorVertIdx = mesh.findSymmetricVertex(vp, doc.symmetryWeldTol * 3.0f);
            }
        }
        return;
    }

    // 6. Left-Click on surface -> drop snapped Quad Draw dot (auto-builds quad on 4th dot if enabled!)
    if (mouse.lmbPressed && m_snap.valid) {
        mesh.pendingDots.push_back(m_snap.worldPos);

        // If user dropped 4 floating dots and autoQuadOnFourDots is on, stamp the quad immediately!
        if (settings.autoQuadOnFourDots && mesh.pendingDots.size() >= 4) {
            Vec3f centroid = (mesh.pendingDots[0] + mesh.pendingDots[1] +
                              mesh.pendingDots[2] + mesh.pendingDots[3]) * 0.25f;
            std::array<Vec3f, 4> pts = {
                mesh.pendingDots[0], mesh.pendingDots[1],
                mesh.pendingDots[2], mesh.pendingDots[3]
            };
            std::array<int, 4> ids = {-1, -2, -3, -4};
            orderFourPointsCCW(pts, ids, normalize(camera.position() - centroid));
            doc.pushUndo("Create Quad");
            tryCreateQuadWithSymmetry(doc, refMesh, pts, ids);
        }
    }
}

void ToolSystem::rebuildPolyStripRibbon(const RefMesh& refMesh, const RetopoMesh& mesh) {
    m_stripLeftRail.clear();
    m_stripRightRail.clear();
    if (m_stripRawPoints.size() < 2) return;

    // 1. Multi-pass smoothing of raw stroke centerline (endpoints stay pinned!)
    std::vector<Vec3f> smooth = m_stripRawPoints;
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<Vec3f> next = smooth;
        for (size_t i = 1; i + 1 < smooth.size(); ++i) {
            next[i] = smooth[i] * 0.5f + (smooth[i - 1] + smooth[i + 1]) * 0.25f;
        }
        smooth = std::move(next);
    }

    // 2. Cumulative arc length
    std::vector<float> cumLen(smooth.size(), 0.0f);
    for (size_t i = 1; i < smooth.size(); ++i) {
        cumLen[i] = cumLen[i - 1] + (smooth[i] - smooth[i - 1]).length();
    }
    float totalLen = cumLen.back();
    float width = std::max(m_stripActiveWidth, 1e-4f);
    float targetSegLen = std::max(width * std::clamp(settings.polyStripAspect, 0.35f, 3.0f), 1e-4f);
    if (totalLen < targetSegLen * 0.35f) return;

    int segCount = settings.polyStripFixedSegs > 0
                 ? std::clamp(settings.polyStripFixedSegs, 1, 64)
                 : std::clamp(static_cast<int>(std::round(totalLen / targetSegLen)), 1, 96);

    // 3. Uniform arc-length resampling + surface projection
    std::vector<Vec3f> centers(segCount + 1);
    std::vector<Vec3f> normals(segCount + 1);
    for (int s = 0; s <= segCount; ++s) {
        float targetD = totalLen * (static_cast<float>(s) / static_cast<float>(segCount));
        auto it = std::upper_bound(cumLen.begin(), cumLen.end(), targetD);
        size_t idx = std::clamp<size_t>(it == cumLen.begin() ? 0 : static_cast<size_t>(it - cumLen.begin() - 1),
                                        0, smooth.size() - 2);
        float dSeg = std::max(cumLen[idx + 1] - cumLen[idx], 1e-6f);
        float lt = std::clamp((targetD - cumLen[idx]) / dSeg, 0.0f, 1.0f);
        Vec3f p = lerp(smooth[idx], smooth[idx + 1], lt);
        Vec3f n = normalize(lerp(m_stripRawNormals[idx], m_stripRawNormals[idx + 1], lt));
        if (auto h = refMesh.closestPoint(p); h.valid) {
            p = h.point;
            n = h.normal;
        }
        centers[s] = p;
        normals[s] = n;
    }

    // Smooth normals along ribbon so crossing bevels doesn't jitter side frames
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<Vec3f> nextN = normals;
        for (int s = 1; s < segCount; ++s) {
            nextN[s] = normalize(normals[s] * 0.5f + (normals[s - 1] + normals[s + 1]) * 0.25f);
        }
        normals = std::move(nextN);
    }

    // 4. Parallel-transport ribbon frame -> twist-free Left & Right rails
    float halfW = width * 0.5f;
    m_stripLeftRail.resize(segCount + 1);
    m_stripRightRail.resize(segCount + 1);

    Vec3f prevSide{0.0f};
    bool hasPrevSide = false;

    for (int s = 0; s <= segCount; ++s) {
        if (s == 0 && m_stripAnchoredStart &&
            mesh.isVertexAlive(m_stripStartU) && mesh.isVertexAlive(m_stripStartV)) {
            Vec3f pU = mesh.vertices()[m_stripStartU].pos;
            Vec3f pV = mesh.vertices()[m_stripStartV].pos;
            m_stripLeftRail[0] = pU;
            m_stripRightRail[0] = pV;
            prevSide = normalize(pU - pV);
            hasPrevSide = true;
            continue;
        }

        Vec3f tang;
        if (s == 0) tang = centers[1] - centers[0];
        else if (s == segCount) tang = centers[segCount] - centers[segCount - 1];
        else tang = centers[s + 1] - centers[s - 1];
        tang = normalize(tang);

        Vec3f side = cross(normals[s], tang);
        if (side.lengthSq() < 1e-6f) {
            side = hasPrevSide ? prevSide : Vec3f{1.0f, 0.0f, 0.0f};
        } else {
            side = normalize(side);
        }
        if (hasPrevSide && dot(side, prevSide) < 0.0f) {
            side = -side;
        }
        prevSide = side;
        hasPrevSide = true;

        Vec3f pL = centers[s] + side * halfW;
        Vec3f pR = centers[s] - side * halfW;
        if (auto h = refMesh.closestPoint(pL); h.valid) pL = h.point;
        if (auto h = refMesh.closestPoint(pR); h.valid) pR = h.point;

        if (settings.snapToFeatureEdges) {
            float fRad = width * 0.16f;
            if (auto fs = snapToHardSurfaceFeature(refMesh, pL, fRad); fs.snapped) pL = fs.position;
            if (auto fs = snapToHardSurfaceFeature(refMesh, pR, fRad); fs.snapped) pR = fs.position;
        }

        m_stripLeftRail[s] = pL;
        m_stripRightRail[s] = pR;
    }
}

void ToolSystem::handlePolyStrip(const MouseState& mouse, float vpW, float vpH,
                                 const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;

    if (mouse.lmbPressed) {
        Rayf ray = camera.screenToRay(mouse.x, mouse.y, vpW, vpH);
        RayHit hit = refMesh.raycast(ray);

        // If starting right on an open border edge, lock start endpoints & width to that border edge!
        if (m_snap.hasHoveredEdge && mesh.isBoundaryEdge(m_snap.hoveredEdge.a, m_snap.hoveredEdge.b)) {
            m_drawingStrip = true;
            m_stripAnchoredStart = true;
            m_stripStartU = m_snap.hoveredEdge.a;
            m_stripStartV = m_snap.hoveredEdge.b;
            const Vec3f& pU = mesh.vertices()[m_stripStartU].pos;
            const Vec3f& pV = mesh.vertices()[m_stripStartV].pos;
            m_stripActiveWidth = std::max((pU - pV).length(), 1e-4f);
            Vec3f mid = (pU + pV) * 0.5f;
            Vec3f n = hit.hit ? hit.normal : normalize(mesh.vertices()[m_stripStartU].normal + mesh.vertices()[m_stripStartV].normal);
            m_stripRawPoints = {mid};
            m_stripRawNormals = {n};
            m_stripLeftRail.clear();
            m_stripRightRail.clear();
            return;
        }

        if (hit.hit) {
            m_drawingStrip = true;
            m_stripAnchoredStart = false;
            m_stripStartU = UINT32_MAX;
            m_stripStartV = UINT32_MAX;
            m_stripActiveWidth = settings.polyStripWidth;
            m_stripRawPoints = {hit.point};
            m_stripRawNormals = {hit.normal};
            m_stripLeftRail.clear();
            m_stripRightRail.clear();
        }
        return;
    }

    if (m_drawingStrip && mouse.lmbDown) {
        Rayf ray = camera.screenToRay(mouse.x, mouse.y, vpW, vpH);
        RayHit hit = refMesh.raycast(ray);
        if (hit.hit) {
            float sampleStep = std::max(m_stripActiveWidth * 0.14f, camera.worldUnitsPerPixel(hit.point, vpH) * 4.0f);
            if (m_stripRawPoints.empty() || (hit.point - m_stripRawPoints.back()).length() >= sampleStep) {
                m_stripRawPoints.push_back(hit.point);
                m_stripRawNormals.push_back(hit.normal);
                rebuildPolyStripRibbon(refMesh, mesh);
            }
        }
        return;
    }

    if (m_drawingStrip && mouse.lmbReleased) {
        m_drawingStrip = false;
        rebuildPolyStripRibbon(refMesh, mesh);

        if (m_stripLeftRail.size() >= 2 && m_stripLeftRail.size() == m_stripRightRail.size()) {
            doc.pushUndo("PolyStrip");

            auto emitRibbon = [&](const std::vector<Vec3f>& leftPts, const std::vector<Vec3f>& rightPts,
                                  bool useStartAnchor, uint32_t anchorU, uint32_t anchorV) {
                std::vector<uint32_t> leftIds(leftPts.size());
                std::vector<uint32_t> rightIds(rightPts.size());
                for (size_t i = 0; i < leftPts.size(); ++i) {
                    if (i == 0 && useStartAnchor && mesh.isVertexAlive(anchorU) && mesh.isVertexAlive(anchorV)) {
                        leftIds[0] = anchorU;
                        rightIds[0] = anchorV;
                    } else {
                        leftIds[i] = mesh.addVertex(leftPts[i]);
                        rightIds[i] = mesh.addVertex(rightPts[i]);
                    }
                }
                for (size_t i = 0; i + 1 < leftIds.size(); ++i) {
                    mesh.addFace({leftIds[i], rightIds[i], rightIds[i + 1], leftIds[i + 1]}, &refMesh);
                }
            };

            emitRibbon(m_stripLeftRail, m_stripRightRail, m_stripAnchoredStart, m_stripStartU, m_stripStartV);

            // Mirror PolyStrip when X-Symmetry is active
            if (doc.symmetryX) {
                std::vector<Vec3f> mL(m_stripLeftRail.size()), mR(m_stripRightRail.size());
                for (size_t i = 0; i < m_stripLeftRail.size(); ++i) {
                    Vec3f pL{-m_stripLeftRail[i].x, m_stripLeftRail[i].y, m_stripLeftRail[i].z};
                    Vec3f pR{-m_stripRightRail[i].x, m_stripRightRail[i].y, m_stripRightRail[i].z};
                    if (auto h = refMesh.closestPoint(pL); h.valid) pL = h.point;
                    if (auto h = refMesh.closestPoint(pR); h.valid) pR = h.point;
                    mL[i] = pL;
                    mR[i] = pR;
                }
                emitRibbon(mR, mL, false, UINT32_MAX, UINT32_MAX);
            }
        }

        m_stripAnchoredStart = false;
        m_stripStartU = UINT32_MAX;
        m_stripStartV = UINT32_MAX;
        m_stripRawPoints.clear();
        m_stripRawNormals.clear();
        m_stripLeftRail.clear();
        m_stripRightRail.clear();
    }
}

void ToolSystem::handleEdgeExtend(const MouseState& mouse, float vpW, float vpH,
                                  const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;
    const bool isPolyModel = (settings.workMode == WorkMode::PolyModel);
    const RefMesh* snapRef = isPolyModel ? nullptr : &refMesh;

    // Intersect mouse ray with camera-facing plane through `anchor` (used in freeform PolyModel mode)
    auto rayToViewPlane = [&](const Vec3f& anchor, Vec3f& outPt) -> bool {
        Rayf ray = camera.screenToRay(mouse.x, mouse.y, vpW, vpH);
        Vec3f planeN = camera.forward();
        float denom = dot(ray.dir, planeN);
        if (std::abs(denom) < 1e-6f) return false;
        float t = dot(anchor - ray.origin, planeN) / denom;
        if (t <= 0.0f) return false;
        outPt = ray.origin + ray.dir * t;
        return true;
    };

    if (mouse.lmbPressed && m_snap.hasHoveredEdge && mesh.isBoundaryEdge(m_snap.hoveredEdge.a, m_snap.hoveredEdge.b)) {
        m_extendingEdge = true;
        m_extU = m_snap.hoveredEdge.a;
        m_extV = m_snap.hoveredEdge.b;
        m_extSnapU = UINT32_MAX;
        m_extSnapV = UINT32_MAX;

        Vec3f edgeMid = (mesh.vertices()[m_extU].pos + mesh.vertices()[m_extV].pos) * 0.5f;
        if (isPolyModel) {
            Vec3f planePt = edgeMid;
            rayToViewPlane(edgeMid, planePt);
            m_extStartHit = planePt;
        } else {
            Rayf ray = camera.screenToRay(mouse.x, mouse.y, vpW, vpH);
            RayHit hit = refMesh.raycast(ray);
            m_extStartHit = hit.hit ? hit.point : edgeMid;
        }
        m_extNewU = mesh.vertices()[m_extU].pos;
        m_extNewV = mesh.vertices()[m_extV].pos;
        return;
    }

    if (m_extendingEdge && mouse.lmbDown) {
        const Vec3f& origU = mesh.vertices()[m_extU].pos;
        const Vec3f& origV = mesh.vertices()[m_extV].pos;
        const float edgeLen = std::max((origV - origU).length(), 1e-4f);

        Vec3f curPt{};
        if (isPolyModel) {
            if (!rayToViewPlane(m_extStartHit, curPt)) return;
        } else {
            Rayf ray = camera.screenToRay(mouse.x, mouse.y, vpW, vpH);
            RayHit hit = refMesh.raycast(ray);
            if (!hit.hit) return;
            curPt = hit.point;
        }

        Vec3f delta = curPt - m_extStartHit;
        Vec3f candU = origU + delta;
        Vec3f candV = origV + delta;
        if (snapRef && !snapRef->empty()) {
            if (auto h = snapRef->closestPoint(candU); h.valid) candU = h.point;
            if (auto h = snapRef->closestPoint(candV); h.valid) candV = h.point;
            if (settings.snapToFeatureEdges) {
                float rU = std::min(camera.worldUnitsPerPixel(candU, vpH) * (settings.snapRadiusPx * 0.55f), edgeLen * 0.25f);
                float rV = std::min(camera.worldUnitsPerPixel(candV, vpH) * (settings.snapRadiusPx * 0.55f), edgeLen * 0.25f);
                if (auto fs = snapToHardSurfaceFeature(*snapRef, candU, rU); fs.snapped) candU = fs.position;
                if (auto fs = snapToHardSurfaceFeature(*snapRef, candV, rV); fs.snapped) candV = fs.position;
            }
        }

        // Tight, scale-aware visual corner weld check (shown live in preview — zero surprise snaps on release!)
        m_extSnapU = UINT32_MAX;
        m_extSnapV = UINT32_MAX;
        if (settings.edgeExtendAutoWeld && !mouse.shift) {
            constexpr float kWeldPx = 8.0f;
            const float maxWeldWorld = edgeLen * 0.22f;
            auto findCornerWeld = [&](const Vec3f& cand, uint32_t excludeOther) -> uint32_t {
                Vec2f scCand;
                if (!camera.worldToScreen(cand, vpW, vpH, scCand)) return UINT32_MAX;
                float bestPx = kWeldPx;
                uint32_t bestIdx = UINT32_MAX;
                for (uint32_t i = 0; i < mesh.vertices().size(); ++i) {
                    if (!mesh.vertices()[i].alive || i == m_extU || i == m_extV || i == excludeOther) continue;
                    const Vec3f& vp = mesh.vertices()[i].pos;
                    if ((vp - cand).length() > maxWeldWorld) continue;
                    Vec2f scV;
                    if (!camera.worldToScreen(vp, vpW, vpH, scV)) continue;
                    float dPx = (scV - scCand).length();
                    if (dPx < bestPx) {
                        bestPx = dPx;
                        bestIdx = i;
                    }
                }
                return bestIdx;
            };

            m_extSnapU = findCornerWeld(candU, UINT32_MAX);
            if (m_extSnapU != UINT32_MAX) candU = mesh.vertices()[m_extSnapU].pos;
            m_extSnapV = findCornerWeld(candV, m_extSnapU);
            if (m_extSnapV != UINT32_MAX) candV = mesh.vertices()[m_extSnapV].pos;
        }

        m_extNewU = candU;
        m_extNewV = candV;
        return;
    }

    if (m_extendingEdge && mouse.lmbReleased) {
        m_extendingEdge = false;
        float moved = ((m_extNewU - mesh.vertices()[m_extU].pos).length() +
                       (m_extNewV - mesh.vertices()[m_extV].pos).length()) * 0.5f;
        if (moved > 1e-4f) {
            doc.pushUndo("Edge Extend");
            // Commit the EXACT previewed vertices/welds — never re-snap unexpectedly on release!
            uint32_t nu = (m_extSnapU != UINT32_MAX && mesh.isVertexAlive(m_extSnapU))
                        ? m_extSnapU : mesh.addVertex(m_extNewU);
            uint32_t nv = (m_extSnapV != UINT32_MAX && mesh.isVertexAlive(m_extSnapV) && m_extSnapV != nu)
                        ? m_extSnapV : mesh.addVertex(m_extNewV);
            if (nu != nv) {
                mesh.addFace({m_extU, m_extV, nv, nu}, snapRef);
            }
        }
        m_extSnapU = UINT32_MAX;
        m_extSnapV = UINT32_MAX;
    }
}

void ToolSystem::handleBridge(const MouseState& mouse, const RefMesh& refMesh, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;
    if (!mouse.lmbPressed) return;
    if (!m_snap.hasHoveredEdge) return;

    if (!m_hasBridgeFirst) {
        m_bridgeFirstEdge = m_snap.hoveredEdge;
        m_hasBridgeFirst = true;
    } else {
        if (!(m_snap.hoveredEdge == m_bridgeFirstEdge)) {
            doc.pushUndo("Bridge Edges");
            const RefMesh* snapRef = (settings.workMode == WorkMode::PolyModel) ? nullptr : &refMesh;
            mesh.bridgeEdges(m_bridgeFirstEdge.a, m_bridgeFirstEdge.b,
                             m_snap.hoveredEdge.a, m_snap.hoveredEdge.b,
                             settings.bridgeSegments, snapRef);
        }
        m_hasBridgeFirst = false;
    }
}

void ToolSystem::handleCrease(const MouseState& mouse, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;
    if (!m_snap.hasHoveredEdge) return;

    if (mouse.lmbPressed) {
        doc.pushUndo("Toggle Crease");
        float cur = mesh.getEdgeCrease(m_snap.hoveredEdge.a, m_snap.hoveredEdge.b);
        float next = (cur > 0.01f && !mouse.shift) ? 0.0f : (mouse.shift ? 0.0f : settings.creaseWeight);
        mesh.setEdgeCrease(m_snap.hoveredEdge.a, m_snap.hoveredEdge.b, next);

        if (doc.symmetryX) {
            uint32_t ma = mesh.findSymmetricVertex(mesh.vertices()[m_snap.hoveredEdge.a].pos, doc.symmetryWeldTol * 3.0f);
            uint32_t mb = mesh.findSymmetricVertex(mesh.vertices()[m_snap.hoveredEdge.b].pos, doc.symmetryWeldTol * 3.0f);
            if (ma != UINT32_MAX && mb != UINT32_MAX && ma != mb) {
                mesh.setEdgeCrease(ma, mb, next);
            }
        }
    }
}

void ToolSystem::handleKnife(const MouseState& mouse, const RefMesh& refMesh, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;
    if (!mouse.lmbPressed) return;

    auto resolveCutPoint = [&]() -> uint32_t {
        if (m_snap.kind == SnapKind::ActiveVertex && m_snap.hoveredVertex != UINT32_MAX) {
            return m_snap.hoveredVertex;
        }
        if (m_snap.hasHoveredEdge) {
            Vec3f p = lerp(mesh.vertices()[m_snap.hoveredEdge.a].pos,
                           mesh.vertices()[m_snap.hoveredEdge.b].pos, m_snap.hoveredEdgeT);
            if (settings.workMode == WorkMode::Retopo && !refMesh.empty()) {
                if (auto h = refMesh.closestPoint(p); h.valid) p = h.point;
            }
            return mesh.splitEdge(m_snap.hoveredEdge.a, m_snap.hoveredEdge.b, p);
        }
        return UINT32_MAX;
    };

    if (!m_hasKnifeStart) {
        doc.pushUndo("Knife Cut");
        uint32_t v = resolveCutPoint();
        if (v != UINT32_MAX) {
            m_hasKnifeStart = true;
            m_knifeStartVert = v;
            m_knifeStartPos = mesh.vertices()[v].pos;
        }
    } else {
        uint32_t vEnd = resolveCutPoint();
        if (vEnd != UINT32_MAX && vEnd != m_knifeStartVert) {
            // Find shared face containing both m_knifeStartVert and vEnd
            auto facesA = mesh.getVertexFaces(m_knifeStartVert);
            for (uint32_t fi : facesA) {
                const auto& fv = mesh.faces()[fi].verts;
                if (std::find(fv.begin(), fv.end(), vEnd) != fv.end()) {
                    mesh.splitFaceBetweenVertices(fi, m_knifeStartVert, vEnd);
                    break;
                }
            }
        }
        m_hasKnifeStart = false;
    }
}

bool ToolSystem::selectHoveredLoop(RetopoDocument& doc) {
    if (!m_snap.hasHoveredEdge) return false;
    auto& mesh = doc.activeLayer().mesh;
    EdgeLoopChain chain = mesh.findEdgeLoopChain(m_snap.hoveredEdge.a, m_snap.hoveredEdge.b);
    if (chain.empty()) return false;
    m_selectedLoop = std::move(chain);
    mesh.clearSelection();
    for (uint32_t vi : m_selectedLoop.verts) {
        if (mesh.isVertexAlive(vi)) mesh.vertices()[vi].selected = true;
    }
    return true;
}

void ToolSystem::handleSelect(const MouseState& mouse, float vpW, float vpH,
                              const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;

    if (mouse.lmbPressed) {
        m_boxSelecting = true;
        m_boxDragging = false;
        m_boxStart = {mouse.x, mouse.y};
        m_boxEnd = m_boxStart;
        return;
    }

    if (m_boxSelecting && mouse.lmbDown) {
        m_boxEnd = {mouse.x, mouse.y};
        if ((m_boxEnd - m_boxStart).length() >= 5.0f) {
            m_boxDragging = true;
        }
        return;
    }

    if (m_boxSelecting && mouse.lmbReleased) {
        bool wasBox = m_boxDragging;
        m_boxSelecting = false;
        m_boxDragging = false;

        if (wasBox) {
            Vec2f bMin = boxSelectMin();
            Vec2f bMax = boxSelectMax();
            if (!mouse.shift && !mouse.ctrl) {
                mesh.clearSelection();
                m_selectedLoop = {};
            }
            const Vec3f camPos = camera.position();
            const float occEps = std::max(refMesh.boundingRadius() * 0.025f, 0.01f);

            for (uint32_t i = 0; i < mesh.vertices().size(); ++i) {
                if (!mesh.vertices()[i].alive) continue;
                const Vec3f& vp = mesh.vertices()[i].pos;
                Vec2f sp;
                if (!camera.worldToScreen(vp, vpW, vpH, sp)) continue;
                if (sp.x < bMin.x || sp.x > bMax.x || sp.y < bMin.y || sp.y > bMax.y) continue;

                // Occlusion test against high-poly ref mesh (only in Retopo mode!)
                if (settings.workMode == WorkMode::Retopo && !refMesh.empty()) {
                    Vec3f toV = vp - camPos;
                    float dist = toV.length();
                    if (dist > 1e-4f) {
                        RayHit hit = refMesh.raycast(Rayf(camPos, toV / dist), dist - occEps);
                        if (hit.hit) continue;
                    }
                }
                mesh.vertices()[i].selected = !mouse.ctrl;
            }
            mesh.syncFaceSelectionFromVertices();
            return;
        }

        // Single click selection (vertex / edge loop / face)
        if (!mouse.shift && !mouse.ctrl) {
            mesh.clearSelection();
            m_selectedLoop = {};
        }
        if (m_snap.kind == SnapKind::ActiveVertex && m_snap.hoveredVertex != UINT32_MAX) {
            mesh.vertices()[m_snap.hoveredVertex].selected =
                mouse.ctrl ? false : !mesh.vertices()[m_snap.hoveredVertex].selected;
            mesh.syncFaceSelectionFromVertices();
        } else if (m_snap.hasHoveredEdge) {
            selectHoveredLoop(doc);
            mesh.syncFaceSelectionFromVertices();
        } else if (m_snap.hoveredFace != UINT32_MAX) {
            bool next = mouse.ctrl ? false : !mesh.faces()[m_snap.hoveredFace].selected;
            mesh.faces()[m_snap.hoveredFace].selected = next;
            for (uint32_t vi : mesh.faces()[m_snap.hoveredFace].verts) {
                mesh.vertices()[vi].selected = next;
            }
        }
    }
}

void ToolSystem::handleMoveBrush(const MouseState& mouse, float vpW, float vpH,
                                 const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;
    const bool snapToRef = (settings.workMode == WorkMode::Retopo) &&
                           settings.moveBrushSnapToRefInRetopo && !refMesh.empty();

    if (mouse.lmbPressed) {
        m_moveBrushVerts.clear();
        m_moveBrushStartMouse = {mouse.x, mouse.y};

        const Vec2f center{mouse.x, mouse.y};
        const float rad = std::max(settings.moveBrushRadiusPx, 6.0f);
        const Vec3f camPos = camera.position();
        const Vec3f camFwd = camera.forward();
        std::unordered_set<uint32_t> captured;

        for (uint32_t i = 0; i < mesh.vertices().size(); ++i) {
            const auto& v = mesh.vertices()[i];
            if (!v.alive) continue;

            // Backface cull so we don't grab vertices on the far side of the model
            if (v.normal.lengthSq() > 0.25f) {
                Vec3f toCam = camera.orthographic ? (-camFwd) : normalize(camPos - v.pos);
                if (dot(v.normal, toCam) < -0.25f) continue;
            }

            Vec2f sp;
            if (!camera.worldToScreen(v.pos, vpW, vpH, sp)) continue;
            float dPx = (sp - center).length();
            if (dPx > rad) continue;

            // Occlusion check in Retopo mode against refMesh
            if (snapToRef) {
                float occEps = std::max(camera.worldUnitsPerPixel(v.pos, vpH) * 5.0f,
                                        refMesh.boundingRadius() * 0.003f);
                if (camera.orthographic) {
                    float span = camera.distance * 2.0f;
                    if (refMesh.raycast(Rayf(v.pos - camFwd * span, camFwd), span - occEps).hit) continue;
                } else {
                    Vec3f toV = v.pos - camPos;
                    float dist = toV.length();
                    if (dist > occEps * 2.0f && refMesh.raycast(Rayf(camPos, toV / dist), dist - occEps).hit) continue;
                }
            }

            // Smooth ZBrush-style bell-curve falloff: (1 - (d/R)^2)^2
            float t = std::clamp(dPx / rad, 0.0f, 1.0f);
            float falloff = (1.0f - t * t);
            float w = falloff * falloff * std::clamp(settings.moveBrushStrength, 0.05f, 1.0f);
            float wpp = camera.worldUnitsPerPixel(v.pos, vpH);

            m_moveBrushVerts.push_back({i, v.pos, w, wpp, false});
            captured.insert(i);
        }

        // Add mirrored partner vertices for live X-Symmetry sculpting!
        if (doc.symmetryX && !m_moveBrushVerts.empty()) {
            size_t baseCount = m_moveBrushVerts.size();
            for (size_t k = 0; k < baseCount; ++k) {
                const auto& mv = m_moveBrushVerts[k];
                if (std::abs(mv.origPos.x) <= doc.symmetryWeldTol) continue;
                uint32_t symIdx = mesh.findSymmetricVertex(mv.origPos, doc.symmetryWeldTol * 3.0f);
                if (symIdx != UINT32_MAX && !captured.count(symIdx)) {
                    m_moveBrushVerts.push_back({symIdx, mesh.vertices()[symIdx].pos, mv.weight, mv.wpp, true});
                    captured.insert(symIdx);
                }
            }
        }

        if (!m_moveBrushVerts.empty()) {
            doc.pushUndo("Move Brush");
            m_moveBrushing = true;
        }
        return;
    }

    if (m_moveBrushing && mouse.lmbDown) {
        Vec2f dragPx{mouse.x - m_moveBrushStartMouse.x, mouse.y - m_moveBrushStartMouse.y};
        Vec3f camRight = camera.right();
        Vec3f camUp = camera.up();

        for (const auto& mv : m_moveBrushVerts) {
            if (!mesh.isVertexAlive(mv.idx)) continue;
            Vec3f delta = (camRight * dragPx.x - camUp * dragPx.y) * (mv.wpp * mv.weight);
            if (mv.mirrored) delta.x = -delta.x;
            Vec3f np = mv.origPos + delta;
            if (snapToRef) {
                if (auto h = refMesh.closestPoint(np); h.valid) np = h.point;
            }
            mesh.vertices()[mv.idx].pos = np;
        }
        mesh.computeNormals();
        mesh.bumpRevision();
        return;
    }

    if (m_moveBrushing && mouse.lmbReleased) {
        m_moveBrushing = false;
        m_moveBrushVerts.clear();
    }
}

void ToolSystem::buildPreviewGeometry(const Camera& camera,
                                      const RetopoDocument& doc,
                                      std::vector<SolidVertex>& outPreviewTris,
                                      std::vector<LineVertex>& outPreviewLines) const {
    (void)camera;
    const auto& mesh = doc.activeLayer().mesh;

    // 1. Quad Draw Shift-Hover Candidate Quad Preview
    if (settings.activeTool == RetopoTool::QuadDraw && m_hasCandidateQuad) {
        Vec3f fn = normalize(cross(m_candidatePts[1] - m_candidatePts[0], m_candidatePts[2] - m_candidatePts[0]));
        auto pushTri = [&](const Vec3f& a, const Vec3f& b, const Vec3f& c) {
            outPreviewTris.push_back({a.x, a.y, a.z, fn.x, fn.y, fn.z, 0.25f, 0.95f, 0.65f, 0.45f});
            outPreviewTris.push_back({b.x, b.y, b.z, fn.x, fn.y, fn.z, 0.25f, 0.95f, 0.65f, 0.45f});
            outPreviewTris.push_back({c.x, c.y, c.z, fn.x, fn.y, fn.z, 0.25f, 0.95f, 0.65f, 0.45f});
        };
        pushTri(m_candidatePts[0], m_candidatePts[1], m_candidatePts[2]);
        pushTri(m_candidatePts[0], m_candidatePts[2], m_candidatePts[3]);
        for (int i = 0; i < 4; ++i) {
            const Vec3f& a = m_candidatePts[i];
            const Vec3f& b = m_candidatePts[(i + 1) % 4];
            outPreviewLines.push_back({a.x, a.y, a.z, 0.35f, 1.0f, 0.72f, 1.0f});
            outPreviewLines.push_back({b.x, b.y, b.z, 0.35f, 1.0f, 0.72f, 1.0f});
        }
    }

    // 1b. Selected faces highlight (amber) & Ctrl+Shift Delete Poly preview highlight (bright red!)
    auto emitFaceOverlay = [&](uint32_t fi, const Vec4f& fillCol, const Vec4f& lineCol) {
        if (!mesh.isFaceAlive(fi)) return;
        const auto& f = mesh.faces()[fi];
        if (f.verts.size() < 3) return;
        const Vec3f& v0 = mesh.vertices()[f.verts[0]].pos;
        Vec3f fn = f.normal;
        for (size_t k = 1; k + 1 < f.verts.size(); ++k) {
            const Vec3f& v1 = mesh.vertices()[f.verts[k]].pos;
            const Vec3f& v2 = mesh.vertices()[f.verts[k + 1]].pos;
            outPreviewTris.push_back({v0.x, v0.y, v0.z, fn.x, fn.y, fn.z, fillCol.x, fillCol.y, fillCol.z, fillCol.w});
            outPreviewTris.push_back({v1.x, v1.y, v1.z, fn.x, fn.y, fn.z, fillCol.x, fillCol.y, fillCol.z, fillCol.w});
            outPreviewTris.push_back({v2.x, v2.y, v2.z, fn.x, fn.y, fn.z, fillCol.x, fillCol.y, fillCol.z, fillCol.w});
        }
        for (size_t k = 0; k < f.verts.size(); ++k) {
            const Vec3f& a = mesh.vertices()[f.verts[k]].pos;
            const Vec3f& b = mesh.vertices()[f.verts[(k + 1) % f.verts.size()]].pos;
            outPreviewLines.push_back({a.x, a.y, a.z, lineCol.x, lineCol.y, lineCol.z, lineCol.w});
            outPreviewLines.push_back({b.x, b.y, b.z, lineCol.x, lineCol.y, lineCol.z, lineCol.w});
        }
    };

    for (uint32_t fi = 0; fi < mesh.faces().size(); ++fi) {
        if (mesh.faces()[fi].alive && mesh.faces()[fi].selected) {
            emitFaceOverlay(fi, {1.0f, 0.78f, 0.18f, 0.36f}, {1.0f, 0.85f, 0.25f, 1.0f});
        }
    }
    if (m_deletePreviewActive && m_deletePreviewFace != UINT32_MAX) {
        emitFaceOverlay(m_deletePreviewFace, {1.0f, 0.18f, 0.22f, 0.52f}, {1.0f, 0.28f, 0.32f, 1.0f});
    }

    // 2. Quad Draw Ctrl-Hover Multi-Cut Edge Loop Preview Rings
    if (m_showLoopPreview && !m_loopPreviews.empty()) {
        for (const auto& lp : m_loopPreviews) {
            if (lp.cuts.size() < 2) continue;
            for (size_t i = 0; i + 1 < lp.cuts.size(); ++i) {
                const Vec3f& a = lp.cuts[i].pos;
                const Vec3f& b = lp.cuts[i + 1].pos;
                outPreviewLines.push_back({a.x, a.y, a.z, 1.0f, 0.88f, 0.12f, 1.0f});
                outPreviewLines.push_back({b.x, b.y, b.z, 1.0f, 0.88f, 0.12f, 1.0f});
            }
            if (lp.closed) {
                const Vec3f& a = lp.cuts.back().pos;
                const Vec3f& b = lp.cuts.front().pos;
                outPreviewLines.push_back({a.x, a.y, a.z, 1.0f, 0.88f, 0.12f, 1.0f});
                outPreviewLines.push_back({b.x, b.y, b.z, 1.0f, 0.88f, 0.12f, 1.0f});
            }
        }
    }

    // 2b. Selected Edge Loop / Border Loop Highlight (bright cyan-gold)
    if (!m_selectedLoop.empty()) {
        Vec4f col = m_selectedLoop.isBorder ? Vec4f{1.0f, 0.62f, 0.18f, 1.0f} : Vec4f{0.18f, 0.96f, 1.0f, 1.0f};
        for (const EdgeKey& ek : m_selectedLoop.edges) {
            if (mesh.isVertexAlive(ek.a) && mesh.isVertexAlive(ek.b)) {
                const Vec3f& a = mesh.vertices()[ek.a].pos;
                const Vec3f& b = mesh.vertices()[ek.b].pos;
                outPreviewLines.push_back({a.x, a.y, a.z, col.x, col.y, col.z, col.w});
                outPreviewLines.push_back({b.x, b.y, b.z, col.x, col.y, col.z, col.w});
            }
        }
    }

    // 3. PolyStrip live shaded 3D quad ribbon preview!
    if (m_drawingStrip && m_stripLeftRail.size() >= 2 && m_stripLeftRail.size() == m_stripRightRail.size()) {
        for (size_t i = 0; i + 1 < m_stripLeftRail.size(); ++i) {
            const Vec3f& a = m_stripLeftRail[i];
            const Vec3f& b = m_stripRightRail[i];
            const Vec3f& c = m_stripRightRail[i + 1];
            const Vec3f& d = m_stripLeftRail[i + 1];
            Vec3f fn = normalize(cross(b - a, c - a));
            outPreviewTris.push_back({a.x, a.y, a.z, fn.x, fn.y, fn.z, 0.22f, 0.85f, 1.0f, 0.45f});
            outPreviewTris.push_back({b.x, b.y, b.z, fn.x, fn.y, fn.z, 0.22f, 0.85f, 1.0f, 0.45f});
            outPreviewTris.push_back({c.x, c.y, c.z, fn.x, fn.y, fn.z, 0.22f, 0.85f, 1.0f, 0.45f});
            outPreviewTris.push_back({a.x, a.y, a.z, fn.x, fn.y, fn.z, 0.22f, 0.85f, 1.0f, 0.45f});
            outPreviewTris.push_back({c.x, c.y, c.z, fn.x, fn.y, fn.z, 0.22f, 0.85f, 1.0f, 0.45f});
            outPreviewTris.push_back({d.x, d.y, d.z, fn.x, fn.y, fn.z, 0.22f, 0.85f, 1.0f, 0.45f});

            // Crisp quad wireframe preview
            outPreviewLines.push_back({a.x, a.y, a.z, 0.35f, 0.96f, 1.0f, 1.0f});
            outPreviewLines.push_back({d.x, d.y, d.z, 0.35f, 0.96f, 1.0f, 1.0f});
            outPreviewLines.push_back({b.x, b.y, b.z, 0.35f, 0.96f, 1.0f, 1.0f});
            outPreviewLines.push_back({c.x, c.y, c.z, 0.35f, 0.96f, 1.0f, 1.0f});
            outPreviewLines.push_back({a.x, a.y, a.z, 1.0f, 0.86f, 0.28f, 0.95f});
            outPreviewLines.push_back({b.x, b.y, b.z, 1.0f, 0.86f, 0.28f, 0.95f});
        }
        const Vec3f& eL = m_stripLeftRail.back();
        const Vec3f& eR = m_stripRightRail.back();
        outPreviewLines.push_back({eL.x, eL.y, eL.z, 1.0f, 0.86f, 0.28f, 0.95f});
        outPreviewLines.push_back({eR.x, eR.y, eR.z, 1.0f, 0.86f, 0.28f, 0.95f});
    } else if (m_drawingStrip && m_stripRawPoints.size() >= 2) {
        for (size_t i = 0; i + 1 < m_stripRawPoints.size(); ++i) {
            const Vec3f& a = m_stripRawPoints[i];
            const Vec3f& b = m_stripRawPoints[i + 1];
            outPreviewLines.push_back({a.x, a.y, a.z, 1.0f, 0.70f, 0.15f, 1.0f});
            outPreviewLines.push_back({b.x, b.y, b.z, 1.0f, 0.70f, 0.15f, 1.0f});
        }
    }

    // 4. Edge Extend live quad preview
    if (m_extendingEdge && mesh.isVertexAlive(m_extU) && mesh.isVertexAlive(m_extV)) {
        const Vec3f& a = mesh.vertices()[m_extU].pos;
        const Vec3f& b = mesh.vertices()[m_extV].pos;
        const Vec3f& c = m_extNewV;
        const Vec3f& d = m_extNewU;
        Vec3f fn = normalize(cross(b - a, c - a));
        outPreviewTris.push_back({a.x, a.y, a.z, fn.x, fn.y, fn.z, 0.98f, 0.75f, 0.22f, 0.45f});
        outPreviewTris.push_back({b.x, b.y, b.z, fn.x, fn.y, fn.z, 0.98f, 0.75f, 0.22f, 0.45f});
        outPreviewTris.push_back({c.x, c.y, c.z, fn.x, fn.y, fn.z, 0.98f, 0.75f, 0.22f, 0.45f});
        outPreviewTris.push_back({a.x, a.y, a.z, fn.x, fn.y, fn.z, 0.98f, 0.75f, 0.22f, 0.45f});
        outPreviewTris.push_back({c.x, c.y, c.z, fn.x, fn.y, fn.z, 0.98f, 0.75f, 0.22f, 0.45f});
        outPreviewTris.push_back({d.x, d.y, d.z, fn.x, fn.y, fn.z, 0.98f, 0.75f, 0.22f, 0.45f});

        outPreviewLines.push_back({a.x, a.y, a.z, 1.0f, 0.85f, 0.25f, 1.0f});
        outPreviewLines.push_back({d.x, d.y, d.z, 1.0f, 0.85f, 0.25f, 1.0f});
        outPreviewLines.push_back({d.x, d.y, d.z, 1.0f, 0.85f, 0.25f, 1.0f});
        outPreviewLines.push_back({c.x, c.y, c.z, 1.0f, 0.85f, 0.25f, 1.0f});
        outPreviewLines.push_back({c.x, c.y, c.z, 1.0f, 0.85f, 0.25f, 1.0f});
        outPreviewLines.push_back({b.x, b.y, b.z, 1.0f, 0.85f, 0.25f, 1.0f});
    }

    // 5. Hovered edge highlight for Extend / PolyStrip / Bridge / Crease / Knife
    if (m_snap.hasHoveredEdge &&
        (settings.activeTool == RetopoTool::EdgeExtend ||
         settings.activeTool == RetopoTool::PolyStrip ||
         settings.activeTool == RetopoTool::Bridge ||
         settings.activeTool == RetopoTool::Crease ||
         settings.activeTool == RetopoTool::Knife)) {
        if (mesh.isVertexAlive(m_snap.hoveredEdge.a) && mesh.isVertexAlive(m_snap.hoveredEdge.b)) {
            const Vec3f& a = mesh.vertices()[m_snap.hoveredEdge.a].pos;
            const Vec3f& b = mesh.vertices()[m_snap.hoveredEdge.b].pos;
            outPreviewLines.push_back({a.x, a.y, a.z, 1.0f, 0.92f, 0.25f, 1.0f});
            outPreviewLines.push_back({b.x, b.y, b.z, 1.0f, 0.92f, 0.25f, 1.0f});
        }
    }

    // 6. Bridge first selected edge highlight
    if (m_hasBridgeFirst && mesh.isVertexAlive(m_bridgeFirstEdge.a) && mesh.isVertexAlive(m_bridgeFirstEdge.b)) {
        const Vec3f& a = mesh.vertices()[m_bridgeFirstEdge.a].pos;
        const Vec3f& b = mesh.vertices()[m_bridgeFirstEdge.b].pos;
        outPreviewLines.push_back({a.x, a.y, a.z, 0.30f, 1.0f, 0.95f, 1.0f});
        outPreviewLines.push_back({b.x, b.y, b.z, 0.30f, 1.0f, 0.95f, 1.0f});
    }

    // 7. Knife live cut line
    if (m_hasKnifeStart && m_snap.valid) {
        outPreviewLines.push_back({m_knifeStartPos.x, m_knifeStartPos.y, m_knifeStartPos.z, 1.0f, 0.30f, 0.45f, 1.0f});
        outPreviewLines.push_back({m_snap.worldPos.x, m_snap.worldPos.y, m_snap.worldPos.z, 1.0f, 0.30f, 0.45f, 1.0f});
    }
}

bool ToolSystem::computeGizmoParams(float vpW, float vpH,
                                    const Camera& camera, const RetopoDocument& doc,
                                    Vec3f& outPivot, Vec3f& outNormal, float& outAxisLen) const {
    (void)vpW;
    if (settings.workMode != WorkMode::PolyModel || settings.activeTool != RetopoTool::Select) return false;

    const auto& mesh = doc.activeLayer().mesh;
    auto sel = mesh.selectedVertices();
    if (sel.empty()) return false;

    Vec3f pivot{0.0f}, avgN{0.0f};
    for (uint32_t vi : sel) {
        pivot += mesh.vertices()[vi].pos;
        avgN += mesh.vertices()[vi].normal;
    }
    pivot = pivot / static_cast<float>(sel.size());
    avgN = avgN.lengthSq() > 1e-6f ? normalize(avgN) : Vec3f{0.0f, 1.0f, 0.0f};

    outPivot = pivot;
    outNormal = avgN;
    outAxisLen = std::max(camera.worldUnitsPerPixel(pivot, vpH) * 68.0f, 1e-4f);
    return true;
}

GizmoAxis ToolSystem::hitTestGizmo(float mx, float my, float vpW, float vpH,
                                   const Camera& camera,
                                   const Vec3f& pivot, const Vec3f& normal, float axisLen) const {
    Vec2f scOrigin;
    if (!camera.worldToScreen(pivot, vpW, vpH, scOrigin)) return GizmoAxis::None;
    Vec2f mp{mx, my};

    // Priority 1: Center circle (View-Plane free translate)
    if ((mp - scOrigin).length() <= 12.0f) {
        return GizmoAxis::ViewPlane;
    }

    // Priority 2: Closest axis arrow (X, Y, Z, Normal)
    struct AxisTest { GizmoAxis id; Vec3f dir; float lenScale; };
    AxisTest tests[] = {
        {GizmoAxis::X,      {1, 0, 0}, 1.0f},
        {GizmoAxis::Y,      {0, 1, 0}, 1.0f},
        {GizmoAxis::Z,      {0, 0, 1}, 1.0f},
        {GizmoAxis::Normal, normal,    0.78f},
    };
    GizmoAxis hovered = GizmoAxis::None;
    float bestPx = 11.0f;
    for (const auto& at : tests) {
        Vec2f scEnd;
        if (!camera.worldToScreen(pivot + at.dir * (axisLen * at.lenScale), vpW, vpH, scEnd)) continue;
        float t = 0.0f;
        float d = distPointToSegment2D(mp, scOrigin, scEnd, t);
        if (d < bestPx && t >= 0.12f) {
            bestPx = d;
            hovered = at.id;
        }
    }
    return hovered;
}

void ToolSystem::updateGizmoState(float mx, float my, float vpW, float vpH,
                                  const Camera& camera, const RetopoDocument& doc) {
    if (m_gizmoDragging) return;

    m_gizmoVisible = false;
    m_gizmoHoveredAxis = GizmoAxis::None;
    if (!computeGizmoParams(vpW, vpH, camera, doc, m_gizmoPivot, m_gizmoNormal, m_gizmoAxisLen)) return;

    m_gizmoVisible = true;
    m_gizmoHoveredAxis = hitTestGizmo(mx, my, vpW, vpH, camera, m_gizmoPivot, m_gizmoNormal, m_gizmoAxisLen);
}

bool ToolSystem::handleGizmoInput(const MouseState& mouse, float vpW, float vpH,
                                  const Camera& camera, RetopoDocument& doc) {
    auto& mesh = doc.activeLayer().mesh;

    if (m_gizmoDragging) {
        if (mouse.lmbDown) {
            Vec2f scOrigin;
            if (!camera.worldToScreen(m_gizmoPivot, vpW, vpH, scOrigin)) return true;
            Vec2f dragPx{mouse.x - m_gizmoDragStartMouse.x, mouse.y - m_gizmoDragStartMouse.y};

            if (m_gizmoActiveAxis == GizmoAxis::ViewPlane) {
                float wpp = camera.worldUnitsPerPixel(m_gizmoPivot, vpH);
                Vec3f delta = camera.right() * (dragPx.x * wpp) - camera.up() * (dragPx.y * wpp);
                for (size_t i = 0; i < m_gizmoDragVerts.size(); ++i) {
                    if (mesh.isVertexAlive(m_gizmoDragVerts[i])) {
                        mesh.vertices()[m_gizmoDragVerts[i]].pos = m_gizmoOrigPos[i] + delta;
                    }
                }
                if (doc.symmetryX) {
                    Vec3f mDelta{-delta.x, delta.y, delta.z};
                    for (size_t i = 0; i < m_gizmoMirrorVerts.size(); ++i) {
                        if (mesh.isVertexAlive(m_gizmoMirrorVerts[i])) {
                            mesh.vertices()[m_gizmoMirrorVerts[i]].pos = m_gizmoMirrorOrigPos[i] + mDelta;
                        }
                    }
                }
            } else {
                Vec3f axisDir{1, 0, 0};
                float lenScale = 1.0f;
                if (m_gizmoActiveAxis == GizmoAxis::Y) axisDir = {0, 1, 0};
                else if (m_gizmoActiveAxis == GizmoAxis::Z) axisDir = {0, 0, 1};
                else if (m_gizmoActiveAxis == GizmoAxis::Normal) { axisDir = m_gizmoNormal; lenScale = 0.78f; }

                Vec2f scEnd;
                float worldLen = m_gizmoAxisLen * lenScale;
                if (camera.worldToScreen(m_gizmoPivot + axisDir * worldLen, vpW, vpH, scEnd)) {
                    Vec2f scVec = scEnd - scOrigin;
                    float scLen = scVec.length();
                    if (scLen > 2.0f) {
                        float projPx = (dragPx.x * scVec.x + dragPx.y * scVec.y) / scLen;
                        float amount = projPx * (worldLen / scLen);

                        if (m_gizmoActiveAxis == GizmoAxis::Normal) {
                            for (size_t i = 0; i < m_gizmoDragVerts.size(); ++i) {
                                if (mesh.isVertexAlive(m_gizmoDragVerts[i])) {
                                    mesh.vertices()[m_gizmoDragVerts[i]].pos =
                                        m_gizmoOrigPos[i] + m_gizmoOrigNormals[i] * amount;
                                }
                            }
                        } else {
                            Vec3f delta = axisDir * amount;
                            for (size_t i = 0; i < m_gizmoDragVerts.size(); ++i) {
                                if (mesh.isVertexAlive(m_gizmoDragVerts[i])) {
                                    mesh.vertices()[m_gizmoDragVerts[i]].pos = m_gizmoOrigPos[i] + delta;
                                }
                            }
                            if (doc.symmetryX) {
                                Vec3f mDelta{-delta.x, delta.y, delta.z};
                                for (size_t i = 0; i < m_gizmoMirrorVerts.size(); ++i) {
                                    if (mesh.isVertexAlive(m_gizmoMirrorVerts[i])) {
                                        mesh.vertices()[m_gizmoMirrorVerts[i]].pos = m_gizmoMirrorOrigPos[i] + mDelta;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            mesh.computeNormals();
            mesh.bumpRevision();
        }
        if (mouse.lmbReleased) {
            m_gizmoDragging = false;
            m_gizmoActiveAxis = GizmoAxis::None;
        }
        return true;
    }

    if (mouse.lmbPressed && m_gizmoHoveredAxis != GizmoAxis::None) {
        m_gizmoDragVerts = mesh.selectedVertices();
        if (m_gizmoDragVerts.empty()) return false;

        doc.pushUndo("Move Selection");
        mesh.computeNormals();
        m_gizmoDragging = true;
        m_gizmoActiveAxis = m_gizmoHoveredAxis;
        m_gizmoDragStartMouse = {mouse.x, mouse.y};
        m_gizmoOrigPos.resize(m_gizmoDragVerts.size());
        m_gizmoOrigNormals.resize(m_gizmoDragVerts.size());

        std::unordered_set<uint32_t> selSet(m_gizmoDragVerts.begin(), m_gizmoDragVerts.end());
        m_gizmoMirrorVerts.clear();
        m_gizmoMirrorOrigPos.clear();

        for (size_t i = 0; i < m_gizmoDragVerts.size(); ++i) {
            uint32_t vi = m_gizmoDragVerts[i];
            m_gizmoOrigPos[i] = mesh.vertices()[vi].pos;
            m_gizmoOrigNormals[i] = mesh.vertices()[vi].normal;
            if (doc.symmetryX && std::abs(m_gizmoOrigPos[i].x) > doc.symmetryWeldTol) {
                uint32_t mv = mesh.findSymmetricVertex(m_gizmoOrigPos[i], doc.symmetryWeldTol * 3.0f);
                if (mv != UINT32_MAX && !selSet.count(mv)) {
                    m_gizmoMirrorVerts.push_back(mv);
                    m_gizmoMirrorOrigPos.push_back(mesh.vertices()[mv].pos);
                }
            }
        }
        return true;
    }

    return false;
}

std::string ToolSystem::statusHint() const {
    if (settings.workMode == WorkMode::PolyModel) {
        switch (settings.activeTool) {
            case RetopoTool::Select:
                return "POLYMODEL [Move/Select]: Drag RGB/Normal Gizmo to move | LMB+Drag box select | Click edge = loop | Extrude / Inset / Solidify in Left Dock";
            case RetopoTool::MoveBrush:
                return "MOVE BRUSH [G]: LMB+Drag to pull vertices smoothly in screen space (ZBrush style) | Shift+Wheel or [ / ] resizes brush";
            case RetopoTool::QuadDraw:
                return "POLYMODEL [Tweak/Loop]: Drag vert freely | Ctrl+LMB insert edge loop | Shift+Drag smooth | Ctrl+Shift+LMB/Del delete poly";
            case RetopoTool::EdgeExtend:
                return "POLYMODEL [Free Edge Extend]: Drag any open border edge freely in 3D space | Hold Shift to bypass corner weld";
            case RetopoTool::Bridge:
                return "POLYMODEL [Bridge]: Click two open edges to bridge cleanly in 3D";
            case RetopoTool::Crease:
                return "POLYMODEL [Crease]: Click edges to toggle hard-surface SubD creases | Tab to inspect Dynamic SubD";
            case RetopoTool::Knife:
                return "POLYMODEL [Knife]: Click two edges/verts on a face to cut cleanly";
            default:
                return "POLYMODEL MODE: Reference hidden & snapping off | Press [M] to return to Retopo Mode";
        }
    }
    switch (settings.activeTool) {
        case RetopoTool::QuadDraw:
            return "QUAD DRAW: LMB dot/drag | Shift+LMB fill | Shift+Drag relax | Ctrl+LMB loop cut | Ctrl+Shift+LMB or Del: delete poly | L loop";
        case RetopoTool::PolyStrip:
            return "POLYSTRIP: LMB+Drag on surface (or start on open edge to branch) | Shift+Wheel or [ / ] resizes strip width live";
        case RetopoTool::EdgeExtend:
            return "EDGE EXTEND: Hover open border edge & LMB+Drag along surface | Hold Shift to bypass corner auto-weld";
        case RetopoTool::Bridge:
            return "BRIDGE: Click first edge, then click second edge to bridge with surface-snapped segments";
        case RetopoTool::Crease:
            return "CREASE PAINT: LMB click edge to toggle hard-surface SubD crease | Shift+LMB to clear crease | Press Tab to inspect Dynamic SubD";
        case RetopoTool::Knife:
            return "KNIFE: LMB click two edges/vertices on a face to split cleanly | RMB cancel";
        case RetopoTool::Select:
            return "SELECT / ALIGN: LMB+Drag marquee box (Shift add, Ctrl remove) | Click edge = loop | Use Align Flow / De-Noise / Flatten in Left Dock";
        case RetopoTool::MoveBrush:
            return "MOVE BRUSH [G]: LMB+Drag soft-falloff screen-space sculpt (snaps to ref in Retopo mode, free 3D in PolyModel) | Shift+Wheel or [ / ] resizes";
    }
    return "";
}

} // namespace tf
