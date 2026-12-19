#pragma once

#include "core/math.h"
#include "geo/mesh_io.h"
#include "geo/ref_mesh.h"

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tf {

struct EdgeKey {
    uint32_t a = 0;
    uint32_t b = 0;
    EdgeKey() = default;
    EdgeKey(uint32_t u, uint32_t v) : a(std::min(u, v)), b(std::max(u, v)) {}
    bool operator==(const EdgeKey& o) const { return a == o.a && b == o.b; }
};

struct EdgeKeyHash {
    size_t operator()(const EdgeKey& k) const noexcept {
        uint64_t v = (static_cast<uint64_t>(k.a) << 32) | static_cast<uint64_t>(k.b);
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        return static_cast<size_t>(v);
    }
};

struct RetopoVertex {
    Vec3f pos{};
    Vec3f normal{0.0f, 1.0f, 0.0f};
    bool alive = true;
    bool selected = false;
};

struct RetopoFace {
    std::vector<uint32_t> verts; // 3 = tri, 4 = quad, >4 = ngon
    Vec3f normal{0.0f, 1.0f, 0.0f};
    bool alive = true;
    bool selected = false;
};

struct EdgeLoopPreview {
    // Ordered list of (edge u->v, interpolated split position) along a quad edge ring
    struct CutEdge {
        uint32_t u = 0;
        uint32_t v = 0;
        float t = 0.5f;
        Vec3f pos{};
    };
    std::vector<CutEdge> cuts;
    std::vector<uint32_t> faces;
    bool closed = false;
};

struct EdgeLoopChain {
    std::vector<uint32_t> verts;  // ordered vertices along the loop
    std::vector<EdgeKey> edges;   // ordered edges along the loop
    bool closed = false;
    bool isBorder = false;
    bool empty() const { return edges.empty(); }
};

class RetopoMesh {
public:
    uint32_t addVertex(const Vec3f& pos);
    uint32_t addFace(const std::vector<uint32_t>& verts, const RefMesh* orientRef = nullptr);

    void deleteVertex(uint32_t vIdx);
    void deleteFace(uint32_t fIdx, bool removeOrphanVerts = true);
    void deleteEdge(uint32_t u, uint32_t v);
    bool mergeVertices(uint32_t keepV, uint32_t dropV);

    // Creases (0.0 = smooth, 10.0 = infinitely sharp hard-surface edge)
    void setEdgeCrease(uint32_t u, uint32_t v, float weight);
    float getEdgeCrease(uint32_t u, uint32_t v) const;
    void autoCreaseByAngle(float angleDeg, float weight = 10.0f);

    // Queries & topology navigation
    bool isVertexAlive(uint32_t v) const { return v < m_vertices.size() && m_vertices[v].alive; }
    bool isFaceAlive(uint32_t f) const { return f < m_faces.size() && m_faces[f].alive; }
    bool hasEdge(uint32_t u, uint32_t v) const;
    std::vector<uint32_t> getEdgeFaces(uint32_t u, uint32_t v) const;
    bool isBoundaryEdge(uint32_t u, uint32_t v) const;
    bool isBoundaryVertex(uint32_t v) const;
    bool isCreasedVertex(uint32_t v) const;
    std::vector<uint32_t> getVertexNeighbors(uint32_t v) const;
    std::vector<uint32_t> getVertexFaces(uint32_t v) const;
    std::vector<EdgeKey> getAllUniqueEdges() const;
    std::vector<std::pair<uint32_t, uint32_t>> getDirectedBoundaryEdges() const;

    // Edge-ring loop preview & insertion (supports 1..8 cuts, center-snap, and surface snap)
    EdgeLoopPreview computeEdgeLoopPreview(uint32_t startU, uint32_t startV, float t,
                                           const RefMesh* refMesh, bool snapToSurface = true) const;
    std::vector<EdgeLoopPreview> computeMultiEdgeLoopPreview(uint32_t startU, uint32_t startV, float t,
                                                             int cutCount, bool centerSnap,
                                                             const RefMesh* refMesh, bool snapToSurface = true) const;
    bool insertEdgeLoop(const EdgeLoopPreview& preview, const RefMesh* refMesh, bool snapToSurface = true);
    bool insertMultiEdgeLoop(uint32_t startU, uint32_t startV, float t, int cutCount,
                             bool centerSnap, const RefMesh* refMesh, bool snapToSurface = true);

    // Edge-loop / border-loop traversal and pro hard-surface loop operations
    EdgeLoopChain findEdgeLoopChain(uint32_t u, uint32_t v) const;
    bool dissolveEdgeLoop(const EdgeLoopChain& loop);
    bool deleteQuadRing(uint32_t u, uint32_t v);
    void evenSpaceLoop(const EdgeLoopChain& loop, const RefMesh* refMesh);
    void setLoopCrease(const EdgeLoopChain& loop, float weight);
    bool extrudeBorderLoop(const EdgeLoopChain& loop, float distance, const RefMesh* refMesh);

    // Bridge two open edges with `segments` subdivisions snapped to reference surface
    bool bridgeEdges(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1,
                     int segments, const RefMesh* refMesh);

    // Knife cut across a face connecting two vertices (splits face in two)
    bool splitFaceBetweenVertices(uint32_t faceId, uint32_t vA, uint32_t vB);
    // Split a single edge by inserting a vertex into adjacent faces
    uint32_t splitEdge(uint32_t u, uint32_t v, const Vec3f& newPos);

    // Hard-surface precision & de-noise alignment operators
    void relaxVertices(const std::vector<uint32_t>& verts, const RefMesh* refMesh,
                       float strength = 0.35f, bool lockHardFeatures = true);
    void smoothDeNoiseVertices(const std::vector<uint32_t>& verts, const RefMesh* refMesh,
                               int iterations = 5, float strength = 0.45f, bool lockHardFeatures = true);
    void alignVerticesToFlow(const std::vector<uint32_t>& verts, const RefMesh* refMesh,
                             bool evenSpace = true, bool preserveCurve = true, bool snapToRef = true);
    void alignVerticesToAxis(const std::vector<uint32_t>& verts, int axis,
                             const RefMesh* refMesh, bool snapToRef = true);
    void flattenVerticesToBestPlane(const std::vector<uint32_t>& verts,
                                    const RefMesh* refMesh, bool snapBackToRef = false);
    void projectAllToRef(const RefMesh& refMesh);

    // Freeform PolyModeling operators (used when reference mesh is turned off!)
    void translateVertices(const std::vector<uint32_t>& verts, const Vec3f& delta);
    void scaleVertices(const std::vector<uint32_t>& verts, const Vec3f& pivot, const Vec3f& scale);
    void pushVerticesAlongNormals(const std::vector<uint32_t>& verts, float amount);
    bool extrudeFaces(const std::vector<uint32_t>& faceIds, float distance, std::vector<uint32_t>* outNewFaces = nullptr);
    bool insetFaces(const std::vector<uint32_t>& faceIds, float insetFraction, std::vector<uint32_t>* outInnerFaces = nullptr);
    bool solidifyMesh(float thickness);
    bool weldVerticesToCenter(const std::vector<uint32_t>& verts);

    // Selection helpers
    void clearSelection();
    void selectAll();
    void syncFaceSelectionFromVertices();
    bool selectConnectedShell();
    std::vector<uint32_t> selectedVertices() const;
    std::vector<uint32_t> selectedFaces() const;

    // Symmetry helper (finds vertex near (-x, y, z))
    uint32_t findSymmetricVertex(const Vec3f& pos, float tolerance = 0.02f) const;

    void computeNormals();

    // Stats & export
    uint32_t aliveVertexCount() const;
    uint32_t aliveFaceCount() const;
    uint32_t quadCount() const;
    ExportLayerMesh toExportMesh(const std::string& layerName) const;

    const std::vector<RetopoVertex>& vertices() const { return m_vertices; }
    std::vector<RetopoVertex>& vertices() { return m_vertices; }
    const std::vector<RetopoFace>& faces() const { return m_faces; }
    std::vector<RetopoFace>& faces() { return m_faces; }
    const std::unordered_map<EdgeKey, float, EdgeKeyHash>& creases() const { return m_creases; }
    std::unordered_map<EdgeKey, float, EdgeKeyHash>& creases() { return m_creases; }

    // Pending floating Quad Draw dots (not yet connected to faces, shown cleanly as bright pins)
    std::vector<Vec3f> pendingDots;

    // Revision counter for caching SubD and GPU meshes
    uint64_t revision() const { return m_revision; }
    void bumpRevision() { ++m_revision; }

private:
    std::vector<RetopoVertex> m_vertices;
    std::vector<RetopoFace> m_faces;
    std::unordered_map<EdgeKey, float, EdgeKeyHash> m_creases;
    uint64_t m_revision = 1;
};

struct RetopoLayer {
    uint64_t id = 0;
    std::string name = "Layer 1";
    bool visible = true;
    bool locked = false;
    Vec4f color{0.24f, 0.68f, 0.96f, 1.0f}; // distinct per-layer color
    RetopoMesh mesh;
};

// Multi-layer retopology document with full Undo/Redo history & section isolation
class RetopoDocument {
public:
    RetopoDocument();

    void reset();

    // Layer management
    int layerCount() const { return static_cast<int>(m_layers.size()); }
    int activeLayerIndex() const { return m_activeLayer; }
    void setActiveLayer(int idx);
    RetopoLayer& activeLayer() { return m_layers[m_activeLayer]; }
    const RetopoLayer& activeLayer() const { return m_layers[m_activeLayer]; }
    std::vector<RetopoLayer>& layers() { return m_layers; }
    const std::vector<RetopoLayer>& layers() const { return m_layers; }

    bool isLayerEffectivelyVisible(int idx) const;
    bool canEditActiveLayer() const;

    int addLayer(const std::string& name = "");
    int duplicateActiveLayer();
    int splitSelectionToNewLayer(const std::string& name = "");
    bool deleteLayer(int idx);
    bool mergeLayerDown(int idx);
    bool moveLayer(int idx, int delta);

    bool soloActive = false;
    bool symmetryX = false;
    float symmetryWeldTol = 0.015f;

    // Undo / Redo (captures complete multi-layer state)
    void pushUndo(const std::string& actionLabel = "");
    bool canUndo() const { return !m_undoStack.empty(); }
    bool canRedo() const { return !m_redoStack.empty(); }
    bool undo();
    bool redo();

    uint64_t combinedRevision() const;

    // Build OBJ export payload for either active layer or all visible layers
    std::vector<ExportLayerMesh> gatherExportLayers(bool onlyActiveLayer) const;

private:
    struct Snapshot {
        std::vector<RetopoLayer> layers;
        int activeLayer = 0;
        std::string label;
    };

    static Vec4f paletteColor(int index);

    std::vector<RetopoLayer> m_layers;
    int m_activeLayer = 0;
    int m_nextColorIndex = 1;
    uint64_t m_nextLayerId = 1;
    std::deque<Snapshot> m_undoStack;
    std::deque<Snapshot> m_redoStack;
    static constexpr size_t kMaxUndoDepth = 80;
};

} // namespace tf
