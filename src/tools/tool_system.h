#pragma once

#include "core/math.h"
#include "geo/ref_mesh.h"
#include "geo/retopo_mesh.h"
#include "render/camera.h"
#include "render/dx11_renderer.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tf {

enum class WorkMode : int {
    Retopo = 0,     // Surface-locked to Reference Mesh BVH
    PolyModel = 1   // Freeform SubD / Hard-Surface modeling (Reference Mesh hidden & unsnapped)
};

enum class GizmoAxis : int {
    None = 0,
    X = 1,
    Y = 2,
    Z = 3,
    Normal = 4,
    ViewPlane = 5
};

enum class RetopoTool : int {
    QuadDraw = 0,
    PolyStrip = 1,
    EdgeExtend = 2,
    Bridge = 3,
    Crease = 4,
    Knife = 5,
    Select = 6,
    MoveBrush = 7
};

enum class SnapKind {
    None,
    Surface,
    FeatureEdge,
    FeatureCorner,
    ActiveVertex,
    CrossLayerVertex,
    SymmetryCenter
};

struct CursorSnap {
    bool valid = false;
    SnapKind kind = SnapKind::None;
    Vec3f worldPos{};
    Vec3f normal{0.0f, 1.0f, 0.0f};
    uint32_t hoveredVertex = UINT32_MAX;
    uint32_t hoveredFace = UINT32_MAX;
    EdgeKey hoveredEdge{UINT32_MAX, UINT32_MAX};
    float hoveredEdgeT = 0.5f;
    bool hasHoveredEdge = false;
};

struct ToolSettings {
    WorkMode workMode = WorkMode::Retopo;
    RetopoTool activeTool = RetopoTool::QuadDraw;
    bool autoQuadOnFourDots = true;     // Instant quad fill when 4th dot is dropped
    bool snapToFeatureEdges = true;     // Hard-surface magnetic ridge & corner snap
    bool snapToOtherLayers = true;      // Snap to vertices on other visible layers without mutating them
    float snapRadiusPx = 14.0f;         // Screen-space magnetic snap radius
    float relaxBrushRadiusPx = 56.0f;
    float relaxStrength = 0.35f;
    bool relaxLockHardFeatures = true;
    float polyStripWidth = 0.14f;
    float polyStripAspect = 1.0f;   // Quad length / width ratio (1.0 = square quads)
    int polyStripFixedSegs = 0;     // 0 = auto uniform spacing; >0 = exact quad count
    bool edgeExtendAutoWeld = true; // Only welds when corner visibly snaps in screen-space preview
    int bridgeSegments = 3;
    float creaseWeight = 10.0f;

    // Loop Options
    int loopCutCount = 1;           // 1..8 parallel loop cuts (Ctrl+Wheel adjusts live!)
    bool loopCenterSnap = false;    // Lock single cut to exact 50% midpoint
    bool loopSnapToSurface = true;  // Shrinkwrap inserted loop onto reference surface
    float borderExtrudeDist = 0.14f;

    // Align & De-Noise Options
    bool alignEvenSpace = true;
    bool alignPreserveCurve = true;
    bool alignSnapToRef = true;
    int denoiseIterations = 5;

    // PolyModel & Move Brush Options
    float moveBrushRadiusPx = 78.0f;
    float moveBrushStrength = 1.0f;
    bool moveBrushSnapToRefInRetopo = true;
    float extrudeDistance = 0.08f;
    float insetFraction = 0.22f;
    float solidifyThickness = 0.05f;
    float scaleStep = 0.90f;
};

struct MouseState {
    float x = 0.0f, y = 0.0f;
    float dx = 0.0f, dy = 0.0f;
    bool lmbDown = false;
    bool lmbPressed = false;
    bool lmbReleased = false;
    bool rmbPressed = false;
    bool shift = false;
    bool ctrl = false;
    bool alt = false;
};

class ToolSystem {
public:
    ToolSettings settings;

    void cancelTransientState();
    void calibrateToRefMesh(const RefMesh& refMesh);

    void update(const MouseState& mouse,
                float vpW, float vpH,
                const Camera& camera,
                const RefMesh& refMesh,
                RetopoDocument& doc);

    // True when (mx, my) misses the visible reference mesh, all visible retopo layers,
    // the PolyModel transform gizmo, and (for LMB) active brush/marquee targets.
    bool isCursorOnOpenSpace(float mx, float my, float vpW, float vpH,
                             const Camera& camera, const RefMesh& refMesh,
                             const RetopoDocument& doc,
                             bool showRefMesh,
                             bool forLmb, bool shift) const;

    // Emit 3D preview geometry (translucent candidate quad, edge loop ring, strip ribbon, bridge, knife)
    void buildPreviewGeometry(const Camera& camera,
                              const RetopoDocument& doc,
                              std::vector<SolidVertex>& outPreviewTris,
                              std::vector<LineVertex>& outPreviewLines) const;

    const CursorSnap& cursorSnap() const { return m_snap; }
    const EdgeLoopChain& selectedLoop() const { return m_selectedLoop; }
    void clearSelectedLoop() { m_selectedLoop = {}; }
    bool selectHoveredLoop(RetopoDocument& doc);
    bool isRelaxing() const { return m_relaxing; }
    bool isMoveBrushing() const { return m_moveBrushing; }
    bool isDragging() const { return m_draggingVertex || m_extendingEdge || m_drawingStrip || m_boxSelecting || m_gizmoDragging || m_moveBrushing; }
    bool isBoxSelecting() const { return m_boxSelecting && m_boxDragging; }
    bool isGizmoVisible() const { return m_gizmoVisible; }
    Vec3f gizmoPivot() const { return m_gizmoPivot; }
    Vec3f gizmoNormal() const { return m_gizmoNormal; }
    float gizmoAxisLen() const { return m_gizmoAxisLen; }
    GizmoAxis hoveredGizmoAxis() const { return m_gizmoDragging ? m_gizmoActiveAxis : m_gizmoHoveredAxis; }
    Vec2f boxSelectMin() const { return {std::min(m_boxStart.x, m_boxEnd.x), std::min(m_boxStart.y, m_boxEnd.y)}; }
    Vec2f boxSelectMax() const { return {std::max(m_boxStart.x, m_boxEnd.x), std::max(m_boxStart.y, m_boxEnd.y)}; }
    std::string statusHint() const;

private:
    CursorSnap evaluateSnap(float mx, float my, float vpW, float vpH,
                            const Camera& camera, const RefMesh& refMesh,
                            const RetopoDocument& doc, uint32_t ignoreVertex = UINT32_MAX) const;

    bool findCandidateQuad(const Vec3f& cursorPos, const RetopoMesh& mesh,
                           const RefMesh& refMesh,
                           std::array<Vec3f, 4>& outPts,
                           std::array<int, 4>& outVertIds,   // >=0 existing vert, -1..-N pendingDot, kSynthId new vert
                           const Camera& camera) const;

    void handleQuadDraw(const MouseState& mouse, float vpW, float vpH,
                        const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc);
    void handlePolyStrip(const MouseState& mouse, float vpW, float vpH,
                         const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc);
    void handleEdgeExtend(const MouseState& mouse, float vpW, float vpH,
                          const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc);
    void handleBridge(const MouseState& mouse, const RefMesh& refMesh, RetopoDocument& doc);
    void handleCrease(const MouseState& mouse, RetopoDocument& doc);
    void handleKnife(const MouseState& mouse, const RefMesh& refMesh, RetopoDocument& doc);
    void handleSelect(const MouseState& mouse, float vpW, float vpH,
                      const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc);
    void handleMoveBrush(const MouseState& mouse, float vpW, float vpH,
                         const Camera& camera, const RefMesh& refMesh, RetopoDocument& doc);

    void tryCreateQuadWithSymmetry(RetopoDocument& doc, const RefMesh& refMesh,
                                   const std::array<Vec3f, 4>& pts,
                                   const std::array<int, 4>& ids);

    CursorSnap m_snap{};

    // Quad Draw transient state
    bool m_draggingVertex = false;
    uint32_t m_dragVertIdx = UINT32_MAX;
    uint32_t m_dragMirrorVertIdx = UINT32_MAX;
    bool m_relaxing = false;
    bool m_deletePreviewActive = false;
    uint32_t m_deletePreviewFace = UINT32_MAX;
    bool m_hasCandidateQuad = false;
    std::array<Vec3f, 4> m_candidatePts{};
    std::array<int, 4> m_candidateIds{-1, -1, -1, -1};
    std::vector<EdgeLoopPreview> m_loopPreviews;
    bool m_showLoopPreview = false;
    EdgeLoopChain m_selectedLoop;

    void rebuildPolyStripRibbon(const RefMesh& refMesh, const RetopoMesh& mesh);

    // PolyStrip transient state
    bool m_drawingStrip = false;
    bool m_stripAnchoredStart = false;
    uint32_t m_stripStartU = UINT32_MAX, m_stripStartV = UINT32_MAX;
    float m_stripActiveWidth = 0.14f;
    std::vector<Vec3f> m_stripRawPoints;
    std::vector<Vec3f> m_stripRawNormals;
    std::vector<Vec3f> m_stripLeftRail;
    std::vector<Vec3f> m_stripRightRail;

    // Edge Extend transient state
    bool m_extendingEdge = false;
    uint32_t m_extU = UINT32_MAX, m_extV = UINT32_MAX;
    uint32_t m_extSnapU = UINT32_MAX, m_extSnapV = UINT32_MAX;
    Vec3f m_extStartHit{};
    Vec3f m_extNewU{}, m_extNewV{};

    // Bridge transient state
    bool m_hasBridgeFirst = false;
    EdgeKey m_bridgeFirstEdge{UINT32_MAX, UINT32_MAX};

    // Knife transient state
    bool m_hasKnifeStart = false;
    uint32_t m_knifeStartVert = UINT32_MAX;
    Vec3f m_knifeStartPos{};

    bool computeGizmoParams(float vpW, float vpH,
                            const Camera& camera, const RetopoDocument& doc,
                            Vec3f& outPivot, Vec3f& outNormal, float& outAxisLen) const;
    GizmoAxis hitTestGizmo(float mx, float my, float vpW, float vpH,
                           const Camera& camera,
                           const Vec3f& pivot, const Vec3f& normal, float axisLen) const;
    void updateGizmoState(float mx, float my, float vpW, float vpH,
                          const Camera& camera, const RetopoDocument& doc);
    bool handleGizmoInput(const MouseState& mouse, float vpW, float vpH,
                          const Camera& camera, RetopoDocument& doc);

    // Marquee Box Select transient state
    bool m_boxSelecting = false;
    bool m_boxDragging = false;
    Vec2f m_boxStart{};
    Vec2f m_boxEnd{};

    // 3D Transform Gizmo state (PolyModel mode)
    bool m_gizmoVisible = false;
    bool m_gizmoDragging = false;
    GizmoAxis m_gizmoHoveredAxis = GizmoAxis::None;
    GizmoAxis m_gizmoActiveAxis = GizmoAxis::None;
    Vec3f m_gizmoPivot{};
    Vec3f m_gizmoNormal{0.0f, 1.0f, 0.0f};
    float m_gizmoAxisLen = 0.25f;
    Vec2f m_gizmoDragStartMouse{};
    std::vector<uint32_t> m_gizmoDragVerts;
    std::vector<Vec3f> m_gizmoOrigPos;
    std::vector<Vec3f> m_gizmoOrigNormals;
    std::vector<uint32_t> m_gizmoMirrorVerts;
    std::vector<Vec3f> m_gizmoMirrorOrigPos;

    // ZBrush-style Screen-Space Move Brush transient state
    struct MoveBrushVert {
        uint32_t idx = UINT32_MAX;
        Vec3f origPos{};
        float weight = 0.0f;
        float wpp = 0.0f;
        bool mirrored = false;
    };
    bool m_moveBrushing = false;
    Vec2f m_moveBrushStartMouse{};
    std::vector<MoveBrushVert> m_moveBrushVerts;
};

} // namespace tf
