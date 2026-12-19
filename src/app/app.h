#pragma once

#include "geo/procedural.h"
#include "geo/ref_mesh.h"
#include "geo/retopo_mesh.h"
#include "geo/subdiv.h"
#include "render/camera.h"
#include "render/dx11_renderer.h"
#include "tools/tool_system.h"

#include <windows.h>
#include <string>
#include <vector>

namespace tf {

struct CachedLayerSubdiv {
    uint64_t layerId = 0;
    uint64_t meshRevision = 0;
    uint64_t settingsHash = 0;
    SubdivOutput output;
};

class TopoForgeApp {
public:
    bool init(HWND hwnd, int width, int height);
    void shutdown();
    void onResize(int width, int height);
    void onFileDrop(const std::string& path);

    void tickAndRender();

private:
    void applyImGuiTheme();
    void setWorkMode(WorkMode mode);
    void loadProceduralPreset(ProceduralPreset preset);
    void loadRefMeshFromFile(const std::string& path);
    void saveProject(bool saveAs);
    void openProject(const std::string& path);
    void updateWindowTitle();
    void exportRetopoObj(bool onlyActiveLayer, bool exportSubdivided);
    void spawnSampleMultiLayerDemo();

    void handleShortcuts();
    void handleViewportInput();
    void rebuildLayerSubdivCaches();
    void buildRetopoRenderBuffers(std::vector<SolidVertex>& outTris,
                                  std::vector<LineVertex>& outDepthLines,
                                  std::vector<LineVertex>& outOverlayLines);

    void drawTopMenuBar();
    void drawLeftToolDock();
    void drawRightInspectorDock();
    void drawBottomStatusBar();
    void drawViewport2DOverlay();

    uint64_t computeSubdivSettingsHash() const;

    HWND m_hwnd = nullptr;
    Dx11Renderer m_renderer;
    Camera m_camera;
    RefMesh m_refMesh;
    RetopoDocument m_doc;
    ToolSystem m_tools;

    RenderSettings m_renderSettings;
    DynamicSubdivSettings m_subdivSettings;

    std::vector<CachedLayerSubdiv> m_layerSubdivCache;

    // Input tracking
    enum class NavMode { None, Orbit, Pan, Zoom };
    NavMode m_navMode = NavMode::None;
    int m_navButton = -1; // 0 = LMB, 1 = RMB, 2 = MMB
    bool m_pendingRmbNav = false;
    NavMode m_pendingRmbNavMode = NavMode::None;
    Vec2f m_pendingRmbStart{0.0f, 0.0f};
    bool m_hasValidLastMouse = false;
    Vec2f m_lastMouse{0.0f, 0.0f};
    bool m_prevLmbDown = false;
    bool m_prevRmbDown = false;

    // Project / Reference source tracking
    std::string m_currentProjectPath;
    bool m_refFromFile = false;
    std::string m_refFilePath;
    ProceduralPreset m_refPreset = ProceduralPreset::MechHousing;

    // UI transient state
    float m_featureAngleSlider = 32.0f;
    float m_autoCreaseAngle = 35.0f;
    std::string m_toastMessage;
    double m_toastTimer = 0.0;
    int m_renamingLayerIdx = -1;
    char m_renameBuf[128] = {};

    // Aggregated SubD stats
    float m_lastMaxDeviation = 0.0f;
    float m_lastRmsDeviation = 0.0f;
    double m_lastSubdivMs = 0.0;
    double m_lastFrameTime = 0.0;
    float m_fpsSmoothed = 60.0f;
};

} // namespace tf
