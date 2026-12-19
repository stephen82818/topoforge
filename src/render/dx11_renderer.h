#pragma once

#include "core/math.h"
#include "geo/ref_mesh.h"
#include "geo/retopo_mesh.h"
#include "geo/subdiv.h"
#include "render/camera.h"

#include <d3d11.h>
#include <wrl/client.h>

#include <cstdint>
#include <vector>

namespace tf {

enum class RefShadingMode : int {
    StudioClay = 0,
    HardSurfaceCeramic = 1,
    ZebraStripes = 2
};

enum class RetopoShadingMode : int {
    LayerTint = 0,
    HardSurfaceCeramic = 1,
    GlossyStudio = 2,
    ZebraStripes = 3,
    StudioClay = 4
};

struct RenderSettings {
    RefShadingMode refShading = RefShadingMode::HardSurfaceCeramic;
    RetopoShadingMode retopoShading = RetopoShadingMode::LayerTint;
    bool showRefMesh = true;
    bool showRefWireframe = false;
    bool showFeatureEdges = true;
    bool showGrid = true;
    bool showRetopoOverlay = true;
    bool showControlCageInSubdiv = true; // Isoline control cage over Dynamic SubD
    bool showSubdivWireframe = true;     // Subdivided quad wireframe lines in Dynamic SubD
    bool cullBackfacePoints = true;      // Hide vertex dots occluded behind the reference/retopo geometry
    bool cleanPreview = false;           // [H] Hide all wireframes, dots & ridges for clean surface inspection
    bool showDeviationHeatmap = false;
    bool showSymmetryPlane = true;
    float refOpacity = 1.0f;
    float retopoOpacity = 0.78f;
    float retopoDepthBias = 0.0012f;
    float zebraFrequency = 18.0f;
    bool zebraVertical = false;          // Flip Zebra stripes horizontal <-> vertical
};

struct LineVertex {
    float x, y, z;
    float r, g, b, a;
};

struct SolidVertex {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b, a;
};

struct RenderStats {
    uint32_t refTotalChunks = 0;
    uint32_t refVisibleChunks = 0;
    uint32_t refDrawnTris = 0;
    uint32_t retopoDrawnTris = 0;
};

class Dx11Renderer {
public:
    bool init(HWND hwnd, int width, int height);
    void shutdown();
    void resize(int width, int height);

    ID3D11Device* device() const { return m_device.Get(); }
    ID3D11DeviceContext* context() const { return m_context.Get(); }
    int width() const { return m_width; }
    int height() const { return m_height; }

    // Upload massive reference mesh + detected hard-surface feature lines once on load/change
    void uploadRefMesh(const RefMesh& refMesh);
    void uploadFeatureLines(const RefMesh& refMesh);

    // Frame lifecycle
    void beginFrame(const Camera& camera, const RenderSettings& settings);
    void drawScene(const RefMesh& refMesh,
                   const Camera& camera,
                   const RenderSettings& settings,
                   const std::vector<SolidVertex>& retopoTris,
                   const std::vector<LineVertex>& overlayLines,
                   const std::vector<LineVertex>& depthLines);
    void endFrame(bool vsync = true);

    const RenderStats& stats() const { return m_stats; }

private:
    bool createRenderTargets(int width, int height);
    bool createShadersAndStates();
    void ensureDynamicBuffer(Microsoft::WRL::ComPtr<ID3D11Buffer>& buf, size_t& capBytes,
                             size_t neededBytes, UINT bindFlags);
    void drawGridAndAxes(const Camera& camera, const RenderSettings& settings);

    HWND m_hwnd = nullptr;
    int m_width = 1280;
    int m_height = 720;

    Microsoft::WRL::ComPtr<ID3D11Device> m_device;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> m_context;
    Microsoft::WRL::ComPtr<IDXGISwapChain> m_swapChain;
    Microsoft::WRL::ComPtr<ID3D11RenderTargetView> m_rtv;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilView> m_dsv;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> m_depthTex;

    // Constant buffer
    Microsoft::WRL::ComPtr<ID3D11Buffer> m_frameCB;

    // Shaders & Input Layouts
    Microsoft::WRL::ComPtr<ID3D11VertexShader> m_refVS;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> m_refPS;
    Microsoft::WRL::ComPtr<ID3D11InputLayout> m_refLayout;

    Microsoft::WRL::ComPtr<ID3D11VertexShader> m_solidVS;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> m_solidPS;
    Microsoft::WRL::ComPtr<ID3D11InputLayout> m_solidLayout;

    Microsoft::WRL::ComPtr<ID3D11VertexShader> m_lineVS;
    Microsoft::WRL::ComPtr<ID3D11PixelShader> m_linePS;
    Microsoft::WRL::ComPtr<ID3D11InputLayout> m_lineLayout;

    // Pipeline states
    Microsoft::WRL::ComPtr<ID3D11RasterizerState> m_rsSolid;
    Microsoft::WRL::ComPtr<ID3D11RasterizerState> m_rsSolidNoCull;
    Microsoft::WRL::ComPtr<ID3D11RasterizerState> m_rsWireframe;
    Microsoft::WRL::ComPtr<ID3D11RasterizerState> m_rsRetopoBias;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilState> m_dsDefault;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilState> m_dsEqual;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilState> m_dsReadOnly;
    Microsoft::WRL::ComPtr<ID3D11DepthStencilState> m_dsDisabled;
    Microsoft::WRL::ComPtr<ID3D11BlendState> m_bsAlpha;
    Microsoft::WRL::ComPtr<ID3D11BlendState> m_bsColorNone;

    // Massive Reference Mesh GPU Buffers (static immutable chunks)
    Microsoft::WRL::ComPtr<ID3D11Buffer> m_refVB;
    Microsoft::WRL::ComPtr<ID3D11Buffer> m_refIB;
    std::vector<MeshChunk> m_refChunks;

    // Feature edges static line buffer
    Microsoft::WRL::ComPtr<ID3D11Buffer> m_featureVB;
    uint32_t m_featureVertCount = 0;

    // Dynamic buffers for Retopo mesh + interactive previews
    Microsoft::WRL::ComPtr<ID3D11Buffer> m_retopoVB;
    size_t m_retopoVBCap = 0;
    Microsoft::WRL::ComPtr<ID3D11Buffer> m_lineVB;
    size_t m_lineVBCap = 0;

    RenderStats m_stats{};
};

} // namespace tf
