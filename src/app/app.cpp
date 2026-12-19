#include "app/app.h"
#include "core/file_dialog.h"
#include "core/project_io.h"
#include "geo/mesh_io.h"

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace tf {

namespace {

Vec3f heatmapColor(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    // Green (exact) -> Yellow (moderate) -> Red (high deviation)
    if (t < 0.5f) {
        float u = t * 2.0f;
        return lerp({0.14f, 0.85f, 0.36f}, {0.96f, 0.84f, 0.16f}, u);
    }
    float u = (t - 0.5f) * 2.0f;
    return lerp({0.96f, 0.84f, 0.16f}, {0.96f, 0.22f, 0.18f}, u);
}

std::string fileNameFromPath(const std::string& p) {
    auto pos = p.find_last_of("\\/");
    return pos == std::string::npos ? p : p.substr(pos + 1);
}

} // namespace

bool TopoForgeApp::init(HWND hwnd, int width, int height) {
    m_hwnd = hwnd;
    if (!m_renderer.init(hwnd, width, height)) return false;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr; // keep clean portable layout

    applyImGuiTheme();
    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(m_renderer.device(), m_renderer.context());

    loadProceduralPreset(ProceduralPreset::MechHousing);
    return true;
}

void TopoForgeApp::shutdown() {
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    m_renderer.shutdown();
}

void TopoForgeApp::onResize(int width, int height) {
    m_renderer.resize(width, height);
}

void TopoForgeApp::onFileDrop(const std::string& path) {
    auto dotPos = path.find_last_of('.');
    if (dotPos != std::string::npos) {
        std::string ext = path.substr(dotPos);
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext == ".tfg") {
            openProject(path);
            return;
        }
    }
    loadRefMeshFromFile(path);
}

void TopoForgeApp::updateWindowTitle() {
    std::string title = "TopoForge — Hard-Surface Retopology";
    if (!m_currentProjectPath.empty()) {
        title += " [" + fileNameFromPath(m_currentProjectPath) + "]";
    }
    int sz = MultiByteToWideChar(CP_UTF8, 0, title.c_str(), static_cast<int>(title.size()), nullptr, 0);
    std::wstring wt(sz, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, title.c_str(), static_cast<int>(title.size()), wt.data(), sz);
    SetWindowTextW(m_hwnd, wt.c_str());
}

void TopoForgeApp::saveProject(bool saveAs) {
    std::string targetPath = m_currentProjectPath;
    if (saveAs || targetPath.empty()) {
        std::string defName = m_currentProjectPath.empty() ? "retopo_project.tfg" : fileNameFromPath(m_currentProjectPath);
        targetPath = saveProjectFileDialog(m_hwnd, defName);
        if (targetPath.empty()) return;
    }

    ProjectState state{};
    state.refFromFile = m_refFromFile;
    state.refFilePath = m_refFilePath;
    state.refPreset = static_cast<int>(m_refPreset);
    state.featureAngleDeg = m_featureAngleSlider;
    state.camera = m_camera;
    state.subdiv = m_subdivSettings;
    state.refShadingMode = static_cast<int>(m_renderSettings.refShading);
    state.refOpacity = m_renderSettings.refOpacity;
    state.retopoOpacity = m_renderSettings.retopoOpacity;
    state.showFeatureEdges = m_renderSettings.showFeatureEdges;
    state.showControlCageInSubdiv = m_renderSettings.showControlCageInSubdiv;
    state.showDeviationHeatmap = m_renderSettings.showDeviationHeatmap;

    std::string err;
    if (saveProjectFile(targetPath, state, m_doc, err)) {
        m_currentProjectPath = targetPath;
        updateWindowTitle();
        m_toastMessage = "Saved project: " + fileNameFromPath(targetPath);
        m_toastTimer = 3.5;
    } else {
        m_toastMessage = "Project save failed: " + err;
        m_toastTimer = 5.0;
    }
}

void TopoForgeApp::openProject(const std::string& path) {
    if (path.empty()) return;
    ProjectState state{};
    RetopoDocument loadedDoc;
    std::string err;
    if (!loadProjectFile(path, state, loadedDoc, err)) {
        m_toastMessage = "Open project failed: " + err;
        m_toastTimer = 5.0;
        return;
    }

    // Restore reference mesh first
    bool refLoaded = false;
    if (state.refFromFile && !state.refFilePath.empty()) {
        RawTriMesh raw = loadReferenceMeshFile(state.refFilePath);
        if (raw.ok()) {
            m_refMesh.setMesh(std::move(raw.positions), std::move(raw.indices), fileNameFromPath(state.refFilePath));
            m_refFromFile = true;
            m_refFilePath = state.refFilePath;
            refLoaded = true;
        }
    }
    if (!refLoaded) {
        int pIdx = std::clamp(state.refPreset, 0, 2);
        m_refPreset = static_cast<ProceduralPreset>(pIdx);
        RawTriMesh raw = generateProceduralMesh(m_refPreset);
        std::string label = (m_refPreset == ProceduralPreset::PrecisionTurbine) ? "Precision_Turbine_260K"
                          : (m_refPreset == ProceduralPreset::MassiveStressTest) ? "Massive_Armor_1.0M"
                                                                                 : "Mech_Housing_130K";
        m_refMesh.setMesh(std::move(raw.positions), std::move(raw.indices), label);
        m_refFromFile = false;
        m_refFilePath.clear();
    }

    m_featureAngleSlider = state.featureAngleDeg;
    m_refMesh.rebuildFeatureEdges(m_featureAngleSlider);
    m_renderer.uploadRefMesh(m_refMesh);

    m_doc = std::move(loadedDoc);
    m_camera = state.camera;
    if (!std::isfinite(m_camera.yaw) || std::abs(m_camera.yaw) > 1e6f) m_camera.yaw = 0.65f;
    else m_camera.yaw = std::remainder(m_camera.yaw, 2.0f * PI_F);
    if (!std::isfinite(m_camera.pitch)) m_camera.pitch = 0.42f;
    m_camera.pitch = std::clamp(m_camera.pitch, -PI_F * 0.495f, PI_F * 0.495f);
    m_subdivSettings = state.subdiv;
    m_renderSettings.refShading = static_cast<RefShadingMode>(std::clamp(state.refShadingMode, 0, 2));
    m_renderSettings.refOpacity = std::clamp(state.refOpacity, 0.05f, 1.0f);
    m_renderSettings.retopoOpacity = std::clamp(state.retopoOpacity, 0.1f, 1.0f);
    m_renderSettings.showFeatureEdges = state.showFeatureEdges;
    m_renderSettings.showControlCageInSubdiv = state.showControlCageInSubdiv;
    m_renderSettings.showDeviationHeatmap = state.showDeviationHeatmap;

    m_layerSubdivCache.clear();
    m_tools.cancelTransientState();
    m_tools.clearSelectedLoop();

    m_currentProjectPath = path;
    updateWindowTitle();
    m_toastMessage = "Opened project: " + fileNameFromPath(path) + " (" + std::to_string(m_doc.layerCount()) + " layer(s))";
    m_toastTimer = 4.0;
}

void TopoForgeApp::applyImGuiTheme() {
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding = 6.0f;
    s.FrameRounding = 4.0f;
    s.GrabRounding = 4.0f;
    s.PopupRounding = 5.0f;
    s.ScrollbarRounding = 4.0f;
    s.WindowPadding = ImVec2(10, 9);
    s.FramePadding = ImVec2(7, 4);
    s.ItemSpacing = ImVec2(7, 5);
    s.WindowBorderSize = 1.0f;
    s.FrameBorderSize = 0.0f;

    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg]         = ImVec4(0.11f, 0.12f, 0.145f, 0.94f);
    c[ImGuiCol_ChildBg]          = ImVec4(0.09f, 0.10f, 0.12f, 0.85f);
    c[ImGuiCol_PopupBg]          = ImVec4(0.12f, 0.13f, 0.16f, 0.96f);
    c[ImGuiCol_Border]           = ImVec4(0.24f, 0.27f, 0.33f, 0.65f);
    c[ImGuiCol_FrameBg]          = ImVec4(0.17f, 0.19f, 0.23f, 1.00f);
    c[ImGuiCol_FrameBgHovered]   = ImVec4(0.23f, 0.26f, 0.32f, 1.00f);
    c[ImGuiCol_FrameBgActive]    = ImVec4(0.28f, 0.32f, 0.39f, 1.00f);
    c[ImGuiCol_TitleBg]          = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    c[ImGuiCol_TitleBgActive]    = ImVec4(0.12f, 0.14f, 0.18f, 1.00f);
    c[ImGuiCol_MenuBarBg]        = ImVec4(0.09f, 0.10f, 0.125f, 1.00f);
    c[ImGuiCol_Button]           = ImVec4(0.19f, 0.22f, 0.27f, 1.00f);
    c[ImGuiCol_ButtonHovered]    = ImVec4(0.25f, 0.30f, 0.37f, 1.00f);
    c[ImGuiCol_ButtonActive]     = ImVec4(0.16f, 0.56f, 0.82f, 1.00f);
    c[ImGuiCol_Header]           = ImVec4(0.18f, 0.34f, 0.48f, 0.80f);
    c[ImGuiCol_HeaderHovered]    = ImVec4(0.22f, 0.44f, 0.62f, 0.90f);
    c[ImGuiCol_HeaderActive]     = ImVec4(0.20f, 0.52f, 0.76f, 1.00f);
    c[ImGuiCol_CheckMark]        = ImVec4(0.26f, 0.82f, 0.98f, 1.00f);
    c[ImGuiCol_SliderGrab]       = ImVec4(0.24f, 0.72f, 0.94f, 1.00f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.34f, 0.84f, 1.00f, 1.00f);
    c[ImGuiCol_Separator]        = ImVec4(0.24f, 0.27f, 0.32f, 0.70f);
    c[ImGuiCol_Text]             = ImVec4(0.92f, 0.94f, 0.97f, 1.00f);
    c[ImGuiCol_TextDisabled]     = ImVec4(0.54f, 0.58f, 0.65f, 1.00f);
}

void TopoForgeApp::setWorkMode(WorkMode mode) {
    if (m_tools.settings.workMode == mode) return;
    m_tools.settings.workMode = mode;
    m_tools.cancelTransientState();

    if (mode == WorkMode::PolyModel) {
        m_renderSettings.showRefMesh = false;
        if (m_tools.settings.activeTool == RetopoTool::PolyStrip) {
            m_tools.settings.activeTool = RetopoTool::Select;
        }
        m_toastMessage = "POLYMODEL MODE — Reference hidden, freeform 3D modeling & gizmo active ([M] to return)";
        m_toastTimer = 3.5;
    } else {
        m_renderSettings.showRefMesh = true;
        m_toastMessage = "RETOPO MODE — Reference visible & surface snapping active";
        m_toastTimer = 2.8;
    }
}

void TopoForgeApp::loadProceduralPreset(ProceduralPreset preset) {
    RawTriMesh raw = generateProceduralMesh(preset);
    std::string label = "Mech_Housing_130K";
    if (preset == ProceduralPreset::PrecisionTurbine) label = "Precision_Turbine_260K";
    else if (preset == ProceduralPreset::MassiveStressTest) label = "Massive_Armor_1.0M";

    m_refMesh.setMesh(std::move(raw.positions), std::move(raw.indices), label);
    m_refFromFile = false;
    m_refFilePath.clear();
    m_refPreset = preset;
    m_featureAngleSlider = m_refMesh.featureAngleThresholdDeg();
    m_renderer.uploadRefMesh(m_refMesh);
    m_camera.frameBounds(m_refMesh.bounds());
    m_layerSubdivCache.clear();
    m_tools.calibrateToRefMesh(m_refMesh);
    m_tools.cancelTransientState();
    m_tools.clearSelectedLoop();

    char buf[196];
    std::snprintf(buf, sizeof(buf), "Loaded %s (%u tris, BVH %.1f ms, %zu sharp ridges)",
                  label.c_str(), m_refMesh.triangleCount(), m_refMesh.bvhBuildMs(), m_refMesh.featureEdges().size());
    m_toastMessage = buf;
    m_toastTimer = 4.0;
}

void TopoForgeApp::loadRefMeshFromFile(const std::string& path) {
    if (path.empty()) return;
    RawTriMesh raw = loadReferenceMeshFile(path);
    if (!raw.ok()) {
        m_toastMessage = "Load failed: " + raw.error;
        m_toastTimer = 5.0;
        return;
    }
    m_refMesh.setMesh(std::move(raw.positions), std::move(raw.indices), fileNameFromPath(path));
    m_refFromFile = true;
    m_refFilePath = path;
    m_featureAngleSlider = m_refMesh.featureAngleThresholdDeg();
    m_renderer.uploadRefMesh(m_refMesh);
    m_camera.frameBounds(m_refMesh.bounds());
    m_layerSubdivCache.clear();
    m_tools.calibrateToRefMesh(m_refMesh);
    m_tools.cancelTransientState();
    m_tools.clearSelectedLoop();

    char buf[196];
    std::snprintf(buf, sizeof(buf), "Loaded %s (%u tris, BVH %.1f ms)",
                  m_refMesh.name().c_str(), m_refMesh.triangleCount(), m_refMesh.bvhBuildMs());
    m_toastMessage = buf;
    m_toastTimer = 4.0;
}

void TopoForgeApp::exportRetopoObj(bool onlyActiveLayer, bool exportSubdivided) {
    std::string defaultName = exportSubdivided ? "retopo_subdiv.obj" : "retopo_cage.obj";
    std::string path = saveObjFileDialog(m_hwnd, defaultName);
    if (path.empty()) return;

    std::vector<ExportLayerMesh> payload;
    if (!exportSubdivided) {
        payload = m_doc.gatherExportLayers(onlyActiveLayer);
    } else {
        DynamicSubdivSettings expSet = m_subdivSettings;
        expSet.enabled = true;
        expSet.computeDeviation = false;
        for (int i = 0; i < m_doc.layerCount(); ++i) {
            if (onlyActiveLayer && i != m_doc.activeLayerIndex()) continue;
            if (!onlyActiveLayer && !m_doc.isLayerEffectivelyVisible(i)) continue;
            auto sub = evaluateDynamicSubdiv(m_doc.layers()[i].mesh, expSet, &m_refMesh);
            if (sub.positions.empty()) continue;
            ExportLayerMesh em;
            em.name = m_doc.layers()[i].name + "_SubD" + std::to_string(expSet.levels);
            em.positions = std::move(sub.positions);
            for (const auto& q : sub.quads) em.faces.push_back({q[0], q[1], q[2], q[3]});
            if (!em.faces.empty()) payload.push_back(std::move(em));
        }
    }

    if (payload.empty()) {
        m_toastMessage = "Nothing to export — visible layers have no faces yet.";
        m_toastTimer = 3.5;
        return;
    }

    std::string err;
    if (exportLayersToObj(path, payload, err)) {
        m_toastMessage = "Exported " + std::to_string(payload.size()) + " layer(s) to " + fileNameFromPath(path);
        m_toastTimer = 4.0;
    } else {
        m_toastMessage = "Export failed: " + err;
        m_toastTimer = 5.0;
    }
}

void TopoForgeApp::spawnSampleMultiLayerDemo() {
    m_doc.reset();

    // Layer 0: Main_Chassis top deck quad patch snapped onto high-poly reference mesh with hard-surface creases!
    auto& chassis = m_doc.activeLayer();
    chassis.name = "Top_Panel_Deck";
    auto snap = [&](const Vec3f& p) -> Vec3f {
        auto h = m_refMesh.closestPoint(p);
        return h.valid ? h.point : p;
    };

    // Build a clean 4x3 quad patch over the right armor panel with crisp outer creases
    constexpr int nx = 3, nz = 2;
    uint32_t grid[nz + 1][nx + 1];
    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nx; ++i) {
            float x = 0.78f + (0.54f * static_cast<float>(i) / nx);
            float z = -0.68f + (1.36f * static_cast<float>(j) / nz);
            grid[j][i] = chassis.mesh.addVertex(snap({x, 1.35f, z}));
        }
    }
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nx; ++i) {
            chassis.mesh.addFace({grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]}, &m_refMesh);
        }
    }
    // Add crisp hard-surface crease along perimeter so Dynamic SubD stays razor sharp!
    for (int i = 0; i < nx; ++i) {
        chassis.mesh.setEdgeCrease(grid[0][i], grid[0][i + 1], 10.0f);
        chassis.mesh.setEdgeCrease(grid[nz][i], grid[nz][i + 1], 10.0f);
    }
    for (int j = 0; j < nz; ++j) {
        chassis.mesh.setEdgeCrease(grid[j][0], grid[j + 1][0], 10.0f);
        chassis.mesh.setEdgeCrease(grid[j][nx], grid[j + 1][nx], 10.0f);
    }

    // Layer 1: Separate isolated layer for the central Turret Ring!
    m_doc.addLayer("Center_Turret_Ring");
    auto& turret = m_doc.activeLayer();
    constexpr int segs = 12;
    std::vector<uint32_t> innerRing(segs), outerRing(segs);
    for (int s = 0; s < segs; ++s) {
        float ang = (static_cast<float>(s) / segs) * 2.0f * PI_F;
        float ca = std::cos(ang), sa = std::sin(ang);
        innerRing[s] = turret.mesh.addVertex(snap({0.33f * ca, 1.40f, 0.33f * sa}));
        outerRing[s] = turret.mesh.addVertex(snap({0.56f * ca, 1.40f, 0.56f * sa}));
    }
    for (int s = 0; s < segs; ++s) {
        int next = (s + 1) % segs;
        turret.mesh.addFace({innerRing[s], outerRing[s], outerRing[next], innerRing[next]}, &m_refMesh);
        turret.mesh.setEdgeCrease(innerRing[s], innerRing[next], 3.0f);
        turret.mesh.setEdgeCrease(outerRing[s], outerRing[next], 2.0f);
    }

    m_subdivSettings.enabled = true;
    m_subdivSettings.levels = 2;
    m_renderSettings.showControlCageInSubdiv = true;
    m_toastMessage = "Spawned 2 isolated demo layers — press Tab to toggle Dynamic SubD!";
    m_toastTimer = 4.5;
}

uint64_t TopoForgeApp::computeSubdivSettingsHash() const {
    uint64_t h = m_subdivSettings.enabled ? 1ull : 0ull;
    h = (h << 1) | (m_tools.settings.workMode == WorkMode::PolyModel ? 1ull : 0ull);
    h = (h << 4) | static_cast<uint64_t>(m_subdivSettings.levels & 0xF);
    h = (h << 1) | (m_subdivSettings.shrinkwrapPreview ? 1ull : 0ull);
    h = (h << 1) | (m_subdivSettings.computeDeviation ? 1ull : 0ull);
    uint32_t scaleBits = 0;
    std::memcpy(&scaleBits, &m_subdivSettings.deviationMaxScale, sizeof(scaleBits));
    h ^= static_cast<uint64_t>(scaleBits) << 16;
    return h;
}

void TopoForgeApp::rebuildLayerSubdivCaches() {
    m_subdivSettings.computeDeviation = m_renderSettings.showDeviationHeatmap;
    uint64_t setHash = computeSubdivSettingsHash();

    if (m_layerSubdivCache.size() != static_cast<size_t>(m_doc.layerCount())) {
        m_layerSubdivCache.resize(m_doc.layerCount());
    }

    float worstMax = 0.0f;
    float sumRms = 0.0f;
    int rmsCount = 0;
    double totalMs = 0.0;

    for (int i = 0; i < m_doc.layerCount(); ++i) {
        if (!m_doc.isLayerEffectivelyVisible(i)) continue;
        const auto& layer = m_doc.layers()[i];
        auto& cache = m_layerSubdivCache[i];
        if (cache.layerId != layer.id || cache.meshRevision != layer.mesh.revision() || cache.settingsHash != setHash) {
            const RefMesh* subdivRef = (m_tools.settings.workMode == WorkMode::PolyModel) ? nullptr : &m_refMesh;
            cache.output = evaluateDynamicSubdiv(layer.mesh, m_subdivSettings, subdivRef);
            cache.layerId = layer.id;
            cache.meshRevision = layer.mesh.revision();
            cache.settingsHash = setHash;
        }
        worstMax = std::max(worstMax, cache.output.maxDeviation);
        if (!cache.output.positions.empty()) {
            sumRms += cache.output.rmsDeviation;
            rmsCount++;
            totalMs += cache.output.evalMs;
        }
    }

    m_lastMaxDeviation = worstMax;
    m_lastRmsDeviation = rmsCount > 0 ? (sumRms / rmsCount) : 0.0f;
    m_lastSubdivMs = totalMs;
}

void TopoForgeApp::buildRetopoRenderBuffers(std::vector<SolidVertex>& outTris,
                                            std::vector<LineVertex>& outDepthLines,
                                            std::vector<LineVertex>& outOverlayLines) {
    outTris.clear();
    outDepthLines.clear();
    outOverlayLines.clear();

    for (int li = 0; li < m_doc.layerCount(); ++li) {
        if (!m_doc.isLayerEffectivelyVisible(li)) continue;

        const auto& layer = m_doc.layers()[li];
        const bool isActive = (li == m_doc.activeLayerIndex());
        const auto& sub = m_layerSubdivCache[li].output;

        // 1. Solid shaded mesh (either Dynamic SubD preview OR raw control cage)
        float alpha = isActive ? m_renderSettings.retopoOpacity : (m_renderSettings.retopoOpacity * 0.58f);
        Vec4f tint = layer.color;
        if (!isActive) {
            // Subtle dim for inactive/locked sections so active section pops clearly
            tint.x *= 0.72f; tint.y *= 0.72f; tint.z *= 0.72f;
        }

        if (!sub.triIndices.empty()) {
            outTris.reserve(outTris.size() + sub.triIndices.size());
            for (uint32_t idx : sub.triIndices) {
                const Vec3f& p = sub.positions[idx];
                const Vec3f& n = sub.normals[idx];
                Vec3f c{tint.x, tint.y, tint.z};
                if (m_renderSettings.showDeviationHeatmap && idx < sub.deviation.size()) {
                    c = heatmapColor(sub.deviation[idx]);
                }
                outTris.push_back({p.x, p.y, p.z, n.x, n.y, n.z, c.x, c.y, c.z, alpha});
            }
        }

        // 2. SubD refined quad lines (toggleable via Show SubD Wireframe / Clean Preview [H])
        if (!m_renderSettings.cleanPreview && m_subdivSettings.enabled &&
            m_renderSettings.showSubdivWireframe && !sub.quads.empty() && isActive) {
            for (const auto& q : sub.quads) {
                for (int k = 0; k < 4; ++k) {
                    const Vec3f& a = sub.positions[q[k]];
                    const Vec3f& b = sub.positions[q[(k + 1) % 4]];
                    outDepthLines.push_back({a.x, a.y, a.z, 0.08f, 0.12f, 0.16f, 0.22f});
                    outDepthLines.push_back({b.x, b.y, b.z, 0.08f, 0.12f, 0.16f, 0.22f});
                }
            }
        }

        // 3. Control Cage Wireframe & Hard-Surface Crease Highlighting
        if (!m_renderSettings.cleanPreview && (!m_subdivSettings.enabled || m_renderSettings.showControlCageInSubdiv)) {
            auto edges = layer.mesh.getAllUniqueEdges();
            for (const EdgeKey& ek : edges) {
                const Vec3f& a = layer.mesh.vertices()[ek.a].pos;
                const Vec3f& b = layer.mesh.vertices()[ek.b].pos;
                float crease = layer.mesh.getEdgeCrease(ek.a, ek.b);
                bool isBound = layer.mesh.isBoundaryEdge(ek.a, ek.b);

                Vec4f col;
                if (crease > 0.01f) {
                    // Crisp Magenta-Orange hard-surface crease edge!
                    float t = std::clamp(crease / 5.0f, 0.25f, 1.0f);
                    col = {1.0f, 0.25f + 0.35f * (1.0f - t), 0.78f * t, isActive ? 1.0f : 0.65f};
                } else if (isBound && isActive) {
                    col = {std::min(1.0f, tint.x + 0.28f), std::min(1.0f, tint.y + 0.28f), std::min(1.0f, tint.z + 0.28f), 0.96f};
                } else {
                    col = {0.92f * tint.x + 0.08f, 0.92f * tint.y + 0.08f, 0.92f * tint.z + 0.08f, isActive ? 0.85f : 0.40f};
                }
                outDepthLines.push_back({a.x, a.y, a.z, col.x, col.y, col.z, col.w});
                outDepthLines.push_back({b.x, b.y, b.z, col.x, col.y, col.z, col.w});
            }
        }
    }

    // 4. Interactive Tool Previews (Candidate quad, Edge Loop ring, Strip, Extend, Bridge, Knife)
    m_tools.buildPreviewGeometry(m_camera, m_doc, outTris, outOverlayLines);
}

void TopoForgeApp::handleShortcuts() {
    ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput) return;

    // Tab: Instant Non-Destructive Dynamic SubD Toggle!
    if (ImGui::IsKeyPressed(ImGuiKey_Tab, false)) {
        m_subdivSettings.enabled = !m_subdivSettings.enabled;
        m_toastMessage = m_subdivSettings.enabled
            ? ("Dynamic SubD Preview ON (Level " + std::to_string(m_subdivSettings.levels) + " — non-baked)")
            : "Dynamic SubD Preview OFF (Control Cage)";
        m_toastTimer = 2.2;
    }

    // 1..4: Quick Dynamic SubD level select
    if (!io.KeyCtrl && !io.KeyAlt) {
        if (ImGui::IsKeyPressed(ImGuiKey_1, false)) { m_subdivSettings.enabled = true; m_subdivSettings.levels = 1; }
        if (ImGui::IsKeyPressed(ImGuiKey_2, false)) { m_subdivSettings.enabled = true; m_subdivSettings.levels = 2; }
        if (ImGui::IsKeyPressed(ImGuiKey_3, false)) { m_subdivSettings.enabled = true; m_subdivSettings.levels = 3; }
        if (ImGui::IsKeyPressed(ImGuiKey_4, false)) { m_subdivSettings.enabled = true; m_subdivSettings.levels = 4; }
        if (ImGui::IsKeyPressed(ImGuiKey_5, false)) { m_camera.orthographic = !m_camera.orthographic; }
    }

    // Undo / Redo / Project & File shortcuts
    if (io.KeyCtrl) {
        if (ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
            if (io.KeyShift) m_doc.redo();
            else m_doc.undo();
            m_tools.cancelTransientState();
            m_tools.clearSelectedLoop();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Y, false)) {
            m_doc.redo();
            m_tools.cancelTransientState();
            m_tools.clearSelectedLoop();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_O, false)) {
            if (io.KeyShift) {
                std::string p = openProjectFileDialog(m_hwnd);
                if (!p.empty()) openProject(p);
            } else {
                std::string p = openMeshFileDialog(m_hwnd);
                if (!p.empty()) loadRefMeshFromFile(p);
            }
        }
        if (ImGui::IsKeyPressed(ImGuiKey_S, false)) {
            saveProject(io.KeyShift);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_E, false)) {
            exportRetopoObj(false, false);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_A, false) && m_doc.canEditActiveLayer()) {
            m_doc.activeLayer().mesh.selectAll();
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Backspace, false) && m_doc.canEditActiveLayer()) {
            // Ctrl+Backspace: Dissolve selected edge loop OR hovered edge loop cleanly (no hole!)
            auto& mesh = m_doc.activeLayer().mesh;
            EdgeLoopChain target = m_tools.selectedLoop();
            if (target.empty() && m_tools.cursorSnap().hasHoveredEdge) {
                const auto& ek = m_tools.cursorSnap().hoveredEdge;
                target = mesh.findEdgeLoopChain(ek.a, ek.b);
            }
            if (!target.empty() && !target.isBorder) {
                m_doc.pushUndo("Dissolve Edge Loop");
                if (mesh.dissolveEdgeLoop(target)) {
                    m_tools.clearSelectedLoop();
                    m_toastMessage = "Dissolved edge loop (" + std::to_string(target.edges.size()) + " edges)";
                    m_toastTimer = 2.2;
                }
            }
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Delete, false) && m_doc.canEditActiveLayer()) {
            // Ctrl+Shift+Delete (or Ctrl+Delete): Delete selected polys or hovered poly cleanly!
            auto& mesh = m_doc.activeLayer().mesh;
            auto selFaces = mesh.selectedFaces();
            if (!selFaces.empty()) {
                m_doc.pushUndo("Delete Selected Polys");
                for (uint32_t fi : selFaces) mesh.deleteFace(fi, true);
                m_tools.clearSelectedLoop();
                m_toastMessage = "Deleted " + std::to_string(selFaces.size()) + " poly(s)";
                m_toastTimer = 2.0;
            } else if (m_tools.cursorSnap().hoveredFace != UINT32_MAX) {
                m_doc.pushUndo("Delete Poly");
                mesh.deleteFace(m_tools.cursorSnap().hoveredFace, true);
                m_tools.clearSelectedLoop();
                m_toastMessage = "Deleted poly";
                m_toastTimer = 2.0;
            }
        }
        return;
    }

    // Tool hotkeys
    if (ImGui::IsKeyPressed(ImGuiKey_Q, false)) { m_tools.settings.activeTool = RetopoTool::QuadDraw; m_tools.cancelTransientState(); }
    if (ImGui::IsKeyPressed(ImGuiKey_W, false)) { m_tools.settings.activeTool = RetopoTool::PolyStrip; m_tools.cancelTransientState(); }
    if (ImGui::IsKeyPressed(ImGuiKey_E, false)) { m_tools.settings.activeTool = RetopoTool::EdgeExtend; m_tools.cancelTransientState(); }
    if (ImGui::IsKeyPressed(ImGuiKey_B, false)) { m_tools.settings.activeTool = RetopoTool::Bridge; m_tools.cancelTransientState(); }
    if (ImGui::IsKeyPressed(ImGuiKey_C, false)) { m_tools.settings.activeTool = RetopoTool::Crease; m_tools.cancelTransientState(); }
    if (ImGui::IsKeyPressed(ImGuiKey_K, false)) { m_tools.settings.activeTool = RetopoTool::Knife; m_tools.cancelTransientState(); }
    if (ImGui::IsKeyPressed(ImGuiKey_S, false)) { m_tools.settings.activeTool = RetopoTool::Select; m_tools.cancelTransientState(); }

    // L: Select Edge Loop / Border Loop under cursor; Shift+L: Select Connected Shell (island)
    if (ImGui::IsKeyPressed(ImGuiKey_L, false)) {
        if (io.KeyShift) {
            auto& mesh = m_doc.activeLayer().mesh;
            // Seed from hovered face/vert if nothing selected yet
            if (mesh.selectedVertices().empty() && mesh.selectedFaces().empty()) {
                if (m_tools.cursorSnap().hoveredFace != UINT32_MAX) {
                    mesh.faces()[m_tools.cursorSnap().hoveredFace].selected = true;
                } else if (m_tools.cursorSnap().hoveredVertex != UINT32_MAX) {
                    mesh.vertices()[m_tools.cursorSnap().hoveredVertex].selected = true;
                }
            }
            if (mesh.selectConnectedShell()) {
                m_toastMessage = "Selected connected shell (" + std::to_string(mesh.selectedFaces().size()) + " faces)";
                m_toastTimer = 2.5;
            }
        } else if (m_tools.selectHoveredLoop(m_doc)) {
            const auto& lp = m_tools.selectedLoop();
            m_toastMessage = std::string("Selected ") + (lp.isBorder ? "Border Loop (" : "Edge Loop (")
                           + std::to_string(lp.edges.size()) + " edges)";
            m_toastTimer = 2.5;
        }
    }

    // [ / ] live sizing for PolyStrip width OR Move Brush radius
    if (m_tools.settings.activeTool == RetopoTool::PolyStrip) {
        float minW = std::max(m_refMesh.boundingRadius() * 0.005f, 1e-4f);
        float maxW = std::max(m_refMesh.boundingRadius() * 0.6f, 0.2f);
        if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket, true)) {
            m_tools.settings.polyStripWidth = std::clamp(m_tools.settings.polyStripWidth * 0.88f, minW, maxW);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_RightBracket, true)) {
            m_tools.settings.polyStripWidth = std::clamp(m_tools.settings.polyStripWidth * 1.14f, minW, maxW);
        }
    } else if (m_tools.settings.activeTool == RetopoTool::MoveBrush) {
        if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket, true)) {
            m_tools.settings.moveBrushRadiusPx = std::clamp(m_tools.settings.moveBrushRadiusPx * 0.88f, 14.0f, 320.0f);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_RightBracket, true)) {
            m_tools.settings.moveBrushRadiusPx = std::clamp(m_tools.settings.moveBrushRadiusPx * 1.14f, 14.0f, 320.0f);
        }
    }

    if (ImGui::IsKeyPressed(ImGuiKey_G, false)) {
        m_tools.settings.activeTool = RetopoTool::MoveBrush;
        m_tools.cancelTransientState();
    }
    if (ImGui::IsKeyPressed(ImGuiKey_M, false)) {
        setWorkMode(m_tools.settings.workMode == WorkMode::Retopo ? WorkMode::PolyModel : WorkMode::Retopo);
    }
    if (m_tools.settings.workMode == WorkMode::PolyModel && m_doc.canEditActiveLayer()) {
        if (ImGui::IsKeyPressed(ImGuiKey_I, false)) {
            auto sf = m_doc.activeLayer().mesh.selectedFaces();
            if (!sf.empty()) {
                m_doc.pushUndo("Inset Faces");
                m_doc.activeLayer().mesh.insetFaces(sf, m_tools.settings.insetFraction);
                m_toastMessage = "Inset " + std::to_string(sf.size()) + " face(s)";
                m_toastTimer = 2.0;
            }
        }
        if (io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_E, false)) {
            auto sf = m_doc.activeLayer().mesh.selectedFaces();
            if (!sf.empty()) {
                m_doc.pushUndo("Extrude Faces");
                m_doc.activeLayer().mesh.extrudeFaces(sf, m_tools.settings.extrudeDistance);
                m_toastMessage = "Extruded " + std::to_string(sf.size()) + " face(s)";
                m_toastTimer = 2.0;
            }
        }
    }
    if (ImGui::IsKeyPressed(ImGuiKey_H, false)) {
        m_renderSettings.cleanPreview = !m_renderSettings.cleanPreview;
        m_toastMessage = m_renderSettings.cleanPreview ? "Clean Shaded Preview ON (wireframes hidden)" : "Clean Shaded Preview OFF";
        m_toastTimer = 2.0;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_X, false)) {
        m_doc.symmetryX = !m_doc.symmetryX;
        m_toastMessage = m_doc.symmetryX ? "X-Symmetry ON" : "X-Symmetry OFF";
        m_toastTimer = 2.0;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_F, false)) {
        if (m_tools.settings.workMode == WorkMode::PolyModel && m_doc.activeLayer().mesh.aliveVertexCount() > 0) {
            AABBf b;
            for (const auto& v : m_doc.activeLayer().mesh.vertices()) {
                if (v.alive) b.expand(v.pos);
            }
            if (b.valid()) m_camera.frameBounds(b);
            else m_camera.frameBounds(m_refMesh.bounds());
        } else {
            m_camera.frameBounds(m_refMesh.bounds());
        }
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        m_tools.cancelTransientState();
        m_tools.clearSelectedLoop();
        m_doc.activeLayer().mesh.pendingDots.clear();
        m_doc.activeLayer().mesh.clearSelection();
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Backspace, false) && m_doc.canEditActiveLayer()) {
        auto& mesh = m_doc.activeLayer().mesh;
        if (io.KeyShift) {
            // Shift+Backspace: Delete entire quad ring crossing hovered edge (or selected loop's first edge)
            EdgeKey ek{UINT32_MAX, UINT32_MAX};
            bool hasEdge = false;
            if (m_tools.cursorSnap().hasHoveredEdge) {
                ek = m_tools.cursorSnap().hoveredEdge;
                hasEdge = true;
            } else if (!m_tools.selectedLoop().empty()) {
                ek = m_tools.selectedLoop().edges.front();
                hasEdge = true;
            }
            if (hasEdge) {
                m_doc.pushUndo("Delete Quad Ring");
                if (mesh.deleteQuadRing(ek.a, ek.b)) {
                    m_tools.clearSelectedLoop();
                    m_toastMessage = "Deleted quad ring";
                    m_toastTimer = 2.2;
                }
            }
        } else {
            // Backspace: Dissolve selected edge loop (or hovered interior edge loop) cleanly without holes
            EdgeLoopChain target = m_tools.selectedLoop();
            if (target.empty() && m_tools.cursorSnap().hasHoveredEdge) {
                const auto& ek = m_tools.cursorSnap().hoveredEdge;
                target = mesh.findEdgeLoopChain(ek.a, ek.b);
            }
            if (!target.empty() && !target.isBorder) {
                m_doc.pushUndo("Dissolve Edge Loop");
                if (mesh.dissolveEdgeLoop(target)) {
                    m_tools.clearSelectedLoop();
                    m_toastMessage = "Dissolved edge loop (" + std::to_string(target.edges.size()) + " edges)";
                    m_toastTimer = 2.2;
                }
            }
        }
    }
    if (ImGui::IsKeyPressed(ImGuiKey_Delete, false) && m_doc.canEditActiveLayer()) {
        auto& mesh = m_doc.activeLayer().mesh;
        auto selFaces = mesh.selectedFaces();
        if (!selFaces.empty()) {
            m_doc.pushUndo("Delete Selected Polys");
            for (uint32_t fi : selFaces) mesh.deleteFace(fi, true);
            m_tools.clearSelectedLoop();
            m_toastMessage = "Deleted " + std::to_string(selFaces.size()) + " poly(s)";
            m_toastTimer = 2.0;
        } else {
            auto selVerts = mesh.selectedVertices();
            if (!selVerts.empty()) {
                m_doc.pushUndo("Delete Selected Vertices");
                for (uint32_t v : selVerts) mesh.deleteVertex(v);
                m_tools.clearSelectedLoop();
            } else if (m_tools.cursorSnap().hoveredFace != UINT32_MAX) {
                m_doc.pushUndo("Delete Poly");
                mesh.deleteFace(m_tools.cursorSnap().hoveredFace, true);
                m_tools.clearSelectedLoop();
                m_toastMessage = "Deleted poly";
                m_toastTimer = 2.0;
            }
        }
    }
}

void TopoForgeApp::handleViewportInput() {
    ImGuiIO& io = ImGui::GetIO();
    const float vpW = static_cast<float>(m_renderer.width());
    const float vpH = static_cast<float>(m_renderer.height());

    // Guard against ImGui's (-FLT_MAX, -FLT_MAX) invalid-mouse sentinel on focus loss / dialogs
    if (!ImGui::IsMousePosValid(&io.MousePos)) {
        m_hasValidLastMouse = false;
        m_navMode = NavMode::None;
        m_navButton = -1;
        m_pendingRmbNav = false;
        m_pendingRmbNavMode = NavMode::None;
        m_prevLmbDown = false;
        m_prevRmbDown = false;
        return;
    }

    Vec2f curMouse{io.MousePos.x, io.MousePos.y};
    Vec2f delta = m_hasValidLastMouse ? (curMouse - m_lastMouse) : Vec2f{0.0f, 0.0f};
    m_lastMouse = curMouse;
    m_hasValidLastMouse = true;

    bool navActive = (m_navMode != NavMode::None) || m_pendingRmbNav;
    bool uiBlocking = io.WantCaptureMouse && !navActive && !m_tools.isDragging();
    if (uiBlocking) {
        m_prevLmbDown = io.MouseDown[0];
        m_prevRmbDown = io.MouseDown[1];
        return;
    }

    // Wheel: Ctrl+Wheel in Quad Draw adjusts multi-loop cut count; Shift+Wheel in PolyStrip resizes width; normal zooms
    if (std::abs(io.MouseWheel) > 0.001f && !io.WantCaptureMouse) {
        if (io.KeyCtrl && m_tools.settings.activeTool == RetopoTool::QuadDraw) {
            int deltaCuts = io.MouseWheel > 0.0f ? 1 : -1;
            m_tools.settings.loopCutCount = std::clamp(m_tools.settings.loopCutCount + deltaCuts, 1, 8);
            m_toastMessage = "Edge Loop Cuts: " + std::to_string(m_tools.settings.loopCutCount);
            m_toastTimer = 1.6;
        } else if (io.KeyShift && m_tools.settings.activeTool == RetopoTool::PolyStrip) {
            float factor = std::pow(1.12f, io.MouseWheel);
            float minW = std::max(m_refMesh.boundingRadius() * 0.005f, 1e-4f);
            float maxW = std::max(m_refMesh.boundingRadius() * 0.6f, 0.2f);
            m_tools.settings.polyStripWidth = std::clamp(m_tools.settings.polyStripWidth * factor, minW, maxW);
        } else if (io.KeyShift && m_tools.settings.activeTool == RetopoTool::MoveBrush) {
            float factor = std::pow(1.12f, io.MouseWheel);
            m_tools.settings.moveBrushRadiusPx = std::clamp(m_tools.settings.moveBrushRadiusPx * factor, 14.0f, 320.0f);
        } else {
            m_camera.zoom(io.MouseWheel);
        }
    }

    // 1. Release active navigation cleanly when its owning mouse button goes up
    if (m_navMode != NavMode::None) {
        if (m_navButton < 0 || m_navButton > 2 || !io.MouseDown[m_navButton]) {
            if (m_navButton == 0) m_prevLmbDown = false;
            if (m_navButton == 1) m_prevRmbDown = false;
            m_navMode = NavMode::None;
            m_navButton = -1;
        }
    }

    // 2. Resolve pending open-space RMB click-vs-drag (drag >= 4px -> Orbit/Pan; short click -> cancel)
    bool synthRmbCancel = false;
    if (m_pendingRmbNav) {
        if (io.MouseDown[1]) {
            Vec2f dragVec = curMouse - m_pendingRmbStart;
            if (dragVec.length() >= 4.0f) {
                m_pendingRmbNav = false;
                m_navMode = m_pendingRmbNavMode;
                m_navButton = 1;
                delta = dragVec;
            } else {
                m_prevLmbDown = io.MouseDown[0];
                m_prevRmbDown = io.MouseDown[1];
                return;
            }
        } else {
            m_pendingRmbNav = false;
            m_pendingRmbNavMode = NavMode::None;
            synthRmbCancel = true;
        }
    }

    // 3. Start navigation: Maya (Alt+LMB/MMB/RMB), Blender (MMB / Shift+MMB), and open-space LMB/RMB
    if (m_navMode == NavMode::None && !m_pendingRmbNav) {
        if (io.KeyAlt && ImGui::IsMouseClicked(0)) {
            m_navMode = NavMode::Orbit;
            m_navButton = 0;
            delta = {0.0f, 0.0f};
        } else if ((io.KeyAlt || io.KeyShift) && ImGui::IsMouseClicked(2)) {
            m_navMode = NavMode::Pan;
            m_navButton = 2;
            delta = {0.0f, 0.0f};
        } else if (!io.KeyShift && !io.KeyAlt && ImGui::IsMouseClicked(2)) {
            m_navMode = NavMode::Orbit;
            m_navButton = 2;
            delta = {0.0f, 0.0f};
        } else if (io.KeyAlt && ImGui::IsMouseClicked(1)) {
            m_navMode = NavMode::Zoom;
            m_navButton = 1;
            delta = {0.0f, 0.0f};
        } else if (!m_tools.isDragging() && !io.KeyAlt && !io.KeyCtrl) {
            if (ImGui::IsMouseClicked(0) &&
                m_tools.isCursorOnOpenSpace(curMouse.x, curMouse.y, vpW, vpH, m_camera, m_refMesh, m_doc,
                                            m_renderSettings.showRefMesh, /*forLmb=*/true, io.KeyShift)) {
                m_navMode = io.KeyShift ? NavMode::Pan : NavMode::Orbit;
                m_navButton = 0;
                delta = {0.0f, 0.0f};
            } else if (ImGui::IsMouseClicked(1) &&
                       m_tools.isCursorOnOpenSpace(curMouse.x, curMouse.y, vpW, vpH, m_camera, m_refMesh, m_doc,
                                                   m_renderSettings.showRefMesh, /*forLmb=*/false, io.KeyShift)) {
                m_pendingRmbNav = true;
                m_pendingRmbNavMode = io.KeyShift ? NavMode::Pan : NavMode::Orbit;
                m_pendingRmbStart = curMouse;
                m_prevLmbDown = io.MouseDown[0];
                m_prevRmbDown = io.MouseDown[1];
                return;
            }
        }
    }

    if (m_navMode == NavMode::Orbit) {
        m_camera.orbit(delta.x, delta.y);
        m_prevLmbDown = io.MouseDown[0];
        m_prevRmbDown = io.MouseDown[1];
        return;
    }
    if (m_navMode == NavMode::Pan) {
        m_camera.pan(delta.x, delta.y, vpH);
        m_prevLmbDown = io.MouseDown[0];
        m_prevRmbDown = io.MouseDown[1];
        return;
    }
    if (m_navMode == NavMode::Zoom) {
        m_camera.zoom((delta.x - delta.y) * 0.015f);
        m_prevLmbDown = io.MouseDown[0];
        m_prevRmbDown = io.MouseDown[1];
        return;
    }

    // Route mouse to active Retopo Tool
    MouseState ms{};
    ms.x = curMouse.x;
    ms.y = curMouse.y;
    ms.dx = delta.x;
    ms.dy = delta.y;
    ms.lmbDown = io.MouseDown[0];
    ms.lmbPressed = io.MouseDown[0] && !m_prevLmbDown;
    ms.lmbReleased = !io.MouseDown[0] && m_prevLmbDown;
    ms.rmbPressed = (io.MouseDown[1] && !m_prevRmbDown) || synthRmbCancel;
    ms.shift = io.KeyShift;
    ms.ctrl = io.KeyCtrl;
    ms.alt = io.KeyAlt;

    m_prevLmbDown = io.MouseDown[0];
    m_prevRmbDown = io.MouseDown[1];

    if (!ms.alt || synthRmbCancel) {
        m_tools.update(ms, vpW, vpH, m_camera, m_refMesh, m_doc);
    }
}

void TopoForgeApp::drawTopMenuBar() {
    if (ImGui::BeginMainMenuBar()) {
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("Open Project (.tfg)...", "Ctrl+Shift+O")) {
                std::string p = openProjectFileDialog(m_hwnd);
                if (!p.empty()) openProject(p);
            }
            if (ImGui::MenuItem("Save Project (.tfg)", "Ctrl+S")) {
                saveProject(false);
            }
            if (ImGui::MenuItem("Save Project As...", "Ctrl+Shift+S")) {
                saveProject(true);
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Import Reference Mesh (.obj/.ply/.stl)...", "Ctrl+O")) {
                std::string p = openMeshFileDialog(m_hwnd);
                if (!p.empty()) loadRefMeshFromFile(p);
            }
            if (ImGui::BeginMenu("Load Built-In Hard-Surface Mesh")) {
                if (ImGui::MenuItem("Mech Housing (130K tris — Sharp Panels & Bore)"))
                    loadProceduralPreset(ProceduralPreset::MechHousing);
                if (ImGui::MenuItem("Precision Turbine Flange (260K tris — Radial Ribs)"))
                    loadProceduralPreset(ProceduralPreset::PrecisionTurbine);
                if (ImGui::MenuItem("Massive Stress Test (1,009,200 tris — 1M+ Benchmark)"))
                    loadProceduralPreset(ProceduralPreset::MassiveStressTest);
                ImGui::EndMenu();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Spawn 2-Layer Demo Retopo Cage")) {
                spawnSampleMultiLayerDemo();
            }
            if (ImGui::MenuItem("New Empty Project")) {
                m_doc.reset();
                m_currentProjectPath.clear();
                updateWindowTitle();
                m_layerSubdivCache.clear();
                m_tools.cancelTransientState();
                m_tools.clearSelectedLoop();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Export Active Layer Cage (.obj)")) exportRetopoObj(true, false);
            if (ImGui::MenuItem("Export All Visible Layers Cage (.obj)", "Ctrl+E")) exportRetopoObj(false, false);
            if (ImGui::MenuItem("Export Dynamic SubD Preview (.obj)")) exportRetopoObj(false, true);
            ImGui::Separator();
            if (ImGui::MenuItem("Exit", "Alt+F4")) PostQuitMessage(0);
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Edit")) {
            if (ImGui::MenuItem("Undo", "Ctrl+Z", false, m_doc.canUndo())) m_doc.undo();
            if (ImGui::MenuItem("Redo", "Ctrl+Y", false, m_doc.canRedo())) m_doc.redo();
            ImGui::Separator();
            if (ImGui::MenuItem("Select All (Active Layer)")) m_doc.activeLayer().mesh.selectAll();
            if (ImGui::MenuItem("Clear Selection", "Esc")) m_doc.activeLayer().mesh.clearSelection();
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("View")) {
            if (ImGui::MenuItem("Frame Reference Mesh", "F")) m_camera.frameBounds(m_refMesh.bounds());
            ImGui::MenuItem("Orthographic Camera", "5", &m_camera.orthographic);
            ImGui::Separator();
            if (ImGui::MenuItem("Front"))  m_camera.setViewFront();
            if (ImGui::MenuItem("Right"))  m_camera.setViewRight();
            if (ImGui::MenuItem("Top"))    m_camera.setViewTop();
            if (ImGui::MenuItem("Back"))   m_camera.setViewBack();
            ImGui::Separator();
            ImGui::MenuItem("Show Reference Mesh", nullptr, &m_renderSettings.showRefMesh);
            ImGui::MenuItem("Show Reference Wireframe", nullptr, &m_renderSettings.showRefWireframe);
            ImGui::MenuItem("Show Hard-Surface Ridges", nullptr, &m_renderSettings.showFeatureEdges);
            ImGui::MenuItem("Show Ground Grid", nullptr, &m_renderSettings.showGrid);
            ImGui::EndMenu();
        }

        ImGui::Separator();

        // Prominent Work Mode Switch: Retopo <-> PolyModel [M]
        bool isPoly = (m_tools.settings.workMode == WorkMode::PolyModel);
        if (!isPoly) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.50f, 0.72f, 1.0f));
        if (ImGui::SmallButton("Retopo")) setWorkMode(WorkMode::Retopo);
        if (!isPoly) ImGui::PopStyleColor();
        ImGui::SameLine(0.0f, 2.0f);
        if (isPoly) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.84f, 0.44f, 0.14f, 1.0f));
        if (ImGui::SmallButton("PolyModel [M]")) setWorkMode(WorkMode::PolyModel);
        if (isPoly) ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Switch between surface-locked Retopo and freeform PolyModel (hides reference mesh)");

        ImGui::SameLine();

        // Quick Dynamic SubD Pill right in the top bar!
        if (m_subdivSettings.enabled) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.56f, 0.78f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.18f, 0.66f, 0.88f, 1.0f));
        }
        char subLabel[64];
        std::snprintf(subLabel, sizeof(subLabel), "Dynamic SubD: %s [Tab]",
                      m_subdivSettings.enabled ? ("L" + std::to_string(m_subdivSettings.levels)).c_str() : "OFF");
        if (ImGui::SmallButton(subLabel)) {
            m_subdivSettings.enabled = !m_subdivSettings.enabled;
        }
        if (m_subdivSettings.enabled) ImGui::PopStyleColor(2);

        ImGui::SameLine();
        if (m_doc.symmetryX) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.22f, 0.42f, 1.0f));
        if (ImGui::SmallButton(m_doc.symmetryX ? "Sym X: ON [X]" : "Sym X: OFF [X]")) {
            m_doc.symmetryX = !m_doc.symmetryX;
        }
        if (m_doc.symmetryX) ImGui::PopStyleColor();

        ImGui::SameLine();
        if (m_tools.settings.snapToFeatureEdges) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.12f, 0.52f, 0.55f, 1.0f));
        if (ImGui::SmallButton(m_tools.settings.snapToFeatureEdges ? "Edge Snap: ON" : "Edge Snap: OFF")) {
            m_tools.settings.snapToFeatureEdges = !m_tools.settings.snapToFeatureEdges;
        }
        if (m_tools.settings.snapToFeatureEdges) ImGui::PopStyleColor();

        ImGui::SameLine();
        const char* shadeNames[] = {"Clay", "Ceramic", "Zebra"};
        int sm = static_cast<int>(m_renderSettings.refShading);
        if (ImGui::SmallButton((std::string("Ref: ") + shadeNames[sm]).c_str())) {
            m_renderSettings.refShading = static_cast<RefShadingMode>((sm + 1) % 3);
        }

        ImGui::SameLine();
        const char* retopoNames[] = {"Tint", "Ceramic", "Glossy", "Zebra", "Clay"};
        int rm = static_cast<int>(m_renderSettings.retopoShading);
        if (rm != 0) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.28f, 0.44f, 0.68f, 1.0f));
        if (ImGui::SmallButton((std::string("Topo: ") + retopoNames[rm]).c_str())) {
            m_renderSettings.retopoShading = static_cast<RetopoShadingMode>((rm + 1) % 5);
        }
        if (rm != 0) ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Cycle Retopo Surface Shading (Layer Tint / Ceramic / Glossy Studio / Zebra / Clay)");

        ImGui::SameLine();
        bool isGhost = m_renderSettings.refOpacity < 0.95f;
        if (isGhost) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.32f, 0.42f, 0.64f, 1.0f));
        char refOpBtn[32];
        std::snprintf(refOpBtn, sizeof(refOpBtn), "Ref: %.0f%%", m_renderSettings.refOpacity * 100.0f);
        if (ImGui::SmallButton(refOpBtn)) {
            m_renderSettings.refOpacity = isGhost ? 1.0f : 0.40f;
        }
        if (isGhost) ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Quick toggle Reference Mesh Ghost Opacity (fine-tune in Right Dock)");

        ImGui::SameLine();
        if (m_renderSettings.cleanPreview) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.58f, 0.42f, 1.0f));
        if (ImGui::SmallButton(m_renderSettings.cleanPreview ? "Clean View: ON [H]" : "Clean [H]")) {
            m_renderSettings.cleanPreview = !m_renderSettings.cleanPreview;
        }
        if (m_renderSettings.cleanPreview) ImGui::PopStyleColor();
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Hide all wireframes, vertex dots, and ridges for clean surface inspection");

        // Right-aligned live performance telemetry
        char statsBuf[160];
        const auto& rs = m_renderer.stats();
        std::snprintf(statsBuf, sizeof(statsBuf), "FPS: %.0f  |  Ref: %.1fK tris (%u/%u chunks)  |  Active: %s",
                      m_fpsSmoothed,
                      static_cast<float>(rs.refDrawnTris) / 1000.0f,
                      rs.refVisibleChunks, rs.refTotalChunks,
                      m_doc.activeLayer().name.c_str());
        float textW = ImGui::CalcTextSize(statsBuf).x;
        ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX() + 12.0f, ImGui::GetWindowWidth() - textW - 14.0f));
        ImGui::TextColored(ImVec4(0.68f, 0.78f, 0.88f, 1.0f), "%s", statsBuf);

        ImGui::EndMainMenuBar();
    }
}

void TopoForgeApp::drawLeftToolDock() {
    ImGui::SetNextWindowPos(ImVec2(10.0f, 34.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(226.0f, static_cast<float>(m_renderer.height()) - 72.0f), ImGuiCond_Always);
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse;

    if (ImGui::Begin("Tools & Hard-Surface", nullptr, flags)) {
        auto toolBtn = [&](const char* label, RetopoTool t) {
            bool active = (m_tools.settings.activeTool == t);
            if (active) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.54f, 0.80f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.18f, 0.62f, 0.88f, 1.0f));
            }
            if (ImGui::Button(label, ImVec2(-1.0f, 28.0f))) {
                m_tools.settings.activeTool = t;
                m_tools.cancelTransientState();
            }
            if (active) ImGui::PopStyleColor(2);
        };

        const bool isPolyMode = (m_tools.settings.workMode == WorkMode::PolyModel);
        const RefMesh* activeRefPtr = isPolyMode ? nullptr : &m_refMesh;

        if (!isPolyMode) {
            toolBtn("[Q] Quad Draw", RetopoTool::QuadDraw);
            toolBtn("[G] Move Brush", RetopoTool::MoveBrush);
            toolBtn("[W] PolyStrip Draw", RetopoTool::PolyStrip);
            toolBtn("[E] Edge Extend", RetopoTool::EdgeExtend);
            toolBtn("[B] Bridge Edges", RetopoTool::Bridge);
            toolBtn("[C] Crease Paint", RetopoTool::Crease);
            toolBtn("[K] Knife Cut", RetopoTool::Knife);
            toolBtn("[S] Select / Align", RetopoTool::Select);
        } else {
            toolBtn("[G] Move Brush (ZBrush)", RetopoTool::MoveBrush);
            toolBtn("[S] Select / Move Gizmo", RetopoTool::Select);
            toolBtn("[Q] Tweak / Edge Loop", RetopoTool::QuadDraw);
            toolBtn("[E] Free Edge Extend", RetopoTool::EdgeExtend);
            toolBtn("[B] Bridge Edges", RetopoTool::Bridge);
            toolBtn("[C] Crease Paint", RetopoTool::Crease);
            toolBtn("[K] Knife Cut", RetopoTool::Knife);
        }

        if (isPolyMode) {
            ImGui::Separator();
            auto selFaces = m_doc.activeLayer().mesh.selectedFaces();
            auto selV = m_doc.activeLayer().mesh.selectedVertices();
            ImGui::TextColored(ImVec4(1.0f, 0.62f, 0.24f, 1.0f), "PolyModel (%zu f, %zu v)", selFaces.size(), selV.size());
            bool canEditPoly = m_doc.canEditActiveLayer();
            if (!canEditPoly) ImGui::BeginDisabled();

            float maxExt = std::max(m_refMesh.boundingRadius() * 0.4f, 0.5f);
            ImGui::SliderFloat("Extrude", &m_tools.settings.extrudeDistance, -maxExt, maxExt, "%.3f");
            if (selFaces.empty()) ImGui::BeginDisabled();
            if (ImGui::Button("Extrude Faces [Shift+E]", ImVec2(-1.0f, 24.0f))) {
                m_doc.pushUndo("Extrude Faces");
                m_doc.activeLayer().mesh.extrudeFaces(selFaces, m_tools.settings.extrudeDistance);
            }
            ImGui::SliderFloat("Inset", &m_tools.settings.insetFraction, 0.05f, 0.80f, "%.2f");
            if (ImGui::Button("Inset Faces [I]", ImVec2(-1.0f, 24.0f))) {
                m_doc.pushUndo("Inset Faces");
                m_doc.activeLayer().mesh.insetFaces(selFaces, m_tools.settings.insetFraction);
            }
            if (selFaces.empty()) ImGui::EndDisabled();

            if (selV.size() < 2) ImGui::BeginDisabled();
            if (ImGui::Button("Scale -5%", ImVec2(98.0f, 23.0f))) {
                m_doc.pushUndo("Scale Down");
                Vec3f piv{0.0f};
                for (uint32_t vi : selV) piv += m_doc.activeLayer().mesh.vertices()[vi].pos;
                piv = piv / static_cast<float>(selV.size());
                m_doc.activeLayer().mesh.scaleVertices(selV, piv, {0.95f, 0.95f, 0.95f});
            }
            ImGui::SameLine();
            if (ImGui::Button("Scale +5%", ImVec2(-1.0f, 23.0f))) {
                m_doc.pushUndo("Scale Up");
                Vec3f piv{0.0f};
                for (uint32_t vi : selV) piv += m_doc.activeLayer().mesh.vertices()[vi].pos;
                piv = piv / static_cast<float>(selV.size());
                m_doc.activeLayer().mesh.scaleVertices(selV, piv, {1.05f, 1.05f, 1.05f});
            }
            if (ImGui::Button("Weld Selected Verts", ImVec2(-1.0f, 23.0f))) {
                m_doc.pushUndo("Weld Vertices");
                m_doc.activeLayer().mesh.weldVerticesToCenter(selV);
            }
            if (selV.size() < 2) ImGui::EndDisabled();

            ImGui::SliderFloat("Thickness", &m_tools.settings.solidifyThickness, 0.002f, maxExt * 0.5f, "%.3f");
            if (ImGui::Button("Solidify Layer (Shell)", ImVec2(-1.0f, 24.0f))) {
                m_doc.pushUndo("Solidify Layer");
                if (m_doc.activeLayer().mesh.solidifyMesh(m_tools.settings.solidifyThickness)) {
                    m_toastMessage = "Added 3D shell thickness to active layer";
                    m_toastTimer = 2.5;
                }
            }
            if (!canEditPoly) ImGui::EndDisabled();
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.45f, 0.82f, 0.98f, 1.0f), "Tool Options");

        if (m_tools.settings.activeTool == RetopoTool::QuadDraw) {
            ImGui::Checkbox("Auto-Quad on 4th Dot", &m_tools.settings.autoQuadOnFourDots);
            ImGui::SliderFloat("Relax Radius", &m_tools.settings.relaxBrushRadiusPx, 20.0f, 140.0f, "%.0f px");
            ImGui::SliderFloat("Relax Strength", &m_tools.settings.relaxStrength, 0.05f, 0.85f, "%.2f");
            ImGui::Checkbox("Lock Creases in Relax", &m_tools.settings.relaxLockHardFeatures);
        } else if (m_tools.settings.activeTool == RetopoTool::PolyStrip) {
            float minW = std::max(m_refMesh.boundingRadius() * 0.005f, 1e-4f);
            float maxW = std::max(m_refMesh.boundingRadius() * 0.5f, 0.2f);
            ImGui::SliderFloat("Strip Width", &m_tools.settings.polyStripWidth, minW, maxW, "%.3f");
            ImGui::SliderFloat("Quad Aspect", &m_tools.settings.polyStripAspect, 0.4f, 2.5f, "%.2f");
            ImGui::SliderInt("Fixed Quads", &m_tools.settings.polyStripFixedSegs, 0, 32, m_tools.settings.polyStripFixedSegs == 0 ? "Auto" : "%d");
            ImGui::TextDisabled("Shift+Wheel or [ / ] resizes width");
            ImGui::TextDisabled("Start on open edge to branch");
        } else if (m_tools.settings.activeTool == RetopoTool::EdgeExtend) {
            ImGui::Checkbox("Auto-Weld Corners", &m_tools.settings.edgeExtendAutoWeld);
            ImGui::TextDisabled("Hold Shift while dragging to bypass weld");
        } else if (m_tools.settings.activeTool == RetopoTool::Bridge) {
            ImGui::SliderInt("Bridge Segments", &m_tools.settings.bridgeSegments, 1, 12);
        } else if (m_tools.settings.activeTool == RetopoTool::Crease) {
            ImGui::SliderFloat("Crease Weight", &m_tools.settings.creaseWeight, 0.5f, 10.0f, "%.1f");
            ImGui::TextWrapped("1.0-3.0 = smooth bevel\n10.0 = razor sharp CAD edge");
        } else if (m_tools.settings.activeTool == RetopoTool::MoveBrush) {
            ImGui::SliderFloat("Brush Radius", &m_tools.settings.moveBrushRadiusPx, 14.0f, 320.0f, "%.0f px");
            ImGui::SliderFloat("Brush Strength", &m_tools.settings.moveBrushStrength, 0.1f, 1.0f, "%.2f");
            if (!isPolyMode) {
                ImGui::Checkbox("Glide on Reference", &m_tools.settings.moveBrushSnapToRefInRetopo);
            }
            ImGui::TextDisabled("Shift+Wheel or [ / ] resizes brush");
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.32f, 0.92f, 0.98f, 1.0f), "Loop Options");
        ImGui::SliderInt("Loop Cuts", &m_tools.settings.loopCutCount, 1, 8);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Tip: Hold Ctrl + Mouse Wheel over an edge in Quad Draw to adjust cuts live");
        ImGui::Checkbox("Center Snap (50%)", &m_tools.settings.loopCenterSnap);
        ImGui::Checkbox("Snap Cuts to Ref", &m_tools.settings.loopSnapToSurface);

        const auto& selLoop = m_tools.selectedLoop();
        bool hasLoop = !selLoop.empty();
        if (hasLoop) {
            ImGui::TextColored(selLoop.isBorder ? ImVec4(1.0f, 0.68f, 0.24f, 1.0f) : ImVec4(0.24f, 0.96f, 1.0f, 1.0f),
                               "%s: %zu edges", selLoop.isBorder ? "Border Loop" : "Edge Loop", selLoop.edges.size());
        } else {
            ImGui::TextDisabled("Hover edge + [L] to select loop");
        }

        bool canEdit = m_doc.canEditActiveLayer();
        if (!canEdit || !hasLoop) ImGui::BeginDisabled();
        if (ImGui::Button("Even-Space Loop", ImVec2(-1.0f, 23.0f))) {
            m_doc.pushUndo("Even-Space Loop");
            m_doc.activeLayer().mesh.evenSpaceLoop(selLoop, activeRefPtr);
        }
        if (ImGui::Button("Flatten Loop (PCA)", ImVec2(-1.0f, 23.0f))) {
            m_doc.pushUndo("Flatten Loop");
            m_doc.activeLayer().mesh.flattenVerticesToBestPlane(selLoop.verts, activeRefPtr, false);
        }
        if (ImGui::Button("Crease Loop", ImVec2(98.0f, 23.0f))) {
            m_doc.pushUndo("Crease Loop");
            m_doc.activeLayer().mesh.setLoopCrease(selLoop, m_tools.settings.creaseWeight);
        }
        ImGui::SameLine();
        if (ImGui::Button("Uncrease", ImVec2(-1.0f, 23.0f))) {
            m_doc.pushUndo("Clear Loop Crease");
            m_doc.activeLayer().mesh.setLoopCrease(selLoop, 0.0f);
        }
        if (!selLoop.isBorder) {
            if (ImGui::Button("Dissolve Loop [Bksp]", ImVec2(-1.0f, 23.0f))) {
                m_doc.pushUndo("Dissolve Edge Loop");
                if (m_doc.activeLayer().mesh.dissolveEdgeLoop(selLoop)) {
                    m_tools.clearSelectedLoop();
                }
            }
        } else {
            ImGui::SliderFloat("Extrude Dist", &m_tools.settings.borderExtrudeDist, 0.02f, 0.50f, "%.2f");
            if (ImGui::Button("Extrude Border Loop", ImVec2(-1.0f, 23.0f))) {
                m_doc.pushUndo("Extrude Border Loop");
                if (m_doc.activeLayer().mesh.extrudeBorderLoop(selLoop, m_tools.settings.borderExtrudeDist, activeRefPtr)) {
                    m_tools.clearSelectedLoop();
                }
            }
        }
        if (ImGui::Button("Delete Quad Ring [Shift+Bksp]", ImVec2(-1.0f, 23.0f))) {
            if (!selLoop.empty()) {
                m_doc.pushUndo("Delete Quad Ring");
                const auto& ek = selLoop.edges.front();
                if (m_doc.activeLayer().mesh.deleteQuadRing(ek.a, ek.b)) {
                    m_tools.clearSelectedLoop();
                }
            }
        }
        if (!canEdit || !hasLoop) ImGui::EndDisabled();

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.45f, 0.82f, 0.98f, 1.0f), "Snapping");
        ImGui::Checkbox("Hard-Surface Ridge Snap", &m_tools.settings.snapToFeatureEdges);
        ImGui::Checkbox("Snap to Other Layers", &m_tools.settings.snapToOtherLayers);
        ImGui::SliderFloat("Snap Radius", &m_tools.settings.snapRadiusPx, 6.0f, 28.0f, "%.0f px");

        ImGui::Separator();
        auto selVerts = m_doc.activeLayer().mesh.selectedVertices();
        ImGui::TextColored(ImVec4(0.98f, 0.72f, 0.30f, 1.0f), "Align & De-Noise (%zu sel)", selVerts.size());
        if (!canEdit) ImGui::BeginDisabled();

        ImGui::Checkbox("Even Space", &m_tools.settings.alignEvenSpace);
        ImGui::SameLine();
        ImGui::Checkbox("Keep Curve", &m_tools.settings.alignPreserveCurve);
        ImGui::Checkbox("Snap Aligned to Ref", &m_tools.settings.alignSnapToRef);

        bool hasSel2 = selVerts.size() >= 2;
        bool hasSel3 = selVerts.size() >= 3;

        if (!hasSel2) ImGui::BeginDisabled();
        if (ImGui::Button("Straighten / Align Flow", ImVec2(-1.0f, 25.0f))) {
            m_doc.pushUndo("Align Flow");
            m_doc.activeLayer().mesh.alignVerticesToFlow(
                selVerts, activeRefPtr,
                m_tools.settings.alignEvenSpace,
                m_tools.settings.alignPreserveCurve,
                !isPolyMode && m_tools.settings.alignSnapToRef);
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Removes hand-placed wobble along selected edge/row while preserving surface curve");

        ImGui::SliderInt("De-Noise Passes", &m_tools.settings.denoiseIterations, 1, 15);
        if (ImGui::Button("De-Noise Relax Selected", ImVec2(-1.0f, 25.0f))) {
            m_doc.pushUndo("De-Noise Selected");
            m_doc.activeLayer().mesh.smoothDeNoiseVertices(
                selVerts, activeRefPtr,
                m_tools.settings.denoiseIterations,
                m_tools.settings.relaxStrength,
                m_tools.settings.relaxLockHardFeatures);
        }

        if (ImGui::Button("Align X", ImVec2(64.0f, 23.0f))) {
            m_doc.pushUndo("Align X");
            m_doc.activeLayer().mesh.alignVerticesToAxis(selVerts, 0, activeRefPtr, !isPolyMode && m_tools.settings.alignSnapToRef);
        }
        ImGui::SameLine();
        if (ImGui::Button("Align Y", ImVec2(64.0f, 23.0f))) {
            m_doc.pushUndo("Align Y");
            m_doc.activeLayer().mesh.alignVerticesToAxis(selVerts, 1, activeRefPtr, !isPolyMode && m_tools.settings.alignSnapToRef);
        }
        ImGui::SameLine();
        if (ImGui::Button("Align Z", ImVec2(-1.0f, 23.0f))) {
            m_doc.pushUndo("Align Z");
            m_doc.activeLayer().mesh.alignVerticesToAxis(selVerts, 2, activeRefPtr, !isPolyMode && m_tools.settings.alignSnapToRef);
        }
        if (!hasSel2) ImGui::EndDisabled();

        if (!hasSel3) ImGui::BeginDisabled();
        if (ImGui::Button("Flatten Selected (PCA Plane)", ImVec2(-1.0f, 25.0f))) {
            m_doc.pushUndo("Flatten to Plane");
            m_doc.activeLayer().mesh.flattenVerticesToBestPlane(selVerts, activeRefPtr, !isPolyMode && m_tools.settings.alignSnapToRef);
        }
        if (!hasSel3) ImGui::EndDisabled();

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.98f, 0.72f, 0.30f, 1.0f), "Layer Actions");
        if (ImGui::Button("Select Connected Shell [Shift+L]", ImVec2(-1.0f, 24.0f))) {
            if (m_doc.activeLayer().mesh.selectConnectedShell()) {
                m_toastMessage = "Selected connected shell (" + std::to_string(m_doc.activeLayer().mesh.selectedFaces().size()) + " faces)";
                m_toastTimer = 2.5;
            }
        }
        bool hasSplitFaces = !m_doc.activeLayer().mesh.selectedFaces().empty();
        if (!hasSplitFaces) ImGui::BeginDisabled();
        if (ImGui::Button("Split Selection -> New Layer", ImVec2(-1.0f, 25.0f))) {
            int newIdx = m_doc.splitSelectionToNewLayer();
            if (newIdx >= 0) {
                m_tools.cancelTransientState();
                m_tools.clearSelectedLoop();
                m_toastMessage = "Split section into new layer: " + m_doc.layers()[newIdx].name;
                m_toastTimer = 3.0;
            }
        }
        if (!hasSplitFaces) ImGui::EndDisabled();

        if (ImGui::Button("Snap Active Layer to Ref", ImVec2(-1.0f, 25.0f))) {
            m_doc.pushUndo("Project to Reference");
            m_doc.activeLayer().mesh.projectAllToRef(m_refMesh);
        }
        if (ImGui::Button("De-Noise Whole Layer", ImVec2(-1.0f, 25.0f))) {
            std::vector<uint32_t> allV;
            auto& m = m_doc.activeLayer().mesh;
            for (uint32_t i = 0; i < m.vertices().size(); ++i) if (m.vertices()[i].alive) allV.push_back(i);
            if (!allV.empty()) {
                m_doc.pushUndo("De-Noise Layer");
                m.smoothDeNoiseVertices(allV, &m_refMesh, m_tools.settings.denoiseIterations,
                                        m_tools.settings.relaxStrength, m_tools.settings.relaxLockHardFeatures);
            }
        }
        ImGui::SliderFloat("Crease Angle", &m_autoCreaseAngle, 15.0f, 80.0f, "%.0f deg");
        if (ImGui::Button("Auto-Crease Sharp Edges", ImVec2(-1.0f, 25.0f))) {
            m_doc.pushUndo("Auto Crease");
            m_doc.activeLayer().mesh.autoCreaseByAngle(m_autoCreaseAngle, m_tools.settings.creaseWeight);
        }

        if (!canEdit) ImGui::EndDisabled();

        if (m_doc.activeLayer().mesh.aliveFaceCount() == 0) {
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.48f, 0.34f, 1.0f));
            if (ImGui::Button("Spawn 2-Layer Demo Cage", ImVec2(-1.0f, 30.0f))) {
                spawnSampleMultiLayerDemo();
            }
            ImGui::PopStyleColor();
        }
    }
    ImGui::End();
}

void TopoForgeApp::drawRightInspectorDock() {
    const float w = 286.0f;
    ImGui::SetNextWindowPos(ImVec2(static_cast<float>(m_renderer.width()) - w - 10.0f, 34.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(w, static_cast<float>(m_renderer.height()) - 72.0f), ImGuiCond_Always);
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse;

    if (ImGui::Begin("Layers & Dynamic SubD", nullptr, flags)) {
        // ====================================================================
        // 1. SECTION LAYERS PANEL
        // ====================================================================
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "SECTION LAYERS");
        ImGui::SameLine();
        if (m_doc.soloActive) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.86f, 0.56f, 0.14f, 1.0f));
        if (ImGui::SmallButton(m_doc.soloActive ? "SOLO: ON" : "Solo")) {
            m_doc.soloActive = !m_doc.soloActive;
        }
        if (m_doc.soloActive) ImGui::PopStyleColor();

        // Layer action buttons
        if (ImGui::SmallButton("+ New")) m_doc.addLayer();
        ImGui::SameLine();
        if (ImGui::SmallButton("Dup")) m_doc.duplicateActiveLayer();
        ImGui::SameLine();
        bool canSplitBtn = m_doc.canEditActiveLayer() && !m_doc.activeLayer().mesh.selectedFaces().empty();
        if (!canSplitBtn) ImGui::BeginDisabled();
        if (ImGui::SmallButton("Split Sel")) {
            int newIdx = m_doc.splitSelectionToNewLayer();
            if (newIdx >= 0) {
                m_tools.cancelTransientState();
                m_tools.clearSelectedLoop();
                m_toastMessage = "Split section into new layer: " + m_doc.layers()[newIdx].name;
                m_toastTimer = 3.0;
            }
        }
        if (!canSplitBtn) ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Detach selected faces (Box Select, Click, or Shift+L Shell) into a new isolated layer");
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Merge")) m_doc.mergeLayerDown(m_doc.activeLayerIndex());
        ImGui::SameLine();
        if (ImGui::SmallButton("Del")) m_doc.deleteLayer(m_doc.activeLayerIndex());

        ImGui::BeginChild("LayerList", ImVec2(0.0f, 185.0f), true);
        for (int i = m_doc.layerCount() - 1; i >= 0; --i) {
            auto& layer = m_doc.layers()[i];
            bool isActive = (i == m_doc.activeLayerIndex());
            ImGui::PushID(i);

            // Color swatch button (click to cycle/edit)
            ImVec4 col(layer.color.x, layer.color.y, layer.color.z, 1.0f);
            if (ImGui::ColorEdit3("##col", &layer.color.x, ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel)) {
                // instant visual tint update
            }
            ImGui::SameLine();

            // Visibility eye toggle
            if (!layer.visible) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.15f, 0.18f, 1.0f));
            if (ImGui::SmallButton(layer.visible ? "V" : "-")) {
                layer.visible = !layer.visible;
            }
            if (!layer.visible) ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Toggle Layer Visibility");
            ImGui::SameLine();

            // Lock toggle (prevents accidental edits!)
            if (layer.locked) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.76f, 0.28f, 0.24f, 1.0f));
            if (ImGui::SmallButton(layer.locked ? "L" : "U")) {
                layer.locked = !layer.locked;
            }
            if (layer.locked) ImGui::PopStyleColor();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip(layer.locked ? "Locked (Protected)" : "Unlocked (Editable)");
            ImGui::SameLine();

            // Layer name (double-click to rename!)
            if (m_renamingLayerIdx == i) {
                ImGui::SetNextItemWidth(135.0f);
                if (ImGui::InputText("##rename", m_renameBuf, sizeof(m_renameBuf), ImGuiInputTextFlags_EnterReturnsTrue)) {
                    if (std::strlen(m_renameBuf) > 0) layer.name = m_renameBuf;
                    m_renamingLayerIdx = -1;
                }
            } else {
                char rowLabel[128];
                std::snprintf(rowLabel, sizeof(rowLabel), "%s  (%uq)", layer.name.c_str(), layer.mesh.quadCount());
                if (ImGui::Selectable(rowLabel, isActive, ImGuiSelectableFlags_AllowDoubleClick)) {
                    m_doc.setActiveLayer(i);
                    m_tools.cancelTransientState();
                    m_tools.clearSelectedLoop();
                    if (ImGui::IsMouseDoubleClicked(0)) {
                        m_renamingLayerIdx = i;
                        std::strncpy(m_renameBuf, layer.name.c_str(), sizeof(m_renameBuf) - 1);
                        m_renameBuf[sizeof(m_renameBuf) - 1] = '\0';
                    }
                }
            }
            ImGui::PopID();
        }
        ImGui::EndChild();

        if (!m_doc.canEditActiveLayer()) {
            ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.36f, 1.0f), "Active layer is LOCKED or HIDDEN.");
        }

        // ====================================================================
        // 2. NON-DESTRUCTIVE DYNAMIC SUBDIVISION PREVIEW
        // ====================================================================
        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "DYNAMIC SUBD (NON-BAKED)");

        ImGui::Checkbox("Enable Dynamic SubD [Tab]", &m_subdivSettings.enabled);
        if (m_subdivSettings.enabled) {
            ImGui::TextColored(ImVec4(0.32f, 0.92f, 0.62f, 1.0f), "Live preview active — control cage intact");
        }
        ImGui::SliderInt("SubD Level [1-4]", &m_subdivSettings.levels, 1, 4);
        ImGui::Checkbox("Show SubD Wireframe", &m_renderSettings.showSubdivWireframe);
        ImGui::Checkbox("Isoline Control Cage", &m_renderSettings.showControlCageInSubdiv);
        ImGui::Checkbox("Clean Shaded View [H]", &m_renderSettings.cleanPreview);
        ImGui::Checkbox("Dynamic Shrinkwrap to Ref", &m_subdivSettings.shrinkwrapPreview);
        ImGui::Checkbox("Surface Deviation Heatmap", &m_renderSettings.showDeviationHeatmap);
        if (m_renderSettings.showDeviationHeatmap) {
            ImGui::SliderFloat("Red Error Scale", &m_subdivSettings.deviationMaxScale, 0.002f, 0.15f, "%.4f");
            ImGui::Text("Max Err: %.5f  |  RMS: %.5f", m_lastMaxDeviation, m_lastRmsDeviation);
        }
        ImGui::TextDisabled("SubD eval: %.2f ms  |  Cage: %u verts, %u faces",
                            m_lastSubdivMs,
                            m_doc.activeLayer().mesh.aliveVertexCount(),
                            m_doc.activeLayer().mesh.aliveFaceCount());

        // ====================================================================
        // 3. DISPLAY & REFERENCE MESH SETTINGS
        // ====================================================================
        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "REFERENCE & DISPLAY");

        ImGui::Text("Ref: %s", m_refMesh.name().c_str());
        ImGui::TextDisabled("%u tris | BVH %.1f ms | %zu ridges",
                            m_refMesh.triangleCount(), m_refMesh.bvhBuildMs(), m_refMesh.featureEdges().size());

        const char* modes[] = {"Studio Clay", "Hard-Surface Ceramic", "Zebra Reflection Stripes"};
        int curMode = static_cast<int>(m_renderSettings.refShading);
        if (ImGui::Combo("Ref Shading", &curMode, modes, 3)) {
            m_renderSettings.refShading = static_cast<RefShadingMode>(curMode);
        }

        const char* retopoModes[] = {
            "Layer Color Tint",
            "Hard-Surface Ceramic",
            "Glossy Studio / Chrome",
            "Zebra Reflection Stripes",
            "Studio Clay"
        };
        int curRetopoMode = static_cast<int>(m_renderSettings.retopoShading);
        if (ImGui::Combo("Retopo Shading", &curRetopoMode, retopoModes, 5)) {
            m_renderSettings.retopoShading = static_cast<RetopoShadingMode>(curRetopoMode);
        }

        if (m_renderSettings.refShading == RefShadingMode::ZebraStripes ||
            m_renderSettings.retopoShading == RetopoShadingMode::ZebraStripes) {
            ImGui::SliderFloat("Zebra Density", &m_renderSettings.zebraFrequency, 4.0f, 48.0f, "%.0f");
            ImGui::Checkbox("Vertical Zebra Stripes", &m_renderSettings.zebraVertical);
        }

        ImGui::Checkbox("Show Sharp Ridges", &m_renderSettings.showFeatureEdges);
        ImGui::Checkbox("Cull Occluded Points", &m_renderSettings.cullBackfacePoints);
        if (ImGui::SliderFloat("Ridge Angle", &m_featureAngleSlider, 12.0f, 75.0f, "%.0f deg")) {
            m_refMesh.rebuildFeatureEdges(m_featureAngleSlider);
            m_renderer.uploadRefMesh(m_refMesh);
        }
        ImGui::SliderFloat("Ref Mesh Opacity", &m_renderSettings.refOpacity, 0.05f, 1.0f, "%.2f");
        ImGui::SliderFloat("Retopo Opacity", &m_renderSettings.retopoOpacity, 0.15f, 1.0f, "%.2f");
        ImGui::SliderFloat("Surface Offset", &m_renderSettings.retopoDepthBias, 0.0001f, 0.008f, "%.4f");
    }
    ImGui::End();
}

void TopoForgeApp::drawBottomStatusBar() {
    const float h = 28.0f;
    ImGui::SetNextWindowPos(ImVec2(0.0f, static_cast<float>(m_renderer.height()) - h), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(static_cast<float>(m_renderer.width()), h), ImGuiCond_Always);
    ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 5.0f));
    if (ImGui::Begin("##StatusBar", nullptr, flags)) {
        if (m_toastTimer > 0.0 && !m_toastMessage.empty()) {
            ImGui::TextColored(ImVec4(0.32f, 0.94f, 0.68f, 1.0f), "%s", m_toastMessage.c_str());
        } else {
            ImGui::TextColored(ImVec4(0.78f, 0.84f, 0.92f, 1.0f), "%s", m_tools.statusHint().c_str());
        }
        const char* nav = "Orbit: MMB / Alt+LMB / Empty LMB,RMB | Pan: +Shift | Zoom: Wheel";
        float nw = ImGui::CalcTextSize(nav).x;
        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 16.0f, ImGui::GetWindowWidth() - nw - 12.0f));
        ImGui::TextDisabled("%s", nav);
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

void TopoForgeApp::drawViewport2DOverlay() {
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    const float vpW = static_cast<float>(m_renderer.width());
    const float vpH = static_cast<float>(m_renderer.height());

    // Helper: exact occlusion + backface visibility check against the high-poly ref mesh
    const Vec3f camPos = m_camera.position();
    const Vec3f camFwd = m_camera.forward();
    auto isPointVisible = [&](const Vec3f& worldPos, const Vec3f* optNormal) -> bool {
        if (!m_renderSettings.cullBackfacePoints) return true;

        // 1. Fast backface check (generous -0.25 margin so curved silhouette verts stay visible)
        if (optNormal && optNormal->lengthSq() > 0.25f) {
            Vec3f toCam = m_camera.orthographic ? (-camFwd) : normalize(camPos - worldPos);
            if (dot(*optNormal, toCam) < -0.28f) return false;
        }

        // 2. Exact BVH occlusion raycast against reference mesh (only when reference mesh is active/visible!)
        if (m_tools.settings.workMode == WorkMode::Retopo && m_renderSettings.showRefMesh && !m_refMesh.empty()) {
            float occEps = std::max(m_camera.worldUnitsPerPixel(worldPos, vpH) * 5.0f,
                                    m_refMesh.boundingRadius() * 0.003f);
            if (m_camera.orthographic) {
                float span = m_camera.distance * 2.0f;
                Rayf ray(worldPos - camFwd * span, camFwd);
                RayHit h = m_refMesh.raycast(ray, span - occEps);
                if (h.hit) return false;
            } else {
                Vec3f toV = worldPos - camPos;
                float dist = toV.length();
                if (dist > occEps * 2.0f) {
                    Rayf ray(camPos, toV / dist);
                    RayHit h = m_refMesh.raycast(ray, dist - occEps);
                    if (h.hit) return false;
                }
            }
        }
        return true;
    };

    // 1. Crisp active-layer vertex dots & floating Quad Draw pins (hidden when locked, hidden, or in Clean Preview)
    const auto& activeMesh = m_doc.activeLayer().mesh;
    const bool showActivePoints = m_doc.canEditActiveLayer() && !m_renderSettings.cleanPreview;
    if (showActivePoints && (!m_subdivSettings.enabled || m_renderSettings.showControlCageInSubdiv)) {
        for (uint32_t i = 0; i < activeMesh.vertices().size(); ++i) {
            const auto& v = activeMesh.vertices()[i];
            if (!v.alive) continue;
            Vec2f sp;
            if (!m_camera.worldToScreen(v.pos, vpW, vpH, sp)) continue;
            if (sp.x < -10.0f || sp.x > vpW + 10.0f || sp.y < -10.0f || sp.y > vpH + 10.0f) continue;
            if (!isPointVisible(v.pos, &v.normal)) continue;

            bool isHovered = (m_tools.cursorSnap().hoveredVertex == i);
            ImU32 col = v.selected ? IM_COL32(255, 215, 45, 255)
                      : isHovered  ? IM_COL32(80, 255, 160, 255)
                                   : IM_COL32(220, 240, 255, 210);
            float rad = isHovered ? 5.2f : (v.selected ? 4.5f : 3.2f);
            dl->AddCircleFilled(ImVec2(sp.x, sp.y), rad, col);
            dl->AddCircle(ImVec2(sp.x, sp.y), rad + 0.5f, IM_COL32(15, 20, 28, 220), 12, 1.2f);
        }
    }

    // Floating Quad Draw pending pins (also hidden when locked/hidden/Clean Preview)
    if (showActivePoints) {
        for (const Vec3f& dp : activeMesh.pendingDots) {
            Vec2f sp;
            if (!m_camera.worldToScreen(dp, vpW, vpH, sp)) continue;
            if (sp.x < -10.0f || sp.x > vpW + 10.0f || sp.y < -10.0f || sp.y > vpH + 10.0f) continue;
            if (!isPointVisible(dp, nullptr)) continue;
            dl->AddCircleFilled(ImVec2(sp.x, sp.y), 4.8f, IM_COL32(60, 255, 130, 255));
            dl->AddCircle(ImVec2(sp.x, sp.y), 6.5f, IM_COL32(10, 25, 15, 220), 12, 1.5f);
        }
    }

    // 2. Magnetic Snap Reticle & Badge
    const auto& snap = m_tools.cursorSnap();
    if (snap.valid && !ImGui::GetIO().WantCaptureMouse) {
        Vec2f sp;
        if (m_camera.worldToScreen(snap.worldPos, vpW, vpH, sp)) {
            ImVec2 pt(sp.x, sp.y);
            const char* badge = nullptr;
            ImU32 badgeCol = IM_COL32(255, 255, 255, 220);

            switch (snap.kind) {
                case SnapKind::FeatureCorner:
                    // Amber precision diamond for hard-surface corners!
                    dl->AddQuad(ImVec2(pt.x, pt.y - 8), ImVec2(pt.x + 8, pt.y),
                                ImVec2(pt.x, pt.y + 8), ImVec2(pt.x - 8, pt.y),
                                IM_COL32(255, 188, 40, 255), 2.2f);
                    badge = "CORNER";
                    badgeCol = IM_COL32(255, 200, 60, 255);
                    break;
                case SnapKind::FeatureEdge:
                    dl->AddCircle(pt, 7.0f, IM_COL32(45, 235, 255, 255), 16, 2.0f);
                    badge = "RIDGE";
                    badgeCol = IM_COL32(60, 240, 255, 255);
                    break;
                case SnapKind::CrossLayerVertex:
                    dl->AddCircle(pt, 7.5f, IM_COL32(205, 115, 255, 255), 16, 2.0f);
                    badge = "LAYER SNAP";
                    badgeCol = IM_COL32(215, 135, 255, 255);
                    break;
                case SnapKind::SymmetryCenter:
                    dl->AddCircle(pt, 7.5f, IM_COL32(255, 80, 130, 255), 16, 2.0f);
                    badge = "X=0";
                    badgeCol = IM_COL32(255, 95, 145, 255);
                    break;
                case SnapKind::ActiveVertex:
                    dl->AddCircle(pt, 8.0f, IM_COL32(80, 255, 150, 255), 16, 2.0f);
                    break;
                case SnapKind::Surface:
                    dl->AddCircle(pt, 4.5f, IM_COL32(230, 240, 255, 180), 12, 1.2f);
                    break;
                default: break;
            }
            if (badge) {
                dl->AddText(ImVec2(pt.x + 11.0f, pt.y - 8.0f), badgeCol, badge);
            }
        }
    }

    // 3. Relax Brush Screen-Space Circle when holding Shift in Quad Draw
    if (m_tools.settings.activeTool == RetopoTool::QuadDraw &&
        (m_tools.isRelaxing() || (ImGui::GetIO().KeyShift && !ImGui::GetIO().KeyCtrl && !ImGui::GetIO().WantCaptureMouse))) {
        ImVec2 mp = ImGui::GetIO().MousePos;
        dl->AddCircle(mp, m_tools.settings.relaxBrushRadiusPx, IM_COL32(100, 210, 255, 140), 40, 1.5f);
    }

    // 3b. PolyStrip World-Accurate Width Ring & Move Brush ZBrush-style Dual Ring
    if (m_tools.settings.activeTool == RetopoTool::PolyStrip && snap.valid && !ImGui::GetIO().WantCaptureMouse) {
        Vec2f sp;
        if (m_camera.worldToScreen(snap.worldPos, vpW, vpH, sp)) {
            float wpp = std::max(m_camera.worldUnitsPerPixel(snap.worldPos, vpH), 1e-6f);
            float radPx = std::clamp((m_tools.settings.polyStripWidth * 0.5f) / wpp, 6.0f, 260.0f);
            dl->AddCircle(ImVec2(sp.x, sp.y), radPx, IM_COL32(60, 225, 255, 175), 36, 1.6f);
        }
    } else if (m_tools.settings.activeTool == RetopoTool::MoveBrush && !ImGui::GetIO().WantCaptureMouse) {
        ImVec2 mp = ImGui::GetIO().MousePos;
        float r = m_tools.settings.moveBrushRadiusPx;
        ImU32 outerCol = m_tools.isMoveBrushing() ? IM_COL32(255, 195, 65, 220) : IM_COL32(255, 115, 75, 190);
        ImU32 innerCol = m_tools.isMoveBrushing() ? IM_COL32(255, 225, 120, 150) : IM_COL32(255, 140, 95, 110);
        dl->AddCircle(mp, r, outerCol, 48, 1.8f);
        dl->AddCircle(mp, r * 0.35f, innerCol, 32, 1.0f);
    }

    // 3c. Marquee Box Select Rectangle
    if (m_tools.isBoxSelecting()) {
        Vec2f bMin = m_tools.boxSelectMin();
        Vec2f bMax = m_tools.boxSelectMax();
        bool subtracting = ImGui::GetIO().KeyCtrl;
        ImU32 fillCol   = subtracting ? IM_COL32(255, 85, 95, 40)  : IM_COL32(55, 215, 255, 40);
        ImU32 borderCol = subtracting ? IM_COL32(255, 95, 110, 220) : IM_COL32(75, 225, 255, 220);
        dl->AddRectFilled(ImVec2(bMin.x, bMin.y), ImVec2(bMax.x, bMax.y), fillCol, 2.0f);
        dl->AddRect(ImVec2(bMin.x, bMin.y), ImVec2(bMax.x, bMax.y), borderCol, 2.0f, 0, 1.5f);
    }

    // 3d. PolyModel 3D Transform Gizmo (Red X, Green Y, Blue Z, Cyan Normal Push/Pull, White View-Plane Center)
    if (m_tools.isGizmoVisible() && !m_renderSettings.cleanPreview) {
        Vec3f piv = m_tools.gizmoPivot();
        float L = m_tools.gizmoAxisLen();
        Vec2f scO;
        if (m_camera.worldToScreen(piv, vpW, vpH, scO)) {
            GizmoAxis hov = m_tools.hoveredGizmoAxis();
            auto drawAxis = [&](GizmoAxis id, const Vec3f& dir, float lenScale, ImU32 baseCol, const char* lbl) {
                Vec2f scE;
                if (!m_camera.worldToScreen(piv + dir * (L * lenScale), vpW, vpH, scE)) return;
                bool active = (hov == id);
                ImU32 col = active ? IM_COL32(255, 235, 65, 255) : baseCol;
                float thick = active ? 3.5f : 2.4f;
                dl->AddLine(ImVec2(scO.x, scO.y), ImVec2(scE.x, scE.y), col, thick);
                dl->AddCircleFilled(ImVec2(scE.x, scE.y), active ? 5.5f : 4.2f, col);
                dl->AddText(ImVec2(scE.x + 7.0f, scE.y - 7.0f), col, lbl);
            };
            drawAxis(GizmoAxis::X, {1, 0, 0}, 1.0f, IM_COL32(245, 78, 78, 255), "X");
            drawAxis(GizmoAxis::Y, {0, 1, 0}, 1.0f, IM_COL32(78, 225, 110, 255), "Y");
            drawAxis(GizmoAxis::Z, {0, 0, 1}, 1.0f, IM_COL32(82, 155, 255, 255), "Z");
            drawAxis(GizmoAxis::Normal, m_tools.gizmoNormal(), 0.78f, IM_COL32(55, 235, 255, 255), "N");

            ImU32 centerCol = (hov == GizmoAxis::ViewPlane) ? IM_COL32(255, 235, 65, 255) : IM_COL32(240, 246, 255, 235);
            dl->AddCircleFilled(ImVec2(scO.x, scO.y), 5.0f, IM_COL32(20, 24, 30, 220));
            dl->AddCircle(ImVec2(scO.x, scO.y), 9.0f, centerCol, 20, (hov == GizmoAxis::ViewPlane) ? 2.6f : 1.8f);
        }
    }

    // 4. Mode / Non-Baked Dynamic SubD / Heatmap Watermark Pills at Top-Center of Viewport
    float pillY = 36.0f;
    if (m_tools.settings.workMode == WorkMode::PolyModel) {
        const char* pmPill = "POLYMODEL MODE (Freeform 3D — Ref Hidden)";
        ImVec2 sz = ImGui::CalcTextSize(pmPill);
        float px = (vpW - sz.x) * 0.5f;
        dl->AddRectFilled(ImVec2(px - 10, pillY - 4), ImVec2(px + sz.x + 10, pillY + sz.y + 4),
                          IM_COL32(150, 72, 22, 215), 5.0f);
        dl->AddText(ImVec2(px, pillY), IM_COL32(255, 240, 225, 255), pmPill);
        pillY += sz.y + 12.0f;
    }
    if (m_subdivSettings.enabled) {
        char pill[96];
        std::snprintf(pill, sizeof(pill), "DYNAMIC SUBD L%d (NON-BAKED)", m_subdivSettings.levels);
        ImVec2 sz = ImGui::CalcTextSize(pill);
        float px = (vpW - sz.x) * 0.5f;
        dl->AddRectFilled(ImVec2(px - 10, pillY - 4), ImVec2(px + sz.x + 10, pillY + sz.y + 4),
                          IM_COL32(20, 90, 130, 210), 5.0f);
        dl->AddText(ImVec2(px, pillY), IM_COL32(230, 248, 255, 255), pill);
        pillY += sz.y + 12.0f;
    }
    if (m_renderSettings.showDeviationHeatmap) {
        const char* hmPill = "DEVIATION HEATMAP ON (Overrides Layer Colors)";
        ImVec2 sz = ImGui::CalcTextSize(hmPill);
        float px = (vpW - sz.x) * 0.5f;
        dl->AddRectFilled(ImVec2(px - 10, pillY - 4), ImVec2(px + sz.x + 10, pillY + sz.y + 4),
                          IM_COL32(24, 115, 58, 215), 5.0f);
        dl->AddText(ImVec2(px, pillY), IM_COL32(230, 255, 236, 255), hmPill);
    }
}

void TopoForgeApp::tickAndRender() {
    auto now = std::chrono::steady_clock::now();
    double curSec = std::chrono::duration<double>(now.time_since_epoch()).count();
    double dt = (m_lastFrameTime > 0.0) ? std::clamp(curSec - m_lastFrameTime, 0.0001, 0.1) : 0.016;
    m_lastFrameTime = curSec;
    m_fpsSmoothed = m_fpsSmoothed * 0.92f + static_cast<float>(1.0 / dt) * 0.08f;
    if (m_toastTimer > 0.0) m_toastTimer = std::max(0.0, m_toastTimer - dt);

    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();

    handleShortcuts();
    handleViewportInput();
    rebuildLayerSubdivCaches();

    std::vector<SolidVertex> retopoTris;
    std::vector<LineVertex> depthLines;
    std::vector<LineVertex> overlayLines;
    buildRetopoRenderBuffers(retopoTris, depthLines, overlayLines);

    m_renderer.beginFrame(m_camera, m_renderSettings);
    m_renderer.drawScene(m_refMesh, m_camera, m_renderSettings, retopoTris, overlayLines, depthLines);

    drawTopMenuBar();
    drawLeftToolDock();
    drawRightInspectorDock();
    drawBottomStatusBar();
    drawViewport2DOverlay();

    ImGui::Render();
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    m_renderer.endFrame(true);
}

} // namespace tf
