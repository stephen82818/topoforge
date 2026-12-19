#include "core/project_io.h"

#include <fstream>
#include <iomanip>
#include <sstream>

namespace tf {

namespace {

std::string trimLine(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string readRest(std::istringstream& ss) {
    std::string rest;
    std::getline(ss, rest);
    return trimLine(rest);
}

} // namespace

bool saveProjectFile(const std::string& path,
                     const ProjectState& state,
                     const RetopoDocument& doc,
                     std::string& outError) {
    std::ofstream f(path, std::ios::out | std::ios::trunc);
    if (!f) {
        outError = "Failed to open project file for writing: " + path;
        return false;
    }

    f << std::setprecision(9);
    f << "TOPOFORGE_PROJECT 1\n";

    if (state.refFromFile && !state.refFilePath.empty()) {
        f << "REF_FILE " << state.refFilePath << "\n";
    } else {
        f << "REF_PRESET " << state.refPreset << "\n";
    }
    f << "FEATURE_ANGLE " << state.featureAngleDeg << "\n";

    const Camera& c = state.camera;
    f << "CAMERA " << c.target.x << " " << c.target.y << " " << c.target.z << " "
      << c.yaw << " " << c.pitch << " " << c.distance << " "
      << c.fovYDeg << " " << (c.orthographic ? 1 : 0) << "\n";

    f << "DOC " << doc.activeLayerIndex() << " "
      << (doc.soloActive ? 1 : 0) << " "
      << (doc.symmetryX ? 1 : 0) << " "
      << doc.symmetryWeldTol << "\n";

    f << "SUBDIV " << (state.subdiv.enabled ? 1 : 0) << " "
      << state.subdiv.levels << " "
      << (state.subdiv.shrinkwrapPreview ? 1 : 0) << " "
      << state.subdiv.deviationMaxScale << "\n";

    f << "DISPLAY " << state.refShadingMode << " "
      << state.refOpacity << " "
      << state.retopoOpacity << " "
      << (state.showFeatureEdges ? 1 : 0) << " "
      << (state.showControlCageInSubdiv ? 1 : 0) << " "
      << (state.showDeviationHeatmap ? 1 : 0) << "\n";

    for (const auto& layer : doc.layers()) {
        f << "LAYER_BEGIN\n";
        f << "NAME " << (layer.name.empty() ? "Layer" : layer.name) << "\n";
        f << "FLAGS " << (layer.visible ? 1 : 0) << " " << (layer.locked ? 1 : 0) << "\n";
        f << "COLOR " << layer.color.x << " " << layer.color.y << " "
          << layer.color.z << " " << layer.color.w << "\n";

        const auto& verts = layer.mesh.vertices();
        std::vector<uint32_t> remap(verts.size(), UINT32_MAX);
        uint32_t nextIdx = 0;
        for (uint32_t i = 0; i < verts.size(); ++i) {
            if (!verts[i].alive) continue;
            remap[i] = nextIdx++;
            const Vec3f& p = verts[i].pos;
            f << "V " << p.x << " " << p.y << " " << p.z << "\n";
        }

        for (const auto& face : layer.mesh.faces()) {
            if (!face.alive || face.verts.size() < 3) continue;
            bool ok = true;
            for (uint32_t vi : face.verts) {
                if (vi >= remap.size() || remap[vi] == UINT32_MAX) { ok = false; break; }
            }
            if (!ok) continue;
            f << "F " << face.verts.size();
            for (uint32_t vi : face.verts) f << " " << remap[vi];
            f << "\n";
        }

        for (const auto& [ek, w] : layer.mesh.creases()) {
            if (w <= 0.0f) continue;
            if (ek.a < remap.size() && ek.b < remap.size() &&
                remap[ek.a] != UINT32_MAX && remap[ek.b] != UINT32_MAX) {
                f << "C " << remap[ek.a] << " " << remap[ek.b] << " " << w << "\n";
            }
        }

        for (const Vec3f& dp : layer.mesh.pendingDots) {
            f << "DOT " << dp.x << " " << dp.y << " " << dp.z << "\n";
        }

        f << "LAYER_END\n";
    }

    return static_cast<bool>(f);
}

bool loadProjectFile(const std::string& path,
                     ProjectState& outState,
                     RetopoDocument& outDoc,
                     std::string& outError) {
    std::ifstream f(path);
    if (!f) {
        outError = "Failed to open project file: " + path;
        return false;
    }

    std::string header;
    if (!std::getline(f, header) || header.rfind("TOPOFORGE_PROJECT", 0) != 0) {
        outError = "Not a valid TopoForge project (.tfg) file.";
        return false;
    }

    ProjectState state{};
    std::vector<RetopoLayer> loadedLayers;
    int activeLayerIdx = 0;
    bool soloActive = false;
    bool symmetryX = false;
    float symmetryTol = 0.015f;

    bool inLayer = false;
    RetopoLayer curLayer;

    std::string line;
    while (std::getline(f, line)) {
        line = trimLine(line);
        if (line.empty() || line[0] == '#') continue;

        std::istringstream ss(line);
        std::string tag;
        ss >> tag;

        if (!inLayer) {
            if (tag == "REF_FILE") {
                state.refFromFile = true;
                state.refFilePath = readRest(ss);
            } else if (tag == "REF_PRESET") {
                state.refFromFile = false;
                ss >> state.refPreset;
            } else if (tag == "FEATURE_ANGLE") {
                ss >> state.featureAngleDeg;
            } else if (tag == "CAMERA") {
                int ortho = 0;
                ss >> state.camera.target.x >> state.camera.target.y >> state.camera.target.z
                   >> state.camera.yaw >> state.camera.pitch >> state.camera.distance
                   >> state.camera.fovYDeg >> ortho;
                state.camera.orthographic = (ortho != 0);
            } else if (tag == "DOC") {
                int solo = 0, sym = 0;
                ss >> activeLayerIdx >> solo >> sym >> symmetryTol;
                soloActive = (solo != 0);
                symmetryX = (sym != 0);
            } else if (tag == "SUBDIV") {
                int en = 0, sw = 0;
                ss >> en >> state.subdiv.levels >> sw >> state.subdiv.deviationMaxScale;
                state.subdiv.enabled = (en != 0);
                state.subdiv.shrinkwrapPreview = (sw != 0);
            } else if (tag == "DISPLAY") {
                int fe = 1, cage = 1, hm = 0;
                ss >> state.refShadingMode >> state.refOpacity >> state.retopoOpacity >> fe >> cage >> hm;
                state.showFeatureEdges = (fe != 0);
                state.showControlCageInSubdiv = (cage != 0);
                state.showDeviationHeatmap = (hm != 0);
            } else if (tag == "LAYER_BEGIN") {
                inLayer = true;
                curLayer = RetopoLayer{};
            }
        } else {
            if (tag == "NAME") {
                curLayer.name = readRest(ss);
            } else if (tag == "FLAGS") {
                int vis = 1, lck = 0;
                ss >> vis >> lck;
                curLayer.visible = (vis != 0);
                curLayer.locked = (lck != 0);
            } else if (tag == "COLOR") {
                ss >> curLayer.color.x >> curLayer.color.y >> curLayer.color.z >> curLayer.color.w;
            } else if (tag == "V") {
                Vec3f p{};
                ss >> p.x >> p.y >> p.z;
                curLayer.mesh.addVertex(p);
            } else if (tag == "F") {
                size_t cnt = 0;
                ss >> cnt;
                std::vector<uint32_t> fv;
                fv.reserve(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    uint32_t idx = 0;
                    if (ss >> idx) fv.push_back(idx);
                }
                if (fv.size() >= 3) curLayer.mesh.addFace(fv);
            } else if (tag == "C") {
                uint32_t a = 0, b = 0;
                float w = 0.0f;
                ss >> a >> b >> w;
                curLayer.mesh.setEdgeCrease(a, b, w);
            } else if (tag == "DOT") {
                Vec3f p{};
                ss >> p.x >> p.y >> p.z;
                curLayer.mesh.pendingDots.push_back(p);
            } else if (tag == "LAYER_END") {
                curLayer.mesh.computeNormals();
                curLayer.mesh.bumpRevision();
                loadedLayers.push_back(std::move(curLayer));
                inLayer = false;
            }
        }
    }

    outDoc.reset();
    if (!loadedLayers.empty()) {
        uint64_t nextId = 1000;
        for (auto& l : loadedLayers) l.id = nextId++;
        outDoc.layers() = std::move(loadedLayers);
    }
    outDoc.setActiveLayer(std::clamp(activeLayerIdx, 0, outDoc.layerCount() - 1));
    outDoc.soloActive = soloActive;
    outDoc.symmetryX = symmetryX;
    outDoc.symmetryWeldTol = symmetryTol;

    outState = state;
    return true;
}

} // namespace tf
