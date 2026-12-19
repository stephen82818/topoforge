#pragma once

#include "geo/procedural.h"
#include "geo/retopo_mesh.h"
#include "geo/subdiv.h"
#include "render/camera.h"

#include <string>

namespace tf {

struct ProjectState {
    // Reference mesh source
    bool refFromFile = false;
    std::string refFilePath;
    int refPreset = static_cast<int>(ProceduralPreset::MechHousing);
    float featureAngleDeg = 32.0f;

    // Camera
    Camera camera;

    // Dynamic SubD & Display settings
    DynamicSubdivSettings subdiv;
    int refShadingMode = 1;
    float refOpacity = 1.0f;
    float retopoOpacity = 0.78f;
    bool showFeatureEdges = true;
    bool showControlCageInSubdiv = true;
    bool showDeviationHeatmap = false;
};

bool saveProjectFile(const std::string& path,
                     const ProjectState& state,
                     const RetopoDocument& doc,
                     std::string& outError);

bool loadProjectFile(const std::string& path,
                     ProjectState& outState,
                     RetopoDocument& outDoc,
                     std::string& outError);

} // namespace tf
