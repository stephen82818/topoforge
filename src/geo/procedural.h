#pragma once

#include "geo/mesh_io.h"

namespace tf {

enum class ProceduralPreset {
    MechHousing,       // ~130K tris crisp hard-surface chassis w/ bevels, recessed panels, cylindrical bore
    PrecisionTurbine,  // ~260K tris cylindrical flange + ribs + sharp fillets
    MassiveStressTest  // ~1.0M tris beveled hard-surface armor shell for massive-mesh benchmarking
};

RawTriMesh generateProceduralMesh(ProceduralPreset preset);

} // namespace tf
