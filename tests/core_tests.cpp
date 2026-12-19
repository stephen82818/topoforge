#include "core/math.h"
#include "core/project_io.h"
#include "geo/bvh.h"
#include "geo/hard_surface.h"
#include "geo/mesh_io.h"
#include "geo/procedural.h"
#include "geo/ref_mesh.h"
#include "geo/retopo_mesh.h"
#include "geo/subdiv.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>

using namespace tf;

static void testOctahedralNormalRoundTrip() {
    Vec3f samples[] = {
        normalize(Vec3f{1, 0, 0}), normalize(Vec3f{0, 1, 0}), normalize(Vec3f{0, 0, -1}),
        normalize(Vec3f{0.37f, -0.82f, 0.44f}), normalize(Vec3f{-0.61f, -0.45f, -0.65f})
    };
    for (const Vec3f& n : samples) {
        Vec3f u = unpackNormalOct(packNormalOct(n));
        float err = (n - u).length();
        assert(err < 1e-3f);
    }
    std::cout << "[PASS] Octahedral normal packing round-trip\n";
}

static void testPcaBestFitPlane() {
    // Points lying on z = 2*x - y + 3 with tiny noise
    std::vector<Vec3f> pts;
    Vec3d trueN = normalize(Vec3d{2.0, -1.0, -1.0});
    for (int i = -4; i <= 4; ++i) {
        for (int j = -4; j <= 4; ++j) {
            float x = static_cast<float>(i) * 0.5f;
            float y = static_cast<float>(j) * 0.5f;
            float z = 2.0f * x - y + 3.0f;
            pts.push_back({x, y, z});
        }
    }
    Planed plane = fitBestPlanePCA(pts);
    double align = std::abs(dot(plane.normal, trueN));
    assert(align > 0.999999);
    std::cout << "[PASS] Double-precision PCA plane fit (alignment = " << align << ")\n";
}

static void testDynamicSubdivWithCreases() {
    // Build a unit cube control cage
    RetopoMesh cage;
    uint32_t v0 = cage.addVertex({-1, -1, -1});
    uint32_t v1 = cage.addVertex({ 1, -1, -1});
    uint32_t v2 = cage.addVertex({ 1,  1, -1});
    uint32_t v3 = cage.addVertex({-1,  1, -1});
    uint32_t v4 = cage.addVertex({-1, -1,  1});
    uint32_t v5 = cage.addVertex({ 1, -1,  1});
    uint32_t v6 = cage.addVertex({ 1,  1,  1});
    uint32_t v7 = cage.addVertex({-1,  1,  1});

    cage.addFace({v0, v3, v2, v1});
    cage.addFace({v4, v5, v6, v7});
    cage.addFace({v0, v1, v5, v4});
    cage.addFace({v2, v3, v7, v6});
    cage.addFace({v1, v2, v6, v5});
    cage.addFace({v3, v0, v4, v7});

    const uint32_t origVerts = cage.aliveVertexCount();
    const uint32_t origFaces = cage.aliveFaceCount();

    // 1. Smooth Dynamic SubD Level 2
    DynamicSubdivSettings s{};
    s.enabled = true;
    s.levels = 2;
    auto smoothOut = evaluateDynamicSubdiv(cage, s, nullptr);

    // Control cage must remain completely unbaked!
    assert(cage.aliveVertexCount() == origVerts);
    assert(cage.aliveFaceCount() == origFaces);
    assert(smoothOut.quads.size() == 6 * 16); // 6 quads * 4^2 = 96 quads

    // Smooth cube shrinks inward (corner distance < sqrt(3))
    float smoothMaxR = 0.0f;
    for (const Vec3f& p : smoothOut.positions) smoothMaxR = std::max(smoothMaxR, p.length());
    assert(smoothMaxR < 1.35f);

    // 2. Hard-Surface Creased Cube (all edges crease = 10.0) stays crisp at full radius sqrt(3)
    for (const auto& ek : cage.getAllUniqueEdges()) {
        cage.setEdgeCrease(ek.a, ek.b, 10.0f);
    }
    auto sharpOut = evaluateDynamicSubdiv(cage, s, nullptr);
    float sharpMaxR = 0.0f;
    for (const Vec3f& p : sharpOut.positions) sharpMaxR = std::max(sharpMaxR, p.length());
    assert(std::abs(sharpMaxR - std::sqrt(3.0f)) < 1e-4f);
    assert(cage.aliveVertexCount() == origVerts); // Still non-baked!

    std::cout << "[PASS] Dynamic Catmull-Clark SubD (smoothR=" << smoothMaxR
              << ", sharpCreaseR=" << sharpMaxR << ", eval=" << sharpOut.evalMs << " ms)\n";
}

static void testLayersEdgeLoopAndExport() {
    RetopoDocument doc;
    assert(doc.layerCount() == 1);

    // Build 2 quads on Layer 0
    auto& l0 = doc.activeLayer();
    uint32_t a = l0.mesh.addVertex({0, 0, 0});
    uint32_t b = l0.mesh.addVertex({1, 0, 0});
    uint32_t c = l0.mesh.addVertex({2, 0, 0});
    uint32_t d = l0.mesh.addVertex({0, 0, 1});
    uint32_t e = l0.mesh.addVertex({1, 0, 1});
    uint32_t f = l0.mesh.addVertex({2, 0, 1});
    l0.mesh.addFace({a, b, e, d});
    l0.mesh.addFace({b, c, f, e});
    assert(l0.mesh.quadCount() == 2);

    // Insert edge loop across (a, b) -> splits both quads into 4 quads!
    auto preview = l0.mesh.computeEdgeLoopPreview(a, d, 0.5f, nullptr);
    assert(preview.faces.size() == 2);
    assert(l0.mesh.insertEdgeLoop(preview, nullptr));
    assert(l0.mesh.quadCount() == 4);

    // Lock Layer 0 and add Layer 1
    l0.locked = true;
    assert(!doc.canEditActiveLayer());
    doc.addLayer("Armor_Trim");
    assert(doc.layerCount() == 2);
    assert(doc.canEditActiveLayer());

    // Edit Layer 1 and verify Layer 0 is untouched
    auto& l1 = doc.activeLayer();
    uint32_t x0 = l1.mesh.addVertex({0, 1, 0});
    uint32_t x1 = l1.mesh.addVertex({1, 1, 0});
    uint32_t x2 = l1.mesh.addVertex({1, 1, 1});
    uint32_t x3 = l1.mesh.addVertex({0, 1, 1});
    l1.mesh.addFace({x0, x1, x2, x3});
    assert(doc.layers()[0].mesh.quadCount() == 4);
    assert(doc.layers()[1].mesh.quadCount() == 1);

    // Test multi-layer OBJ export payload
    auto exported = doc.gatherExportLayers(false);
    assert(exported.size() == 2);

    // Test Undo restores back before addLayer / edits cleanly
    doc.pushUndo("Before delete");
    doc.deleteLayer(1);
    assert(doc.layerCount() == 1);
    assert(doc.undo());
    assert(doc.layerCount() == 2);

    std::cout << "[PASS] Multi-layer isolation, edge-loop insertion, and Undo/Redo\n";
}

static void testMultiCutLoopDissolveAndBorderExtrude() {
    RetopoMesh m;
    // Create a 2x1 quad strip
    uint32_t v0 = m.addVertex({0, 0, 0});
    uint32_t v1 = m.addVertex({2, 0, 0});
    uint32_t v2 = m.addVertex({2, 0, 1});
    uint32_t v3 = m.addVertex({0, 0, 1});
    m.addFace({v0, v1, v2, v3});
    assert(m.quadCount() == 1);

    // 1. Multi-cut: insert 3 evenly spaced parallel loops across (v0, v1) -> 1 quad becomes 4 quads!
    assert(m.insertMultiEdgeLoop(v0, v1, 0.5f, 3, true, nullptr, false));
    assert(m.quadCount() == 4);

    // 2. Find an interior edge loop and verify even-space + crease + dissolve cleanly removes it (4 -> 3 quads!)
    auto edges = m.getAllUniqueEdges();
    EdgeLoopChain interiorLoop;
    for (const auto& ek : edges) {
        if (!m.isBoundaryEdge(ek.a, ek.b)) {
            interiorLoop = m.findEdgeLoopChain(ek.a, ek.b);
            if (!interiorLoop.empty()) break;
        }
    }
    assert(!interiorLoop.empty() && !interiorLoop.isBorder);
    m.setLoopCrease(interiorLoop, 8.0f);
    assert(m.getEdgeCrease(interiorLoop.edges[0].a, interiorLoop.edges[0].b) > 7.5f);
    m.evenSpaceLoop(interiorLoop, nullptr);

    assert(m.dissolveEdgeLoop(interiorLoop));
    assert(m.quadCount() == 3);

    // 3. Find border loop and extrude outward cleanly (+8 quads along perimeter of 3-quad strip)
    EdgeLoopChain borderLoop;
    for (const auto& ek : m.getAllUniqueEdges()) {
        if (m.isBoundaryEdge(ek.a, ek.b)) {
            borderLoop = m.findEdgeLoopChain(ek.a, ek.b);
            break;
        }
    }
    assert(!borderLoop.empty() && borderLoop.isBorder && borderLoop.closed);
    uint32_t beforeQuads = m.quadCount();
    assert(m.extrudeBorderLoop(borderLoop, 0.25f, nullptr));
    assert(m.quadCount() == beforeQuads + borderLoop.edges.size());

    // 4. Delete Quad Ring across an interior edge -> cleanly removes that strip of quads
    uint32_t preRingQuads = m.quadCount();
    for (const auto& ek : m.getAllUniqueEdges()) {
        if (!m.isBoundaryEdge(ek.a, ek.b)) {
            assert(m.deleteQuadRing(ek.a, ek.b));
            break;
        }
    }
    assert(m.quadCount() < preRingQuads);

    std::cout << "[PASS] Multi-cut loops (3 cuts), loop crease/even-space, dissolve, border extrude, and delete quad ring\n";
}

static void testProjectSaveAndLoadRoundTrip() {
    RetopoDocument doc;
    doc.symmetryX = true;
    doc.soloActive = false;

    auto& l0 = doc.activeLayer();
    l0.name = "Hull_Panel";
    l0.locked = true;
    l0.color = {0.2f, 0.7f, 0.9f, 1.0f};
    uint32_t a = l0.mesh.addVertex({0, 0, 0});
    uint32_t b = l0.mesh.addVertex({1, 0, 0});
    uint32_t c = l0.mesh.addVertex({1, 1, 0});
    uint32_t d = l0.mesh.addVertex({0, 1, 0});
    l0.mesh.addFace({a, b, c, d});
    l0.mesh.setEdgeCrease(a, b, 7.5f);
    l0.mesh.pendingDots.push_back({0.5f, 0.5f, 0.1f});

    doc.addLayer("Rim_Bevel");
    auto& l1 = doc.activeLayer();
    l1.visible = false;
    uint32_t p0 = l1.mesh.addVertex({2, 0, 0});
    uint32_t p1 = l1.mesh.addVertex({3, 0, 0});
    uint32_t p2 = l1.mesh.addVertex({3, 1, 0});
    uint32_t p3 = l1.mesh.addVertex({2, 1, 0});
    l1.mesh.addFace({p0, p1, p2, p3});

    ProjectState st{};
    st.refFromFile = false;
    st.refPreset = 1;
    st.featureAngleDeg = 28.5f;
    st.refOpacity = 0.42f;
    st.retopoOpacity = 0.85f;
    st.subdiv.enabled = true;
    st.subdiv.levels = 3;
    st.camera.yaw = 1.23f;
    st.camera.distance = 6.5f;

    std::string tmpPath = "build/test_roundtrip.tfg";
    std::string err;
    assert(saveProjectFile(tmpPath, st, doc, err));

    ProjectState loadedSt{};
    RetopoDocument loadedDoc;
    assert(loadProjectFile(tmpPath, loadedSt, loadedDoc, err));

    assert(loadedDoc.layerCount() == 2);
    assert(loadedDoc.activeLayerIndex() == 1);
    assert(loadedDoc.symmetryX == true);
    assert(loadedDoc.layers()[0].name == "Hull_Panel");
    assert(loadedDoc.layers()[0].locked == true);
    assert(loadedDoc.layers()[0].mesh.quadCount() == 1);
    assert(std::abs(loadedDoc.layers()[0].mesh.getEdgeCrease(0, 1) - 7.5f) < 1e-4f);
    assert(loadedDoc.layers()[0].mesh.pendingDots.size() == 1);
    assert(loadedDoc.layers()[1].name == "Rim_Bevel");
    assert(loadedDoc.layers()[1].visible == false);
    assert(std::abs(loadedSt.refOpacity - 0.42f) < 1e-4f);
    assert(loadedSt.subdiv.enabled == true && loadedSt.subdiv.levels == 3);
    assert(std::abs(loadedSt.camera.yaw - 1.23f) < 1e-4f);

    std::remove(tmpPath.c_str());
    std::cout << "[PASS] Project .tfg save/load round-trip (layers, creases, opacity, SubD, camera)\n";
}

static void testAlignFlowAndAxisDeNoise() {
    RetopoMesh m;
    // Create 5 wobbly hand-placed points roughly along X from 0..4 with Y noise
    uint32_t v0 = m.addVertex({0.0f,  0.00f, 0.0f});
    uint32_t v1 = m.addVertex({0.8f,  0.18f, 0.0f});
    uint32_t v2 = m.addVertex({2.3f, -0.15f, 0.0f});
    uint32_t v3 = m.addVertex({2.9f,  0.12f, 0.0f});
    uint32_t v4 = m.addVertex({4.0f,  0.00f, 0.0f});

    std::vector<uint32_t> row = {v0, v1, v2, v3, v4};
    m.alignVerticesToFlow(row, nullptr, true, false, false);

    // After Straighten + Even Space: all points should be collinear and evenly spaced!
    float d01 = (m.vertices()[v1].pos - m.vertices()[v0].pos).length();
    float d12 = (m.vertices()[v2].pos - m.vertices()[v1].pos).length();
    float d23 = (m.vertices()[v3].pos - m.vertices()[v2].pos).length();
    float d34 = (m.vertices()[v4].pos - m.vertices()[v3].pos).length();
    assert(std::abs(d01 - d12) < 1e-3f && std::abs(d12 - d23) < 1e-3f && std::abs(d23 - d34) < 1e-3f);

    // Axis align Y -> all Y coords identical
    m.alignVerticesToAxis(row, 1, nullptr, false);
    float y0 = m.vertices()[v0].pos.y;
    for (uint32_t vi : row) assert(std::abs(m.vertices()[vi].pos.y - y0) < 1e-5f);

    std::cout << "[PASS] PCA Align Flow (straighten + even-space) and Axis Align\n";
}

static void testPolyModelOperators() {
    RetopoMesh m;
    uint32_t v0 = m.addVertex({0, 0, 0});
    uint32_t v1 = m.addVertex({1, 0, 0});
    uint32_t v2 = m.addVertex({1, 0, 1});
    uint32_t v3 = m.addVertex({0, 0, 1});
    uint32_t f0 = m.addFace({v0, v1, v2, v3});
    assert(m.quadCount() == 1);

    // 1. Inset single quad -> 1 inner quad + 4 rim quads = 5 quads
    std::vector<uint32_t> innerFaces;
    assert(m.insetFaces({f0}, 0.25f, &innerFaces));
    assert(m.quadCount() == 5);
    assert(innerFaces.size() == 1);

    // 2. Extrude inner quad -> +4 wall quads = 9 quads
    std::vector<uint32_t> extFaces;
    assert(m.extrudeFaces(innerFaces, 0.35f, &extFaces));
    assert(m.quadCount() == 9);
    assert(extFaces.size() == 1);

    // 3. Solidify open single-quad panel -> front (1) + back (1) + 4 rim quads = 6 closed box quads!
    RetopoMesh panel;
    uint32_t a = panel.addVertex({0, 0, 0});
    uint32_t b = panel.addVertex({1, 0, 0});
    uint32_t c = panel.addVertex({1, 0, 1});
    uint32_t d = panel.addVertex({0, 0, 1});
    panel.addFace({a, b, c, d});
    assert(panel.solidifyMesh(0.15f));
    assert(panel.quadCount() == 6);
    assert(panel.getDirectedBoundaryEdges().empty()); // completely watertight 3D solid shell!

    // 4. Weld 2 vertices to center
    assert(panel.weldVerticesToCenter({a, b}));
    assert(panel.aliveVertexCount() == 7);

    // 5. Split selected faces to a brand-new isolated layer (with crease preservation + undo!)
    RetopoDocument splitDoc;
    auto& base = splitDoc.activeLayer().mesh;
    uint32_t s0 = base.addVertex({0, 0, 0});
    uint32_t s1 = base.addVertex({1, 0, 0});
    uint32_t s2 = base.addVertex({2, 0, 0});
    uint32_t s3 = base.addVertex({0, 0, 1});
    uint32_t s4 = base.addVertex({1, 0, 1});
    uint32_t s5 = base.addVertex({2, 0, 1});
    uint32_t q0 = base.addFace({s0, s1, s4, s3});
    uint32_t q1 = base.addFace({s1, s2, s5, s4});
    base.setEdgeCrease(s1, s2, 6.0f);
    base.faces()[q1].selected = true;
    int splitIdx = splitDoc.splitSelectionToNewLayer("Split_Section");
    assert(splitIdx == 1 && splitDoc.layerCount() == 2);
    assert(splitDoc.layers()[0].mesh.quadCount() == 1);
    assert(splitDoc.layers()[1].mesh.quadCount() == 1);
    assert(splitDoc.layers()[1].mesh.creases().size() == 1);
    assert(splitDoc.undo());
    assert(splitDoc.layerCount() == 1 && splitDoc.layers()[0].mesh.quadCount() == 2);

    std::cout << "[PASS] PolyModel operators (Inset, Extrude, Solidify, Weld, Split-to-Layer)\n";
}

static void testMassiveMeshBVHBenchmark() {
    auto tGen0 = std::chrono::steady_clock::now();
    RawTriMesh raw = generateProceduralMesh(ProceduralPreset::MassiveStressTest);
    auto tGen1 = std::chrono::steady_clock::now();
    double genMs = std::chrono::duration<double, std::milli>(tGen1 - tGen0).count();

    RefMesh ref;
    ref.setMesh(std::move(raw.positions), std::move(raw.indices), "Stress1M");
    assert(ref.triangleCount() > 1000000);
    assert(!ref.featureEdges().empty());

    // Benchmark 2,000 raycasts + 2,000 closest-point queries against >1,000,000 triangles
    constexpr int kQueries = 2000;
    int rayHits = 0;
    auto tRay0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kQueries; ++i) {
        float ang = static_cast<float>(i) * 0.0137f;
        Vec3f origin{std::cos(ang) * 4.0f, std::sin(ang * 0.7f) * 2.0f, std::sin(ang) * 4.0f};
        Rayf ray(origin, -origin);
        if (ref.raycast(ray).hit) rayHits++;
    }
    auto tRay1 = std::chrono::steady_clock::now();
    double rayUs = std::chrono::duration<double, std::micro>(tRay1 - tRay0).count() / kQueries;

    int cpHits = 0;
    auto tCp0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kQueries; ++i) {
        float ang = static_cast<float>(i) * 0.0211f;
        Vec3f q{std::cos(ang) * 1.9f, std::sin(ang * 1.3f) * 1.1f, std::sin(ang) * 1.5f};
        if (ref.closestPoint(q).valid) cpHits++;
    }
    auto tCp1 = std::chrono::steady_clock::now();
    double cpUs = std::chrono::duration<double, std::micro>(tCp1 - tCp0).count() / kQueries;

    assert(rayHits > kQueries * 0.9);
    assert(cpHits == kQueries);

    std::printf("[PASS] Massive Mesh Benchmark: %u tris | Gen: %.1f ms | BVH: %.1f ms | Features: %zu (%.1f ms) | Chunks: %zu | Raycast: %.2f us | ClosestPt: %.2f us\n",
                ref.triangleCount(), genMs, ref.bvhBuildMs(), ref.featureEdges().size(),
                ref.featureDetectMs(), ref.chunks().size(), rayUs, cpUs);
}

int main() {
    std::cout << "=== TopoForge Core Verification & Massive-Mesh Benchmark ===\n";
    testOctahedralNormalRoundTrip();
    testPcaBestFitPlane();
    testDynamicSubdivWithCreases();
    testLayersEdgeLoopAndExport();
    testMultiCutLoopDissolveAndBorderExtrude();
    testProjectSaveAndLoadRoundTrip();
    testAlignFlowAndAxisDeNoise();
    testPolyModelOperators();
    testMassiveMeshBVHBenchmark();
    std::cout << "ALL TESTS PASSED!\n";
    return 0;
}
