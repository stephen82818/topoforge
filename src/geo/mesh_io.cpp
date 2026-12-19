#include "geo/mesh_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace tf {

namespace {

std::string toLowerExt(const std::string& path) {
    auto dotPos = path.find_last_of('.');
    if (dotPos == std::string::npos) return {};
    std::string ext = path.substr(dotPos);
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

bool readFileBytes(const std::string& path, std::vector<char>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(out.data(), sz));
}

struct QuantKey {
    int64_t x, y, z;
    bool operator==(const QuantKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct QuantHash {
    size_t operator()(const QuantKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ull
                   ^ static_cast<uint64_t>(k.y) * 19349663ull
                   ^ static_cast<uint64_t>(k.z) * 83492791ull;
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

// Weld coincident vertices (used for STL triangle soup so smooth normals & dihedral feature edges work)
void weldVertices(std::vector<Vec3f>& positions, std::vector<uint32_t>& indices, float eps = 1e-5f) {
    std::unordered_map<QuantKey, uint32_t, QuantHash> map;
    map.reserve(positions.size() / 2 + 16);
    std::vector<Vec3f> welded;
    welded.reserve(positions.size() / 2 + 16);
    std::vector<uint32_t> remap(positions.size());

    double invEps = 1.0 / static_cast<double>(eps);
    for (size_t i = 0; i < positions.size(); ++i) {
        const Vec3f& p = positions[i];
        QuantKey key{
            static_cast<int64_t>(std::llround(p.x * invEps)),
            static_cast<int64_t>(std::llround(p.y * invEps)),
            static_cast<int64_t>(std::llround(p.z * invEps))
        };
        auto it = map.find(key);
        if (it == map.end()) {
            uint32_t newIdx = static_cast<uint32_t>(welded.size());
            welded.push_back(p);
            map.emplace(key, newIdx);
            remap[i] = newIdx;
        } else {
            remap[i] = it->second;
        }
    }
    for (uint32_t& idx : indices) idx = remap[idx];
    positions = std::move(welded);
}

inline void skipSpaces(const char*& p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
}

inline float parseFastFloat(const char*& p, const char* end) {
    skipSpaces(p, end);
    char* next = nullptr;
    float v = std::strtof(p, &next);
    if (next == p) return 0.0f;
    p = next;
    return v;
}

RawTriMesh loadObj(const std::string& path) {
    RawTriMesh out;
    std::vector<char> buf;
    if (!readFileBytes(path, buf)) {
        out.error = "Failed to open OBJ file: " + path;
        return out;
    }
    buf.push_back('\0');
    const char* p = buf.data();
    const char* end = buf.data() + buf.size() - 1;

    out.positions.reserve(buf.size() / 48);
    out.indices.reserve(buf.size() / 24);
    std::vector<uint32_t> faceVerts;
    faceVerts.reserve(16);

    while (p < end) {
        skipSpaces(p, end);
        if (p >= end) break;
        if (p[0] == 'v' && (p[1] == ' ' || p[1] == '\t')) {
            p += 2;
            float x = parseFastFloat(p, end);
            float y = parseFastFloat(p, end);
            float z = parseFastFloat(p, end);
            out.positions.emplace_back(x, y, z);
        } else if (p[0] == 'f' && (p[1] == ' ' || p[1] == '\t')) {
            p += 2;
            faceVerts.clear();
            const int64_t vCount = static_cast<int64_t>(out.positions.size());
            while (p < end && *p != '\n' && *p != '\r') {
                skipSpaces(p, end);
                if (p >= end || *p == '\n' || *p == '\r' || *p == '#') break;
                char* next = nullptr;
                long idx = std::strtol(p, &next, 10);
                if (next == p) {
                    while (p < end && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
                    continue;
                }
                p = next;
                // Skip /vt/vn
                while (p < end && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;

                int64_t resolved = (idx > 0) ? (idx - 1) : (vCount + idx);
                if (resolved >= 0 && resolved < vCount) {
                    faceVerts.push_back(static_cast<uint32_t>(resolved));
                }
            }
            if (faceVerts.size() >= 3) {
                for (size_t i = 1; i + 1 < faceVerts.size(); ++i) {
                    out.indices.push_back(faceVerts[0]);
                    out.indices.push_back(faceVerts[i]);
                    out.indices.push_back(faceVerts[i + 1]);
                }
            }
        }
        // Advance to next line
        while (p < end && *p != '\n') ++p;
        if (p < end && *p == '\n') ++p;
    }

    if (out.indices.empty()) out.error = "OBJ contained no valid triangles.";
    return out;
}

RawTriMesh loadStl(const std::string& path) {
    RawTriMesh out;
    std::vector<char> buf;
    if (!readFileBytes(path, buf)) {
        out.error = "Failed to open STL file: " + path;
        return out;
    }

    // Check binary STL size match first
    bool isBinary = false;
    if (buf.size() >= 84) {
        uint32_t triCount = 0;
        std::memcpy(&triCount, buf.data() + 80, sizeof(uint32_t));
        size_t expected = 84ull + static_cast<size_t>(triCount) * 50ull;
        if (expected == buf.size() && triCount > 0) isBinary = true;
    }

    if (isBinary) {
        uint32_t triCount = 0;
        std::memcpy(&triCount, buf.data() + 80, sizeof(uint32_t));
        out.positions.resize(static_cast<size_t>(triCount) * 3);
        out.indices.resize(static_cast<size_t>(triCount) * 3);
        const char* ptr = buf.data() + 84;
        for (uint32_t t = 0; t < triCount; ++t) {
            ptr += 12; // skip facet normal
            Vec3f v0, v1, v2;
            std::memcpy(&v0, ptr + 0, 12);
            std::memcpy(&v1, ptr + 12, 12);
            std::memcpy(&v2, ptr + 24, 12);
            ptr += 36 + 2; // vertices + attribute byte count
            out.positions[t * 3 + 0] = v0;
            out.positions[t * 3 + 1] = v1;
            out.positions[t * 3 + 2] = v2;
            out.indices[t * 3 + 0] = t * 3 + 0;
            out.indices[t * 3 + 1] = t * 3 + 1;
            out.indices[t * 3 + 2] = t * 3 + 2;
        }
    } else {
        // ASCII STL
        std::istringstream ss(std::string(buf.data(), buf.size()));
        std::string tok;
        while (ss >> tok) {
            if (tok == "vertex") {
                Vec3f v;
                if (ss >> v.x >> v.y >> v.z) {
                    out.indices.push_back(static_cast<uint32_t>(out.positions.size()));
                    out.positions.push_back(v);
                }
            }
        }
        if (out.indices.size() % 3 != 0) {
            out.indices.resize((out.indices.size() / 3) * 3);
        }
    }

    if (out.indices.empty()) {
        out.error = "STL contained no valid triangles.";
        return out;
    }
    weldVertices(out.positions, out.indices, 1e-5f);
    return out;
}

size_t plyTypeSize(const std::string& t) {
    if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
    if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
    if (t == "int" || t == "uint" || t == "float" || t == "int32" || t == "uint32" || t == "float32") return 4;
    if (t == "double" || t == "float64") return 8;
    return 0;
}

double readPlyScalarBin(const char*& ptr, const std::string& t) {
    if (t == "float" || t == "float32") { float v; std::memcpy(&v, ptr, 4); ptr += 4; return v; }
    if (t == "double" || t == "float64") { double v; std::memcpy(&v, ptr, 8); ptr += 8; return v; }
    if (t == "uchar" || t == "uint8") { uint8_t v = static_cast<uint8_t>(*ptr++); return v; }
    if (t == "char" || t == "int8") { int8_t v = static_cast<int8_t>(*ptr++); return v; }
    if (t == "ushort" || t == "uint16") { uint16_t v; std::memcpy(&v, ptr, 2); ptr += 2; return v; }
    if (t == "short" || t == "int16") { int16_t v; std::memcpy(&v, ptr, 2); ptr += 2; return v; }
    if (t == "uint" || t == "uint32") { uint32_t v; std::memcpy(&v, ptr, 4); ptr += 4; return v; }
    if (t == "int" || t == "int32") { int32_t v; std::memcpy(&v, ptr, 4); ptr += 4; return v; }
    return 0.0;
}

RawTriMesh loadPly(const std::string& path) {
    RawTriMesh out;
    std::vector<char> buf;
    if (!readFileBytes(path, buf)) {
        out.error = "Failed to open PLY file: " + path;
        return out;
    }

    // Find end_header
    const std::string marker = "end_header";
    auto it = std::search(buf.begin(), buf.end(), marker.begin(), marker.end());
    if (it == buf.end()) {
        out.error = "Invalid PLY header.";
        return out;
    }
    size_t headerEnd = static_cast<size_t>(it - buf.begin()) + marker.size();
    while (headerEnd < buf.size() && (buf[headerEnd] == '\r' || buf[headerEnd] == '\n')) {
        ++headerEnd;
        if (buf[headerEnd - 1] == '\n') break;
    }

    std::istringstream hs(std::string(buf.data(), headerEnd));
    std::string line;
    bool isBinaryLE = false;
    bool isAscii = false;
    size_t vertexCount = 0, faceCount = 0;
    enum class Elem { None, Vertex, Face, Other } curElem = Elem::None;
    struct Prop { std::string type, name; };
    std::vector<Prop> vertProps;
    std::string faceCountType = "uchar", faceIdxType = "int";

    while (std::getline(hs, line)) {
        std::istringstream ls(line);
        std::string cmd;
        ls >> cmd;
        if (cmd == "format") {
            std::string fmt;
            ls >> fmt;
            if (fmt == "ascii") isAscii = true;
            else if (fmt == "binary_little_endian") isBinaryLE = true;
        } else if (cmd == "element") {
            std::string name; size_t cnt = 0;
            ls >> name >> cnt;
            if (name == "vertex") { curElem = Elem::Vertex; vertexCount = cnt; }
            else if (name == "face") { curElem = Elem::Face; faceCount = cnt; }
            else curElem = Elem::Other;
        } else if (cmd == "property") {
            if (curElem == Elem::Vertex) {
                std::string t, n;
                ls >> t >> n;
                vertProps.push_back({t, n});
            } else if (curElem == Elem::Face) {
                std::string kind;
                ls >> kind;
                if (kind == "list") {
                    ls >> faceCountType >> faceIdxType;
                }
            }
        }
    }

    if (!isAscii && !isBinaryLE) {
        out.error = "Unsupported PLY format (only ASCII and binary_little_endian supported).";
        return out;
    }

    out.positions.resize(vertexCount);
    out.indices.reserve(faceCount * 3);

    if (isBinaryLE) {
        const char* ptr = buf.data() + headerEnd;
        const char* end = buf.data() + buf.size();
        for (size_t v = 0; v < vertexCount && ptr < end; ++v) {
            Vec3f pos{};
            for (const auto& pr : vertProps) {
                double val = readPlyScalarBin(ptr, pr.type);
                if (pr.name == "x") pos.x = static_cast<float>(val);
                else if (pr.name == "y") pos.y = static_cast<float>(val);
                else if (pr.name == "z") pos.z = static_cast<float>(val);
            }
            out.positions[v] = pos;
        }
        std::vector<uint32_t> fv;
        for (size_t f = 0; f < faceCount && ptr < end; ++f) {
            int cnt = static_cast<int>(readPlyScalarBin(ptr, faceCountType));
            fv.clear();
            for (int k = 0; k < cnt && ptr < end; ++k) {
                uint32_t idx = static_cast<uint32_t>(readPlyScalarBin(ptr, faceIdxType));
                if (idx < vertexCount) fv.push_back(idx);
            }
            for (size_t i = 1; i + 1 < fv.size(); ++i) {
                out.indices.push_back(fv[0]);
                out.indices.push_back(fv[i]);
                out.indices.push_back(fv[i + 1]);
            }
        }
    } else {
        std::istringstream ds(std::string(buf.data() + headerEnd, buf.size() - headerEnd));
        for (size_t v = 0; v < vertexCount; ++v) {
            Vec3f pos{};
            for (const auto& pr : vertProps) {
                double val = 0.0;
                ds >> val;
                if (pr.name == "x") pos.x = static_cast<float>(val);
                else if (pr.name == "y") pos.y = static_cast<float>(val);
                else if (pr.name == "z") pos.z = static_cast<float>(val);
            }
            out.positions[v] = pos;
        }
        std::vector<uint32_t> fv;
        for (size_t f = 0; f < faceCount; ++f) {
            int cnt = 0;
            ds >> cnt;
            fv.clear();
            for (int k = 0; k < cnt; ++k) {
                uint32_t idx = 0;
                ds >> idx;
                if (idx < vertexCount) fv.push_back(idx);
            }
            for (size_t i = 1; i + 1 < fv.size(); ++i) {
                out.indices.push_back(fv[0]);
                out.indices.push_back(fv[i]);
                out.indices.push_back(fv[i + 1]);
            }
        }
    }

    if (out.indices.empty()) out.error = "PLY contained no valid faces.";
    return out;
}

} // namespace

RawTriMesh loadReferenceMeshFile(const std::string& path) {
    std::string ext = toLowerExt(path);
    if (ext == ".obj") return loadObj(path);
    if (ext == ".stl") return loadStl(path);
    if (ext == ".ply") return loadPly(path);
    RawTriMesh err;
    err.error = "Unsupported mesh extension: " + ext;
    return err;
}

bool exportLayersToObj(const std::string& path, const std::vector<ExportLayerMesh>& layers, std::string& outError) {
    std::ofstream f(path, std::ios::out | std::ios::trunc);
    if (!f) {
        outError = "Failed to open output file for writing: " + path;
        return false;
    }

    f << "# Exported by TopoForge (Hard-Surface Retopology)\n";
    uint64_t vertOffset = 1; // OBJ is 1-indexed

    for (const auto& layer : layers) {
        if (layer.positions.empty() || layer.faces.empty()) continue;
        std::string safeName = layer.name.empty() ? "Layer" : layer.name;
        for (char& c : safeName) {
            if (c == ' ' || c == '\t') c = '_';
        }
        f << "\no " << safeName << "\n";
        f << "g " << safeName << "\n";
        for (const Vec3f& p : layer.positions) {
            f << "v " << p.x << " " << p.y << " " << p.z << "\n";
        }
        for (const auto& face : layer.faces) {
            if (face.size() < 3) continue;
            f << "f";
            for (uint32_t idx : face) {
                f << " " << (vertOffset + idx);
            }
            f << "\n";
        }
        vertOffset += layer.positions.size();
    }

    return true;
}

} // namespace tf
