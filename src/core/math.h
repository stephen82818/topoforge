#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace tf {

constexpr float PI_F = 3.14159265358979323846f;
constexpr double PI_D = 3.14159265358979323846;
constexpr float DEG2RAD_F = PI_F / 180.0f;
constexpr float RAD2DEG_F = 180.0f / PI_F;

struct Vec2f {
    float x = 0.0f, y = 0.0f;
    constexpr Vec2f() = default;
    constexpr Vec2f(float x_, float y_) : x(x_), y(y_) {}
    Vec2f operator+(const Vec2f& o) const { return {x + o.x, y + o.y}; }
    Vec2f operator-(const Vec2f& o) const { return {x - o.x, y - o.y}; }
    Vec2f operator*(float s) const { return {x * s, y * s}; }
    Vec2f operator/(float s) const { return {x / s, y / s}; }
    float lengthSq() const { return x * x + y * y; }
    float length() const { return std::sqrt(lengthSq()); }
};

struct Vec3f {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    constexpr Vec3f() = default;
    constexpr Vec3f(float s) : x(s), y(s), z(s) {}
    constexpr Vec3f(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    float& operator[](int i) { return (&x)[i]; }
    float operator[](int i) const { return (&x)[i]; }

    Vec3f operator+(const Vec3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3f operator-(const Vec3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3f operator-() const { return {-x, -y, -z}; }
    Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3f operator/(float s) const { float inv = 1.0f / s; return {x * inv, y * inv, z * inv}; }
    Vec3f& operator+=(const Vec3f& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3f& operator-=(const Vec3f& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3f& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }

    float lengthSq() const { return x * x + y * y + z * z; }
    float length() const { return std::sqrt(lengthSq()); }
};

inline Vec3f operator*(float s, const Vec3f& v) { return v * s; }
inline float dot(const Vec3f& a, const Vec3f& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross(const Vec3f& a, const Vec3f& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3f normalize(const Vec3f& v) {
    float len = v.length();
    return len > 1e-12f ? v / len : Vec3f{0.0f, 1.0f, 0.0f};
}
inline Vec3f minVec(const Vec3f& a, const Vec3f& b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline Vec3f maxVec(const Vec3f& a, const Vec3f& b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
inline Vec3f lerp(const Vec3f& a, const Vec3f& b, float t) { return a + (b - a) * t; }

// Double-precision 3D vector for hard-surface fitting, snapping, and plane math
struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
    constexpr Vec3d() = default;
    constexpr Vec3d(double s) : x(s), y(s), z(s) {}
    constexpr Vec3d(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    explicit constexpr Vec3d(const Vec3f& v) : x(v.x), y(v.y), z(v.z) {}

    Vec3f toFloat() const { return {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)}; }

    double& operator[](int i) { return (&x)[i]; }
    double operator[](int i) const { return (&x)[i]; }

    Vec3d operator+(const Vec3d& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3d operator-(const Vec3d& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3d operator-() const { return {-x, -y, -z}; }
    Vec3d operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3d operator/(double s) const { double inv = 1.0 / s; return {x * inv, y * inv, z * inv}; }
    Vec3d& operator+=(const Vec3d& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3d& operator-=(const Vec3d& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3d& operator*=(double s) { x *= s; y *= s; z *= s; return *this; }

    double lengthSq() const { return x * x + y * y + z * z; }
    double length() const { return std::sqrt(lengthSq()); }
};

inline Vec3d operator*(double s, const Vec3d& v) { return v * s; }
inline double dot(const Vec3d& a, const Vec3d& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d cross(const Vec3d& a, const Vec3d& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3d normalize(const Vec3d& v) {
    double len = v.length();
    return len > 1e-15 ? v / len : Vec3d{0.0, 1.0, 0.0};
}

struct Vec4f {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
    constexpr Vec4f() = default;
    constexpr Vec4f(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4f(const Vec3f& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
};

// Column-major 4x4 matrix (matches HLSL when uploaded transposed or mul(v, M))
struct Mat4f {
    float m[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    float& at(int col, int row) { return m[col * 4 + row]; }
    float at(int col, int row) const { return m[col * 4 + row]; }

    static Mat4f identity() { return Mat4f{}; }

    static Mat4f perspectiveRH_ZO(float fovYRad, float aspect, float zNear, float zFar) {
        Mat4f r{};
        for (float& v : r.m) v = 0.0f;
        float f = 1.0f / std::tan(fovYRad * 0.5f);
        r.at(0, 0) = f / std::max(aspect, 1e-4f);
        r.at(1, 1) = f;
        r.at(2, 2) = zFar / (zNear - zFar);
        r.at(2, 3) = -1.0f;
        r.at(3, 2) = (zNear * zFar) / (zNear - zFar);
        return r;
    }

    static Mat4f orthoRH_ZO(float left, float right, float bottom, float top, float zNear, float zFar) {
        Mat4f r{};
        for (float& v : r.m) v = 0.0f;
        r.at(0, 0) = 2.0f / (right - left);
        r.at(1, 1) = 2.0f / (top - bottom);
        r.at(2, 2) = 1.0f / (zNear - zFar);
        r.at(3, 0) = -(right + left) / (right - left);
        r.at(3, 1) = -(top + bottom) / (top - bottom);
        r.at(3, 2) = zNear / (zNear - zFar);
        r.at(3, 3) = 1.0f;
        return r;
    }

    static Mat4f lookAtRH(const Vec3f& eye, const Vec3f& target, const Vec3f& up) {
        Vec3f f = normalize(target - eye);
        Vec3f s = normalize(cross(f, up));
        Vec3f u = cross(s, f);

        Mat4f r = identity();
        r.at(0, 0) = s.x;  r.at(1, 0) = s.y;  r.at(2, 0) = s.z;  r.at(3, 0) = -dot(s, eye);
        r.at(0, 1) = u.x;  r.at(1, 1) = u.y;  r.at(2, 1) = u.z;  r.at(3, 1) = -dot(u, eye);
        r.at(0, 2) = -f.x; r.at(1, 2) = -f.y; r.at(2, 2) = -f.z; r.at(3, 2) = dot(f, eye);
        return r;
    }

    Mat4f operator*(const Mat4f& b) const {
        Mat4f r{};
        for (int c = 0; c < 4; ++c) {
            for (int row = 0; row < 4; ++row) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) sum += at(k, row) * b.at(c, k);
                r.at(c, row) = sum;
            }
        }
        return r;
    }

    Vec4f mul(const Vec4f& v) const {
        return {
            at(0, 0) * v.x + at(1, 0) * v.y + at(2, 0) * v.z + at(3, 0) * v.w,
            at(0, 1) * v.x + at(1, 1) * v.y + at(2, 1) * v.z + at(3, 1) * v.w,
            at(0, 2) * v.x + at(1, 2) * v.y + at(2, 2) * v.z + at(3, 2) * v.w,
            at(0, 3) * v.x + at(1, 3) * v.y + at(2, 3) * v.z + at(3, 3) * v.w
        };
    }

    Mat4f transposed() const {
        Mat4f r{};
        for (int c = 0; c < 4; ++c)
            for (int row = 0; row < 4; ++row)
                r.at(c, row) = at(row, c);
        return r;
    }

    Mat4f inverse() const {
        // Standard 4x4 Gauss-Jordan inverse in double precision for rock-solid unprojection
        double inv[16], a[16];
        for (int i = 0; i < 16; ++i) a[i] = static_cast<double>(m[i]);

        inv[0]  =  a[5]*a[10]*a[15] - a[5]*a[11]*a[14] - a[9]*a[6]*a[15] + a[9]*a[7]*a[14] + a[13]*a[6]*a[11] - a[13]*a[7]*a[10];
        inv[4]  = -a[4]*a[10]*a[15] + a[4]*a[11]*a[14] + a[8]*a[6]*a[15] - a[8]*a[7]*a[14] - a[12]*a[6]*a[11] + a[12]*a[7]*a[10];
        inv[8]  =  a[4]*a[9]*a[15]  - a[4]*a[11]*a[13] - a[8]*a[5]*a[15] + a[8]*a[7]*a[13] + a[12]*a[5]*a[11] - a[12]*a[7]*a[9];
        inv[12] = -a[4]*a[9]*a[14]  + a[4]*a[10]*a[13] + a[8]*a[5]*a[14] - a[8]*a[6]*a[13] - a[12]*a[5]*a[10] + a[12]*a[6]*a[9];

        inv[1]  = -a[1]*a[10]*a[15] + a[1]*a[11]*a[14] + a[9]*a[2]*a[15] - a[9]*a[3]*a[14] - a[13]*a[2]*a[11] + a[13]*a[3]*a[10];
        inv[5]  =  a[0]*a[10]*a[15] - a[0]*a[11]*a[14] - a[8]*a[2]*a[15] + a[8]*a[3]*a[14] + a[12]*a[2]*a[11] - a[12]*a[3]*a[10];
        inv[9]  = -a[0]*a[9]*a[15]  + a[0]*a[11]*a[13] + a[8]*a[1]*a[15] - a[8]*a[3]*a[13] - a[12]*a[1]*a[11] + a[12]*a[3]*a[9];
        inv[13] =  a[0]*a[9]*a[14]  - a[0]*a[10]*a[13] - a[8]*a[1]*a[14] + a[8]*a[2]*a[13] + a[12]*a[1]*a[10] - a[12]*a[2]*a[9];

        inv[2]  =  a[1]*a[6]*a[15]  - a[1]*a[7]*a[14]  - a[5]*a[2]*a[15] + a[5]*a[3]*a[14] + a[13]*a[2]*a[7]  - a[13]*a[3]*a[6];
        inv[6]  = -a[0]*a[6]*a[15]  + a[0]*a[7]*a[14]  + a[4]*a[2]*a[15] - a[4]*a[3]*a[14] - a[12]*a[2]*a[7]  + a[12]*a[3]*a[6];
        inv[10] =  a[0]*a[5]*a[15]  - a[0]*a[7]*a[13]  - a[4]*a[1]*a[15] + a[4]*a[3]*a[13] + a[12]*a[1]*a[7]  - a[12]*a[3]*a[5];
        inv[14] = -a[0]*a[5]*a[14]  + a[0]*a[6]*a[13]  + a[4]*a[1]*a[14] - a[4]*a[2]*a[13] - a[12]*a[1]*a[6]  + a[12]*a[2]*a[5];

        inv[3]  = -a[1]*a[6]*a[11]  + a[1]*a[7]*a[10]  + a[5]*a[2]*a[11] - a[5]*a[3]*a[10] - a[9]*a[2]*a[7]   + a[9]*a[3]*a[6];
        inv[7]  =  a[0]*a[6]*a[11]  - a[0]*a[7]*a[10]  - a[4]*a[2]*a[11] + a[4]*a[3]*a[10] + a[8]*a[2]*a[7]   - a[8]*a[3]*a[6];
        inv[11] = -a[0]*a[5]*a[11]  + a[0]*a[7]*a[9]   + a[4]*a[1]*a[11] - a[4]*a[3]*a[9]  - a[8]*a[1]*a[7]   + a[8]*a[3]*a[5];
        inv[15] =  a[0]*a[5]*a[10]  - a[0]*a[6]*a[9]   - a[4]*a[1]*a[10] + a[4]*a[2]*a[9]  + a[8]*a[1]*a[6]   - a[8]*a[2]*a[5];

        double det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
        if (std::abs(det) < 1e-18) return identity();
        double invDet = 1.0 / det;
        Mat4f res{};
        for (int i = 0; i < 16; ++i) res.m[i] = static_cast<float>(inv[i] * invDet);
        return res;
    }
};

struct AABBf {
    Vec3f minP{ std::numeric_limits<float>::infinity() };
    Vec3f maxP{ -std::numeric_limits<float>::infinity() };

    void expand(const Vec3f& p) {
        minP = minVec(minP, p);
        maxP = maxVec(maxP, p);
    }
    void expand(const AABBf& b) {
        minP = minVec(minP, b.minP);
        maxP = maxVec(maxP, b.maxP);
    }
    bool valid() const { return minP.x <= maxP.x && minP.y <= maxP.y && minP.z <= maxP.z; }
    Vec3f center() const { return (minP + maxP) * 0.5f; }
    Vec3f extent() const { return maxP - minP; }
    float surfaceArea() const {
        Vec3f e = extent();
        if (e.x < 0 || e.y < 0 || e.z < 0) return 0.0f;
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
    float distSqToPoint(const Vec3f& p) const {
        float dx = std::max({minP.x - p.x, 0.0f, p.x - maxP.x});
        float dy = std::max({minP.y - p.y, 0.0f, p.y - maxP.y});
        float dz = std::max({minP.z - p.z, 0.0f, p.z - maxP.z});
        return dx * dx + dy * dy + dz * dz;
    }
};

struct Rayf {
    Vec3f origin;
    Vec3f dir;     // normalized
    Vec3f invDir;  // 1 / dir

    Rayf() = default;
    Rayf(const Vec3f& o, const Vec3f& d) : origin(o), dir(normalize(d)) {
        invDir = {
            std::abs(dir.x) > 1e-8f ? 1.0f / dir.x : (dir.x >= 0 ? 1e8f : -1e8f),
            std::abs(dir.y) > 1e-8f ? 1.0f / dir.y : (dir.y >= 0 ? 1e8f : -1e8f),
            std::abs(dir.z) > 1e-8f ? 1.0f / dir.z : (dir.z >= 0 ? 1e8f : -1e8f)
        };
    }
};

struct Planed {
    Vec3d point{0.0, 0.0, 0.0};
    Vec3d normal{0.0, 1.0, 0.0};

    double signedDistance(const Vec3d& p) const { return dot(p - point, normal); }
    Vec3d project(const Vec3d& p) const { return p - normal * signedDistance(p); }
};

// Fast slab ray-AABB intersection returning distance tMin (or +inf on miss)
inline float intersectRayAABB(const Rayf& ray, const AABBf& box, float maxT) {
    float tx1 = (box.minP.x - ray.origin.x) * ray.invDir.x;
    float tx2 = (box.maxP.x - ray.origin.x) * ray.invDir.x;
    float tmin = std::min(tx1, tx2);
    float tmax = std::max(tx1, tx2);

    float ty1 = (box.minP.y - ray.origin.y) * ray.invDir.y;
    float ty2 = (box.maxP.y - ray.origin.y) * ray.invDir.y;
    tmin = std::max(tmin, std::min(ty1, ty2));
    tmax = std::min(tmax, std::max(ty1, ty2));

    float tz1 = (box.minP.z - ray.origin.z) * ray.invDir.z;
    float tz2 = (box.maxP.z - ray.origin.z) * ray.invDir.z;
    tmin = std::max(tmin, std::min(tz1, tz2));
    tmax = std::min(tmax, std::max(tz1, tz2));

    if (tmax >= std::max(0.0f, tmin) && tmin < maxT) return std::max(0.0f, tmin);
    return std::numeric_limits<float>::infinity();
}

// Moller-Trumbore ray-triangle intersection (double-sided)
inline bool intersectRayTriangle(const Rayf& ray, const Vec3f& v0, const Vec3f& v1, const Vec3f& v2,
                                 float maxT, float& outT, float& outU, float& outV) {
    Vec3f e1 = v1 - v0;
    Vec3f e2 = v2 - v0;
    Vec3f pvec = cross(ray.dir, e2);
    float det = dot(e1, pvec);
    if (std::abs(det) < 1e-10f) return false;
    float invDet = 1.0f / det;
    Vec3f tvec = ray.origin - v0;
    float u = dot(tvec, pvec) * invDet;
    if (u < -1e-6f || u > 1.0f + 1e-6f) return false;
    Vec3f qvec = cross(tvec, e1);
    float v = dot(ray.dir, qvec) * invDet;
    if (v < -1e-6f || u + v > 1.0f + 1e-6f) return false;
    float t = dot(e2, qvec) * invDet;
    if (t <= 1e-6f || t >= maxT) return false;
    outT = t;
    outU = std::clamp(u, 0.0f, 1.0f);
    outV = std::clamp(v, 0.0f, 1.0f - outU);
    return true;
}

// Exact closest point on triangle (Ericson, Real-Time Collision Detection)
inline Vec3f closestPointOnTriangle(const Vec3f& p, const Vec3f& a, const Vec3f& b, const Vec3f& c,
                                    float& outU, float& outV) {
    Vec3f ab = b - a;
    Vec3f ac = c - a;
    Vec3f ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { outU = 0.0f; outV = 0.0f; return a; }

    Vec3f bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { outU = 1.0f; outV = 0.0f; return b; }

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        outU = v; outV = 0.0f;
        return a + ab * v;
    }

    Vec3f cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { outU = 0.0f; outV = 1.0f; return c; }

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        outU = 0.0f; outV = w;
        return a + ac * w;
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        outU = 1.0f - w; outV = w;
        return b + (c - b) * w;
    }

    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    outU = v;
    outV = w;
    return a + ab * v + ac * w;
}

// Closest point on line segment AB in double precision
inline Vec3d closestPointOnSegment(const Vec3d& p, const Vec3d& a, const Vec3d& b, double* outT = nullptr) {
    Vec3d ab = b - a;
    double lenSq = ab.lengthSq();
    double t = lenSq > 1e-24 ? std::clamp(dot(p - a, ab) / lenSq, 0.0, 1.0) : 0.0;
    if (outT) *outT = t;
    return a + ab * t;
}

// Octahedral 2x16-bit normal packing for compact massive-mesh GPU vertices
inline uint32_t packNormalOct(const Vec3f& n) {
    float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    if (l1 < 1e-12f) return 0;
    float ox = n.x / l1;
    float oy = n.y / l1;
    if (n.z < 0.0f) {
        float tx = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float ty = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = tx;
        oy = ty;
    }
    int16_t ix = static_cast<int16_t>(std::clamp(std::round(ox * 32767.0f), -32767.0f, 32767.0f));
    int16_t iy = static_cast<int16_t>(std::clamp(std::round(oy * 32767.0f), -32767.0f, 32767.0f));
    return (static_cast<uint32_t>(static_cast<uint16_t>(iy)) << 16) | static_cast<uint16_t>(ix);
}

inline Vec3f unpackNormalOct(uint32_t packed) {
    int16_t ix = static_cast<int16_t>(packed & 0xFFFFu);
    int16_t iy = static_cast<int16_t>((packed >> 16) & 0xFFFFu);
    float ox = static_cast<float>(ix) / 32767.0f;
    float oy = static_cast<float>(iy) / 32767.0f;
    float oz = 1.0f - std::abs(ox) - std::abs(oy);
    if (oz < 0.0f) {
        float tx = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float ty = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = tx;
        oy = ty;
    }
    return normalize(Vec3f{ox, oy, oz});
}

// Frustum plane extraction for chunked massive-mesh culling
struct Frustum {
    std::array<Vec4f, 6> planes{}; // left, right, bottom, top, near, far (nx, ny, nz, d)

    static Frustum fromViewProj(const Mat4f& vp) {
        Frustum f;
        // Row helpers from column-major matrix
        auto row = [&](int r) -> Vec4f {
            return {vp.at(0, r), vp.at(1, r), vp.at(2, r), vp.at(3, r)};
        };
        Vec4f r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
        auto normPlane = [](Vec4f p) -> Vec4f {
            float len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            if (len > 1e-8f) { p.x /= len; p.y /= len; p.z /= len; p.w /= len; }
            return p;
        };
        f.planes[0] = normPlane({r3.x + r0.x, r3.y + r0.y, r3.z + r0.z, r3.w + r0.w}); // Left
        f.planes[1] = normPlane({r3.x - r0.x, r3.y - r0.y, r3.z - r0.z, r3.w - r0.w}); // Right
        f.planes[2] = normPlane({r3.x + r1.x, r3.y + r1.y, r3.z + r1.z, r3.w + r1.w}); // Bottom
        f.planes[3] = normPlane({r3.x - r1.x, r3.y - r1.y, r3.z - r1.z, r3.w - r1.w}); // Top
        f.planes[4] = normPlane({r2.x,        r2.y,        r2.z,        r2.w});        // Near (ZO: z >= 0)
        f.planes[5] = normPlane({r3.x - r2.x, r3.y - r2.y, r3.z - r2.z, r3.w - r2.w}); // Far
        return f;
    }

    bool intersectsAABB(const AABBf& box) const {
        for (const Vec4f& p : planes) {
            float px = p.x >= 0.0f ? box.maxP.x : box.minP.x;
            float py = p.y >= 0.0f ? box.maxP.y : box.minP.y;
            float pz = p.z >= 0.0f ? box.maxP.z : box.minP.z;
            if (p.x * px + p.y * py + p.z * pz + p.w < 0.0f) return false;
        }
        return true;
    }
};

} // namespace tf
