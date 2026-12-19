#include "render/camera.h"

#include <algorithm>
#include <cmath>

namespace tf {

void Camera::frameBounds(const AABBf& bounds) {
    if (!bounds.valid()) return;
    if (!std::isfinite(yaw) || std::abs(yaw) > 1e6f) yaw = 0.65f;
    else yaw = std::remainder(yaw, 2.0f * PI_F);
    if (!std::isfinite(pitch)) pitch = 0.42f;
    pitch = std::clamp(pitch, -PI_F * 0.495f, PI_F * 0.495f);

    target = bounds.center();
    float radius = std::max(bounds.extent().length() * 0.5f, 0.1f);
    float halfFov = fovYDeg * 0.5f * DEG2RAD_F;
    distance = (radius / std::sin(halfFov)) * 1.15f;
    nearPlane = std::max(radius * 0.002f, 0.001f);
    farPlane = std::max(radius * 120.0f, 200.0f);
}

void Camera::orbit(float dxPx, float dyPx) {
    if (!std::isfinite(dxPx) || !std::isfinite(dyPx)) return;
    dxPx = std::clamp(dxPx, -500.0f, 500.0f);
    dyPx = std::clamp(dyPx, -500.0f, 500.0f);
    if (!std::isfinite(yaw) || std::abs(yaw) > 1e6f) yaw = 0.0f;
    if (!std::isfinite(pitch)) pitch = 0.0f;

    constexpr float sens = 0.0065f;
    yaw = std::remainder(yaw - dxPx * sens, 2.0f * PI_F);
    pitch = std::clamp(pitch + dyPx * sens, -PI_F * 0.495f, PI_F * 0.495f);
}

void Camera::pan(float dxPx, float dyPx, float viewportHeight) {
    float unitsPerPx = worldUnitsPerPixel(target, viewportHeight);
    Vec3f r = right();
    Vec3f u = up();
    target -= r * (dxPx * unitsPerPx);
    target += u * (dyPx * unitsPerPx);
}

void Camera::zoom(float wheelDelta) {
    float factor = std::pow(0.88f, wheelDelta);
    distance = std::clamp(distance * factor, nearPlane * 2.0f, farPlane * 0.45f);
}

Vec3f Camera::position() const {
    float cp = std::cos(pitch);
    Vec3f offset{
        distance * cp * std::sin(yaw),
        distance * std::sin(pitch),
        distance * cp * std::cos(yaw)
    };
    return target + offset;
}

Vec3f Camera::forward() const {
    return normalize(target - position());
}

Vec3f Camera::right() const {
    Vec3f f = forward();
    Vec3f worldUp{0.0f, 1.0f, 0.0f};
    Vec3f r = cross(f, worldUp);
    if (r.lengthSq() < 1e-6f) r = {1.0f, 0.0f, 0.0f};
    return normalize(r);
}

Vec3f Camera::up() const {
    return normalize(cross(right(), forward()));
}

Mat4f Camera::viewMatrix() const {
    Vec3f eye = position();
    Vec3f u = up();
    return Mat4f::lookAtRH(eye, target, u);
}

Mat4f Camera::projMatrix(float aspect) const {
    if (orthographic) {
        float halfH = distance * std::tan(fovYDeg * 0.5f * DEG2RAD_F);
        float halfW = halfH * std::max(aspect, 1e-4f);
        return Mat4f::orthoRH_ZO(-halfW, halfW, -halfH, halfH, -farPlane * 0.5f, farPlane);
    }
    return Mat4f::perspectiveRH_ZO(fovYDeg * DEG2RAD_F, aspect, nearPlane, farPlane);
}

Mat4f Camera::viewProjMatrix(float aspect) const {
    return projMatrix(aspect) * viewMatrix();
}

Rayf Camera::screenToRay(float sx, float sy, float vpW, float vpH) const {
    float aspect = vpW / std::max(vpH, 1.0f);
    float ndcX = (2.0f * sx / std::max(vpW, 1.0f)) - 1.0f;
    float ndcY = 1.0f - (2.0f * sy / std::max(vpH, 1.0f));

    Mat4f invVP = viewProjMatrix(aspect).inverse();
    Vec4f pNear = invVP.mul({ndcX, ndcY, 0.0f, 1.0f});
    Vec4f pFar  = invVP.mul({ndcX, ndcY, 1.0f, 1.0f});

    Vec3f o{pNear.x / pNear.w, pNear.y / pNear.w, pNear.z / pNear.w};
    Vec3f f{pFar.x / pFar.w,   pFar.y / pFar.w,   pFar.z / pFar.w};
    return Rayf(o, f - o);
}

bool Camera::worldToScreen(const Vec3f& worldPos, float vpW, float vpH, Vec2f& outScreen, float* outDepth) const {
    float aspect = vpW / std::max(vpH, 1.0f);
    Vec4f clip = viewProjMatrix(aspect).mul({worldPos.x, worldPos.y, worldPos.z, 1.0f});
    if (clip.w <= 1e-6f) return false;
    float ndcX = clip.x / clip.w;
    float ndcY = clip.y / clip.w;
    float ndcZ = clip.z / clip.w;
    outScreen.x = (ndcX * 0.5f + 0.5f) * vpW;
    outScreen.y = (0.5f - ndcY * 0.5f) * vpH;
    if (outDepth) *outDepth = ndcZ;
    return ndcZ >= 0.0f && ndcZ <= 1.0f;
}

float Camera::worldUnitsPerPixel(const Vec3f& worldPos, float vpH) const {
    float d = orthographic ? distance : std::max((worldPos - position()).length(), 0.01f);
    float viewH = 2.0f * d * std::tan(fovYDeg * 0.5f * DEG2RAD_F);
    return viewH / std::max(vpH, 1.0f);
}

} // namespace tf
