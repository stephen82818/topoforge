#pragma once

#include "core/math.h"

namespace tf {

class Camera {
public:
    Vec3f target{0.0f, 0.0f, 0.0f};
    float yaw = 0.65f;       // radians around Y
    float pitch = 0.42f;     // radians elevation
    float distance = 4.8f;
    float fovYDeg = 42.0f;
    float nearPlane = 0.01f;
    float farPlane = 500.0f;
    bool orthographic = false;

    void frameBounds(const AABBf& bounds);
    void orbit(float dxPx, float dyPx);
    void pan(float dxPx, float dyPx, float viewportHeight);
    void zoom(float wheelDelta);

    void setViewFront()  { yaw = 0.0f;          pitch = 0.0f; }
    void setViewBack()   { yaw = PI_F;          pitch = 0.0f; }
    void setViewRight()  { yaw = PI_F * 0.5f;   pitch = 0.0f; }
    void setViewLeft()   { yaw = -PI_F * 0.5f;  pitch = 0.0f; }
    void setViewTop()    { yaw = 0.0f;          pitch = PI_F * 0.495f; }
    void setViewBottom() { yaw = 0.0f;          pitch = -PI_F * 0.495f; }

    Vec3f position() const;
    Vec3f forward() const;
    Vec3f right() const;
    Vec3f up() const;

    Mat4f viewMatrix() const;
    Mat4f projMatrix(float aspect) const;
    Mat4f viewProjMatrix(float aspect) const;

    Rayf screenToRay(float sx, float sy, float vpW, float vpH) const;
    bool worldToScreen(const Vec3f& worldPos, float vpW, float vpH, Vec2f& outScreen, float* outDepth = nullptr) const;
    float worldUnitsPerPixel(const Vec3f& worldPos, float vpH) const;
};

} // namespace tf
