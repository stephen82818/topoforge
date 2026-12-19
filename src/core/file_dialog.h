#pragma once

#include <string>

namespace tf {

std::string openMeshFileDialog(void* ownerHwnd = nullptr);
std::string saveObjFileDialog(void* ownerHwnd = nullptr, const std::string& defaultName = "retopo.obj");
std::string openProjectFileDialog(void* ownerHwnd = nullptr);
std::string saveProjectFileDialog(void* ownerHwnd = nullptr, const std::string& defaultName = "project.tfg");

} // namespace tf
