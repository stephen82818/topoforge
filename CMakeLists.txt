cmake_minimum_required(VERSION 3.24)
if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded")
endif()
project(TopoForge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS UNICODE _UNICODE)
    add_compile_options(/W3 /permissive- /Zc:__cplusplus /EHsc /bigobj)
    add_compile_options($<$<CONFIG:Release>:/O2> $<$<CONFIG:Release>:/Oi> $<$<CONFIG:Release>:/arch:AVX2>)
endif()

# Dear ImGui library
add_library(imgui STATIC
    third_party/imgui/imgui.cpp
    third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp
    third_party/imgui/imgui_widgets.cpp
    third_party/imgui/backends/imgui_impl_win32.cpp
    third_party/imgui/backends/imgui_impl_dx11.cpp
)
target_include_directories(imgui PUBLIC
    third_party/imgui
    third_party/imgui/backends
)

# Core geometry / math / BVH / SubD / hard-surface / layers library
add_library(topoforge_core STATIC
    src/core/file_dialog.cpp
    src/core/project_io.cpp
    src/geo/bvh.cpp
    src/geo/ref_mesh.cpp
    src/geo/mesh_io.cpp
    src/geo/hard_surface.cpp
    src/geo/procedural.cpp
    src/geo/retopo_mesh.cpp
    src/geo/subdiv.cpp
    src/render/camera.cpp
)
target_include_directories(topoforge_core PUBLIC src)
target_link_libraries(topoforge_core PUBLIC comdlg32 ole32 shell32)

# Main standalone Windows application
add_executable(TopoForge WIN32
    src/main.cpp
    src/render/dx11_renderer.cpp
    src/tools/tool_system.cpp
    src/app/app.cpp
)
target_include_directories(TopoForge PRIVATE src)
target_link_libraries(TopoForge PRIVATE
    topoforge_core
    imgui
    d3d11
    dxgi
    d3dcompiler
    dwmapi
    shell32
)

# Automated unit tests & performance benchmarks
add_executable(topoforge_tests
    tests/core_tests.cpp
)
target_include_directories(topoforge_tests PRIVATE src)
target_link_libraries(topoforge_tests PRIVATE topoforge_core)
