#include "app/app.h"

#include "imgui.h"
#include "imgui_impl_win32.h"

#include <windows.h>
#include <dwmapi.h>
#include <shellapi.h>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace {

tf::TopoForgeApp* g_app = nullptr;

std::string wideToUtf8Local(const wchar_t* ws) {
    if (!ws || !*ws) return {};
    int sz = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (sz <= 1) return {};
    std::string out(sz - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), sz - 1, nullptr, nullptr);
    return out;
}

LRESULT WINAPI WndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (ImGui_ImplWin32_WndProcHandler(hWnd, msg, wParam, lParam)) {
        return true;
    }

    switch (msg) {
        case WM_SYSCOMMAND:
            // Prevent Alt key from activating Windows system menu during Maya Alt+LMB orbit
            if ((wParam & 0xFFF0) == SC_KEYMENU) return 0;
            break;
        case WM_SIZE:
            if (g_app && wParam != SIZE_MINIMIZED) {
                g_app->onResize(LOWORD(lParam), HIWORD(lParam));
            }
            return 0;
        case WM_DROPFILES: {
            HDROP hDrop = reinterpret_cast<HDROP>(wParam);
            wchar_t pathBuf[MAX_PATH * 4] = {};
            if (DragQueryFileW(hDrop, 0, pathBuf, static_cast<UINT>(std::size(pathBuf)))) {
                if (g_app) g_app->onFileDrop(wideToUtf8Local(pathBuf));
            }
            DragFinish(hDrop);
            return 0;
        }
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR, int nCmdShow) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"TopoForgeWindowClass";
    RegisterClassExW(&wc);

    int initW = 1600, initH = 960;
    HWND hwnd = CreateWindowExW(
        WS_EX_ACCEPTFILES,
        wc.lpszClassName,
        L"TopoForge — High-Performance Hard-Surface Retopology",
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, initW, initH,
        nullptr, nullptr, hInstance, nullptr);

    if (!hwnd) return 1;

    // Enable Windows 11 dark titlebar
    BOOL darkMode = TRUE;
    DwmSetWindowAttribute(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &darkMode, sizeof(darkMode));

    RECT rc{};
    GetClientRect(hwnd, &rc);

    tf::TopoForgeApp app;
    g_app = &app;
    if (!app.init(hwnd, rc.right - rc.left, rc.bottom - rc.top)) {
        MessageBoxW(hwnd, L"Failed to initialize DirectX 11 renderer.", L"TopoForge Error", MB_ICONERROR);
        return 1;
    }

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg{};
    bool running = true;
    while (running) {
        while (PeekMessageW(&msg, nullptr, 0U, 0U, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) running = false;
        }
        if (!running) break;

        if (!IsIconic(hwnd)) {
            app.tickAndRender();
        } else {
            Sleep(16);
        }
    }

    app.shutdown();
    g_app = nullptr;
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, hInstance);
    return 0;
}
