#include "render/dx11_renderer.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace tf {

namespace {

struct alignas(16) FrameConstants {
    Mat4f viewProj;
    Vec4f camPosAndMode;   // xyz = camPos, w = refShadingMode
    Vec4f params;          // x = zebraFreq, y = depthBias, z = showFeatureTint, w = refOpacity
    Vec4f retopoParams;    // x = retopoShadingMode, y = heatmapOverride, z = zebraHorizontal, w = unused
};

const char* kRefShaderSrc = R"(
cbuffer FrameCB : register(b0) {
    float4x4 gViewProj;
    float4 gCamPosAndMode;
    float4 gParams;
    float4 gRetopoParams;
};

struct VSIn {
    float3 pos : POSITION;
    uint packedNormal : NORMAL0;
    uint flags : TEXCOORD0;
};

struct VSOut {
    float4 posH : SV_POSITION;
    float3 worldPos : TEXCOORD0;
    float3 normal : TEXCOORD1;
    float featureW : TEXCOORD2;
};

float3 unpackOct(uint p) {
    int ix = (int)(p & 0xFFFFu);
    if (ix >= 32768) ix -= 65536;
    int iy = (int)((p >> 16) & 0xFFFFu);
    if (iy >= 32768) iy -= 65536;
    float2 o = float2((float)ix, (float)iy) / 32767.0;
    float oz = 1.0 - abs(o.x) - abs(o.y);
    if (oz < 0.0) {
        float2 t = (1.0 - abs(o.yx)) * float2(o.x >= 0.0 ? 1.0 : -1.0, o.y >= 0.0 ? 1.0 : -1.0);
        o = t;
    }
    return normalize(float3(o.x, o.y, oz));
}

VSOut VSMain(VSIn vin) {
    VSOut o;
    o.posH = mul(float4(vin.pos, 1.0), gViewProj);
    o.worldPos = vin.pos;
    o.normal = unpackOct(vin.packedNormal);
    o.featureW = (float)(vin.flags & 0xFFFFu) / 65535.0;
    return o;
}

float4 PSMain(VSOut pin) : SV_TARGET {
    float3 N = normalize(pin.normal);
    float3 V = normalize(gCamPosAndMode.xyz - pin.worldPos);
    if (dot(N, V) < 0.0) N = -N;

    int mode = (int)(gCamPosAndMode.w + 0.5);
    float3 L1 = normalize(float3(0.55, 0.85, 0.45));
    float3 L2 = normalize(float3(-0.70, 0.30, -0.55));
    float3 H1 = normalize(L1 + V);
    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    float fresnel = pow(1.0 - saturate(dot(N, V)), 3.0);

    float3 col;
    if (mode == 0) {
        // Warm Sculpt/Studio Clay
        float3 base = float3(0.54, 0.49, 0.46);
        col = base * (0.28 + 0.68 * ndl1 + 0.24 * ndl2) + float3(0.10, 0.11, 0.12) * fresnel;
    } else if (mode == 1) {
        // Hard-Surface Ceramic / Industrial Satin (high readability for bevels & planes)
        float3 base = float3(0.46, 0.49, 0.54);
        float spec = pow(max(dot(N, H1), 0.0), 48.0) * 0.42;
        float hemi = 0.5 + 0.5 * N.y;
        float3 env = lerp(float3(0.14, 0.16, 0.20), float3(0.32, 0.36, 0.42), hemi);
        col = base * (0.20 + 0.72 * ndl1 + 0.22 * ndl2) + env * 0.28 + spec + float3(0.14, 0.18, 0.24) * fresnel;
    } else {
        // CAD Class-A Zebra Reflection Stripes for hard-surface continuity inspection
        float3 R = reflect(-V, N);
        float stripe = sin((R.y * 0.85 + R.x * 0.35) * gParams.x * 3.14159);
        float band = smoothstep(-0.08, 0.08, stripe);
        col = lerp(float3(0.11, 0.13, 0.17), float3(0.86, 0.90, 0.94), band);
        col *= (0.78 + 0.22 * ndl1);
    }

    // Subtle specular highlight along detected hard-surface ridges
    if (gParams.z > 0.5) {
        col = lerp(col, col + float3(0.06, 0.14, 0.18), pin.featureW * 0.45);
    }

    return float4(saturate(col), gParams.w);
}
)";

const char* kSolidShaderSrc = R"(
cbuffer FrameCB : register(b0) {
    float4x4 gViewProj;
    float4 gCamPosAndMode;
    float4 gParams;
    float4 gRetopoParams;
};

struct VSIn {
    float3 pos : POSITION;
    float3 normal : NORMAL0;
    float4 color : COLOR0;
};

struct VSOut {
    float4 posH : SV_POSITION;
    float3 worldPos : TEXCOORD0;
    float3 normal : TEXCOORD1;
    float4 color : COLOR0;
};

VSOut VSMain(VSIn vin) {
    VSOut o;
    float3 V = normalize(gCamPosAndMode.xyz - vin.pos);
    float3 biased = vin.pos + V * gParams.y;
    o.posH = mul(float4(biased, 1.0), gViewProj);
    o.worldPos = vin.pos;
    o.normal = vin.normal;
    o.color = vin.color;
    return o;
}

float4 PSMain(VSOut pin) : SV_TARGET {
    float3 N = normalize(pin.normal);
    float3 V = normalize(gCamPosAndMode.xyz - pin.worldPos);
    if (dot(N, V) < 0.0) N = -N;

    float3 L1 = normalize(float3(0.50, 0.85, 0.50));
    float3 L2 = normalize(float3(-0.65, 0.35, -0.50));
    float3 H1 = normalize(L1 + V);
    float3 H2 = normalize(L2 + V);
    float ndl1 = max(dot(N, L1), 0.0);
    float ndl2 = max(dot(N, L2), 0.0);
    float ndv = saturate(dot(N, V));
    float fresnel = pow(1.0 - ndv, 3.0);

    int mode = (gRetopoParams.y > 0.5) ? 0 : (int)(gRetopoParams.x + 0.5);
    float3 lit;

    if (mode == 0) {
        // Layer Tint (shows per-layer color or Deviation Heatmap)
        float spec = pow(max(dot(N, H1), 0.0), 36.0) * 0.28;
        float rim = pow(1.0 - ndv, 2.5) * 0.18;
        lit = pin.color.rgb * (0.34 + 0.62 * ndl1 + 0.20 * ndl2) + spec + rim;
    } else if (mode == 1) {
        // Hard-Surface Ceramic (crisp neutral industrial satin for bevel inspection)
        float3 base = lerp(float3(0.60, 0.63, 0.68), pin.color.rgb, 0.14);
        float spec = pow(max(dot(N, H1), 0.0), 56.0) * 0.48;
        float hemi = 0.5 + 0.5 * N.y;
        float3 env = lerp(float3(0.14, 0.16, 0.20), float3(0.38, 0.42, 0.48), hemi);
        lit = base * (0.22 + 0.72 * ndl1 + 0.22 * ndl2) + env * 0.28 + spec + float3(0.16, 0.20, 0.26) * fresnel;
    } else if (mode == 2) {
        // Glossy Studio Car-Paint / Dark Chrome (reveals tiniest SubD pinches & poles!)
        float3 R = reflect(-V, N);
        float horizon = smoothstep(-0.18, 0.22, R.y);
        float3 env = lerp(float3(0.08, 0.10, 0.14), float3(0.72, 0.78, 0.86), horizon);
        // Overhead studio softbox strip reflection
        float softbox = smoothstep(0.55, 0.82, R.y) * smoothstep(0.65, 0.15, abs(R.x));
        float sideBox = smoothstep(0.55, 0.85, abs(R.x)) * smoothstep(0.45, 0.0, abs(R.y - 0.15));
        env += float3(0.55, 0.58, 0.62) * softbox + float3(0.28, 0.34, 0.42) * sideBox;
        float3 base = lerp(float3(0.16, 0.19, 0.24), pin.color.rgb * 0.45, 0.22);
        float spec1 = pow(max(dot(N, H1), 0.0), 120.0) * 0.85;
        float spec2 = pow(max(dot(N, H2), 0.0), 64.0) * 0.35;
        lit = base * (0.30 + 0.55 * ndl1) + env * (0.38 + 0.52 * fresnel) + spec1 + spec2;
    } else if (mode == 3) {
        // Class-A CAD Zebra Reflection Stripes directly on the Retopo / SubD surface
        float3 R = reflect(-V, N);
        float coord = (gRetopoParams.z > 0.5) ? (R.x * 0.85 + R.z * 0.35) : (R.y * 0.85 + R.x * 0.35);
        float stripe = sin(coord * gParams.x * 3.14159);
        float band = smoothstep(-0.06, 0.06, stripe);
        lit = lerp(float3(0.06, 0.07, 0.09), float3(0.92, 0.95, 0.98), band);
        lit *= (0.82 + 0.18 * ndl1);
    } else {
        // Warm Sculpt / Studio Clay
        float3 base = float3(0.64, 0.52, 0.45);
        lit = base * (0.28 + 0.68 * ndl1 + 0.24 * ndl2) + float3(0.12, 0.10, 0.09) * fresnel;
    }

    return float4(saturate(lit), pin.color.a);
}
)";

const char* kLineShaderSrc = R"(
cbuffer FrameCB : register(b0) {
    float4x4 gViewProj;
    float4 gCamPosAndMode;
    float4 gParams;
    float4 gRetopoParams;
};

struct VSIn {
    float3 pos : POSITION;
    float4 color : COLOR0;
};

struct VSOut {
    float4 posH : SV_POSITION;
    float4 color : COLOR0;
};

VSOut VSMain(VSIn vin) {
    VSOut o;
    float3 V = normalize(gCamPosAndMode.xyz - vin.pos);
    float3 biased = vin.pos + V * (gParams.y * 1.45);
    o.posH = mul(float4(biased, 1.0), gViewProj);
    o.color = vin.color;
    return o;
}

float4 PSMain(VSOut pin) : SV_TARGET {
    return pin.color;
}
)";

bool compileShader(const char* src, const char* entry, const char* target,
                   Microsoft::WRL::ComPtr<ID3DBlob>& outBlob) {
    UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
    Microsoft::WRL::ComPtr<ID3DBlob> err;
    HRESULT hr = D3DCompile(src, std::strlen(src), nullptr, nullptr, nullptr,
                            entry, target, flags, 0, outBlob.GetAddressOf(), err.GetAddressOf());
    return SUCCEEDED(hr);
}

} // namespace

bool Dx11Renderer::init(HWND hwnd, int width, int height) {
    m_hwnd = hwnd;
    m_width = std::max(width, 1);
    m_height = std::max(height, 1);

    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount = 2;
    sd.BufferDesc.Width = static_cast<UINT>(m_width);
    sd.BufferDesc.Height = static_cast<UINT>(m_height);
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator = 60;
    sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.SampleDesc.Quality = 0;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
    D3D_FEATURE_LEVEL chosen{};
    HRESULT hr = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
        levels, static_cast<UINT>(std::size(levels)), D3D11_SDK_VERSION,
        &sd, m_swapChain.GetAddressOf(), m_device.GetAddressOf(), &chosen, m_context.GetAddressOf());

    if (FAILED(hr)) {
        // Fallback WARP software rasterizer if running headless or without GPU driver
        hr = D3D11CreateDeviceAndSwapChain(
            nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0,
            levels, static_cast<UINT>(std::size(levels)), D3D11_SDK_VERSION,
            &sd, m_swapChain.GetAddressOf(), m_device.GetAddressOf(), &chosen, m_context.GetAddressOf());
        if (FAILED(hr)) return false;
    }

    if (!createRenderTargets(m_width, m_height)) return false;
    if (!createShadersAndStates()) return false;
    return true;
}

void Dx11Renderer::shutdown() {
    if (m_context) m_context->ClearState();
    m_lineVB.Reset();
    m_retopoVB.Reset();
    m_featureVB.Reset();
    m_refIB.Reset();
    m_refVB.Reset();
    m_frameCB.Reset();
    m_dsv.Reset();
    m_depthTex.Reset();
    m_rtv.Reset();
    m_swapChain.Reset();
    m_context.Reset();
    m_device.Reset();
}

bool Dx11Renderer::createRenderTargets(int width, int height) {
    m_rtv.Reset();
    m_dsv.Reset();
    m_depthTex.Reset();

    Microsoft::WRL::ComPtr<ID3D11Texture2D> backBuf;
    if (FAILED(m_swapChain->GetBuffer(0, IID_PPV_ARGS(backBuf.GetAddressOf())))) return false;
    if (FAILED(m_device->CreateRenderTargetView(backBuf.Get(), nullptr, m_rtv.GetAddressOf()))) return false;

    D3D11_TEXTURE2D_DESC dd{};
    dd.Width = static_cast<UINT>(width);
    dd.Height = static_cast<UINT>(height);
    dd.MipLevels = 1;
    dd.ArraySize = 1;
    dd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dd.SampleDesc.Count = 1;
    dd.Usage = D3D11_USAGE_DEFAULT;
    dd.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    if (FAILED(m_device->CreateTexture2D(&dd, nullptr, m_depthTex.GetAddressOf()))) return false;
    if (FAILED(m_device->CreateDepthStencilView(m_depthTex.Get(), nullptr, m_dsv.GetAddressOf()))) return false;

    return true;
}

void Dx11Renderer::resize(int width, int height) {
    if (!m_swapChain || width <= 0 || height <= 0) return;
    if (width == m_width && height == m_height) return;
    m_width = width;
    m_height = height;

    m_context->OMSetRenderTargets(0, nullptr, nullptr);
    m_rtv.Reset();
    m_dsv.Reset();
    m_depthTex.Reset();

    m_swapChain->ResizeBuffers(0, static_cast<UINT>(width), static_cast<UINT>(height), DXGI_FORMAT_UNKNOWN, 0);
    createRenderTargets(width, height);
}

bool Dx11Renderer::createShadersAndStates() {
    // Constant buffer
    D3D11_BUFFER_DESC cbd{};
    cbd.ByteWidth = sizeof(FrameConstants);
    cbd.Usage = D3D11_USAGE_DYNAMIC;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(m_device->CreateBuffer(&cbd, nullptr, m_frameCB.GetAddressOf()))) return false;

    // 1. Reference Mesh Shaders
    Microsoft::WRL::ComPtr<ID3DBlob> vsBlob, psBlob;
    if (!compileShader(kRefShaderSrc, "VSMain", "vs_5_0", vsBlob)) return false;
    if (!compileShader(kRefShaderSrc, "PSMain", "ps_5_0", psBlob)) return false;
    if (FAILED(m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, m_refVS.GetAddressOf()))) return false;
    if (FAILED(m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, m_refPS.GetAddressOf()))) return false;

    D3D11_INPUT_ELEMENT_DESC refDesc[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL",   0, DXGI_FORMAT_R32_UINT,        0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32_UINT,        0, 16, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(m_device->CreateInputLayout(refDesc, 3, vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), m_refLayout.GetAddressOf()))) return false;

    // 2. Solid Retopo Shaders
    if (!compileShader(kSolidShaderSrc, "VSMain", "vs_5_0", vsBlob)) return false;
    if (!compileShader(kSolidShaderSrc, "PSMain", "ps_5_0", psBlob)) return false;
    if (FAILED(m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, m_solidVS.GetAddressOf()))) return false;
    if (FAILED(m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, m_solidPS.GetAddressOf()))) return false;

    D3D11_INPUT_ELEMENT_DESC solidDesc[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(m_device->CreateInputLayout(solidDesc, 3, vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), m_solidLayout.GetAddressOf()))) return false;

    // 3. Line / Overlay Shaders
    if (!compileShader(kLineShaderSrc, "VSMain", "vs_5_0", vsBlob)) return false;
    if (!compileShader(kLineShaderSrc, "PSMain", "ps_5_0", psBlob)) return false;
    if (FAILED(m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, m_lineVS.GetAddressOf()))) return false;
    if (FAILED(m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, m_linePS.GetAddressOf()))) return false;

    D3D11_INPUT_ELEMENT_DESC lineDesc[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    if (FAILED(m_device->CreateInputLayout(lineDesc, 2, vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), m_lineLayout.GetAddressOf()))) return false;

    // Rasterizer states
    D3D11_RASTERIZER_DESC rd{};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE; // double-sided for scanned/open CAD shells
    rd.FrontCounterClockwise = TRUE;
    rd.DepthClipEnable = TRUE;
    rd.AntialiasedLineEnable = TRUE;
    m_device->CreateRasterizerState(&rd, m_rsSolidNoCull.GetAddressOf());

    rd.CullMode = D3D11_CULL_BACK;
    m_device->CreateRasterizerState(&rd, m_rsSolid.GetAddressOf());

    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthBias = -120;
    rd.SlopeScaledDepthBias = -1.2f;
    m_device->CreateRasterizerState(&rd, m_rsRetopoBias.GetAddressOf());

    rd.FillMode = D3D11_FILL_WIREFRAME;
    rd.DepthBias = -80;
    rd.SlopeScaledDepthBias = -1.0f;
    m_device->CreateRasterizerState(&rd, m_rsWireframe.GetAddressOf());

    // Depth stencil states
    D3D11_DEPTH_STENCIL_DESC dsd{};
    dsd.DepthEnable = TRUE;
    dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dsd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    m_device->CreateDepthStencilState(&dsd, m_dsDefault.GetAddressOf());

    dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    m_device->CreateDepthStencilState(&dsd, m_dsReadOnly.GetAddressOf());

    dsd.DepthFunc = D3D11_COMPARISON_EQUAL;
    m_device->CreateDepthStencilState(&dsd, m_dsEqual.GetAddressOf());

    dsd.DepthEnable = FALSE;
    dsd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    m_device->CreateDepthStencilState(&dsd, m_dsDisabled.GetAddressOf());

    // Alpha blend state
    D3D11_BLEND_DESC bd{};
    bd.RenderTarget[0].BlendEnable = TRUE;
    bd.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    bd.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    m_device->CreateBlendState(&bd, m_bsAlpha.GetAddressOf());

    D3D11_BLEND_DESC bdNone{};
    bdNone.RenderTarget[0].BlendEnable = FALSE;
    bdNone.RenderTarget[0].RenderTargetWriteMask = 0;
    m_device->CreateBlendState(&bdNone, m_bsColorNone.GetAddressOf());

    return true;
}

void Dx11Renderer::uploadRefMesh(const RefMesh& refMesh) {
    m_refVB.Reset();
    m_refIB.Reset();
    m_refChunks.clear();

    if (refMesh.empty()) return;
    const auto& verts = refMesh.gpuVertices();
    const auto& indices = refMesh.chunkIndices();
    if (verts.empty() || indices.empty()) return;

    D3D11_BUFFER_DESC vbd{};
    vbd.ByteWidth = static_cast<UINT>(verts.size() * sizeof(RefGpuVertex));
    vbd.Usage = D3D11_USAGE_IMMUTABLE;
    vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA vInit{verts.data(), 0, 0};
    m_device->CreateBuffer(&vbd, &vInit, m_refVB.GetAddressOf());

    D3D11_BUFFER_DESC ibd{};
    ibd.ByteWidth = static_cast<UINT>(indices.size() * sizeof(uint32_t));
    ibd.Usage = D3D11_USAGE_IMMUTABLE;
    ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA iInit{indices.data(), 0, 0};
    m_device->CreateBuffer(&ibd, &iInit, m_refIB.GetAddressOf());

    m_refChunks = refMesh.chunks();
    uploadFeatureLines(refMesh);
}

void Dx11Renderer::uploadFeatureLines(const RefMesh& refMesh) {
    m_featureVB.Reset();
    m_featureVertCount = 0;

    const auto& edges = refMesh.featureEdges();
    const auto& pos = refMesh.positions();
    if (edges.empty()) return;

    std::vector<LineVertex> lines;
    lines.reserve(edges.size() * 2);
    for (const auto& e : edges) {
        const Vec3f& a = pos[e.v0];
        const Vec3f& b = pos[e.v1];
        float intensity = std::clamp((e.dihedralDeg - 20.0f) / 60.0f, 0.35f, 1.0f);
        lines.push_back({a.x, a.y, a.z, 0.10f, 0.85f * intensity, 0.95f * intensity, 0.72f});
        lines.push_back({b.x, b.y, b.z, 0.10f, 0.85f * intensity, 0.95f * intensity, 0.72f});
    }

    D3D11_BUFFER_DESC vbd{};
    vbd.ByteWidth = static_cast<UINT>(lines.size() * sizeof(LineVertex));
    vbd.Usage = D3D11_USAGE_IMMUTABLE;
    vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA init{lines.data(), 0, 0};
    if (SUCCEEDED(m_device->CreateBuffer(&vbd, &init, m_featureVB.GetAddressOf()))) {
        m_featureVertCount = static_cast<uint32_t>(lines.size());
    }
}

void Dx11Renderer::ensureDynamicBuffer(Microsoft::WRL::ComPtr<ID3D11Buffer>& buf, size_t& capBytes,
                                       size_t neededBytes, UINT bindFlags) {
    if (neededBytes == 0) return;
    if (buf && capBytes >= neededBytes) return;

    size_t newCap = std::max(neededBytes, capBytes * 2);
    newCap = std::max<size_t>(newCap, 65536);

    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = static_cast<UINT>(newCap);
    bd.Usage = D3D11_USAGE_DYNAMIC;
    bd.BindFlags = bindFlags;
    bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;

    buf.Reset();
    if (SUCCEEDED(m_device->CreateBuffer(&bd, nullptr, buf.GetAddressOf()))) {
        capBytes = newCap;
    }
}

void Dx11Renderer::beginFrame(const Camera& camera, const RenderSettings& settings) {
    const float clearColor[4] = {0.105f, 0.115f, 0.135f, 1.0f};
    m_context->OMSetRenderTargets(1, m_rtv.GetAddressOf(), m_dsv.Get());
    m_context->ClearRenderTargetView(m_rtv.Get(), clearColor);
    m_context->ClearDepthStencilView(m_dsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0);

    D3D11_VIEWPORT vp{};
    vp.Width = static_cast<float>(m_width);
    vp.Height = static_cast<float>(m_height);
    vp.MaxDepth = 1.0f;
    m_context->RSSetViewports(1, &vp);

    float aspect = static_cast<float>(m_width) / std::max(static_cast<float>(m_height), 1.0f);
    FrameConstants fc{};
    fc.viewProj = camera.viewProjMatrix(aspect).transposed();
    Vec3f cp = camera.position();
    fc.camPosAndMode = {cp.x, cp.y, cp.z, static_cast<float>(static_cast<int>(settings.refShading))};
    fc.params = {settings.zebraFrequency, settings.retopoDepthBias, settings.showFeatureEdges ? 1.0f : 0.0f, settings.refOpacity};
    fc.retopoParams = {
        static_cast<float>(static_cast<int>(settings.retopoShading)),
        settings.showDeviationHeatmap ? 1.0f : 0.0f,
        settings.zebraVertical ? 1.0f : 0.0f,
        0.0f
    };

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(m_context->Map(m_frameCB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &fc, sizeof(fc));
        m_context->Unmap(m_frameCB.Get(), 0);
    }
    m_context->VSSetConstantBuffers(0, 1, m_frameCB.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_frameCB.GetAddressOf());
}

void Dx11Renderer::drawGridAndAxes(const Camera& camera, const RenderSettings& settings) {
    if (!settings.showGrid && !settings.showSymmetryPlane) return;

    std::vector<LineVertex> lines;
    lines.reserve(200);

    if (settings.showGrid) {
        const int halfN = 10;
        const float step = 0.5f;
        const float y = -1.2f;
        for (int i = -halfN; i <= halfN; ++i) {
            float c = static_cast<float>(i) * step;
            float a = (i == 0) ? 0.35f : 0.14f;
            float col = (i == 0) ? 0.45f : 0.30f;
            lines.push_back({c, y, -halfN * step, col, col, col + 0.04f, a});
            lines.push_back({c, y,  halfN * step, col, col, col + 0.04f, a});
            lines.push_back({-halfN * step, y, c, col, col, col + 0.04f, a});
            lines.push_back({ halfN * step, y, c, col, col, col + 0.04f, a});
        }
    }

    if (settings.showSymmetryPlane) {
        // Subtle red/magenta X=0 symmetry guide along ground
        lines.push_back({0.0f, -1.19f, -4.0f, 0.95f, 0.25f, 0.45f, 0.55f});
        lines.push_back({0.0f, -1.19f,  4.0f, 0.95f, 0.25f, 0.45f, 0.55f});
    }

    if (lines.empty()) return;
    ensureDynamicBuffer(m_lineVB, m_lineVBCap, lines.size() * sizeof(LineVertex), D3D11_BIND_VERTEX_BUFFER);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (SUCCEEDED(m_context->Map(m_lineVB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, lines.data(), lines.size() * sizeof(LineVertex));
        m_context->Unmap(m_lineVB.Get(), 0);
    }

    UINT stride = sizeof(LineVertex), offset = 0;
    m_context->IASetInputLayout(m_lineLayout.Get());
    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
    m_context->IASetVertexBuffers(0, 1, m_lineVB.GetAddressOf(), &stride, &offset);
    m_context->VSSetShader(m_lineVS.Get(), nullptr, 0);
    m_context->PSSetShader(m_linePS.Get(), nullptr, 0);
    m_context->RSSetState(m_rsSolidNoCull.Get());
    m_context->OMSetDepthStencilState(m_dsReadOnly.Get(), 0);
    float bf[4] = {};
    m_context->OMSetBlendState(m_bsAlpha.Get(), bf, 0xFFFFFFFFu);
    m_context->Draw(static_cast<UINT>(lines.size()), 0);

    (void)camera;
}

void Dx11Renderer::drawScene(const RefMesh& refMesh,
                             const Camera& camera,
                             const RenderSettings& settings,
                             const std::vector<SolidVertex>& retopoTris,
                             const std::vector<LineVertex>& overlayLines,
                             const std::vector<LineVertex>& depthLines) {
    m_stats = {};
    float blendFactor[4] = {};

    // 0. If reference mesh is semi-transparent, draw background grid first so it shows cleanly through
    const bool refTransparent = settings.refOpacity < 0.995f;
    if (refTransparent) {
        drawGridAndAxes(camera, settings);
    }

    // 1. Massive Reference Mesh (Frustum-culled 64K-tri spatial chunks)
    if (settings.showRefMesh && settings.refOpacity > 0.005f && m_refVB && m_refIB && !m_refChunks.empty()) {
        float aspect = static_cast<float>(m_width) / std::max(static_cast<float>(m_height), 1.0f);
        Frustum frustum = Frustum::fromViewProj(camera.viewProjMatrix(aspect));

        UINT stride = sizeof(RefGpuVertex), offset = 0;
        m_context->IASetInputLayout(m_refLayout.Get());
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->IASetVertexBuffers(0, 1, m_refVB.GetAddressOf(), &stride, &offset);
        m_context->IASetIndexBuffer(m_refIB.Get(), DXGI_FORMAT_R32_UINT, 0);
        m_context->VSSetShader(m_refVS.Get(), nullptr, 0);
        m_context->PSSetShader(m_refPS.Get(), nullptr, 0);
        m_context->RSSetState(m_rsSolidNoCull.Get());

        m_stats.refTotalChunks = static_cast<uint32_t>(m_refChunks.size());

        if (!refTransparent) {
            m_context->OMSetDepthStencilState(m_dsDefault.Get(), 0);
            m_context->OMSetBlendState(nullptr, blendFactor, 0xFFFFFFFFu);
            for (const MeshChunk& chunk : m_refChunks) {
                if (!frustum.intersectsAABB(chunk.bounds)) continue;
                m_context->DrawIndexed(chunk.indexCount, chunk.indexOffset, 0);
                m_stats.refVisibleChunks++;
                m_stats.refDrawnTris += chunk.indexCount / 3;
            }
        } else {
            // 2-pass artifact-free ghost transparency: depth prepass -> equal-depth alpha pass
            m_context->OMSetDepthStencilState(m_dsDefault.Get(), 0);
            m_context->OMSetBlendState(m_bsColorNone.Get(), blendFactor, 0xFFFFFFFFu);
            for (const MeshChunk& chunk : m_refChunks) {
                if (!frustum.intersectsAABB(chunk.bounds)) continue;
                m_context->DrawIndexed(chunk.indexCount, chunk.indexOffset, 0);
            }

            m_context->OMSetDepthStencilState(m_dsEqual.Get(), 0);
            m_context->OMSetBlendState(m_bsAlpha.Get(), blendFactor, 0xFFFFFFFFu);
            for (const MeshChunk& chunk : m_refChunks) {
                if (!frustum.intersectsAABB(chunk.bounds)) continue;
                m_context->DrawIndexed(chunk.indexCount, chunk.indexOffset, 0);
                m_stats.refVisibleChunks++;
                m_stats.refDrawnTris += chunk.indexCount / 3;
            }
        }

        if (settings.showRefWireframe) {
            m_context->RSSetState(m_rsWireframe.Get());
            m_context->OMSetDepthStencilState(m_dsReadOnly.Get(), 0);
            m_context->OMSetBlendState(m_bsAlpha.Get(), blendFactor, 0xFFFFFFFFu);
            for (const MeshChunk& chunk : m_refChunks) {
                if (!frustum.intersectsAABB(chunk.bounds)) continue;
                m_context->DrawIndexed(chunk.indexCount, chunk.indexOffset, 0);
            }
        }
    }

    // 2. Ground Grid & Symmetry Line (for opaque ref mesh)
    if (!refTransparent) {
        drawGridAndAxes(camera, settings);
    }

    // 3. Hard-Surface Detected Feature Ridges on Reference Mesh
    if (settings.showRefMesh && settings.showFeatureEdges && !settings.cleanPreview && m_featureVB && m_featureVertCount > 0) {
        UINT stride = sizeof(LineVertex), offset = 0;
        m_context->IASetInputLayout(m_lineLayout.Get());
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
        m_context->IASetVertexBuffers(0, 1, m_featureVB.GetAddressOf(), &stride, &offset);
        m_context->VSSetShader(m_lineVS.Get(), nullptr, 0);
        m_context->PSSetShader(m_linePS.Get(), nullptr, 0);
        m_context->RSSetState(m_rsSolidNoCull.Get());
        m_context->OMSetDepthStencilState(m_dsReadOnly.Get(), 0);
        m_context->OMSetBlendState(m_bsAlpha.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->Draw(m_featureVertCount, 0);
    }

    // 4. Multi-Layer Retopology & Dynamic SubD Surfaces
    if (settings.showRetopoOverlay && !retopoTris.empty()) {
        ensureDynamicBuffer(m_retopoVB, m_retopoVBCap, retopoTris.size() * sizeof(SolidVertex), D3D11_BIND_VERTEX_BUFFER);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(m_context->Map(m_retopoVB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            std::memcpy(mapped.pData, retopoTris.data(), retopoTris.size() * sizeof(SolidVertex));
            m_context->Unmap(m_retopoVB.Get(), 0);
        }

        UINT stride = sizeof(SolidVertex), offset = 0;
        m_context->IASetInputLayout(m_solidLayout.Get());
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->IASetVertexBuffers(0, 1, m_retopoVB.GetAddressOf(), &stride, &offset);
        m_context->VSSetShader(m_solidVS.Get(), nullptr, 0);
        m_context->PSSetShader(m_solidPS.Get(), nullptr, 0);
        m_context->RSSetState(m_rsRetopoBias.Get());
        m_context->OMSetDepthStencilState(m_dsDefault.Get(), 0);
        m_context->OMSetBlendState(m_bsAlpha.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->Draw(static_cast<UINT>(retopoTris.size()), 0);
        m_stats.retopoDrawnTris = static_cast<uint32_t>(retopoTris.size() / 3);
    }

    // 5. Depth-tested Topology Wireframes, Creases & Previews
    auto drawLineBatch = [&](const std::vector<LineVertex>& batch, ID3D11DepthStencilState* ds) {
        if (batch.empty()) return;
        ensureDynamicBuffer(m_lineVB, m_lineVBCap, batch.size() * sizeof(LineVertex), D3D11_BIND_VERTEX_BUFFER);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(m_context->Map(m_lineVB.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            std::memcpy(mapped.pData, batch.data(), batch.size() * sizeof(LineVertex));
            m_context->Unmap(m_lineVB.Get(), 0);
        }
        UINT stride = sizeof(LineVertex), offset = 0;
        m_context->IASetInputLayout(m_lineLayout.Get());
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_LINELIST);
        m_context->IASetVertexBuffers(0, 1, m_lineVB.GetAddressOf(), &stride, &offset);
        m_context->VSSetShader(m_lineVS.Get(), nullptr, 0);
        m_context->PSSetShader(m_linePS.Get(), nullptr, 0);
        m_context->RSSetState(m_rsSolidNoCull.Get());
        m_context->OMSetDepthStencilState(ds, 0);
        m_context->OMSetBlendState(m_bsAlpha.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->Draw(static_cast<UINT>(batch.size()), 0);
    };

    drawLineBatch(depthLines, m_dsReadOnly.Get());
    drawLineBatch(overlayLines, m_dsDisabled.Get());

    (void)refMesh;
}

void Dx11Renderer::endFrame(bool vsync) {
    m_swapChain->Present(vsync ? 1 : 0, 0);
}

} // namespace tf
