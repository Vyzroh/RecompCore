#include "efb_peek.hpp"

#include "../dolphin/vi/vi_internal.hpp"
#include "../gx/gx.hpp"
#include "../gfx/render_worker.hpp"
#include "../webgpu/gpu.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <string>

namespace aurora::gfx::efb_peek {
namespace {
Module Log("aurora::gfx::efb_peek");

using webgpu::g_device;
using webgpu::g_queue;

constexpr uint32_t WorkgroupSize = 8;

struct Params {
  uint32_t dstWidth = 0;
  uint32_t dstHeight = 0;
  uint32_t srcWidth = 0;
  uint32_t srcHeight = 0;
  float offsetX = 0.f;
  float offsetY = 0.f;
  float scaleX = 1.f;
  float scaleY = 1.f;
};
static_assert(sizeof(Params) == 32);

std::mutex g_mutex;
std::atomic_bool g_armed{false};
bool g_pendingCopy = false; // encoded, waiting for after_submit
bool g_inFlight = false;
bool g_ready = false;
bool g_failed = false;
wgpu::Buffer g_storage;
wgpu::Buffer g_readback;
wgpu::Buffer g_params;
uint32_t g_width = 0;
uint32_t g_height = 0;
uint64_t g_byteSize = 0;
EfbSnapshot g_result;
wgpu::BindGroupLayout g_layout;
wgpu::ComputePipeline g_pipeline;
bool g_pipelineFailed = false;

constexpr std::string_view ShaderPreamble = R"(
struct Params {
    dstSize: vec2u,
    srcSize: vec2u,
    offset: vec2f,
    scale: vec2f,
};

@group(0) @binding(0) var src_color: texture_2d<f32>;
@group(0) @binding(1) var src_depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> out_data: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
)"sv;

// Dolphin's HardwareEFBInterface::PeekDepthInternal: z24 = clamp(u32(depth * 2^24)).
constexpr std::string_view ReversedZBody = R"(
fn gx_z24(depth: f32) -> u32 {
    return min(u32(clamp(1.0 - depth, 0.0, 1.0) * 16777216.0), 0x00ffffffu);
}
)"sv;

constexpr std::string_view ForwardZBody = R"(
fn gx_z24(depth: f32) -> u32 {
    return min(u32(clamp(depth, 0.0, 1.0) * 16777216.0), 0x00ffffffu);
}
)"sv;

constexpr std::string_view ShaderMain = R"(
@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.dstSize.x || id.y >= params.dstSize.y) {
        return;
    }
    let dstCenter = vec2f(vec2u(id.xy)) + vec2f(0.5, 0.5);
    let srcPixel = clamp(vec2i(floor(params.offset + dstCenter * params.scale)), vec2i(0, 0),
                         vec2i(params.srcSize) - vec2i(1, 1));
    let c = textureLoad(src_color, srcPixel, 0);
    let q = vec4u(clamp(c, vec4f(0.0), vec4f(1.0)) * 255.0 + 0.5);
    let n = params.dstSize.x * params.dstSize.y;
    let i = id.y * params.dstSize.x + id.x;
    // Little-endian value a<<24 | r<<16 | g<<8 | b, as PeekColorInternal swizzles it.
    out_data[i] = (q.w << 24u) | (q.x << 16u) | (q.y << 8u) | q.z;
    out_data[n + i] = gx_z24(textureLoad(src_depth, srcPixel, 0));
}
)"sv;

bool ensure_pipeline() {
  if (g_pipeline) {
    return true;
  }
  if (g_pipelineFailed) {
    return false;
  }
  constexpr std::array entries{
      wgpu::BindGroupLayoutEntry{
          .binding = 0,
          .visibility = wgpu::ShaderStage::Compute,
          .texture = wgpu::TextureBindingLayout{.sampleType = wgpu::TextureSampleType::Float,
                                                .viewDimension = wgpu::TextureViewDimension::e2D},
      },
      wgpu::BindGroupLayoutEntry{
          .binding = 1,
          .visibility = wgpu::ShaderStage::Compute,
          .texture = wgpu::TextureBindingLayout{.sampleType = wgpu::TextureSampleType::Depth,
                                                .viewDimension = wgpu::TextureViewDimension::e2D},
      },
      wgpu::BindGroupLayoutEntry{
          .binding = 2,
          .visibility = wgpu::ShaderStage::Compute,
          .buffer = wgpu::BufferBindingLayout{.type = wgpu::BufferBindingType::Storage},
      },
      wgpu::BindGroupLayoutEntry{
          .binding = 3,
          .visibility = wgpu::ShaderStage::Compute,
          .buffer = wgpu::BufferBindingLayout{.type = wgpu::BufferBindingType::Uniform},
      },
  };
  const wgpu::BindGroupLayoutDescriptor layoutDescriptor{
      .label = "EFB Peek Bind Group Layout",
      .entryCount = entries.size(),
      .entries = entries.data(),
  };
  g_layout = g_device.CreateBindGroupLayout(&layoutDescriptor);

  std::string source;
  source += ShaderPreamble;
  source += gx::UseReversedZ ? ReversedZBody : ForwardZBody;
  source += ShaderMain;
  const wgpu::ShaderSourceWGSL wgslSource{wgpu::ShaderSourceWGSL::Init{.code = source.c_str()}};
  const wgpu::ShaderModuleDescriptor moduleDescriptor{.nextInChain = &wgslSource, .label = "EFB Peek Shader"};
  const auto module = g_device.CreateShaderModule(&moduleDescriptor);
  const wgpu::PipelineLayoutDescriptor pipelineLayoutDescriptor{
      .bindGroupLayoutCount = 1,
      .bindGroupLayouts = &g_layout,
  };
  const auto pipelineLayout = g_device.CreatePipelineLayout(&pipelineLayoutDescriptor);
  const wgpu::ComputePipelineDescriptor pipelineDescriptor{
      .label = "EFB Peek Pipeline",
      .layout = pipelineLayout,
      .compute = wgpu::ComputeState{.module = module, .entryPoint = "cs_main"},
  };
  g_pipeline = g_device.CreateComputePipeline(&pipelineDescriptor);
  if (!g_pipeline) {
    g_pipelineFailed = true;
    return false;
  }
  return true;
}

Params make_params(wgpu::Extent3D sourceSize, Vec2<uint32_t> dstSize) noexcept {
  Params params{
      .dstWidth = dstSize.x,
      .dstHeight = dstSize.y,
      .srcWidth = sourceSize.width,
      .srcHeight = sourceSize.height,
  };
  if (gx::g_gxState.viewportPolicy == AURORA_VIEWPORT_NATIVE) {
    return params;
  }
  const auto logicalSize = vi::configured_fb_size();
  if (logicalSize.x == 0 || logicalSize.y == 0 || sourceSize.width == 0 || sourceSize.height == 0) {
    return params;
  }
  const bool stretch = gx::g_gxState.viewportPolicy == AURORA_VIEWPORT_STRETCH;
  const float scaleX = static_cast<float>(sourceSize.width) / static_cast<float>(logicalSize.x);
  const float scaleY = static_cast<float>(sourceSize.height) / static_cast<float>(logicalSize.y);
  const float scale = std::min(scaleX, scaleY);
  params.scaleX = stretch ? scaleX : scale;
  params.scaleY = stretch ? scaleY : scale;
  params.offsetX =
      stretch ? 0.f : (static_cast<float>(sourceSize.width) - static_cast<float>(logicalSize.x) * scale) * 0.5f;
  params.offsetY =
      stretch ? 0.f : (static_cast<float>(sourceSize.height) - static_cast<float>(logicalSize.y) * scale) * 0.5f;
  return params;
}

void complete_map(wgpu::MapAsyncStatus status, wgpu::StringView message) {
  std::lock_guard lock{g_mutex};
  if (status == wgpu::MapAsyncStatus::Success) {
    const size_t count = static_cast<size_t>(g_width) * g_height;
    const auto* mapped = static_cast<const uint32_t*>(g_readback.GetConstMappedRange(0, count * 2u * sizeof(uint32_t)));
    if (mapped != nullptr) {
      g_result.width = g_width;
      g_result.height = g_height;
      g_result.color.assign(mapped, mapped + count);
      g_result.depth.assign(mapped + count, mapped + 2u * count);
      g_ready = true;
    } else {
      g_failed = true;
    }
    g_readback.Unmap();
  } else {
    if (status != wgpu::MapAsyncStatus::CallbackCancelled && status != wgpu::MapAsyncStatus::Aborted) {
      Log.warn("EFB peek readback mapping failed: {}", message);
    }
    g_failed = true;
  }
  g_inFlight = false;
}
} // namespace

void arm() noexcept {
  std::lock_guard lock{g_mutex};
  g_ready = false;
  g_failed = false;
  g_inFlight = true;
  g_armed.store(true, std::memory_order_release);
}

void encode(const wgpu::CommandEncoder& cmd, const wgpu::TextureView& colorView, const wgpu::TextureView& depthView,
            wgpu::Extent3D sourceSize, uint32_t msaaSamples) noexcept {
  if (!g_armed.exchange(false, std::memory_order_acq_rel)) {
    return;
  }
  const auto fail = [] {
    std::lock_guard lock{g_mutex};
    g_failed = true;
    g_inFlight = false;
  };
  const auto dstSize = vi::configured_fb_size();
  if (!colorView || !depthView || dstSize.x == 0 || dstSize.y == 0 || sourceSize.width == 0 ||
      sourceSize.height == 0) {
    fail();
    return;
  }
  if (msaaSamples > 1) {
    Log.warn("EFB peeks from a multisampled EFB are not supported");
    fail();
    return;
  }
  if (!ensure_pipeline()) {
    fail();
    return;
  }
  const uint64_t count = static_cast<uint64_t>(dstSize.x) * dstSize.y;
  const uint64_t byteSize = count * 2u * sizeof(uint32_t);
  if (!g_storage || g_width != dstSize.x || g_height != dstSize.y) {
    g_width = dstSize.x;
    g_height = dstSize.y;
    g_byteSize = byteSize;
    const wgpu::BufferDescriptor storageDescriptor{
        .label = "EFB Peek Storage Buffer",
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = byteSize,
    };
    g_storage = g_device.CreateBuffer(&storageDescriptor);
    const wgpu::BufferDescriptor readbackDescriptor{
        .label = "EFB Peek Readback Buffer",
        .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
        .size = byteSize,
    };
    g_readback = g_device.CreateBuffer(&readbackDescriptor);
    const wgpu::BufferDescriptor paramsDescriptor{
        .label = "EFB Peek Params Buffer",
        .usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst,
        .size = sizeof(Params),
    };
    g_params = g_device.CreateBuffer(&paramsDescriptor);
  }
  if (!g_storage || !g_readback || !g_params) {
    fail();
    return;
  }
  const Params params = make_params(sourceSize, dstSize);
  g_queue.WriteBuffer(g_params, 0, &params, sizeof(params));
  const std::array bindGroupEntries{
      wgpu::BindGroupEntry{.binding = 0, .textureView = colorView},
      wgpu::BindGroupEntry{.binding = 1, .textureView = depthView},
      wgpu::BindGroupEntry{.binding = 2, .buffer = g_storage, .size = g_byteSize},
      wgpu::BindGroupEntry{.binding = 3, .buffer = g_params, .size = sizeof(Params)},
  };
  const wgpu::BindGroupDescriptor bindGroupDescriptor{
      .label = "EFB Peek Bind Group",
      .layout = g_layout,
      .entryCount = bindGroupEntries.size(),
      .entries = bindGroupEntries.data(),
  };
  const auto bindGroup = g_device.CreateBindGroup(&bindGroupDescriptor);
  const wgpu::ComputePassDescriptor passDescriptor{.label = "EFB Peek Compute Pass"};
  const auto pass = cmd.BeginComputePass(&passDescriptor);
  pass.SetPipeline(g_pipeline);
  pass.SetBindGroup(0, bindGroup);
  pass.DispatchWorkgroups((dstSize.x + WorkgroupSize - 1) / WorkgroupSize,
                          (dstSize.y + WorkgroupSize - 1) / WorkgroupSize);
  pass.End();
  cmd.CopyBufferToBuffer(g_storage, 0, g_readback, 0, g_byteSize);
  std::lock_guard lock{g_mutex};
  g_pendingCopy = true;
}

void after_submit() noexcept {
  wgpu::Buffer readback;
  uint64_t size = 0;
  {
    std::lock_guard lock{g_mutex};
    if (!g_pendingCopy) {
      return;
    }
    g_pendingCopy = false;
    readback = g_readback;
    size = g_byteSize;
  }
  // MapAsync outside the lock: Dawn may run the callback inline.
  readback.MapAsync(wgpu::MapMode::Read, 0, size, wgpu::CallbackMode::AllowSpontaneous,
                    [](wgpu::MapAsyncStatus status, wgpu::StringView message) { complete_map(status, message); });
}

bool take(EfbSnapshot& out) noexcept {
  std::lock_guard lock{g_mutex};
  if (!g_ready) {
    return false;
  }
  out = std::move(g_result);
  g_ready = false;
  return true;
}

// 1 = still pending, 0 = failed (no data will come), 2 = ready.
int status() noexcept {
  std::lock_guard lock{g_mutex};
  if (g_ready) {
    return 2;
  }
  return g_failed || !g_inFlight ? 0 : 1;
}

void cancel() noexcept {
  g_armed.store(false, std::memory_order_release);
  std::lock_guard lock{g_mutex};
  g_inFlight = false;
  g_ready = false;
}

void shutdown() noexcept {
  g_pipeline = {};
  g_layout = {};
  g_storage = {};
  g_readback = {};
  g_params = {};
  g_width = g_height = 0;
}

} // namespace aurora::gfx::efb_peek
