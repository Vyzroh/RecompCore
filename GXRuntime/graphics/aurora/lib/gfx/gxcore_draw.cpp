#include <cstdlib>
#include "gxcore_draw.hpp"

#include "../webgpu/gpu.hpp"
#include "../gx/gx.hpp" // UseReversedZ + set_logical_viewport (substrate glue)
#include "texture.hpp"
#include "texture_convert.hpp"
#include "tex_copy_conv.hpp" // EFB-copy format conversion (63/S16)

#include <gxruntime/gxcore/gxcore.hpp> // EfbCopyCommand
#include <gxruntime/gxcore/texture_decode.hpp>

#include <absl/container/flat_hash_map.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace aurora::gfx::gxcore {

namespace gxc = gxruntime::gxcore;

using webgpu::g_device;
using webgpu::g_graphicsConfig;

static Module Log("aurora::gfx::gxcore");

namespace {

wgpu::CompareFunction to_compare(gxc::CompareMode func) {
  // GC compare flipped for the substrate's reversed-Z (gx/gx.cpp:526 shape).
  switch (func) {
  case gxc::CompareMode::Never:
    return wgpu::CompareFunction::Never;
  case gxc::CompareMode::Less:
    return gx::UseReversedZ ? wgpu::CompareFunction::Greater
                            : wgpu::CompareFunction::Less;
  case gxc::CompareMode::Equal:
    return wgpu::CompareFunction::Equal;
  case gxc::CompareMode::LEqual:
    return gx::UseReversedZ ? wgpu::CompareFunction::GreaterEqual
                            : wgpu::CompareFunction::LessEqual;
  case gxc::CompareMode::Greater:
    return gx::UseReversedZ ? wgpu::CompareFunction::Less
                            : wgpu::CompareFunction::Greater;
  case gxc::CompareMode::NEqual:
    return wgpu::CompareFunction::NotEqual;
  case gxc::CompareMode::GEqual:
    return gx::UseReversedZ ? wgpu::CompareFunction::LessEqual
                            : wgpu::CompareFunction::GreaterEqual;
  case gxc::CompareMode::Always:
  default:
    return wgpu::CompareFunction::Always;
  }
}

wgpu::BlendFactor to_blend_factor_src(gxc::SrcBlendFactor factor) {
  switch (factor) {
  case gxc::SrcBlendFactor::Zero:
    return wgpu::BlendFactor::Zero;
  case gxc::SrcBlendFactor::One:
    return wgpu::BlendFactor::One;
  case gxc::SrcBlendFactor::DstClr:
    return wgpu::BlendFactor::Dst;
  case gxc::SrcBlendFactor::InvDstClr:
    return wgpu::BlendFactor::OneMinusDst;
  case gxc::SrcBlendFactor::SrcAlpha:
    return wgpu::BlendFactor::SrcAlpha;
  case gxc::SrcBlendFactor::InvSrcAlpha:
    return wgpu::BlendFactor::OneMinusSrcAlpha;
  case gxc::SrcBlendFactor::DstAlpha:
    return wgpu::BlendFactor::DstAlpha;
  case gxc::SrcBlendFactor::InvDstAlpha:
  default:
    return wgpu::BlendFactor::OneMinusDstAlpha;
  }
}

wgpu::BlendFactor to_blend_factor_dst(gxc::DstBlendFactor factor) {
  switch (factor) {
  case gxc::DstBlendFactor::Zero:
    return wgpu::BlendFactor::Zero;
  case gxc::DstBlendFactor::One:
    return wgpu::BlendFactor::One;
  case gxc::DstBlendFactor::SrcClr:
    return wgpu::BlendFactor::Src;
  case gxc::DstBlendFactor::InvSrcClr:
    return wgpu::BlendFactor::OneMinusSrc;
  case gxc::DstBlendFactor::SrcAlpha:
    return wgpu::BlendFactor::SrcAlpha;
  case gxc::DstBlendFactor::InvSrcAlpha:
    return wgpu::BlendFactor::OneMinusSrcAlpha;
  case gxc::DstBlendFactor::DstAlpha:
    return wgpu::BlendFactor::DstAlpha;
  case gxc::DstBlendFactor::InvDstAlpha:
  default:
    return wgpu::BlendFactor::OneMinusDstAlpha;
  }
}

// Texture bind group layout for a used-texmap set (63/Mfin multi-texmap): texmap
// t occupies binding 2t (texture) + 2t+1 (sampler), matching the WGSL. Cached per
// mask; used_mask=1 (texmap 0 only) reproduces the pre-Mfin single-texmap layout.
// Released in shutdown() with the device (a function-local static outlived it
// and, in a DLL, released the last device reference at process detach).
absl::flat_hash_map<uint32_t, wgpu::BindGroupLayout> g_textureBindGroupLayouts;

wgpu::BindGroupLayout texture_bind_group_layout(uint32_t used_mask = 1u) {
  auto& cache = g_textureBindGroupLayouts;
  auto it = cache.find(used_mask);
  if (it != cache.end())
    return it->second;
  std::vector<wgpu::BindGroupLayoutEntry> entries;
  for (uint32_t t = 0; t < 8u; ++t) {
    if ((used_mask & (1u << t)) == 0u)
      continue;
    entries.push_back(wgpu::BindGroupLayoutEntry{
        .binding = 2u * t,
        .visibility = wgpu::ShaderStage::Fragment,
        .texture =
            wgpu::TextureBindingLayout{
                .sampleType = wgpu::TextureSampleType::Float,
                .viewDimension = wgpu::TextureViewDimension::e2D,
            },
    });
    entries.push_back(wgpu::BindGroupLayoutEntry{
        .binding = 2u * t + 1u,
        .visibility = wgpu::ShaderStage::Fragment,
        .sampler =
            wgpu::SamplerBindingLayout{
                .type = wgpu::SamplerBindingType::Filtering,
            },
    });
  }
  const wgpu::BindGroupLayoutDescriptor descriptor{
      .label = "GXCore Texture Bind Group Layout",
      .entryCount = entries.size(),
      .entries = entries.data(),
  };
  auto layout = g_device.CreateBindGroupLayout(&descriptor);
  cache.emplace(used_mask, layout);
  return layout;
}

// Guest-identity texture cache (S13 A3). Keyed by the texture's guest identity
// AND the TLUT identity it indexes: the same CI image bytes re-palettized to a
// different TLUT decode to different pixels, so the palette address/format/
// entries are part of the key. 63/Mfin adds `content_hash` (xxh3 of the actual
// source texels + TLUT): the live game reuses one guest texture-buffer address
// for different images across screens (stadium select overwrites the captain
// art) and streams movie frames through a single buffer, so identity alone would
// bind the stale decode. Hashing the content makes a content change under an
// unchanged identity a distinct entry (Dolphin/Aurora texel-hash model). Static
// replay fixtures never rewrite an address, so the no-reconvert property holds.
struct TextureKey {
  uint32_t address;
  uint32_t size;
  uint32_t format;
  uint32_t width;
  uint32_t height;
  uint32_t mip_count;
  uint32_t tlut_address;
  uint32_t tlut_format;
  uint32_t tlut_entries;
  uint64_t content_hash;
  bool operator==(const TextureKey&) const = default;
  template <typename H>
  friend H AbslHashValue(H h, const TextureKey& key) {
    return H::combine(std::move(h), key.address, key.size, key.format,
                      key.width, key.height, key.mip_count, key.tlut_address,
                      key.tlut_format, key.tlut_entries, key.content_hash);
  }
};

absl::flat_hash_map<TextureKey, TextureHandle> g_textureCache;
// address -> the key currently cached at that guest address. When new content
// arrives at an address (movie streaming, screen transitions), the prior entry
// for that address is evicted so the content-hashed cache stays bounded to one
// live entry per buffer instead of accumulating every historical frame.
absl::flat_hash_map<uint32_t, TextureKey> g_textureAddrKey;
TextureCacheStats g_textureCacheStats;

// EFB copy-to-texture destinations (63/S16): dest guest address -> resolved EFB
// texture. A draw binding a texture at one of these addresses samples the copied
// EFB content instead of the (stale, never-written-by-us) guest memory there.
// Mirrors aurora lib/gx GXState::copyTextures. Copies key by dest address only
// (a re-copy to the same address updates in place, matching the live path).
//
// The copy never reaches guest RAM, so RAM at the destination keeps whatever
// the game left there. A copy stays the texture at its address until a new copy
// replaces it or the CPU writes real texels over it: each entry keeps a
// fingerprint of that RAM taken at copy time and a bind whose RAM no longer
// matches retires the copy and decodes RAM (Dolphin's FIFO recorder shadows the
// copy range the same way, so a later memory update there is a CPU write). The
// offline replay gets those writes as MEM_UPDATE records, the live game
// (gxlive) writes the RAM directly; neither needs an explicit invalidation.
struct EfbCopyEntry {
  TextureHandle handle;
  uint64_t ram_fingerprint = 0;
  uint32_t ram_size = 0;
  bool has_ram = false; // destination RAM resolved at copy time
  uint32_t verified_epoch = 0; // g_hashEpoch at the last fingerprint match
};
absl::flat_hash_map<uint32_t, EfbCopyEntry> g_efbCopyTextures;

// Samplers by their TX_SETMODE0/1 words, and the last single-texmap texture
// bind group (see submit_draw_plan). Released in shutdown().
absl::flat_hash_map<uint64_t, wgpu::Sampler> g_samplerMemo;
struct LastTextureBind {
  uint32_t frame = UINT32_MAX;
  WGPUTextureView view = nullptr;
  WGPUSampler sampler = nullptr;
  BindGroupRef ref = 0;
};
LastTextureBind g_lastTextureBind;
struct LastPipeline {
  uint32_t frame = UINT32_MAX;
  uint32_t msaaSamples = 0;
  gxc::PipelineKey key{};
  PipelineRef ref = 0;
};
LastPipeline g_lastPipeline;

// Draw batching. Most draws are the next strip of the same mesh: same
// pipeline, uniform blocks and texture bind group as the draw before, with no
// viewport or scissor change between them. Such a draw is appended to the
// previous draw command: its vertices already follow that command's in the
// frame's vertex buffer, so its indices are rebased by the vertex count drawn
// so far and appended to the command's index range. Primitives of one draw
// rasterize and blend in index order, so the result is that of separate draws.
// GXCORE_BATCH=0 turns batching (and the repeat path below) off.
const bool g_batchEnabled = [] {
  const char* value = std::getenv("GXCORE_BATCH");
  return value == nullptr || value[0] != '0';
}();
constexpr uint32_t kVertexStride = gxc::kVertexFloats * sizeof(float);
std::vector<uint16_t> g_rebasedIndices;
unsigned long long g_drawsMerged = 0, g_drawsRepeated = 0;

// The last draw submitted, for plans that repeat its state (same nonzero
// DrawPlan::state_serial): within the same frame, texture hash epoch and
// sample count, everything submit_draw_plan derives from the plan's state
// (viewport, scissor, texture handles, bind group, uniform blocks, pipeline)
// comes out the same, so only the geometry is pushed.
struct LastSubmit {
  uint32_t serial = 0; // 0 = nothing to repeat
  uint32_t frame = UINT32_MAX;
  uint32_t epoch = 0;
  uint32_t samples = 0;
  DrawData draw{}; // state of the draw as pushed (ranges of its own geometry)
};
LastSubmit g_lastSubmit;

bool same_draw_state(const DrawData& a, const DrawData& b) {
  return a.pipeline == b.pipeline && a.uniformRange.offset == b.uniformRange.offset &&
         a.uniformRange.size == b.uniformRange.size &&
         a.pixelUniformRange.offset == b.pixelUniformRange.offset &&
         a.pixelUniformRange.size == b.pixelUniformRange.size &&
         a.textureBindGroup == b.textureBindGroup && a.tev == b.tev;
}

// Push the plan's vertices and indices, and either extend the previous draw
// command (same state, nothing pushed in between, indices still fit 16 bits)
// or push a new one with `state`'s pipeline, uniforms and bind group.
void push_geometry(const gxc::DrawPlan& plan, const DrawData& state) {
  const auto vertRange = push_verts(
      reinterpret_cast<const uint8_t*>(plan.vertices.data()),
      plan.vertices.size() * sizeof(float), 4);
  const uint32_t indexCount = static_cast<uint32_t>(plan.indices.size());
  DrawData* last = g_batchEnabled ? get_last_draw_command<DrawData>() : nullptr;
  if (last != nullptr && same_draw_state(*last, state) &&
      last->vertRange.offset + last->vertRange.size == vertRange.offset &&
      last->vertRange.size % kVertexStride == 0u &&
      last->idxRange.offset + last->idxRange.size == index_bytes_pushed()) {
    const uint32_t base = last->vertRange.size / kVertexStride;
    if (base + plan.vertex_count <= 0x10000u) {
      g_rebasedIndices.resize(indexCount);
      for (uint32_t i = 0; i < indexCount; ++i)
        g_rebasedIndices[i] = static_cast<uint16_t>(plan.indices[i] + base);
      const auto idxRange = push_indices(
          reinterpret_cast<const uint8_t*>(g_rebasedIndices.data()),
          indexCount * sizeof(uint16_t), 0);
      last->vertRange.size += vertRange.size;
      last->idxRange.size += idxRange.size;
      last->indexCount += indexCount;
      ++g_drawsMerged;
      return;
    }
  }
  const auto idxRange = push_indices(
      reinterpret_cast<const uint8_t*>(plan.indices.data()),
      indexCount * sizeof(uint16_t), 4);
  DrawData draw = state;
  draw.vertRange = vertRange;
  draw.idxRange = idxRange;
  draw.indexCount = indexCount;
  push_draw_command(draw);
}

// A palette is hashed on every bind (TMEM loads need no invalidate), so a
// plan that samples a CI texture always takes the full path.
bool plan_reads_palette(const gxc::DrawPlan& plan) {
  if (plan.pipeline.shader.textured == 0)
    return false;
  if (plan.texmap_mask == 0u)
    return plan.has_texture && gxc::is_ci_format(plan.tex_format);
  for (uint32_t t = 0; t < 8u; ++t)
    if ((plan.texmap_mask & (1u << t)) != 0u && gxc::is_ci_format(plan.textures[t].format))
      return true;
  return false;
}

// The previous uniform block of one kind and where it went in this frame's
// uniform buffer. Consecutive draws very often carry an identical block (same
// object, next material): then the draw points at the earlier copy instead of
// writing another one (the staging buffer is write-combined, so the copy is the
// expensive part). The comparison runs against a CPU copy, never the buffer.
struct LastUniform {
  uint32_t frame = UINT32_MAX;
  Range range{};
  std::vector<uint8_t> bytes;
};
LastUniform g_lastVsc;
LastUniform g_lastPsc;
unsigned long long g_uniformShared = 0, g_uniformPushed = 0;

Range push_uniform_shared(LastUniform& last, const uint8_t* data, size_t size) {
  const uint32_t frame = current_frame();
  if (last.frame == frame && last.bytes.size() == size &&
      std::memcmp(last.bytes.data(), data, size) == 0) {
    ++g_uniformShared;
    return last.range;
  }
  ++g_uniformPushed;
  last.range = push_uniform(data, size);
  last.bytes.assign(data, data + size);
  last.frame = frame;
  return last.range;
}

// Hash of the texels at a guest address, reused until `g_hashEpoch` moves on. A
// frame draws tens of thousands of times from a few hundred textures, and
// hashing each bind (~7 KB on average) was ~10% of the CPU path. The GX texture
// cache is not coherent with RAM: software has to invalidate it (BP 0x66,
// GXInvalidateTexAll) after rewriting texels it has used, so RAM that changes
// under a bound texture without one is not expected to show up. The epoch moves
// on every texture invalidate, EFB copy (each frame ends with the display copy)
// and texture cache reset. GXCORE_TEX_HASH_MEMO=0 hashes every bind. The
// palette is never memoized: loading one into TMEM needs no invalidate.
struct HashMemoKey {
  uint32_t address;
  uint32_t size;
  bool operator==(const HashMemoKey&) const = default;
  template <typename H>
  friend H AbslHashValue(H h, const HashMemoKey& key) {
    return H::combine(std::move(h), key.address, key.size);
  }
};
struct HashMemoEntry {
  uint64_t hash = 0;
  uint32_t epoch = 0; // 0 = never hashed
};
absl::flat_hash_map<HashMemoKey, HashMemoEntry> g_hashMemo;
uint32_t g_hashEpoch = 1;
const bool g_hashMemoEnabled = [] {
  const char* value = std::getenv("GXCORE_TEX_HASH_MEMO");
  return value == nullptr || value[0] != '0';
}();

// Texture handles of palette-less binds by everything that feeds their cache
// key bar the texel hash (direct-mapped, valid within one hash epoch): a bind
// that repeats within the epoch skips the key build and the cache lookup.
struct BindMemo {
  uint32_t epoch = 0;
  uint32_t address = 0, tsize = 0, format = 0, width = 0, height = 0;
  uint32_t requested_mips = 0, available = 0;
  TextureHandle handle;
};
BindMemo g_bindMemo[256];

uint64_t texel_hash(uint32_t address, const uint8_t* bytes, uint32_t size) {
  if (!g_hashMemoEnabled)
    return XXH3_64bits(bytes, size);
  if (g_hashMemo.size() > 65536u)
    g_hashMemo.clear();
  HashMemoEntry& entry = g_hashMemo[HashMemoKey{address, size}];
  if (entry.epoch != g_hashEpoch) {
    entry.hash = XXH3_64bits(bytes, size);
    entry.epoch = g_hashEpoch;
  }
  return entry.hash;
}

// Sampled XXH3 of guest RAM (cost bounded per bind): small ranges whole, larger
// ones as 64-byte blocks every 1 KiB plus the tail, ~6% of the bytes, like
// Dolphin's sampled texture hash. A CPU upload of a new image rewrites the
// whole range, so the samples catch it.
uint64_t ram_fingerprint(const uint8_t* data, uint32_t size) {
  constexpr uint32_t kWhole = 16384u;
  constexpr uint32_t kBlock = 64u;
  constexpr uint32_t kStride = 1024u;
  if (size <= kWhole)
    return XXH3_64bits(data, size);
  uint64_t hash = size;
  for (uint32_t offset = 0; offset + kBlock <= size; offset += kStride)
    hash = XXH3_64bits_withSeed(data + offset, kBlock, hash);
  return XXH3_64bits_withSeed(data + size - kBlock, kBlock, hash);
}

} // namespace

wgpu::RenderPipeline create_pipeline(const PipelineConfig& config) {
  gxc::PipelineKey key = config.key;
  // Without dual-source blending a destination-alpha draw whose color blend
  // reads source alpha keeps the TEV alpha in its single output (the stored
  // alpha is then the TEV alpha, not the constant).
  if (key.shader.dst_alpha == 2u && !webgpu::g_dualSourceBlendingSupported)
    key.shader.dst_alpha = 0u;
  const bool dual_source = key.shader.dst_alpha == 2u;
  const std::string wgsl = gxc::generate_wgsl(key.shader);
  wgpu::ShaderSourceWGSL sourceDescriptor{};
  sourceDescriptor.code = wgsl.c_str();
  const wgpu::ShaderModuleDescriptor moduleDescriptor{
      .nextInChain = &sourceDescriptor,
      .label = "GXCore Shader Module",
  };
  const auto module = g_device.CreateShaderModule(&moduleDescriptor);

  // Group 0 keeps the pass preamble's static bind group compatible (the shader
  // never references it); 1 = shared dynamic VS uniform. On the TEV path (S14)
  // 2 = shared dynamic PS uniform and 3 = texture; else 2 = texture. Putting
  // the PS uniform before the texture keeps an untextured TEV draw gap-free.
  const bool tev = key.shader.tev_valid != 0;
  const bool textured = key.shader.textured != 0;
  // Multi-texmap: the texture group's layout matches the set of texmaps the WGSL
  // declares (derived identically from the shader key), so pipeline and bind
  // group agree. Untextured draws never use the texture group (layoutCount below).
  // A single used texmap (any slot, e.g. only an indirect map) is the
  // single-texmap fast path: tex0 at binding 0/1, like its bind group.
  uint32_t tex_mask = textured ? gxc::used_texmap_mask(key.shader) : 1u;
  if (gxc::texmap_popcount(tex_mask) <= 1u)
    tex_mask = 1u;
  std::array<wgpu::BindGroupLayout, 4> bindGroupLayouts{
      g_staticBindGroupLayout,
      g_uniformBindGroupLayout,
      tev ? g_uniformBindGroupLayout : texture_bind_group_layout(tex_mask),
      texture_bind_group_layout(tex_mask),
  };
  const size_t layoutCount = tev ? (textured ? 4 : 3) : (textured ? 3 : 2);
  const wgpu::PipelineLayoutDescriptor layoutDescriptor{
      .label = "GXCore Pipeline Layout",
      .bindGroupLayoutCount = layoutCount,
      .bindGroupLayouts = bindGroupLayouts.data(),
  };
  const auto pipelineLayout = g_device.CreatePipelineLayout(&layoutDescriptor);

  // Fixed decoded-vertex layout (gxruntime/gxcore/shader.hpp). The normal
  // (location 8) is only declared by the lit shader, so add it to the pipeline
  // only when the key is lit — WGSL requires the vertex layout to satisfy every
  // shader input.
  std::vector<wgpu::VertexAttribute> attributes{
      wgpu::VertexAttribute{
          .format = wgpu::VertexFormat::Float32x3,
          .offset = gxc::kVertexPosOffset,
          .shaderLocation = 0,
      },
      wgpu::VertexAttribute{
          .format = wgpu::VertexFormat::Uint32,
          .offset = gxc::kVertexPosMtxOffset,
          .shaderLocation = 1,
      },
      wgpu::VertexAttribute{
          .format = wgpu::VertexFormat::Float32x4,
          .offset = gxc::kVertexColor0Offset,
          .shaderLocation = 2,
      },
      wgpu::VertexAttribute{
          .format = wgpu::VertexFormat::Float32x4,
          .offset = gxc::kVertexColor1Offset,
          .shaderLocation = 3,
      },
      wgpu::VertexAttribute{
          .format = wgpu::VertexFormat::Float32x2,
          .offset = gxc::kVertexUvOffset,
          .shaderLocation = 4,
      },
      wgpu::VertexAttribute{
          .format = wgpu::VertexFormat::Float32x2,
          .offset = gxc::kVertexUvOffset + 8,
          .shaderLocation = 5,
      },
      wgpu::VertexAttribute{
          .format = wgpu::VertexFormat::Float32x2,
          .offset = gxc::kVertexUvOffset + 16,
          .shaderLocation = 6,
      },
      wgpu::VertexAttribute{
          .format = wgpu::VertexFormat::Float32x2,
          .offset = gxc::kVertexUvOffset + 24,
          .shaderLocation = 7,
      },
  };
  // Item-5 texgen inputs must mirror the generator's VertexIn: emboss needs the
  // NBT normal/binormal/tangent + light dir; Normal/BinormalT/BinormalB texgen
  // source rows read the matching vertex attribute even on an unlit draw.
  bool has_emboss = false;
  bool texgen_uses_normal = false;
  bool texgen_uses_binormal = false;
  bool texgen_uses_tangent = false;
  for (std::uint32_t i = 0; i < key.shader.num_tex_gens; ++i) {
    if (static_cast<gxc::TexGenType>(key.shader.tex_gens[i].texgentype) ==
        gxc::TexGenType::EmbossMap)
      has_emboss = true;
    const auto row =
        static_cast<gxc::TexSourceRow>(key.shader.tex_gens[i].sourcerow);
    if (row == gxc::TexSourceRow::Normal)
      texgen_uses_normal = true;
    else if (row == gxc::TexSourceRow::BinormalB)
      texgen_uses_binormal = true;
    else if (row == gxc::TexSourceRow::BinormalT)
      texgen_uses_tangent = true;
  }
  // Mirror the generator exactly: locations 8/10/11 are declared only when the
  // vertex FORMAT carries that attribute. A lit/emboss draw whose format omits
  // it reads the cached fallback from the uniform instead (I_CACHED_NORMAL), so
  // the shader does not declare the input and the layout must not provide it.
  if ((key.shader.lit_valid != 0 || has_emboss || texgen_uses_normal) &&
      key.shader.has_vertex_normal != 0) {
    attributes.push_back(wgpu::VertexAttribute{
        .format = wgpu::VertexFormat::Float32x3,
        .offset = gxc::kVertexNormalOffset,
        .shaderLocation = 8,
    });
  }
  if (key.shader.has_tex_mtx_idx != 0) {
    attributes.push_back(wgpu::VertexAttribute{
        .format = wgpu::VertexFormat::Uint32,
        .offset = gxc::kVertexTexMtxIdxOffset,
        .shaderLocation = 9,
    });
  }
  if ((has_emboss || texgen_uses_binormal) &&
      key.shader.has_vertex_binormal != 0) {
    attributes.push_back(wgpu::VertexAttribute{
        .format = wgpu::VertexFormat::Float32x3,
        .offset = gxc::kVertexBinormalOffset,
        .shaderLocation = 10,
    });
  }
  if ((has_emboss || texgen_uses_tangent) &&
      key.shader.has_vertex_tangent != 0) {
    attributes.push_back(wgpu::VertexAttribute{
        .format = wgpu::VertexFormat::Float32x3,
        .offset = gxc::kVertexTangentOffset,
        .shaderLocation = 11,
    });
  }
  const wgpu::VertexBufferLayout vertexLayout{
      .stepMode = wgpu::VertexStepMode::Vertex,
      .arrayStride = gxc::kVertexStrideBytes,
      .attributeCount = attributes.size(),
      .attributes = attributes.data(),
  };

  static const bool s_noDepth = std::getenv("GXCORE_DEBUG_NO_DEPTH") != nullptr;
  const bool depthCompare = key.depth_test != 0 && !s_noDepth;
  const wgpu::DepthStencilState depthStencil{
      .format = g_graphicsConfig.depthFormat,
      .depthWriteEnabled = depthCompare && key.depth_update != 0,
      .depthCompare =
          depthCompare ? to_compare(static_cast<gxc::CompareMode>(
                             key.depth_func))
                       : wgpu::CompareFunction::Always,
  };

  // GC subtract mode forces ONE/ONE with dst - src (Dolphin RenderState).
  wgpu::BlendState blendState{};
  if (key.blend_subtract != 0) {
    blendState.color = {
        .operation = wgpu::BlendOperation::ReverseSubtract,
        .srcFactor = wgpu::BlendFactor::One,
        .dstFactor = wgpu::BlendFactor::One,
    };
    blendState.alpha = blendState.color;
  } else {
    blendState.color = {
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = to_blend_factor_src(
            static_cast<gxc::SrcBlendFactor>(key.src_factor)),
        .dstFactor = to_blend_factor_dst(
            static_cast<gxc::DstBlendFactor>(key.dst_factor)),
    };
    blendState.alpha = blendState.color;
  }
  // Dual-source: the color blend reads the TEV alpha from the second output.
  if (dual_source) {
    auto src1 = [](wgpu::BlendFactor& f) {
      if (f == wgpu::BlendFactor::SrcAlpha)
        f = wgpu::BlendFactor::Src1Alpha;
      else if (f == wgpu::BlendFactor::OneMinusSrcAlpha)
        f = wgpu::BlendFactor::OneMinusSrc1Alpha;
    };
    src1(blendState.color.srcFactor);
    src1(blendState.color.dstFactor);
  }
  // Destination alpha (Dolphin BlendingState::Generate): alpha factors become
  // One/Zero so the stored alpha is the fragment's constant, or Zero/Zero when
  // the fragment must keep the TEV alpha for the color blend and the constant
  // is 0.
  switch (static_cast<gxc::AlphaBlend>(key.alpha_blend)) {
  case gxc::AlphaBlend::Replace:
    blendState.alpha = {.operation = wgpu::BlendOperation::Add,
                        .srcFactor = wgpu::BlendFactor::One,
                        .dstFactor = wgpu::BlendFactor::Zero};
    break;
  case gxc::AlphaBlend::Zero:
    blendState.alpha = {.operation = wgpu::BlendOperation::Add,
                        .srcFactor = wgpu::BlendFactor::Zero,
                        .dstFactor = wgpu::BlendFactor::Zero};
    break;
  default:
    break;
  }
  auto writeMask = wgpu::ColorWriteMask::None;
  if (key.color_update != 0) {
    writeMask |= wgpu::ColorWriteMask::Red | wgpu::ColorWriteMask::Green |
                 wgpu::ColorWriteMask::Blue;
  }
  if (key.alpha_update != 0)
    writeMask |= wgpu::ColorWriteMask::Alpha;
  const bool blending =
      key.blend_enable != 0 || key.blend_subtract != 0;
  const wgpu::ColorTargetState colorTarget{
      .format = g_graphicsConfig.surfaceConfiguration.format,
      .blend = blending ? &blendState : nullptr,
      .writeMask = writeMask,
  };
  const wgpu::FragmentState fragmentState{
      .module = module,
      .entryPoint = "fs_main",
      .targetCount = 1,
      .targets = &colorTarget,
  };

  auto cullMode = wgpu::CullMode::None;
  static const bool s_noCull = std::getenv("GXCORE_DEBUG_NO_CULL") != nullptr;
  switch (static_cast<gxc::CullMode>(s_noCull ? 0u : key.cull_mode)) {
  case gxc::CullMode::Back:
    cullMode = wgpu::CullMode::Back;
    break;
  case gxc::CullMode::Front:
    cullMode = wgpu::CullMode::Front;
    break;
  default:
    break; // None here; All was skipped at plan time
  }

  const wgpu::RenderPipelineDescriptor descriptor{
      .label = "GXCore Pipeline",
      .layout = pipelineLayout,
      .vertex =
          wgpu::VertexState{
              .module = module,
              .entryPoint = "vs_main",
              .bufferCount = 1,
              .buffers = &vertexLayout,
          },
      .primitive =
          wgpu::PrimitiveState{
              .topology = wgpu::PrimitiveTopology::TriangleList,
              // Substrate winding convention (gx/gx.cpp to_primitive_state).
              .frontFace = wgpu::FrontFace::CW,
              .cullMode = cullMode,
          },
      .depthStencil = &depthStencil,
      .multisample =
          wgpu::MultisampleState{
              .count = config.msaaSamples,
          },
      .fragment = &fragmentState,
  };
  return g_device.CreateRenderPipeline(&descriptor);
}

void render(const DrawData& data, const wgpu::RenderPassEncoder& pass) {
  if (!bind_pipeline(data.pipeline, pass)) {
    return;
  }
  const std::array vsOffsets{data.uniformRange.offset};
  pass.SetBindGroup(1, g_uniformBindGroup, vsOffsets.size(), vsOffsets.data());
  if (data.tev) {
    // group 2 = PS uniform (same dynamic-uniform bind group, its own offset);
    // group 3 = texture.
    const std::array psOffsets{data.pixelUniformRange.offset};
    pass.SetBindGroup(2, g_uniformBindGroup, psOffsets.size(),
                      psOffsets.data());
    if (data.textureBindGroup != 0) {
      pass.SetBindGroup(3, find_bind_group(data.textureBindGroup));
    }
  } else if (data.textureBindGroup != 0) {
    pass.SetBindGroup(2, find_bind_group(data.textureBindGroup));
  }
  pass.SetVertexBuffer(0, g_vertexBuffer, data.vertRange.offset,
                       data.vertRange.size);
  pass.SetIndexBuffer(g_indexBuffer, wgpu::IndexFormat::Uint16,
                      data.idxRange.offset, data.idxRange.size);
  pass.DrawIndexed(data.indexCount);
}

void reset_texture_cache() {
  g_hashMemo.clear();
  for (BindMemo& memo : g_bindMemo)
    memo = BindMemo{};
  ++g_hashEpoch;
  g_textureCache.clear();
  g_textureAddrKey.clear();
  g_efbCopyTextures.clear();
  g_textureCacheStats = {};
}

const TextureCacheStats& texture_cache_stats() { return g_textureCacheStats; }

void shutdown() {
  if (std::getenv("GXCORE_UNIFORM_STATS") != nullptr)
    std::fprintf(stderr, "[gxcore] uniform blocks shared=%llu pushed=%llu, draws repeated=%llu merged=%llu\n",
                 g_uniformShared, g_uniformPushed, g_drawsRepeated, g_drawsMerged);
  g_lastVsc = {};
  g_lastSubmit = {};
  g_lastPsc = {};
  reset_texture_cache();
  g_samplerMemo.clear();
  g_lastTextureBind = {};
  g_textureBindGroupLayouts.clear();
}

// Resolve the current EFB region into a texture the guest-identity path can bind
// later, keyed by the copy's destination address (63/S16). Mirrors aurora
// lib/dolphin/gx/GXFrameBuffer.cpp copy_tex on the same substrate: map the EFB
// source rect through the logical->render scaling, allocate (or reuse) a resolve
// target, then gfx::resolve_pass — which converts per format (tex_copy_conv,
// incl. depth targets) and optionally clears the EFB to the game's copy-clear
// color/Z afterwards. The bound draw's geometry is already in the pass (the
// sink flushed the pending draw before firing this).
void copy_efb_to_texture(const gxc::EfbCopyCommand& cmd) {
  ++g_hashEpoch; // texel hashes are only kept within a frame (see texel_hash)
  static const bool s_dumpCopies = std::getenv("GXCORE_DUMP_COPIES") != nullptr;
  if (s_dumpCopies) {
    std::fprintf(stderr,
                 "[gxcopy] dst=%08x fmt=%x src=%u,%u %ux%u clear=%d cu=%d au=%d zu=%d rgba=%u,%u,%u,%u z=%06x\n",
                 cmd.dest_address, cmd.format, cmd.src_x, cmd.src_y, cmd.width, cmd.height, int(cmd.clear),
                 int(cmd.color_update), int(cmd.alpha_update), int(cmd.depth_update), cmd.clear_r, cmd.clear_g,
                 cmd.clear_b, cmd.clear_a, cmd.clear_z);
  }
  // Mirror the copy-clear color/Z (BP 0x4F-0x51 at this copy) into the gx
  // state GXSetCopyClear would have written: begin_frame's pass-0 EFB clear
  // reads g_gxState.clearColor/clearDepth, and in gxcore mode the live gx
  // layer that normally maintains them is bypassed. Without this every frame
  // cleared to the default alpha=1 and e.g. the Strikers shadow-grab alpha
  // background inverted (glxSwap display-copy clears to {0,0,0,0}).
  gx::g_gxState.clearColor = {
      static_cast<float>(cmd.clear_r) / 255.f,
      static_cast<float>(cmd.clear_g) / 255.f,
      static_cast<float>(cmd.clear_b) / 255.f,
      static_cast<float>(cmd.clear_a) / 255.f,
  };
  gx::g_gxState.clearDepth = cmd.clear_z;
  if (cmd.format == 0xFu) {
    // The XFB copy only clears the EFB when it asks to (BP 0x52 clear bit,
    // masked by the color/alpha/z update bits). Without it Dolphin keeps the
    // EFB contents and the next frame draws over them.
    gx::g_gxState.clearOnBeginColor = cmd.clear && cmd.color_update && cmd.alpha_update;
    gx::g_gxState.clearOnBeginDepth = cmd.clear && cmd.depth_update;
    // Display copy (GXCopyDisp): no texture destination; its requested clear
    // becomes the next frame's EFB clear via the state mirrored above.
    return;
  }
  const auto fmt = static_cast<GXTexFmt>(cmd.format);
  const gfx::ClipRect srcRect = gx::map_logical_scissor(gfx::ClipRect{
      .x = static_cast<int32_t>(cmd.src_x),
      .y = static_cast<int32_t>(cmd.src_y),
      .width = static_cast<int32_t>(cmd.width),
      .height = static_cast<int32_t>(cmd.height),
  });
  const uint32_t dstWidth = static_cast<uint32_t>(std::max(srcRect.width, 1));
  const uint32_t dstHeight = static_cast<uint32_t>(std::max(srcRect.height, 1));

  auto it = g_efbCopyTextures.find(cmd.dest_address);
  if (it == g_efbCopyTextures.end() || !it->second.handle) {
    TextureHandle handle;
    if (gfx::tex_copy_conv::needs_conversion(fmt)) {
      handle = gfx::new_conv_texture(dstWidth, dstHeight, fmt, "GXCore Copy Conv");
    } else {
      handle = gfx::new_render_texture(dstWidth, dstHeight, GX_TF_RGBA8,
                                       "GXCore Copy");
    }
    it = g_efbCopyTextures.insert_or_assign(cmd.dest_address, EfbCopyEntry{.handle = handle}).first;
  }
  if (!it->second.handle) {
    return;
  }
  it->second.has_ram = cmd.dest_data != nullptr;
  it->second.ram_size = it->second.has_ram ? std::min(cmd.byte_size, cmd.dest_available) : 0u;
  it->second.ram_fingerprint =
      it->second.has_ram ? ram_fingerprint(cmd.dest_data, it->second.ram_size) : 0u;
  it->second.verified_epoch = 0u;
  float clearDepthValue = static_cast<float>(cmd.clear_z) / 16777215.f;
  if (gx::UseReversedZ) {
    clearDepthValue = 1.f - clearDepthValue;
  }
  gfx::resolve_pass(it->second.handle, srcRect, cmd.clear && cmd.color_update,
                    cmd.clear && cmd.alpha_update,
                    cmd.clear && cmd.depth_update,
                    Vec4<float>{static_cast<float>(cmd.clear_r) / 255.f,
                                static_cast<float>(cmd.clear_g) / 255.f,
                                static_cast<float>(cmd.clear_b) / 255.f,
                                static_cast<float>(cmd.clear_a) / 255.f},
                    clearDepthValue, fmt);
}

void note_texture_invalidate() { ++g_hashEpoch; }

bool submit_draw_plan(const gxc::DrawPlan& plan) {
  if (!plan.ok || plan.vertex_count == 0 || plan.indices.empty()) {
    return false;
  }
  if (plan.scissor_valid && plan.scissor_empty) {
    return false; // BP scissor leaves nothing visible (Dolphin: bogus rect)
  }
  // Repeat of the last draw's state with nothing submitted in between (the
  // last command is still that draw): only the geometry is new.
  if (g_batchEnabled && plan.state_serial != 0u && plan.state_serial == g_lastSubmit.serial &&
      g_lastSubmit.frame == current_frame() && g_lastSubmit.epoch == g_hashEpoch &&
      g_lastSubmit.samples == get_sample_count() && !plan_reads_palette(plan)) {
    const DrawData* last = get_last_draw_command<DrawData>();
    if (last != nullptr && same_draw_state(*last, g_lastSubmit.draw)) {
      ++g_drawsRepeated;
      push_geometry(plan, g_lastSubmit.draw);
      return true;
    }
  }
  g_lastSubmit.serial = 0;
  if (plan.scissor_valid) {
    gx::set_logical_scissor({.x = plan.scissor[0], .y = plan.scissor[1], .width = plan.scissor[2],
                             .height = plan.scissor[3]});
  }

  gxc::VertexShaderConstants vsc = plan.constants;
  if (plan.viewport_valid) {
    // Raw XF viewport -> logical viewport using the wrapped BP 0x59 scissor
    // offset (Dolphin BPFunctions::SetScissorAndViewport:
    // raw_x = (xOrig - x_off) - wd, raw_y = (yOrig - y_off) + ht).
    const float sx = plan.viewport[0];
    const float sy = plan.viewport[1];
    const float sz = plan.viewport[2];
    const float ox = plan.viewport[3];
    const float oy = plan.viewport[4];
    const float oz = plan.viewport[5];
    const float width = sx * 2.0f;
    const float height = -sy * 2.0f;
    const float vp_left = (ox - static_cast<float>(plan.scissor_offset[0])) - sx;
    const float vp_top = (oy - static_cast<float>(plan.scissor_offset[1])) + sy;
    const float znear = (oz - sz) / 1.6777215e7f;
    const float zfar = oz / 1.6777215e7f;
    const auto [fbW_u, fbH_u] = gx::logical_fb_size();
    const float fbW = static_cast<float>(fbW_u);
    const float fbH = static_cast<float>(fbH_u);
    const bool vp_oob = vp_left < 0.0f || vp_top < 0.0f || width < 0.0f ||
                        height < 0.0f || vp_left + width > fbW ||
                        vp_top + height > fbH;
    if (vp_oob && fbW > 0.0f && fbH > 0.0f) {
      // WebGPU SetViewport requires [x, x+w] <= targetW and [y, y+h] <= targetH.
      // Fold an out-of-bounds or flipped GX viewport (e.g. BP 0x59 shifting into
      // EFB rows 464..528) into clip-space XY over the full logical EFB.
      const float sx_adj = width / fbW;
      const float tx_adj = (2.0f * vp_left + width - fbW) / fbW;
      const float sy_adj = height / fbH;
      const float ty_adj = (fbH - 2.0f * vp_top - height) / fbH;
      for (int j = 0; j < 4; ++j) {
        vsc.projection[0][j] =
            sx_adj * vsc.projection[0][j] + tx_adj * vsc.projection[3][j];
        vsc.projection[1][j] =
            sy_adj * vsc.projection[1][j] + ty_adj * vsc.projection[3][j];
      }
      gx::set_logical_viewport({
          .left = 0.0f,
          .top = 0.0f,
          .width = fbW,
          .height = fbH,
          .znear = znear,
          .zfar = zfar,
      });
    } else {
      gx::set_logical_viewport({
          .left = vp_left,
          .top = vp_top,
          .width = width,
          .height = height,
          .znear = znear,
          .zfar = zfar,
      });
    }
  }

  // Mipmap level count from TX_SETMODE0/1 (Dolphin TextureInfo::FromStage):
  // when mipmap_filter != None, max_lod (4.4 fixed) determines how many mip
  // levels follow mip 0, clamped so no two 1x1 levels are requested.
  auto compute_mip_count = [](uint32_t width, uint32_t height, bool mode0_valid,
                              uint32_t mode0, bool mode1_valid,
                              uint32_t mode1) -> uint32_t {
    if (!mode0_valid || !mode1_valid)
      return 1u;
    const uint32_t mip_mode = (mode0 >> 5u) & 3u;
    if (mip_mode == 0u) // MipMode::None
      return 1u;
    const uint32_t max_lod_raw = (mode1 >> 8u) & 0xFFu;
    const uint32_t raw_mips = (max_lod_raw + 0xFu) / 0x10u;
    uint32_t max_levels = 1u;
    for (uint32_t d = std::max(width, height); d > 1u; d >>= 1u)
      ++max_levels;
    return std::min(max_levels, raw_mips + 1u);
  };

  // Resolve one texmap's texture to a GPU handle: EFB-copy shadow first, else the
  // guest-identity + content-hash decode cache. Shared by the single-texmap fast
  // path and the multi-texmap path (63/Mfin, e.g. THP YUV Y/U/V on texmap 0/1/2).
  auto resolve_texture_handle =
      [&](uint32_t address, uint32_t tsize, uint32_t format, uint32_t width,
          uint32_t height, uint32_t requested_mips, const void* data,
          uint32_t available, bool has_tlut, uint32_t tlut_address,
          uint32_t tlut_format, uint32_t tlut_entries, const void* tlut_data,
          uint32_t tlut_available) -> TextureHandle {
    auto efbIt = g_efbCopyTextures.find(address);
    if (efbIt != g_efbCopyTextures.end() && efbIt->second.handle) {
      EfbCopyEntry& copy = efbIt->second;
      // The fingerprint is compared once per hash epoch (see texel_hash).
      const bool verified = g_hashMemoEnabled && copy.verified_epoch == g_hashEpoch;
      if (!copy.has_ram || data == nullptr || available < copy.ram_size || verified) {
        ++g_textureCacheStats.hits;
        return copy.handle;
      }
      if (ram_fingerprint(static_cast<const uint8_t*>(data), copy.ram_size) ==
          copy.ram_fingerprint) {
        copy.verified_epoch = g_hashEpoch;
        ++g_textureCacheStats.hits;
        return copy.handle;
      }
      // The CPU wrote real texels over the copy: retire it and decode RAM.
      g_efbCopyTextures.erase(efbIt);
      ++g_textureCacheStats.copies_retired;
    }
    if (data == nullptr)
      return TextureHandle{};
    const bool palette = gxc::is_ci_format(format); // decodes through a TLUT
    BindMemo& memo = g_bindMemo[(address * 2654435761u + tsize + width * 31u + height) >> 24];
    if (!palette && g_hashMemoEnabled && memo.epoch == g_hashEpoch &&
        memo.address == address && memo.tsize == tsize && memo.format == format &&
        memo.width == width && memo.height == height &&
        memo.requested_mips == requested_mips && memo.available == available) {
      ++g_textureCacheStats.hits;
      return memo.handle;
    }
    auto remember = [&](const TextureHandle& handle) {
      if (palette || !g_hashMemoEnabled)
        return;
      memo = BindMemo{g_hashEpoch, address, tsize, format, width, height,
                      requested_mips, available, handle};
    };
    const auto* bytes = static_cast<const uint8_t*>(data);
    // Determine how many mip levels fit in the resolved guest range.
    uint32_t mip_count = 1u;
    uint32_t total_src_size = std::min(tsize, available);
    if (requested_mips > 1u) {
      uint32_t acc = 0u;
      uint32_t levels = 0u;
      for (uint32_t lv = 0u; lv < requested_mips; ++lv) {
        const uint32_t mw = std::max(width >> lv, 1u);
        const uint32_t mh = std::max(height >> lv, 1u);
        const uint32_t msize = gxc::texture_level_size(format, mw, mh);
        if (msize == 0u || acc + msize > available)
          break;
        acc += msize;
        ++levels;
      }
      if (levels > 1u) {
        mip_count = levels;
        total_src_size = acc;
      }
    }
    // Hash the actual source texels across all mip levels (+ TLUT for CI) so a
    // content change under an unchanged guest identity is a distinct entry.
    uint64_t content_hash = texel_hash(address, bytes, total_src_size);
    if (gxc::is_ci_format(format) && has_tlut && tlut_data != nullptr)
      // decode_ci reads tlut_entries 16-bit words; hash those, not the rest of
      // the resolved range.
      content_hash = XXH3_64bits_withSeed(
          tlut_data,
          tlut_entries != 0u
              ? std::min<uint32_t>(tlut_available, tlut_entries * 2u)
              : tlut_available,
          content_hash);
    const TextureKey key{address,     total_src_size, format,      width,
                         height,      mip_count,      tlut_address,
                         tlut_format, tlut_entries,   content_hash};
    auto it = g_textureCache.find(key);
    if (it != g_textureCache.end()) {
      ++g_textureCacheStats.hits;
      remember(it->second);
      return it->second;
    }
    // New content for this identity: evict any prior entry cached at the same
    // guest address (its buffer was overwritten) to keep the cache bounded.
    auto addrIt = g_textureAddrKey.find(address);
    if (addrIt != g_textureAddrKey.end())
      g_textureCache.erase(addrIt->second);
    // gxcore owns the decode for every format: produce tightly-packed RGBA8 for
    // every mip level and upload as a pre-decoded PC texture.
    std::vector<uint8_t> decoded;
    uint32_t src_off = 0u;
    uint32_t decoded_mips = 0u;
    for (uint32_t lv = 0u; lv < mip_count; ++lv) {
      const uint32_t mw = std::max(width >> lv, 1u);
      const uint32_t mh = std::max(height >> lv, 1u);
      const uint32_t msize =
          lv == 0u && mip_count == 1u
              ? total_src_size
              : gxc::texture_level_size(format, mw, mh);
      if (msize == 0u || src_off + msize > available)
        break;
      std::vector<uint8_t> level_rgba;
      if (gxc::is_ci_format(format)) {
        if (has_tlut && tlut_data != nullptr)
          level_rgba = gxc::decode_ci(
              format, mw, mh, bytes + src_off, msize, tlut_format, tlut_entries,
              static_cast<const uint8_t*>(tlut_data), tlut_available);
      } else {
        level_rgba =
            gxc::decode_texture(format, mw, mh, bytes + src_off, msize);
      }
      if (level_rgba.empty())
        break;
      decoded.insert(decoded.end(), level_rgba.begin(), level_rgba.end());
      src_off += msize;
      ++decoded_mips;
    }
    TextureHandle handle;
    if (decoded_mips > 0u) {
      handle = new_static_texture_2d(
          width, height, decoded_mips, GX_TF_RGBA8_PC,
          ArrayRef<uint8_t>{decoded.data(), decoded.size()}, false,
          "GXCore Texture");
      if (handle && decoded_mips > 1u) {
        handle->hasArbitraryMips = arb_mip_check(
            width, height, decoded_mips,
            ArrayRef<uint8_t>{decoded.data(), decoded.size()});
      }
      ++g_textureCacheStats.uploads;
      if (gxc::is_ci_format(format))
        ++g_textureCacheStats.ci_uploads;
    } else {
      // CI without a resolved palette, or a format gxcore does not decode: upload
      // the raw GX bytes under the original format (old behavior).
      const uint32_t size = std::min(tsize, available);
      handle = new_static_texture_2d(width, height, 1, format,
                                     ArrayRef<uint8_t>{bytes, size}, false,
                                     "GXCore Texture");
      ++g_textureCacheStats.uploads;
      ++g_textureCacheStats.raw_fallback;
    }
    g_textureCache.emplace(key, handle);
    g_textureAddrKey[address] = key;
    remember(handle);
    return handle;
  };

  gxc::PixelShaderConstants psc = plan.pixel_constants;
  auto set_lod_bias = [&](uint32_t unit, bool m0_valid, uint32_t mode0,
                          bool m1_valid, const TextureHandle& bound) {
    if (!m0_valid || !m1_valid || ((mode0 >> 5u) & 3u) == 0u)
      return;
    float bias =
        static_cast<float>(static_cast<int8_t>((mode0 >> 9u) & 0xFFu)) / 32.0f;
    if (bound && bound->hasArbitraryMips) {
      const float vpScale = std::min(
          gx::g_gxState.renderViewport.width /
              std::max(gx::g_gxState.logicalViewport.width, 1.f),
          gx::g_gxState.renderViewport.height /
              std::max(gx::g_gxState.logicalViewport.height, 1.f));
      if (vpScale > 0.0f)
        bias += std::log2(vpScale);
    }
    const int32_t q = std::clamp(
        static_cast<int32_t>(
            std::lround(std::clamp(bias, -16.0f, 15.99f) * 256.0f)),
        -4096, 4093);
    const uint32_t u = static_cast<uint16_t>(static_cast<int16_t>(q));
    uint32_t word = static_cast<uint32_t>(psc.tex_lod_bias[unit / 2u]);
    if ((unit & 1u) == 0u)
      word = (word & 0xFFFF0000u) | u;
    else
      word = (word & 0x0000FFFFu) | (u << 16u);
    psc.tex_lod_bias[unit / 2u] = static_cast<int32_t>(word);
  };

  BindGroupRef textureBindGroup = 0;
  if (plan.pipeline.shader.textured != 0) {
    // Sampler from BP TX_SETMODE0/1 (Dolphin SamplerState::Generate): wrap S
    // bits 0-1, wrap T bits 2-3 (0/3 clamp, 1 repeat, 2 mirror), mag filter
    // bit 4, mipmap filter bits 5-6 (0 none -> clamp LOD 0, 1 near, 2 linear),
    // min filter bit 7; TX_SETMODE1 min_lod bits 0-7, max_lod bits 8-15 (4.4).
    auto make_sampler = [](bool m0_valid, uint32_t mode0, bool m1_valid,
                           uint32_t mode1) {
      auto wrap = [](uint32_t w) {
        return w == 1u   ? wgpu::AddressMode::Repeat
               : w == 2u ? wgpu::AddressMode::MirrorRepeat
                         : wgpu::AddressMode::ClampToEdge;
      };
      const uint32_t mip_mode = (mode0 >> 5u) & 3u;
      const bool has_mips = m0_valid && m1_valid && mip_mode != 0u;
      float lod_min = 0.0f;
      float lod_max = 0.0f;
      if (has_mips) {
        lod_max = static_cast<float>((mode1 >> 8u) & 0xFFu) / 16.0f;
        lod_min = std::min(lod_max, static_cast<float>(mode1 & 0xFFu) / 16.0f);
      }
      const wgpu::SamplerDescriptor desc{
          .label = "GXCore Sampler",
          .addressModeU = m0_valid ? wrap(mode0 & 3u) : wgpu::AddressMode::Repeat,
          .addressModeV =
              m0_valid ? wrap((mode0 >> 2u) & 3u) : wgpu::AddressMode::Repeat,
          .magFilter = !m0_valid || ((mode0 >> 4u) & 1u)
                           ? wgpu::FilterMode::Linear
                           : wgpu::FilterMode::Nearest,
          .minFilter = !m0_valid || ((mode0 >> 7u) & 1u)
                           ? wgpu::FilterMode::Linear
                           : wgpu::FilterMode::Nearest,
          .mipmapFilter = (has_mips && mip_mode == 2u)
                              ? wgpu::MipmapFilterMode::Linear
                              : wgpu::MipmapFilterMode::Nearest,
          .lodMinClamp = lod_min,
          .lodMaxClamp = lod_max,
      };
      return sampler_ref(desc);
    };
    // The sampler is a function of BP TX_SETMODE0/1 alone: keep the few dozen
    // distinct ones instead of hashing a descriptor and taking the sampler
    // cache's mutex per draw.
    const uint64_t sampler_key =
        (static_cast<uint64_t>(plan.tex_mode0_valid) << 63u) |
        (static_cast<uint64_t>(plan.tex_mode1_valid) << 62u) |
        (static_cast<uint64_t>(plan.tex_mode0 & 0xFFFFFFu) << 24u) |
        (plan.tex_mode1 & 0xFFFFFFu);
    auto samplerIt = g_samplerMemo.find(sampler_key);
    if (samplerIt == g_samplerMemo.end()) {
      samplerIt = g_samplerMemo
                      .emplace(sampler_key,
                               make_sampler(plan.tex_mode0_valid, plan.tex_mode0,
                                            plan.tex_mode1_valid,
                                            plan.tex_mode1))
                      .first;
    }
    const wgpu::Sampler& sampler = samplerIt->second;
    if (plan.texmap_mask == 0u) {
      // Single-texmap fast path: primary texture at binding 0/1 (unchanged).
      if (plan.has_texture) {
        const uint32_t mips = compute_mip_count(
            plan.tex_width, plan.tex_height, plan.tex_mode0_valid,
            plan.tex_mode0, plan.tex_mode1_valid, plan.tex_mode1);
        TextureHandle bound = resolve_texture_handle(
            plan.tex_address, plan.tex_size, plan.tex_format, plan.tex_width,
            plan.tex_height, mips, plan.tex_data, plan.tex_available,
            plan.has_tlut, plan.tlut_address, plan.tlut_format,
            plan.tlut_entries, plan.tlut_data, plan.tlut_available);
        if (bound) {
          set_lod_bias(0u, plan.tex_mode0_valid, plan.tex_mode0,
                       plan.tex_mode1_valid, bound);
          const std::array entries{
              WGPUBindGroupEntry{.binding = 0,
                                 .textureView =
                                     bound->sampleTextureView.Get()},
              WGPUBindGroupEntry{.binding = 1, .sampler = sampler.Get()},
          };
          // Consecutive draws mostly bind the same view and sampler: reuse the
          // last bind group id within a frame (bind_group_ref marks the group
          // used this frame, so it is asked again after the frame moves on).
          const uint32_t frame = current_frame();
          if (g_lastTextureBind.frame == frame &&
              g_lastTextureBind.view == entries[0].textureView &&
              g_lastTextureBind.sampler == entries[1].sampler) {
            textureBindGroup = g_lastTextureBind.ref;
          } else {
            const WGPUBindGroupDescriptor descriptor{
                .label = {"GXCore Texture Bind Group", WGPU_STRLEN},
                .layout = texture_bind_group_layout(1u).Get(),
                .entryCount = entries.size(),
                .entries = entries.data(),
            };
            textureBindGroup = bind_group_ref(descriptor);
            g_lastTextureBind = {frame, entries[0].textureView,
                                 entries[1].sampler, textureBindGroup};
          }
        }
      }
    } else {
      // Multi-texmap: bind each used texmap at 2t (texture) / 2t+1 (sampler),
      // matching the WGSL declarations. If any referenced texmap fails to
      // resolve the draw is not drawable (avoids a missing-bind-group error).
      std::vector<TextureHandle> held;
      std::vector<WGPUBindGroupEntry> entries;
      bool complete = true;
      for (uint32_t t = 0; t < 8u; ++t) {
        if ((plan.texmap_mask & (1u << t)) == 0u)
          continue;
        const gxc::PlanTexture& pt = plan.textures[t];
        TextureHandle bound;
        if (pt.valid) {
          const uint32_t mips = compute_mip_count(
              pt.width, pt.height, pt.mode0_valid, pt.mode0, pt.mode1_valid,
              pt.mode1);
          bound = resolve_texture_handle(
              pt.address, pt.size, pt.format, pt.width, pt.height, mips,
              pt.data, pt.available, pt.has_tlut, pt.tlut_address,
              pt.tlut_format, pt.tlut_entries, pt.tlut_data, pt.tlut_available);
        }
        if (!bound) {
          complete = false;
          break;
        }
        held.push_back(bound);
        set_lod_bias(t, pt.mode0_valid, pt.mode0, pt.mode1_valid, bound);
        entries.push_back(WGPUBindGroupEntry{
            .binding = 2u * t, .textureView = bound->sampleTextureView.Get()});
        const auto tex_sampler =
            make_sampler(pt.mode0_valid, pt.mode0, pt.mode1_valid, pt.mode1);
        entries.push_back(WGPUBindGroupEntry{.binding = 2u * t + 1u,
                                             .sampler = tex_sampler.Get()});
      }
      if (!complete)
        return false;
      const WGPUBindGroupDescriptor descriptor{
          .label = {"GXCore Texture Bind Group", WGPU_STRLEN},
          .layout = texture_bind_group_layout(plan.texmap_mask).Get(),
          .entryCount = entries.size(),
          .entries = entries.data(),
      };
      textureBindGroup = bind_group_ref(descriptor);
    }
  }

  const auto uniformRange = push_uniform_shared(
      g_lastVsc, reinterpret_cast<const uint8_t*>(&vsc),
      gxc::vertex_constants_size(plan.pipeline.shader));
  const bool tev = plan.pipeline.shader.tev_valid != 0;
  Range pixelUniformRange{};
  if (tev) {
    pixelUniformRange = push_uniform_shared(
        g_lastPsc, reinterpret_cast<const uint8_t*>(&psc),
        gxc::pixel_constants_size(plan.pipeline.shader));
  }

  // Runs of draws share one pipeline key: compare it with the previous draw's
  // before building and hashing a PipelineConfig (the key is several hundred
  // bytes). pipeline_ref is asked again once per frame.
  const uint32_t pipelineFrame = current_frame();
  const uint32_t sampleCount = get_sample_count();
  if (g_lastPipeline.frame != pipelineFrame ||
      g_lastPipeline.msaaSamples != sampleCount ||
      std::memcmp(&g_lastPipeline.key, &plan.pipeline, sizeof(plan.pipeline)) != 0) {
    g_lastPipeline.ref = pipeline_ref(PipelineConfig{
        .version = GXCorePipelineConfigVersion,
        .key = plan.pipeline,
        .msaaSamples = sampleCount,
    });
    g_lastPipeline.frame = pipelineFrame;
    g_lastPipeline.msaaSamples = sampleCount;
    g_lastPipeline.key = plan.pipeline;
  }
  const DrawData state{
      .pipeline = g_lastPipeline.ref,
      .uniformRange = uniformRange,
      .pixelUniformRange = pixelUniformRange,
      .indexCount = 0,
      .textureBindGroup = textureBindGroup,
      .tev = tev,
  };
  push_geometry(plan, state);
  g_lastSubmit = LastSubmit{
      .serial = plan.state_serial,
      .frame = pipelineFrame,
      .epoch = g_hashEpoch,
      .samples = sampleCount,
      .draw = state,
  };
  return true;
}

} // namespace aurora::gfx::gxcore
