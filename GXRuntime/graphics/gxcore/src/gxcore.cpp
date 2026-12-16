#include <cstdlib>
#include <cstdio>
// SPDX-License-Identifier: GPL-3.0-or-later
#include "gxruntime/gxcore/gxcore.hpp"
#include "gxruntime/gxcore/shader.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h> // SSE2: the fast vertex decode
#define GXCORE_SSE2 1
#endif

namespace gxruntime::gxcore {

namespace {

namespace ar = gxruntime::aurora_recomp;

std::uint32_t bits(std::uint32_t value, std::uint32_t count,
                   std::uint32_t shift) {
  return (value >> shift) & ((1u << count) - 1u);
}

// FogParam0/FogParam3 FloatValue (Dolphin BPMemory.cpp): mant(11)/exp(8)/sign(1)
// re-expanded to an IEEE-754 f32 (mantissa scaled from 11 to 23 bits).
float fog_param_float(std::uint32_t raw) {
  const std::uint32_t integral =
      (bits(raw, 1, 19) << 31) | (bits(raw, 8, 11) << 23) | (bits(raw, 11, 0) << 12);
  float f;
  std::memcpy(&f, &integral, sizeof f);
  return f;
}

} // namespace

// --- Register state ----------------------------------------------------------

void GxCoreState::reset() { *this = GxCoreState{}; }

void GxCoreState::apply(const ar::RenderStatePacket& state) {
  using ar::RenderStateKind;
  switch (state.kind) {
  case RenderStateKind::BpReg:
    if (state.index < 256u) {
      bp_regs_[state.index] = state.value;
      bp_valid_[state.index] = true;
      bp_dirty_[state.index >> 6u] |= 1ull << (state.index & 63u);
      // TEV color/konst registers (BP 0xE0-0xE7, TevReg RA/BG). The TevRegType
      // bit (23) selects konst vs tev-color; the two alias the same address, so
      // route each half to its own store to keep both (BPMemory.h TevReg).
      if (state.index >= 0xE0u && state.index <= 0xE7u) {
        const std::uint32_t idx = (state.index - 0xE0u) / 2u;
        const bool is_bg = ((state.index - 0xE0u) & 1u) != 0u;
        auto sx11 = [](std::uint32_t v) {
          return static_cast<std::int32_t>(v << 21) >> 21; // sign-extend 11 bits
        };
        misc_dirty_ = true;
        std::int32_t(&dst)[4] =
            bits(state.value, 1, 23) != 0u ? konst_color_[idx] : tev_color_[idx];
        if (!is_bg) {
          dst[0] = sx11(bits(state.value, 11, 0));  // red
          dst[3] = sx11(bits(state.value, 11, 12)); // alpha
        } else {
          dst[2] = sx11(bits(state.value, 11, 0));  // blue
          dst[1] = sx11(bits(state.value, 11, 12)); // green
        }
      }
    }
    break;
  case RenderStateKind::CpVcd:
    misc_dirty_ = true;
    if (state.index == 0u) {
      vcd_lo_ = state.value;
      vcd_lo_valid_ = true;
    } else {
      vcd_hi_ = state.value;
      vcd_hi_valid_ = true;
    }
    break;
  case RenderStateKind::CpVat:
    misc_dirty_ = true;
    if (state.index < 8u && state.aux0 < 3u) {
      vat_[state.index][state.aux0] = state.value;
      vat_valid_[state.index] |= static_cast<std::uint8_t>(1u << state.aux0);
    }
    break;
  default:
    break; // arrays/cull/etc. are handled by the inner consumer
  }
}

namespace {
// Serials handed out by snapshot_into and GxCoreSink: never 0, never repeated.
std::uint32_t next_serial() {
  static std::atomic<std::uint32_t> serial{0};
  std::uint32_t s = serial.fetch_add(1u, std::memory_order_relaxed) + 1u;
  if (s == 0u)
    s = serial.fetch_add(1u, std::memory_order_relaxed) + 1u;
  return s;
}
} // namespace

void GxCoreState::snapshot_into(GxCoreState& dst) {
  // Games rewrite most of a material's registers per draw with the same
  // values; the serial only moves on when a value actually changed.
  bool changed = all_dirty_ || dst.value_serial_ == 0u;
  if (all_dirty_) {
    dst = *this;
  } else {
    for (std::uint32_t w = 0; w < 4u; ++w)
      for (std::uint64_t m = bp_dirty_[w]; m != 0u; m &= m - 1u) {
        const std::uint32_t reg = w * 64u + static_cast<std::uint32_t>(std::countr_zero(m));
        if (dst.bp_regs_[reg] != bp_regs_[reg] || dst.bp_valid_[reg] != bp_valid_[reg]) {
          dst.bp_regs_[reg] = bp_regs_[reg];
          dst.bp_valid_[reg] = bp_valid_[reg];
          changed = true;
        }
      }
    if (misc_dirty_) {
      if (std::memcmp(dst.tev_color_, tev_color_, sizeof tev_color_) != 0 ||
          std::memcmp(dst.konst_color_, konst_color_, sizeof konst_color_) != 0 ||
          dst.vcd_lo_ != vcd_lo_ || dst.vcd_hi_ != vcd_hi_ ||
          dst.vcd_lo_valid_ != vcd_lo_valid_ || dst.vcd_hi_valid_ != vcd_hi_valid_ ||
          std::memcmp(dst.vat_, vat_, sizeof vat_) != 0 ||
          std::memcmp(dst.vat_valid_, vat_valid_, sizeof vat_valid_) != 0)
        changed = true;
      std::memcpy(dst.tev_color_, tev_color_, sizeof tev_color_);
      std::memcpy(dst.konst_color_, konst_color_, sizeof konst_color_);
      dst.vcd_lo_ = vcd_lo_;
      dst.vcd_hi_ = vcd_hi_;
      dst.vcd_lo_valid_ = vcd_lo_valid_;
      dst.vcd_hi_valid_ = vcd_hi_valid_;
      std::memcpy(dst.vat_, vat_, sizeof vat_);
      std::memcpy(dst.vat_valid_, vat_valid_, sizeof vat_valid_);
    }
  }
  if (changed)
    dst.value_serial_ = next_serial();
  std::memset(bp_dirty_, 0, sizeof bp_dirty_);
  misc_dirty_ = false;
  all_dirty_ = false;
}

bool GxCoreState::same_registers(const GxCoreState& o) const {
  return std::memcmp(bp_regs_, o.bp_regs_, sizeof bp_regs_) == 0 &&
         std::memcmp(bp_valid_, o.bp_valid_, sizeof bp_valid_) == 0 &&
         std::memcmp(tev_color_, o.tev_color_, sizeof tev_color_) == 0 &&
         std::memcmp(konst_color_, o.konst_color_, sizeof konst_color_) == 0 &&
         vcd_lo_ == o.vcd_lo_ && vcd_hi_ == o.vcd_hi_ &&
         vcd_lo_valid_ == o.vcd_lo_valid_ && vcd_hi_valid_ == o.vcd_hi_valid_ &&
         std::memcmp(vat_, o.vat_, sizeof vat_) == 0 &&
         std::memcmp(vat_valid_, o.vat_valid_, sizeof vat_valid_) == 0;
}

// --- Vertex decode (Dolphin VertexLoader semantics) ---------------------------

namespace {

// One payload element in GC attribute order. attr uses CP array numbering
// (0 pos, 1 nrm, 2/3 colors, 4-11 tex); matrix-index bytes use kMatIdx.
struct WalkEntry {
  enum Kind : std::uint8_t {
    kPosMtxIdx,
    kTexMtxIdx,
    kPos,
    kNormal,
    kColor,
    kTex,
  };
  Kind kind = kPos;
  std::uint8_t attr = 0;      // CP array index for indexed fetch
  std::uint8_t vcd_type = 0;  // 1 direct, 2 idx8, 3 idx16
  std::uint8_t format = 0;    // ComponentFormat / ColorFormat
  std::uint8_t count = 0;     // components (pos 2/3, tex 1/2, normal 3/9)
  std::uint8_t frac = 0;
  std::uint8_t out_slot = 0;  // color: 0/1; tex: 0-7
  std::uint32_t element_size = 0; // bytes of one element in the source array
};

bool component_scalar_size(std::uint32_t format, std::uint32_t* out) {
  switch (format) {
  case 0u: // u8
  case 1u: // s8
    *out = 1u;
    return true;
  case 2u: // u16
  case 3u: // s16
    *out = 2u;
    return true;
  case 4u: // f32
    *out = 4u;
    return true;
  default:
    return false;
  }
}

bool color_element_size(std::uint32_t format, std::uint32_t* out) {
  switch (format) {
  case 0u: // RGB565
  case 3u: // RGBA4444
    *out = 2u;
    return true;
  case 1u: // RGB888
  case 4u: // RGBA6666
    *out = 3u;
    return true;
  case 2u: // RGB888x
  case 5u: // RGBA8888
    *out = 4u;
    return true;
  default:
    return false;
  }
}

struct WalkLayout {
  WalkEntry entries[24];
  std::uint32_t entry_count = 0;
  std::uint32_t vertex_size = 0;
  bool has_pos_mtx_idx = false;
  bool has_tex_mtx_idx = false;
  bool has_normal = false;
  bool has_nbt = false; // normal attr carries binormal+tangent (emboss inputs)
  bool has_color[2] = {false, false};
  std::uint8_t uv_mask = 0;          // tex0-7 presence
  std::uint8_t tex_mtx_idx_mask = 0; // per-vertex TEXMTXIDX per texgen (0..3)
};

// Derive the payload walk from raw VCD/VAT (CPMemory.h bit positions).
bool derive_walk(std::uint32_t vcd_lo, std::uint32_t vcd_hi,
                 const std::uint32_t vat[3], WalkLayout& out) {
  out = WalkLayout{};
  std::uint32_t offset = 0;
  auto add = [&](const WalkEntry& entry, std::uint32_t payload_size) {
    out.entries[out.entry_count++] = entry;
    offset += payload_size;
  };

  if (bits(vcd_lo, 1, 0) != 0u) { // PosMatIdx
    out.has_pos_mtx_idx = true;
    add({.kind = WalkEntry::kPosMtxIdx, .vcd_type = 1}, 1u);
  }
  for (std::uint32_t t = 0; t < 8; ++t) { // TexMatIdx0-7
    if (bits(vcd_lo, 1, 1 + t) != 0u) {
      out.has_tex_mtx_idx = true;
      if (t < kMaxTexGens)
        out.tex_mtx_idx_mask |= static_cast<std::uint8_t>(1u << t);
      add({.kind = WalkEntry::kTexMtxIdx,
           .vcd_type = 1,
           .out_slot = static_cast<std::uint8_t>(t)},
          1u);
    }
  }

  auto index_size = [](std::uint32_t type) -> std::uint32_t {
    return type == 2u ? 1u : 2u;
  };

  // Position (VCD bits 9-10; VAT g0 bits 0-8).
  {
    const std::uint32_t type = bits(vcd_lo, 2, 9);
    if (type == 0u)
      return false; // a draw without position is malformed
    const std::uint32_t elements = bits(vat[0], 1, 0) != 0u ? 3u : 2u;
    const std::uint32_t format = bits(vat[0], 3, 1);
    const std::uint32_t frac = bits(vat[0], 5, 4);
    std::uint32_t scalar = 0;
    if (!component_scalar_size(format, &scalar))
      return false;
    WalkEntry entry{.kind = WalkEntry::kPos,
                    .attr = 0,
                    .vcd_type = static_cast<std::uint8_t>(type),
                    .format = static_cast<std::uint8_t>(format),
                    .count = static_cast<std::uint8_t>(elements),
                    .frac = static_cast<std::uint8_t>(frac),
                    .element_size = elements * scalar};
    add(entry, type == 1u ? elements * scalar : index_size(type));
  }

  // Normal (VCD bits 11-12; VAT g0 bits 9-12). Decoded for stride only.
  {
    const std::uint32_t type = bits(vcd_lo, 2, 11);
    if (type != 0u) {
      out.has_normal = true;
      const bool nbt = bits(vat[0], 1, 9) != 0u;
      out.has_nbt = nbt;
      const std::uint32_t format = bits(vat[0], 3, 10);
      const bool index3 = bits(vat[0], 1, 31) != 0u;
      std::uint32_t scalar = 0;
      if (!component_scalar_size(format, &scalar))
        return false;
      const std::uint32_t elements = nbt ? 9u : 3u;
      // Normals use a FIXED fractional scale (not the VAT frac field): s8 => 6,
      // s16 => 14, f32 => 0 (GX/Dolphin VertexLoader normal decode).
      const std::uint32_t nfrac = format == 1u ? 6u : format == 3u ? 14u : 0u;
      WalkEntry entry{.kind = WalkEntry::kNormal,
                      .attr = 1,
                      .vcd_type = static_cast<std::uint8_t>(type),
                      .format = static_cast<std::uint8_t>(format),
                      .count = static_cast<std::uint8_t>(elements),
                      .frac = static_cast<std::uint8_t>(nfrac),
                      .element_size = nbt && index3 ? 3u * scalar
                                                    : elements * scalar};
      if (type == 1u) {
        add(entry, elements * scalar);
      } else if (nbt && index3) {
        // Three separate indices, one per 3-component normal.
        for (std::uint32_t n = 0; n < 3; ++n) {
          WalkEntry part = entry;
          part.count = 3;
          add(part, index_size(type));
        }
      } else {
        add(entry, index_size(type));
      }
    }
  }

  // Colors (VCD bits 13-14 / 15-16; VAT g0 bits 13-16 / 17-20).
  for (std::uint32_t c = 0; c < 2; ++c) {
    const std::uint32_t type = bits(vcd_lo, 2, 13 + 2 * c);
    if (type == 0u)
      continue;
    out.has_color[c] = true;
    const std::uint32_t format = bits(vat[0], 3, 14 + 4 * c);
    std::uint32_t element = 0;
    if (!color_element_size(format, &element))
      return false;
    WalkEntry entry{.kind = WalkEntry::kColor,
                    .attr = static_cast<std::uint8_t>(2 + c),
                    .vcd_type = static_cast<std::uint8_t>(type),
                    .format = static_cast<std::uint8_t>(format),
                    .out_slot = static_cast<std::uint8_t>(c),
                    .element_size = element};
    add(entry, type == 1u ? element : index_size(type));
  }

  // Tex coords 0-7 (VCD hi 2 bits each; VAT g0/g1/g2 per CPMemory.h).
  for (std::uint32_t t = 0; t < 8; ++t) {
    const std::uint32_t type = bits(vcd_hi, 2, 2 * t);
    if (type == 0u)
      continue;
    std::uint32_t elements_bit = 0, format = 0, frac = 0;
    switch (t) {
    case 0:
      elements_bit = bits(vat[0], 1, 21);
      format = bits(vat[0], 3, 22);
      frac = bits(vat[0], 5, 25);
      break;
    case 1:
      elements_bit = bits(vat[1], 1, 0);
      format = bits(vat[1], 3, 1);
      frac = bits(vat[1], 5, 4);
      break;
    case 2:
      elements_bit = bits(vat[1], 1, 9);
      format = bits(vat[1], 3, 10);
      frac = bits(vat[1], 5, 13);
      break;
    case 3:
      elements_bit = bits(vat[1], 1, 18);
      format = bits(vat[1], 3, 19);
      frac = bits(vat[1], 5, 22);
      break;
    case 4:
      elements_bit = bits(vat[1], 1, 27);
      format = bits(vat[1], 3, 28);
      frac = bits(vat[2], 5, 0);
      break;
    case 5:
      elements_bit = bits(vat[2], 1, 5);
      format = bits(vat[2], 3, 6);
      frac = bits(vat[2], 5, 9);
      break;
    case 6:
      elements_bit = bits(vat[2], 1, 14);
      format = bits(vat[2], 3, 15);
      frac = bits(vat[2], 5, 18);
      break;
    case 7:
      elements_bit = bits(vat[2], 1, 23);
      format = bits(vat[2], 3, 24);
      frac = bits(vat[2], 5, 27);
      break;
    }
    const std::uint32_t elements = elements_bit != 0u ? 2u : 1u;
    std::uint32_t scalar = 0;
    if (!component_scalar_size(format, &scalar))
      return false;
    out.uv_mask |= static_cast<std::uint8_t>(1u << t);
    WalkEntry entry{.kind = WalkEntry::kTex,
                    .attr = static_cast<std::uint8_t>(4 + t),
                    .vcd_type = static_cast<std::uint8_t>(type),
                    .format = static_cast<std::uint8_t>(format),
                    .count = static_cast<std::uint8_t>(elements),
                    .frac = static_cast<std::uint8_t>(frac),
                    .out_slot = static_cast<std::uint8_t>(t),
                    .element_size = elements * scalar};
    add(entry, type == 1u ? elements * scalar : index_size(type));
  }

  out.vertex_size = offset;
  return out.entry_count > 0;
}

std::uint32_t read_be(const std::uint8_t* p, std::uint32_t size) {
  std::uint32_t v = 0;
  for (std::uint32_t i = 0; i < size; ++i)
    v = (v << 8) | p[i];
  return v;
}

// 2^-frac, the fixed-point scale of an integer component. It is an exact power
// of two, so x * scale rounds exactly like x / 2^frac.
float frac_scale(std::uint32_t frac) {
  return 1.f / static_cast<float>(1u << frac);
}

// `n` consecutive components of one format (the switch is hoisted out of the
// component loop); same values as decode_component per component.
void decode_components(const std::uint8_t* p, std::uint32_t format,
                       float scale, std::uint32_t n, float* dst) {
  switch (format) {
  case 0u: // u8
    for (std::uint32_t i = 0; i < n; ++i)
      dst[i] = static_cast<float>(p[i]) * scale;
    break;
  case 1u: // s8
    for (std::uint32_t i = 0; i < n; ++i)
      dst[i] = static_cast<float>(static_cast<std::int8_t>(p[i])) * scale;
    break;
  case 2u: // u16
    for (std::uint32_t i = 0; i < n; ++i)
      dst[i] = static_cast<float>((static_cast<std::uint32_t>(p[2 * i]) << 8) |
                                  p[2 * i + 1]) *
               scale;
    break;
  case 3u: // s16
    for (std::uint32_t i = 0; i < n; ++i)
      dst[i] = static_cast<float>(static_cast<std::int16_t>(
                   (static_cast<std::uint32_t>(p[2 * i]) << 8) | p[2 * i + 1])) *
               scale;
    break;
  case 4u: // f32 big-endian
    for (std::uint32_t i = 0; i < n; ++i) {
      const std::uint8_t* q = p + 4 * i;
      const std::uint32_t v = (static_cast<std::uint32_t>(q[0]) << 24) |
                              (static_cast<std::uint32_t>(q[1]) << 16) |
                              (static_cast<std::uint32_t>(q[2]) << 8) | q[3];
      std::memcpy(&dst[i], &v, sizeof v);
    }
    break;
  default:
    for (std::uint32_t i = 0; i < n; ++i)
      dst[i] = 0.f;
    break;
  }
}

float decode_component(const std::uint8_t* p, std::uint32_t format,
                       float scale) {
  switch (format) {
  case 0u: // u8
    return static_cast<float>(p[0]) * scale;
  case 1u: // s8
    return static_cast<float>(static_cast<std::int8_t>(p[0])) * scale;
  case 2u: // u16
    return static_cast<float>((static_cast<std::uint32_t>(p[0]) << 8) | p[1]) *
           scale;
  case 3u: { // s16
    const auto raw = static_cast<std::int16_t>(
        (static_cast<std::uint32_t>(p[0]) << 8) | p[1]);
    return static_cast<float>(raw) * scale;
  }
  case 4u: { // f32 big-endian
    const std::uint32_t v = (static_cast<std::uint32_t>(p[0]) << 24) |
                            (static_cast<std::uint32_t>(p[1]) << 16) |
                            (static_cast<std::uint32_t>(p[2]) << 8) | p[3];
    float f;
    std::memcpy(&f, &v, sizeof f);
    return f;
  }
  default:
    return 0.f;
  }
}

std::uint8_t expand5(std::uint32_t v) {
  return static_cast<std::uint8_t>((v << 3) | (v >> 2));
}
std::uint8_t expand6(std::uint32_t v) {
  return static_cast<std::uint8_t>((v << 2) | (v >> 4));
}
std::uint8_t expand4(std::uint32_t v) {
  return static_cast<std::uint8_t>(v * 17u);
}

void decode_color(const std::uint8_t* p, std::uint32_t format, float out[4]) {
  std::uint8_t r = 255, g = 255, b = 255, a = 255;
  switch (format) {
  case 0u: { // RGB565
    const std::uint32_t v = read_be(p, 2);
    r = expand5(bits(v, 5, 11));
    g = expand6(bits(v, 6, 5));
    b = expand5(bits(v, 5, 0));
    break;
  }
  case 1u: // RGB888
    r = p[0];
    g = p[1];
    b = p[2];
    break;
  case 2u: // RGB888x
    r = p[0];
    g = p[1];
    b = p[2];
    break;
  case 3u: { // RGBA4444
    const std::uint32_t v = read_be(p, 2);
    r = expand4(bits(v, 4, 12));
    g = expand4(bits(v, 4, 8));
    b = expand4(bits(v, 4, 4));
    a = expand4(bits(v, 4, 0));
    break;
  }
  case 4u: { // RGBA6666
    const std::uint32_t v = read_be(p, 3);
    r = expand6(bits(v, 6, 18));
    g = expand6(bits(v, 6, 12));
    b = expand6(bits(v, 6, 6));
    a = expand6(bits(v, 6, 0));
    break;
  }
  case 5u: // RGBA8888
    r = p[0];
    g = p[1];
    b = p[2];
    a = p[3];
    break;
  }
  // unit8[i] == i / 255.f, read from a table instead of dividing.
  static const struct Unit8 {
    float v[256];
    Unit8() {
      for (int i = 0; i < 256; ++i)
        v[i] = static_cast<float>(i) / 255.f;
    }
  } unit8;
  out[0] = unit8.v[r];
  out[1] = unit8.v[g];
  out[2] = unit8.v[b];
  out[3] = unit8.v[a];
}

const ar::ConsumedArrayInput* find_array(const ar::ConsumedDraw& draw,
                                         std::uint32_t attr) {
  for (std::uint32_t i = 0; i < draw.array_input_count; ++i) {
    if (draw.arrays[i].attr == attr)
      return &draw.arrays[i];
  }
  return nullptr;
}

// --- Compiled vertex decode ---------------------------------------------------
//
// A draw's decode is a function of its vertex layout (the walk) and, per
// draw, the CP arrays its indexed attributes read. The layout part is compiled
// once into a flat list of ops (source offset in the vertex payload, how the
// element is fetched, how it is converted, where it goes), so a vertex costs
// one pass over a handful of ops instead of re-deriving the entry kinds per
// vertex. The conversions of the common SMG2 formats (s16 / f32 components,
// RGBA8 colors) are specialised; every other format calls the generic
// component decode. A draw the program cannot decode (an indexed array that is
// missing or too short, a payload shorter than its vertices, a layout with
// 9-component normals) is left to the generic decode_geometry loop, which
// reports the failure exactly as before.

struct FastOp {
  enum Fetch : std::uint8_t { kNone, kDirect, kIdx8, kIdx16 };
  enum Conv : std::uint8_t {
    kSkip,    // fetched (and bounds-checked), not stored
    kPosMtx,  // PNMTXIDX byte -> posmtx word
    kTexMtx,  // TEXMTXIDX byte -> packed texmtxidx word, at `shift`
    kS16x3,
    kS16x2,
    kF32x3,
    kF32x2,
    kComp,    // generic decode_components(format, scale, count)
    kTex1,    // one component, second stays 0
    kColRgba8,
    kColRgb8, // RGB888 / RGB888x: alpha 1.0
    kColGeneric,
  };
  Fetch fetch = kNone;
  Conv conv = kSkip;
  std::uint8_t attr = 0;   // CP array index (indexed fetch)
  std::uint8_t format = 0; // component / color format
  std::uint8_t count = 0;  // kComp component count
  std::uint8_t shift = 0;  // kTexMtx bit shift
  std::uint16_t dst = 0;   // destination float index in the vertex
  std::uint32_t src_off = 0;       // offset of the entry's bytes in a vertex payload
  std::uint32_t element_size = 0;  // bytes read at the fetched element
  float scale = 1.f;
};

// The CP array behind an indexed op, for the draw being decoded.
struct BoundArray {
  const std::uint8_t* base;
  std::uint64_t available;
  std::uint64_t stride;
};

struct FastProgram;
// A decode specialised for one op sequence: every vertex of the draw, or false
// (see decode_vertices_fast).
using FastKernel = bool (*)(const FastProgram& prog, const BoundArray* bound,
                            const std::uint8_t* payload,
                            std::uint32_t vertex_size, std::uint32_t vcount,
                            const float* tmpl, float* out);

struct FastProgram {
  bool valid = false;
  std::uint32_t op_count = 0;
  FastKernel kernel = nullptr; // set when the ops are one of the common sequences
  FastOp ops[24];
};

// Byte-swapped loads. The conversions below are written so that each float is
// bit-for-bit what decode_components / decode_color store.
inline std::uint32_t load_be32(const std::uint8_t* p) {
  std::uint32_t v;
  std::memcpy(&v, p, sizeof v);
#if defined(_MSC_VER)
  return _byteswap_ulong(v);
#else
  return __builtin_bswap32(v);
#endif
}

#ifdef GXCORE_SSE2
// Three / two big-endian s16 components -> floats * scale (the lanes past the
// requested ones are not stored).
inline __m128 s16_to_ps(const std::uint8_t* p, std::uint32_t n, __m128 scale) {
  std::uint32_t lo;
  std::memcpy(&lo, p, sizeof lo);
  __m128i x = _mm_cvtsi32_si128(static_cast<int>(lo));
  if (n == 3u) {
    std::uint16_t hi;
    std::memcpy(&hi, p + 4, sizeof hi);
    x = _mm_insert_epi16(x, hi, 2);
  }
  x = _mm_or_si128(_mm_slli_epi16(x, 8), _mm_srli_epi16(x, 8)); // bswap16
  x = _mm_srai_epi32(_mm_unpacklo_epi16(x, x), 16);             // sign-extend
  return _mm_mul_ps(_mm_cvtepi32_ps(x), scale);
}

inline void store3(float* dst, __m128 v) {
  _mm_storel_pi(reinterpret_cast<__m64*>(dst), v);
  _mm_store_ss(dst + 2, _mm_movehl_ps(v, v));
}

// Four bytes (r, g, b, a) -> floats i / 255.f (the same IEEE division the
// scalar table is built with).
inline void bytes4_to_color(std::uint32_t rgba, float* dst) {
  __m128i x = _mm_cvtsi32_si128(static_cast<int>(rgba));
  x = _mm_unpacklo_epi8(x, _mm_setzero_si128());
  x = _mm_unpacklo_epi16(x, _mm_setzero_si128());
  _mm_storeu_ps(dst, _mm_div_ps(_mm_cvtepi32_ps(x), _mm_set1_ps(255.f)));
}
#endif


// Kernels for the sequences the games use. J3D-style vertices are all 16-bit
// indices: [PNMTXIDX byte] pos, normal [, color0 RGBA8] [, tex0 s16x2], with
// pos s16x3 or f32x3 and the normal s16x3. Same results as the generic loop
// over the ops, without a dispatch per op.
template <bool PosMtx, FastOp::Conv PosConv, bool Color, bool Tex>
bool kernel_indexed16(const FastProgram& prog, const BoundArray* bound,
                      const std::uint8_t* payload, std::uint32_t vertex_size,
                      std::uint32_t vcount, const float* tmpl, float* out) {
#ifdef GXCORE_SSE2
  constexpr std::uint32_t kBase = PosMtx ? 1u : 0u;
  constexpr std::uint32_t kPosAt = kBase;
  constexpr std::uint32_t kNrmAt = kBase + 2u;
  constexpr std::uint32_t kClrAt = kBase + 4u;
  constexpr std::uint32_t kTexAt = kBase + 4u + (Color ? 2u : 0u);
  constexpr std::uint32_t kPosOp = PosMtx ? 1u : 0u;
  constexpr std::uint32_t kNrmOp = kPosOp + 1u;
  constexpr std::uint32_t kClrOp = kNrmOp + 1u;
  constexpr std::uint32_t kTexOp = kClrOp + (Color ? 1u : 0u);
  const BoundArray& pos_array = bound[kPosOp];
  const BoundArray& nrm_array = bound[kNrmOp];
  const __m128 pos_scale = _mm_set1_ps(prog.ops[kPosOp].scale);
  const __m128 nrm_scale = _mm_set1_ps(prog.ops[kNrmOp].scale);
  const __m128 tex_scale = _mm_set1_ps(prog.ops[kTexOp].scale);
  constexpr std::uint32_t kPosSize = PosConv == FastOp::kF32x3 ? 12u : 6u;
  constexpr std::uint32_t kChunk = 16;
  const std::uint8_t* pos_el[kChunk];
  const std::uint8_t* nrm_el[kChunk];
  const std::uint8_t* clr_el[kChunk];
  const std::uint8_t* tex_el[kChunk];
  for (std::uint32_t first = 0; first < vcount; first += kChunk) {
    const std::uint32_t n = vcount - first < kChunk ? vcount - first : kChunk;
    // Element addresses first (prefetched, so the misses overlap).
    for (std::uint32_t k = 0; k < n; ++k) {
      const std::uint8_t* vp =
          payload + static_cast<std::size_t>(first + k) * vertex_size;
      const std::uint64_t pos_off =
          static_cast<std::uint64_t>((static_cast<std::uint32_t>(vp[kPosAt]) << 8) |
                                     vp[kPosAt + 1u]) *
          pos_array.stride;
      const std::uint64_t nrm_off =
          static_cast<std::uint64_t>((static_cast<std::uint32_t>(vp[kNrmAt]) << 8) |
                                     vp[kNrmAt + 1u]) *
          nrm_array.stride;
      if (pos_off + kPosSize > pos_array.available ||
          nrm_off + 6u > nrm_array.available)
        return false;
      pos_el[k] = pos_array.base + pos_off;
      nrm_el[k] = nrm_array.base + nrm_off;
      _mm_prefetch(reinterpret_cast<const char*>(pos_el[k]), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(nrm_el[k]), _MM_HINT_T0);
      if constexpr (Color) {
        const BoundArray& b = bound[kClrOp];
        const std::uint64_t off =
            static_cast<std::uint64_t>((static_cast<std::uint32_t>(vp[kClrAt]) << 8) |
                                       vp[kClrAt + 1u]) *
            b.stride;
        if (off + 4u > b.available)
          return false;
        clr_el[k] = b.base + off;
        _mm_prefetch(reinterpret_cast<const char*>(clr_el[k]), _MM_HINT_T0);
      }
      if constexpr (Tex) {
        const BoundArray& b = bound[kTexOp];
        const std::uint64_t off =
            static_cast<std::uint64_t>((static_cast<std::uint32_t>(vp[kTexAt]) << 8) |
                                       vp[kTexAt + 1u]) *
            b.stride;
        if (off + 4u > b.available)
          return false;
        tex_el[k] = b.base + off;
        _mm_prefetch(reinterpret_cast<const char*>(tex_el[k]), _MM_HINT_T0);
      }
    }
    for (std::uint32_t k = 0; k < n; ++k, out += kVertexFloats) {
      std::memcpy(out, tmpl, kVertexFloats * sizeof(float));
      if constexpr (PosMtx) {
        const std::uint32_t row =
            payload[static_cast<std::size_t>(first + k) * vertex_size];
        std::memcpy(out + 3, &row, sizeof row);
      }
      if constexpr (PosConv == FastOp::kF32x3) {
        const std::uint32_t a = load_be32(pos_el[k]),
                            b = load_be32(pos_el[k] + 4),
                            c = load_be32(pos_el[k] + 8);
        std::memcpy(out, &a, 4);
        std::memcpy(out + 1, &b, 4);
        std::memcpy(out + 2, &c, 4);
      } else {
        store3(out, s16_to_ps(pos_el[k], 3u, pos_scale));
      }
      store3(out + kVertexNormalOffset / 4u, s16_to_ps(nrm_el[k], 3u, nrm_scale));
      if constexpr (Color) {
        std::uint32_t rgba;
        std::memcpy(&rgba, clr_el[k], sizeof rgba);
        bytes4_to_color(rgba, out + 4);
      }
      if constexpr (Tex)
        _mm_storel_pi(reinterpret_cast<__m64*>(out + 12),
                      s16_to_ps(tex_el[k], 2u, tex_scale));
    }
  }
  return true;
#else
  (void)prog; (void)bound; (void)payload; (void)vertex_size; (void)vcount;
  (void)tmpl; (void)out;
  return false;
#endif
}

// The kernel for `prog`'s ops, if they are one of the sequences above.
FastKernel select_kernel(const FastProgram& prog) {
  std::uint32_t i = 0;
  const auto op_is = [&](std::uint32_t at, FastOp::Fetch fetch,
                         FastOp::Conv conv, std::uint32_t dst) {
    return at < prog.op_count && prog.ops[at].fetch == fetch &&
           prog.ops[at].conv == conv && prog.ops[at].dst == dst;
  };
  const bool posmtx = op_is(0, FastOp::kDirect, FastOp::kPosMtx, 0);
  if (posmtx)
    ++i;
  FastOp::Conv pos_conv = FastOp::kS16x3;
  if (op_is(i, FastOp::kIdx16, FastOp::kF32x3, 0))
    pos_conv = FastOp::kF32x3;
  else if (!op_is(i, FastOp::kIdx16, FastOp::kS16x3, 0))
    return nullptr;
  ++i;
  if (!op_is(i, FastOp::kIdx16, FastOp::kS16x3, kVertexNormalOffset / 4u))
    return nullptr;
  ++i;
  const bool color = op_is(i, FastOp::kIdx16, FastOp::kColRgba8, 4);
  if (color)
    ++i;
  const bool tex = op_is(i, FastOp::kIdx16, FastOp::kS16x2, 12);
  if (tex)
    ++i;
  if (i != prog.op_count)
    return nullptr;
  const bool f32 = pos_conv == FastOp::kF32x3;
#define GXCORE_KERNEL(PM, F32, CL, TX)                                       \
  if (posmtx == PM && f32 == F32 && color == CL && tex == TX)               \
    return &kernel_indexed16<PM, F32 ? FastOp::kF32x3 : FastOp::kS16x3, CL, TX>;
  GXCORE_KERNEL(false, false, false, false)
  GXCORE_KERNEL(false, false, false, true)
  GXCORE_KERNEL(false, false, true, false)
  GXCORE_KERNEL(false, false, true, true)
  GXCORE_KERNEL(false, true, false, false)
  GXCORE_KERNEL(false, true, false, true)
  GXCORE_KERNEL(false, true, true, false)
  GXCORE_KERNEL(false, true, true, true)
  GXCORE_KERNEL(true, false, false, false)
  GXCORE_KERNEL(true, false, false, true)
  GXCORE_KERNEL(true, false, true, false)
  GXCORE_KERNEL(true, false, true, true)
  GXCORE_KERNEL(true, true, false, false)
  GXCORE_KERNEL(true, true, false, true)
  GXCORE_KERNEL(true, true, true, false)
  GXCORE_KERNEL(true, true, true, true)
#undef GXCORE_KERNEL
  return nullptr;
}

// Compile `walk`. Mirrors the per-entry switch of decode_geometry (the
// generic loop stays as the reference and the fallback).
bool compile_fast_program(const WalkLayout& walk, FastProgram& prog) {
  prog = FastProgram{};
  if (walk.entry_count > sizeof prog.ops / sizeof prog.ops[0])
    return false;
  std::uint32_t offset = 0;
  std::uint32_t normal_part = 0;
  for (std::uint32_t e = 0; e < walk.entry_count; ++e) {
    const WalkEntry& w = walk.entries[e];
    FastOp op;
    op.src_off = offset;
    if (w.kind == WalkEntry::kPosMtxIdx || w.kind == WalkEntry::kTexMtxIdx) {
      op.fetch = FastOp::kDirect;
      op.conv = FastOp::kPosMtx;
      if (w.kind == WalkEntry::kTexMtxIdx) {
        op.conv = w.out_slot < 4u ? FastOp::kTexMtx : FastOp::kSkip;
        op.shift = static_cast<std::uint8_t>(8u * w.out_slot);
      }
      op.element_size = 1u;
      prog.ops[prog.op_count++] = op;
      offset += 1u;
      continue;
    }
    std::uint32_t advance = 0;
    if (w.vcd_type == 1u) {
      op.fetch = FastOp::kDirect;
      advance = w.element_size;
    } else if (w.vcd_type == 2u) {
      op.fetch = FastOp::kIdx8;
      advance = 1u;
    } else {
      op.fetch = FastOp::kIdx16;
      advance = 2u;
    }
    op.attr = w.attr;
    op.format = w.format;
    op.element_size = w.element_size;
    op.scale = frac_scale(w.frac);
    switch (w.kind) {
    case WalkEntry::kPos: {
      const std::uint32_t n = w.count < 3u ? w.count : 3u;
      op.dst = 0;
      if (w.format == 3u && n == 3u) op.conv = FastOp::kS16x3;
      else if (w.format == 3u && n == 2u) op.conv = FastOp::kS16x2;
      else if (w.format == 4u && n == 3u) op.conv = FastOp::kF32x3;
      else if (w.format == 4u && n == 2u) op.conv = FastOp::kF32x2;
      else { op.conv = FastOp::kComp; op.count = static_cast<std::uint8_t>(n); }
      break;
    }
    case WalkEntry::kColor:
      op.dst = static_cast<std::uint16_t>(w.out_slot == 0u ? 4u : 8u);
      op.conv = w.format == 5u ? FastOp::kColRgba8
                : (w.format == 1u || w.format == 2u) ? FastOp::kColRgb8
                                                     : FastOp::kColGeneric;
      break;
    case WalkEntry::kTex:
      if (w.out_slot >= kMaxTexGens) {
        op.conv = FastOp::kSkip;
        break;
      }
      op.dst = static_cast<std::uint16_t>(12u + 2u * w.out_slot);
      if (w.count == 2u && w.format == 3u) op.conv = FastOp::kS16x2;
      else if (w.count == 2u && w.format == 4u) op.conv = FastOp::kF32x2;
      else if (w.count == 2u) { op.conv = FastOp::kComp; op.count = 2; }
      else op.conv = FastOp::kTex1;
      break;
    case WalkEntry::kNormal: {
      if (w.count >= 9u)
        return false; // N+B+T in one element: generic loop
      static constexpr std::uint16_t kDsts[3] = {
          static_cast<std::uint16_t>(kVertexNormalOffset / 4u),
          static_cast<std::uint16_t>(kVertexBinormalOffset / 4u),
          static_cast<std::uint16_t>(kVertexTangentOffset / 4u)};
      if (normal_part >= 3u) {
        op.conv = FastOp::kSkip; // a fourth part: fetched, not decoded
        break;
      }
      op.dst = kDsts[normal_part++];
      if (w.format == 3u) op.conv = FastOp::kS16x3;
      else if (w.format == 4u) op.conv = FastOp::kF32x3;
      else { op.conv = FastOp::kComp; op.count = 3; }
      break;
    }
    default:
      op.conv = FastOp::kSkip;
      break;
    }
    prog.ops[prog.op_count++] = op;
    offset += advance;
  }
  prog.valid = offset == walk.vertex_size;
  if (prog.valid)
    prog.kernel = select_kernel(prog);
  return prog.valid;
}

// A cached vertex layout: the walk and its compiled decode.
struct CachedLayout {
  WalkLayout walk;
  FastProgram fast;
};

// derive_walk through a small per-thread cache: draws mostly repeat a few
// vertex formats, and the walk is a pure function of VCD lo/hi and the VAT.
const CachedLayout* cached_layout(std::uint32_t vcd_lo, std::uint32_t vcd_hi,
                                  const std::uint32_t vat[3]) {
  struct Entry {
    bool used = false;
    bool ok = false;
    std::uint32_t lo = 0, hi = 0, vat[3]{};
    CachedLayout layout;
  };
  static thread_local Entry cache[4];
  static thread_local std::uint32_t next = 0;
  for (Entry& e : cache)
    if (e.used && e.lo == vcd_lo && e.hi == vcd_hi && e.vat[0] == vat[0] &&
        e.vat[1] == vat[1] && e.vat[2] == vat[2])
      return e.ok ? &e.layout : nullptr;
  Entry& e = cache[next++ & 3u];
  e.used = true;
  e.lo = vcd_lo;
  e.hi = vcd_hi;
  std::memcpy(e.vat, vat, sizeof e.vat);
  e.ok = derive_walk(vcd_lo, vcd_hi, vat, e.layout.walk);
  if (e.ok)
    compile_fast_program(e.layout.walk, e.layout.fast);
  return e.ok ? &e.layout : nullptr;
}

void identity_rows(float rows[3][4]) {
  std::memset(rows, 0, sizeof(float) * 12);
  rows[0][0] = 1.f;
  rows[1][1] = 1.f;
  rows[2][2] = 1.f;
}

} // namespace

DrawPlan GxCoreState::build_draw_plan(const ar::ConsumedDraw& draw,
                                      GapCounters& counters,
                                      CachedVertexAttrs* cached) const {
  DrawPlan plan;
  (void)build_draw_plan(draw, counters, cached, plan);
  return plan;
}

namespace {

// Reset the reused `plan` so that a successful build leaves it equal to one
// built into a default-constructed DrawPlan, without rewriting the ~4 KiB the
// build always overwrites. Invariant (holds for a default-constructed plan and
// after every build): a uniform block that is written only under a key flag
// is nonzero only if the plan's key carries that flag, so the previous key says
// which of them to clear. Always rewritten by a successful build, so left
// alone: constants.posnormalmatrix, constants.transformmatrices rows 0-62 (row
// 63 is never written) and the vertex/index contents (sized by the build).
// GXCORE_DEBUG_PLAN_CHECK compares every reused plan with a fresh one.
void reset_plan_keep_buffers(DrawPlan& plan) {
  static_assert(sizeof(DrawPlan) ==
                    offsetof(DrawPlan, textures) + sizeof(PlanTexture) * 8u,
                "reset_plan_keep_buffers resets every DrawPlan field");
  const ShaderKey& old_key = plan.pipeline.shader;
  const bool lights_written = old_key.lit_valid != 0u;
  const bool normal_matrices_written = uses_normal_matrices(old_key);
  const std::uint32_t old_texmaps = plan.texmap_mask;

  plan.ok = false;
  plan.skip_reason = nullptr;
  plan.state_serial = 0;
  static const PipelineKey kDefaultPipeline{};
  plan.pipeline = kDefaultPipeline;
  VertexShaderConstants& c = plan.constants;
  std::memset(c.projection, 0, sizeof c.projection);
  std::memset(c.texmatrices, 0, sizeof c.texmatrices);
  if (lights_written)
    std::memset(c.lights, 0, sizeof c.lights);
  std::memset(c.materials, 0, sizeof c.materials);
  std::memset(c.cached_normal, 0, sizeof c.cached_normal);
  std::memset(c.cached_tangent, 0, sizeof c.cached_tangent);
  std::memset(c.cached_binormal, 0, sizeof c.cached_binormal);
  if (normal_matrices_written)
    std::memset(c.normalmatrices, 0, sizeof c.normalmatrices);
  std::memset(&plan.pixel_constants, 0, sizeof plan.pixel_constants);
  plan.vertex_count = 0;
  plan.viewport_valid = false;
  std::memset(plan.viewport, 0, sizeof plan.viewport);
  plan.scissor_valid = false;
  plan.scissor_empty = false;
  std::memset(plan.scissor, 0, sizeof plan.scissor);
  plan.scissor_offset[0] = 342;
  plan.scissor_offset[1] = 342;
  plan.has_texture = false;
  plan.tex_address = 0;
  plan.tex_mode0_valid = false;
  plan.tex_mode0 = 0;
  plan.tex_mode1_valid = false;
  plan.tex_mode1 = 0;
  plan.tex_size = 0;
  plan.tex_format = 0;
  plan.tex_width = 0;
  plan.tex_height = 0;
  plan.tex_data = nullptr;
  plan.tex_available = 0;
  plan.has_tlut = false;
  plan.tlut_address = 0;
  plan.tlut_format = 0;
  plan.tlut_entries = 0;
  plan.tlut_data = nullptr;
  plan.tlut_available = 0;
  plan.texmap_mask = 0;
  for (std::uint32_t t = 0; t < 8u; ++t)
    if (old_texmaps & (1u << t))
      plan.textures[t] = PlanTexture{};
}

// GXCORE_DEBUG_PLAN_CHECK: a successful reused plan must equal a fresh build.
bool plans_equal(const DrawPlan& a, const DrawPlan& b) {
  auto same = [](const auto& x, const auto& y) {
    return std::memcmp(&x, &y, sizeof x) == 0;
  };
  if (a.ok != b.ok || a.vertex_count != b.vertex_count ||
      a.vertices != b.vertices || a.indices != b.indices ||
      !same(a.pipeline, b.pipeline) || !same(a.constants, b.constants) ||
      !same(a.pixel_constants, b.pixel_constants) ||
      a.viewport_valid != b.viewport_valid || !same(a.viewport, b.viewport) ||
      a.scissor_valid != b.scissor_valid || a.scissor_empty != b.scissor_empty ||
      !same(a.scissor, b.scissor) || !same(a.scissor_offset, b.scissor_offset) ||
      a.has_texture != b.has_texture || a.tex_address != b.tex_address ||
      a.tex_mode0_valid != b.tex_mode0_valid || a.tex_mode0 != b.tex_mode0 ||
      a.tex_mode1_valid != b.tex_mode1_valid || a.tex_mode1 != b.tex_mode1 ||
      a.tex_size != b.tex_size || a.tex_format != b.tex_format ||
      a.tex_width != b.tex_width || a.tex_height != b.tex_height ||
      a.tex_data != b.tex_data || a.tex_available != b.tex_available ||
      a.has_tlut != b.has_tlut || a.tlut_address != b.tlut_address ||
      a.tlut_format != b.tlut_format || a.tlut_entries != b.tlut_entries ||
      a.tlut_data != b.tlut_data || a.tlut_available != b.tlut_available ||
      a.texmap_mask != b.texmap_mask)
    return false;
  for (std::uint32_t t = 0; t < 8u; ++t) {
    const PlanTexture& x = a.textures[t];
    const PlanTexture& y = b.textures[t];
    if (x.valid != y.valid || x.address != y.address || x.size != y.size ||
        x.format != y.format || x.width != y.width || x.height != y.height ||
        x.data != y.data || x.available != y.available ||
        x.has_tlut != y.has_tlut || x.tlut_address != y.tlut_address ||
        x.tlut_format != y.tlut_format || x.tlut_entries != y.tlut_entries ||
        x.tlut_data != y.tlut_data || x.tlut_available != y.tlut_available ||
        x.mode0_valid != y.mode0_valid || x.mode0 != y.mode0 ||
        x.mode1_valid != y.mode1_valid || x.mode1 != y.mode1)
      return false;
  }
  return true;
}

// Triangle-list topology for `primitive`, written straight into `out` (sized
// once). Same order as aurora_recomp::build_topology_indices (Aurora
// prepare_idx_buffer); returns the index count, 0 for lines/points.
std::uint32_t fill_topology_indices(ar::GxPrimitive primitive,
                                    std::uint16_t count,
                                    std::vector<std::uint16_t>& out) {
  std::uint32_t num = 0;
  switch (primitive) {
  case ar::GxPrimitive::Quads:
    num = (count / 4u) * 6u;
    break;
  case ar::GxPrimitive::Triangles:
    num = count;
    break;
  case ar::GxPrimitive::TriangleFan:
  case ar::GxPrimitive::TriangleStrip:
    num = count < 3u ? count : 3u + 3u * (count - 3u);
    break;
  default:
    return 0u;
  }
  out.resize(num);
  std::uint16_t* o = out.data();
  switch (primitive) {
  case ar::GxPrimitive::Quads:
    for (std::uint32_t v = 0; v + 4u <= count; v += 4u) {
      const auto i0 = static_cast<std::uint16_t>(v);
      const auto i1 = static_cast<std::uint16_t>(v + 1u);
      const auto i2 = static_cast<std::uint16_t>(v + 2u);
      const auto i3 = static_cast<std::uint16_t>(v + 3u);
      o[0] = i0;
      o[1] = i1;
      o[2] = i2;
      o[3] = i2;
      o[4] = i3;
      o[5] = i0;
      o += 6;
    }
    break;
  case ar::GxPrimitive::Triangles:
    for (std::uint32_t v = 0; v < count; ++v)
      o[v] = static_cast<std::uint16_t>(v);
    break;
  case ar::GxPrimitive::TriangleFan:
    for (std::uint32_t v = 0; v < count; ++v) {
      if (v < 3u) {
        *o++ = static_cast<std::uint16_t>(v);
        continue;
      }
      o[0] = 0;
      o[1] = static_cast<std::uint16_t>(v - 1u);
      o[2] = static_cast<std::uint16_t>(v);
      o += 3;
    }
    break;
  case ar::GxPrimitive::TriangleStrip:
    for (std::uint32_t v = 0; v < count; ++v) {
      if (v < 3u) {
        *o++ = static_cast<std::uint16_t>(v);
        continue;
      }
      const bool even = (v & 1u) == 0u;
      o[0] = static_cast<std::uint16_t>(even ? v - 2u : v - 1u);
      o[1] = static_cast<std::uint16_t>(even ? v - 1u : v - 2u);
      o[2] = static_cast<std::uint16_t>(v);
      o += 3;
    }
    break;
  default:
    break;
  }
  return num;
}

// Decode every vertex of `draw` with `prog`. Returns false if the program
// cannot decode this draw (see the comment on FastOp); nothing is reported
// then, the generic loop redoes the draw.
bool decode_vertices_fast(const ar::ConsumedDraw& draw, const FastProgram& prog,
                          std::uint32_t vertex_size, DrawPlan& plan) {
#ifdef GXCORE_SSE2
  const std::uint32_t vcount = draw.vertex_count;
  const std::span<const std::uint8_t> payload_span = draw.payload();
  const std::uint8_t* payload = payload_span.data();
  if (!prog.valid ||
      payload_span.size() < static_cast<std::size_t>(vcount) * vertex_size)
    return false;

  // Per draw: the CP array behind each indexed op (the first span of an attr,
  // like find_array).
  BoundArray bound[24];
  for (std::uint32_t i = 0; i < prog.op_count; ++i) {
    const FastOp& op = prog.ops[i];
    if (op.fetch != FastOp::kIdx8 && op.fetch != FastOp::kIdx16)
      continue;
    const ar::ConsumedArrayInput* array = find_array(draw, op.attr);
    if (array == nullptr || !array->resolved || array->host_data == nullptr)
      return false;
    bound[i] = {static_cast<const std::uint8_t*>(array->host_data),
                array->host_available, array->stride};
  }

  float tmpl[kVertexFloats] = {};
  for (std::uint32_t i = 4; i < 12; ++i)
    tmpl[i] = 1.f;
  const std::uint32_t posmtx_default = draw.current_pn_matrix * 3u;
  std::memcpy(tmpl + 3, &posmtx_default, sizeof posmtx_default);

  plan.vertex_count = vcount;
  plan.vertices.resize(static_cast<std::size_t>(vcount) * kVertexFloats);
  float* out = plan.vertices.data();
  if (prog.kernel != nullptr)
    return prog.kernel(prog, bound, payload, vertex_size, vcount, tmpl, out);
  // The elements come from arrays far larger than the cache and a draw is a
  // few vertices: find every vertex's element addresses first (prefetching
  // them, so the misses overlap), then convert. Chunked, so the address table
  // stays small.
  constexpr std::uint32_t kChunk = 16;
  const std::uint8_t* elements[kChunk][24];
  for (std::uint32_t first = 0; first < vcount; first += kChunk) {
    const std::uint32_t n = vcount - first < kChunk ? vcount - first : kChunk;
    for (std::uint32_t k = 0; k < n; ++k) {
      const std::uint8_t* vp =
          payload + static_cast<std::size_t>(first + k) * vertex_size;
      for (std::uint32_t i = 0; i < prog.op_count; ++i) {
        const FastOp& op = prog.ops[i];
        if (op.fetch == FastOp::kDirect) {
          elements[k][i] = vp + op.src_off;
          continue;
        }
        const std::uint8_t* ip = vp + op.src_off;
        const std::uint32_t index =
            op.fetch == FastOp::kIdx8
                ? ip[0]
                : (static_cast<std::uint32_t>(ip[0]) << 8) | ip[1];
        const BoundArray& b = bound[i];
        const std::uint64_t off = static_cast<std::uint64_t>(index) * b.stride;
        if (off + op.element_size > b.available)
          return false;
        elements[k][i] = b.base + off;
        _mm_prefetch(reinterpret_cast<const char*>(b.base + off), _MM_HINT_T0);
      }
    }
    for (std::uint32_t k = 0; k < n; ++k, out += kVertexFloats) {
      std::memcpy(out, tmpl, sizeof tmpl);
      for (std::uint32_t i = 0; i < prog.op_count; ++i) {
        const FastOp& op = prog.ops[i];
        const std::uint8_t* el = elements[k][i];
        float* dst = out + op.dst;
        switch (op.conv) {
        case FastOp::kSkip:
          break;
        case FastOp::kPosMtx: {
          const std::uint32_t row = el[0];
          std::memcpy(out + 3, &row, sizeof row);
          break;
        }
        case FastOp::kTexMtx: {
          std::uint32_t packed;
          std::memcpy(&packed, out + kVertexTexMtxIdxOffset / 4u,
                      sizeof packed);
          packed |= static_cast<std::uint32_t>(el[0]) << op.shift;
          std::memcpy(out + kVertexTexMtxIdxOffset / 4u, &packed,
                      sizeof packed);
          break;
        }
        case FastOp::kS16x3:
          store3(dst, s16_to_ps(el, 3u, _mm_set1_ps(op.scale)));
          break;
        case FastOp::kS16x2:
          _mm_storel_pi(reinterpret_cast<__m64*>(dst),
                        s16_to_ps(el, 2u, _mm_set1_ps(op.scale)));
          break;
        case FastOp::kF32x3: {
          const std::uint32_t a = load_be32(el), b = load_be32(el + 4),
                              c = load_be32(el + 8);
          std::memcpy(dst, &a, 4);
          std::memcpy(dst + 1, &b, 4);
          std::memcpy(dst + 2, &c, 4);
          break;
        }
        case FastOp::kF32x2: {
          const std::uint32_t a = load_be32(el), b = load_be32(el + 4);
          std::memcpy(dst, &a, 4);
          std::memcpy(dst + 1, &b, 4);
          break;
        }
        case FastOp::kComp:
          decode_components(el, op.format, op.scale, op.count, dst);
          break;
        case FastOp::kTex1:
          dst[0] = decode_component(el, op.format, op.scale);
          dst[1] = 0.f;
          break;
        case FastOp::kColRgba8: {
          std::uint32_t rgba;
          std::memcpy(&rgba, el, sizeof rgba);
          bytes4_to_color(rgba, dst);
          break;
        }
        case FastOp::kColRgb8:
          bytes4_to_color(static_cast<std::uint32_t>(el[0]) |
                              (static_cast<std::uint32_t>(el[1]) << 8) |
                              (static_cast<std::uint32_t>(el[2]) << 16) |
                              0xFF000000u,
                          dst);
          break;
        case FastOp::kColGeneric:
          decode_color(el, op.format, dst);
          break;
        }
      }
    }
  }
  return true;
#else
  (void)draw;
  (void)prog;
  (void)vertex_size;
  (void)plan;
  return false;
#endif
}

// Topology and vertex decode of `draw` into plan.indices/vertices/
// vertex_count. Returns why the draw cannot be decoded (build_draw_plan counts
// it as a vertex decode failure), nullptr on success.
const char* decode_geometry(const ar::ConsumedDraw& draw,
                            const CachedLayout& layout, DrawPlan& plan) {
  const WalkLayout& walk = layout.walk;
  // Topology.
  const auto primitive =
      static_cast<ar::GxPrimitive>(draw.primitive & 0xF8u);
  const std::uint32_t index_count = fill_topology_indices(
      primitive, static_cast<std::uint16_t>(draw.vertex_count), plan.indices);
  if (index_count == 0u) {
    return "line/point primitive (outside slice)";
  }

  if (decode_vertices_fast(draw, layout.fast, walk.vertex_size, plan))
    return nullptr;

  // Vertex decode to the fixed layout. The per-entry decode parameters (the
  // indexed array, the fixed-point scale, the component size) are resolved
  // once per draw, and every vertex starts as a copy of the default vertex.
  struct DecodeEntry {
    WalkEntry::Kind kind;
    std::uint8_t vcd_type;
    std::uint8_t format;
    std::uint8_t count;
    std::uint8_t out_slot;
    std::uint32_t element_size;
    std::uint32_t scalar;
    float scale;
    const ar::ConsumedArrayInput* array;
  };
  DecodeEntry entries[sizeof walk.entries / sizeof walk.entries[0]];
  for (std::uint32_t e = 0; e < walk.entry_count; ++e) {
    const WalkEntry& w = walk.entries[e];
    DecodeEntry& d = entries[e];
    d.kind = w.kind;
    d.vcd_type = w.vcd_type;
    d.format = w.format;
    d.count = w.count;
    d.out_slot = w.out_slot;
    d.element_size = w.element_size;
    d.scalar = 0;
    if (w.kind == WalkEntry::kPos || w.kind == WalkEntry::kNormal ||
        w.kind == WalkEntry::kTex)
      component_scalar_size(w.format, &d.scalar);
    d.scale = frac_scale(w.frac);
    d.array = w.vcd_type >= 2u ? find_array(draw, w.attr) : nullptr;
  }
  // Defaults: color0/1 white, everything else 0 (posmtx/texmtxidx are written
  // per vertex below).
  float default_vertex[kVertexFloats] = {};
  for (std::uint32_t i = 4; i < 12; ++i)
    default_vertex[i] = 1.f;
  plan.vertex_count = draw.vertex_count;
  plan.vertices.resize(static_cast<std::size_t>(draw.vertex_count) *
                       kVertexFloats);
  const std::uint8_t* payload = draw.payload().data();
  const std::size_t payload_size = draw.payload().size();
  for (std::uint32_t v = 0; v < draw.vertex_count; ++v) {
    float* out_vertex = plan.vertices.data() +
                        static_cast<std::size_t>(v) * kVertexFloats;
    std::memcpy(out_vertex, default_vertex, sizeof default_vertex);
    // NBT part ordinal for index3 (three separate normal/binormal/tangent
    // entries); a single 9-component entry decodes all three at once.
    std::uint32_t normal_part = 0;
    std::uint32_t posmtx_row = draw.current_pn_matrix * 3u;
    std::uint32_t texmtxidx_packed = 0; // one byte per texgen (item-5 TEXMTXIDX)
    std::size_t offset =
        static_cast<std::size_t>(v) * walk.vertex_size;
    for (std::uint32_t e = 0; e < walk.entry_count; ++e) {
      const DecodeEntry& entry = entries[e];
      if (offset >= payload_size) {
        return "payload overrun";
      }
      const std::uint8_t* p = payload + offset;
      const std::uint8_t* element = nullptr;
      std::uint32_t advance = 0;
      if (entry.kind == WalkEntry::kPosMtxIdx) {
        posmtx_row = p[0];
        offset += 1;
        continue;
      }
      if (entry.kind == WalkEntry::kTexMtxIdx) {
        // GX per-vertex TEXMTXIDX: the byte is a matrix-memory row index (GX
        // pre-multiplies by 3, same convention as PNMTXIDX). Pack one byte per
        // texgen so the VS can select transformmatrices[row] per vertex.
        if (entry.out_slot < 4u)
          texmtxidx_packed |= static_cast<std::uint32_t>(p[0])
                              << (8u * entry.out_slot);
        offset += 1;
        continue;
      }
      if (entry.vcd_type == 1u) {
        element = p;
        advance = entry.element_size;
      } else {
        const std::uint32_t idx_size = entry.vcd_type == 2u ? 1u : 2u;
        const std::uint32_t index =
            idx_size == 1u ? p[0]
                           : (static_cast<std::uint32_t>(p[0]) << 8) | p[1];
        advance = idx_size;
        const ar::ConsumedArrayInput* array = entry.array;
        if (array == nullptr || !array->resolved ||
            array->host_data == nullptr) {
          return "indexed attr has no resolved array";
        }
        const std::uint64_t element_offset =
            static_cast<std::uint64_t>(index) * array->stride;
        if (element_offset + entry.element_size > array->host_available) {
          return "indexed element outside resolved array";
        }
        element =
            static_cast<const std::uint8_t*>(array->host_data) +
            element_offset;
      }
      offset += advance;

      switch (entry.kind) {
      case WalkEntry::kPos: {
        decode_components(element, entry.format, entry.scale,
                          entry.count < 3u ? entry.count : 3u, out_vertex);
        if (entry.count == 2u)
          out_vertex[2] = 0.f;
        break;
      }
      case WalkEntry::kColor:
        decode_color(element, entry.format,
                     out_vertex + (entry.out_slot == 0u ? 4u : 8u));
        break;
      case WalkEntry::kTex: {
        if (entry.out_slot < kMaxTexGens) {
          float* dst = out_vertex + 12u + 2u * entry.out_slot;
          if (entry.count == 2u) {
            decode_components(element, entry.format, entry.scale, 2u, dst);
          } else {
            dst[0] = decode_component(element, entry.format, entry.scale);
            dst[1] = 0.f;
          }
        }
        break;
      }
      case WalkEntry::kNormal: {
        // Normal (+ NBT binormal/tangent for emboss texgens). A single 9-part
        // entry (direct or non-index3 indexed) holds N,B,T contiguously; index3
        // arrives as three count==3 entries routed by normal_part.
        const std::uint32_t scalar = entry.scalar;
        auto decode3 = [&](const std::uint8_t* src, std::uint32_t dst_off) {
          decode_components(src, entry.format, entry.scale, 3u,
                            out_vertex + dst_off / 4u);
        };
        if (entry.count >= 9u) {
          decode3(element, kVertexNormalOffset);
          decode3(element + 3u * scalar, kVertexBinormalOffset);
          decode3(element + 6u * scalar, kVertexTangentOffset);
          normal_part = 3;
        } else if (normal_part == 0u) {
          decode3(element, kVertexNormalOffset);
          normal_part = 1;
        } else if (normal_part == 1u) {
          decode3(element, kVertexBinormalOffset);
          normal_part = 2;
        } else if (normal_part == 2u) {
          decode3(element, kVertexTangentOffset);
          normal_part = 3;
        }
        break;
      }
      default:
        break;
      }
    }
    std::memcpy(out_vertex + 3, &posmtx_row, sizeof posmtx_row);
    std::memcpy(out_vertex + kVertexTexMtxIdxOffset / 4u, &texmtxidx_packed,
                sizeof texmtxidx_packed);
  }
  return nullptr;
}

// Cached N/B/T fallback (Dolphin VertexLoaderManager normal_cache /
// ConstantManager cached_normal). Expose the incoming cross-draw cache in the
// uniform so a draw whose format omits an attribute reads the last-decoded
// vertex's value instead of a zero input (normalize(0) = NaN). Then, if THIS
// draw carried the attribute, advance the cache to its LAST vertex's raw
// object-space value (Dolphin writes the cache on the loader's m_remaining==0
// vertex). N/B/T are appended in the fixed vertex layout at these float slots.
// The shader reads a cached value only when the format omits that attribute
// (normal: has_normal, binormal/tangent: has_nbt), so only those are exposed
// and the others stay zero: consecutive strips of one mesh then carry the same
// uniform block. Returns whether the exposed values changed.
bool apply_cached_attrs(const WalkLayout& walk, CachedVertexAttrs* cached,
                        DrawPlan& plan) {
  if (cached == nullptr)
    return false;
  VertexShaderConstants& c = plan.constants;
  bool changed = false;
  auto expose = [&](float (&dst)[4], const float (&src)[3]) {
    if (std::memcmp(dst, src, sizeof src) != 0) {
      std::memcpy(dst, src, sizeof src);
      changed = true;
    }
  };
  if (!walk.has_normal)
    expose(c.cached_normal, cached->normal);
  if (!walk.has_nbt) {
    expose(c.cached_tangent, cached->tangent);
    expose(c.cached_binormal, cached->binormal);
  }
  if (plan.vertex_count > 0u) {
    const float* last =
        plan.vertices.data() +
        static_cast<std::size_t>(plan.vertex_count - 1u) * kVertexFloats;
    if (walk.has_normal)
      for (std::uint32_t k = 0; k < 3u; ++k)
        cached->normal[k] = last[kVertexNormalOffset / 4u + k];
    if (walk.has_nbt) {
      for (std::uint32_t k = 0; k < 3u; ++k) {
        cached->binormal[k] = last[kVertexBinormalOffset / 4u + k];
        cached->tangent[k] = last[kVertexTangentOffset / 4u + k];
      }
    }
  }
  return changed;
}

} // namespace

bool GxCoreState::build_draw_plan(const ar::ConsumedDraw& draw,
                                  GapCounters& counters,
                                  CachedVertexAttrs* cached,
                                  DrawPlan& plan) const {
  reset_plan_keep_buffers(plan);
  auto skip = [&](const char* reason) {
    plan.ok = false;
    plan.skip_reason = reason;
    ++counters.draws_skipped;
    return false;
  };

  if (draw.cull_all) {
    ++counters.cull_all_draws;
    return skip("cull-all state");
  }
  if (!vcd_lo_valid_ || !vcd_hi_valid_ || draw.vtx_fmt >= 8u ||
      (vat_valid_[draw.vtx_fmt] & 0x7u) != 0x7u) {
    ++counters.missing_vcd;
    return skip("VCD/VAT not yet seen");
  }
  if ((draw.transform_flags &
       ar::kDrawTransformProjectionValid) == 0u) {
    ++counters.vertex_decode_failures;
    return skip("projection never captured");
  }
  if (draw.payload().empty()) {
    ++counters.vertex_decode_failures;
    return skip("draw carried no payload");
  }

  // BP-derived pipeline state.
  const std::uint32_t gen_mode = bp_valid_[0x00] ? bp_regs_[0x00] : 0u;
  const std::uint32_t cull = bits(gen_mode, 2, 14);
  if (cull == static_cast<std::uint32_t>(CullMode::All)) {
    ++counters.cull_all_draws;
    return skip("genMode culls all");
  }
  // Indirect stages are ported on the TEV path (below); count them as ignored
  // only when the draw falls back to the passthrough fragment.
  const std::uint32_t num_ind_stages = bits(gen_mode, 3, 16);
  if (num_ind_stages != 0u && !bp_valid_[0xC0])
    ++counters.indirect_ignored;
  // Alpha test is consumed by the TEV path (below); only count it as ignored
  // when no combiner was captured and we fall back to the passthrough fragment.
  if (!bp_valid_[0xC0] && bp_valid_[0xF3]) {
    const std::uint32_t ac = bp_regs_[0xF3];
    if (bits(ac, 3, 16) != 7u || bits(ac, 3, 19) != 7u)
      ++counters.alpha_compare_ignored;
  }

  // Payload walk from raw VCD/VAT.
  const CachedLayout* layout_ptr =
      cached_layout(vcd_lo_, vcd_hi_, vat_[draw.vtx_fmt]);
  if (layout_ptr == nullptr) {
    ++counters.vertex_decode_failures;
    return skip("VCD/VAT walk underivable");
  }
  const CachedLayout& layout = *layout_ptr;
  const WalkLayout& walk = layout.walk;
  if (walk.vertex_size != draw.vertex_size) {
    // Layout disagreement with the frontend is a correctness bug, not data.
    ++counters.vertex_decode_failures;
    return skip("walk stride != frontend stride");
  }
  // Shader key.
  ShaderKey& key = plan.pipeline.shader;
  const std::uint32_t xf_numtexgens_reg = 0x103Fu - 0x1018u;
  std::uint32_t num_tex_gens = 0;
  if (draw.xf_reg_mask & (1ull << xf_numtexgens_reg))
    num_tex_gens = draw.xf_regs[xf_numtexgens_reg] & 0xFu;
  else
    num_tex_gens = bits(gen_mode, 4, 0);
  if (num_tex_gens > kMaxTexGens) {
    ++counters.unsupported_texgen;
    num_tex_gens = kMaxTexGens;
  }
  key.num_tex_gens = static_cast<std::uint8_t>(num_tex_gens);
  key.has_pos_mtx_idx = walk.has_pos_mtx_idx ? 1u : 0u;
  key.has_tex_mtx_idx = walk.has_tex_mtx_idx ? 1u : 0u;
  key.tex_mtx_idx_mask = walk.tex_mtx_idx_mask;
  key.has_color0 = walk.has_color[0] ? 1u : 0u;
  key.has_color1 = walk.has_color[1] ? 1u : 0u;
  key.uv_mask = static_cast<std::uint8_t>(walk.uv_mask & 0xFu);
  // Vertex-format N/B/T presence (GC packs all three in one NBT attribute, so
  // binormal/tangent presence follows has_nbt). A lit/emboss draw that omits
  // one substitutes the cached fallback from the uniform instead of a
  // per-vertex input (Dolphin I_CACHED_NORMAL, populated below from the last
  // decoded vertex of a draw that DID carry the attribute).
  key.has_vertex_normal = walk.has_normal ? 1u : 0u;
  key.has_vertex_binormal = walk.has_nbt ? 1u : 0u;
  key.has_vertex_tangent = walk.has_nbt ? 1u : 0u;

  // Lighting key (S15). LitChannel bitfields (XFMemory.h): matsource@0,
  // enablelighting@1, lightMask0_3@2, ambsource@6, diffusefunc@7, attnfunc@9,
  // lightMask4_7@11. chan_regs slot = xf_addr - 0x1009: [0]=numColorChans,
  // [1..4]=amb0/amb1/mat0/mat1, [5..8]=color0/color1/alpha0/alpha1 ctrl.
  auto lit_chan = [&](std::uint32_t slot, LightChanKey& ch) {
    if ((draw.chan_reg_mask & (1u << slot)) == 0u)
      return;
    const std::uint32_t v = draw.chan_regs[slot];
    ch.matsource = static_cast<std::uint8_t>(bits(v, 1, 0));
    ch.enablelighting = static_cast<std::uint8_t>(bits(v, 1, 1));
    ch.ambsource = static_cast<std::uint8_t>(bits(v, 1, 6));
    ch.diffusefunc = static_cast<std::uint8_t>(bits(v, 2, 7));
    ch.attnfunc = static_cast<std::uint8_t>(bits(v, 2, 9));
    const std::uint32_t mask = bits(v, 4, 2) | (bits(v, 4, 11) << 4);
    ch.light_mask = ch.enablelighting ? static_cast<std::uint8_t>(mask) : 0u;
  };
  lit_chan(5u, key.litchan[0]);
  lit_chan(6u, key.litchan[1]);
  lit_chan(7u, key.litchan[2]);
  lit_chan(8u, key.litchan[3]);
  // Record which channel-control regs were actually loaded (slots 5..8 map to
  // litchan 0..3). A captured channel selecting MatSource::Register drives the
  // material register; an unconfigured channel stays vertex-color passthrough.
  for (std::uint32_t j = 0; j < 4u; ++j)
    if (draw.chan_reg_mask & (1u << (5u + j)))
      key.chan_captured_mask |= static_cast<std::uint8_t>(1u << j);
  if (draw.chan_reg_mask & 0x1u) {
    std::uint32_t n = bits(draw.chan_regs[0], 2, 0);
    if (n > 2u)
      n = 2u;
    key.num_color_chans = static_cast<std::uint8_t>(n);
  } else {
    // numColorChans reg (XF 0x1009) never captured. GX games always program it;
    // a 0 here is a capture artifact, not "no channels". Assume both channels
    // present so the WGSL numColorChans gate never spuriously blacks a draw whose
    // count we simply did not observe.
    key.num_color_chans = 2u;
  }
  key.lit_valid = (key.litchan[0].enablelighting || key.litchan[1].enablelighting ||
                    key.litchan[2].enablelighting || key.litchan[3].enablelighting)
                      ? 1u
                      : 0u;
  // Only count normals/lighting as ignored when we fall back to passthrough.
  if (walk.has_normal && key.lit_valid == 0u)
    ++counters.normals_ignored;
  if (key.lit_valid == 0u && (draw.chan_reg_mask & (1u << 5)) &&
      (draw.chan_regs[5] & 0x2u) != 0u)
    ++counters.lighting_ignored;

  for (std::uint32_t i = 0; i < num_tex_gens; ++i) {
    const std::uint32_t reg = (0x1040u - 0x1018u) + i;
    TexGenKey& tg = key.tex_gens[i];
    tg.enabled = 1;
    if (draw.xf_reg_mask & (1ull << reg)) {
      const std::uint32_t info = draw.xf_regs[reg];
      // XFMemory.h TexMtxInfo bitfields.
      tg.projection = static_cast<std::uint8_t>(bits(info, 1, 1));
      tg.inputform = static_cast<std::uint8_t>(bits(info, 1, 2));
      tg.texgentype = static_cast<std::uint8_t>(bits(info, 3, 4));
      tg.sourcerow = static_cast<std::uint8_t>(bits(info, 5, 7));
      tg.embosssourceshift = static_cast<std::uint8_t>(bits(info, 3, 12));
      tg.embosslightshift = static_cast<std::uint8_t>(bits(info, 3, 15));
    } else {
      tg.sourcerow =
          static_cast<std::uint8_t>(TexSourceRow::Tex0) +
          static_cast<std::uint8_t>(i);
    }
    // Regular / Color0 / Color1 / Emboss are all generated (item 5). Emboss
    // needs the NBT binormal/tangent vertex inputs; without them in the layout
    // the offset can't be computed, so count that residual case as a gap.
    if (static_cast<TexGenType>(tg.texgentype) == TexGenType::EmbossMap &&
        !walk.has_nbt)
      ++counters.unsupported_texgen;
  }
  const std::uint32_t tex_format = draw.texture.format;
  if (draw.texture.valid &&
      (tex_format == 0x8u || tex_format == 0x9u || tex_format == 0xAu))
    ++counters.tlut_texture;
  key.textured = (draw.texture.valid && draw.texture.resolved &&
                  num_tex_gens > 0u && draw.texture.width > 0u &&
                  draw.texture.height > 0u)
                      ? 1u
                      : 0u;

  // TEV combiner (S14). Combiner reg 0xC0 present => port the integer TEV;
  // otherwise leave tev_valid 0 and the passthrough fragment renders (used by
  // synthetic slices that never write combiner state).
  if (bp_valid_[0xC0]) {
    key.tev_valid = 1;
    if (bp_valid_[0xF5]) {
      const std::uint32_t op = bits(bp_regs_[0xF5], 2, 2);
      const std::uint32_t type = bits(bp_regs_[0xF5], 2, 0);
      if (op == 1u || op == 2u) {
        key.ztex_op = static_cast<std::uint8_t>(op);
        key.ztex_type = static_cast<std::uint8_t>(type > 2u ? 2u : type);
      }
    }
    std::uint32_t stages = bits(gen_mode, 4, 10) + 1u; // numtevstages + 1
    if (stages > kMaxTevStages) {
      counters.tev_stages_over += stages - kMaxTevStages;
      stages = kMaxTevStages;
    }
    key.num_tev_stages = static_cast<std::uint8_t>(stages);
    auto swap_table = [&](std::uint32_t id, std::uint8_t out[4]) {
      const std::uint32_t rg = bp_regs_[0xF6u + 2u * id];
      const std::uint32_t ba = bp_regs_[0xF6u + 2u * id + 1u];
      out[0] = static_cast<std::uint8_t>(bits(rg, 2, 0)); // swap_rb -> red
      out[1] = static_cast<std::uint8_t>(bits(rg, 2, 2)); // swap_ga -> green
      out[2] = static_cast<std::uint8_t>(bits(ba, 2, 0)); // blue
      out[3] = static_cast<std::uint8_t>(bits(ba, 2, 2)); // alpha
    };
    for (std::uint32_t n = 0; n < stages; ++n) {
      TevStageKey& ts = key.tev_stages[n];
      const std::uint32_t cc = bp_regs_[0xC0u + 2u * n]; // ColorCombiner
      const std::uint32_t ac = bp_regs_[0xC1u + 2u * n]; // AlphaCombiner
      ts.cc_d = static_cast<std::uint8_t>(bits(cc, 4, 0));
      ts.cc_c = static_cast<std::uint8_t>(bits(cc, 4, 4));
      ts.cc_b = static_cast<std::uint8_t>(bits(cc, 4, 8));
      ts.cc_a = static_cast<std::uint8_t>(bits(cc, 4, 12));
      ts.cc_bias = static_cast<std::uint8_t>(bits(cc, 2, 16));
      ts.cc_op = static_cast<std::uint8_t>(bits(cc, 1, 18));
      ts.cc_clamp = static_cast<std::uint8_t>(bits(cc, 1, 19));
      ts.cc_scale = static_cast<std::uint8_t>(bits(cc, 2, 20));
      ts.cc_dest = static_cast<std::uint8_t>(bits(cc, 2, 22));
      ts.ac_a = static_cast<std::uint8_t>(bits(ac, 3, 13));
      ts.ac_b = static_cast<std::uint8_t>(bits(ac, 3, 10));
      ts.ac_c = static_cast<std::uint8_t>(bits(ac, 3, 7));
      ts.ac_d = static_cast<std::uint8_t>(bits(ac, 3, 4));
      ts.ac_bias = static_cast<std::uint8_t>(bits(ac, 2, 16));
      ts.ac_op = static_cast<std::uint8_t>(bits(ac, 1, 18));
      ts.ac_clamp = static_cast<std::uint8_t>(bits(ac, 1, 19));
      ts.ac_scale = static_cast<std::uint8_t>(bits(ac, 2, 20));
      ts.ac_dest = static_cast<std::uint8_t>(bits(ac, 2, 22));
      // TwoTevStageOrders (BP 0x28 + n/2), even/odd halves.
      const std::uint32_t ord = bp_regs_[0x28u + n / 2u];
      const bool odd = (n & 1u) != 0u;
      ts.tevorders_texmap =
          static_cast<std::uint8_t>(odd ? bits(ord, 3, 12) : bits(ord, 3, 0));
      ts.tevorders_texcoord =
          static_cast<std::uint8_t>(odd ? bits(ord, 3, 15) : bits(ord, 3, 3));
      ts.tevorders_enable =
          static_cast<std::uint8_t>(odd ? bits(ord, 1, 18) : bits(ord, 1, 6));
      ts.tevorders_colorchan =
          static_cast<std::uint8_t>(odd ? bits(ord, 3, 19) : bits(ord, 3, 7));
      if (ts.tevorders_enable != 0u && ts.tevorders_texmap != 0u)
        ++counters.tev_multi_texmap;
      // Konst selectors (AllTevKSels ksel[n/2]).
      const std::uint32_t ksel = bp_regs_[0xF6u + n / 2u];
      ts.ksel_kc =
          static_cast<std::uint8_t>(odd ? bits(ksel, 5, 14) : bits(ksel, 5, 4));
      ts.ksel_ka =
          static_cast<std::uint8_t>(odd ? bits(ksel, 5, 19) : bits(ksel, 5, 9));
      swap_table(bits(ac, 2, 0), ts.ras_swap); // rswap
      swap_table(bits(ac, 2, 2), ts.tex_swap); // tswap
      // Indirect op (IND_CMD BP 0x10+n, BPMemory.h TevStageIndirect).
      // GXCORE_DEBUG_IND_OFF ignores it (A/B against the pre-indirect path).
      static const bool s_ind_off = std::getenv("GXCORE_DEBUG_IND_OFF") != nullptr;
      if (bp_valid_[0x10u + n] && !s_ind_off) {
        const std::uint32_t ind = bp_regs_[0x10u + n];
        ts.ind_bt = static_cast<std::uint8_t>(bits(ind, 2, 0));
        ts.ind_fmt = static_cast<std::uint8_t>(bits(ind, 2, 2));
        ts.ind_bias = static_cast<std::uint8_t>(bits(ind, 3, 4));
        ts.ind_bs = static_cast<std::uint8_t>(bits(ind, 2, 7));
        ts.ind_mtx_index = static_cast<std::uint8_t>(bits(ind, 2, 9));
        ts.ind_mtx_id = static_cast<std::uint8_t>(bits(ind, 2, 11));
        ts.ind_sw = static_cast<std::uint8_t>(bits(ind, 3, 13));
        ts.ind_tw = static_cast<std::uint8_t>(bits(ind, 3, 16));
        ts.ind_addprev = static_cast<std::uint8_t>(bits(ind, 1, 20));
      }
    }
    // Indirect stages: count (genMode) and per-stage texmap/texcoord
    // (RAS1_IREF BP 0x27, 6 bits per stage: texmap bits 0-2, texcoord 3-5).
    if (key_uses_indirect(key)) {
      key.num_ind_stages =
          static_cast<std::uint8_t>(num_ind_stages > 4u ? 4u : num_ind_stages);
      const std::uint32_t iref = bp_valid_[0x27] ? bp_regs_[0x27] : 0u;
      for (std::uint32_t i = 0; i < 4u; ++i) {
        if (i >= key.num_ind_stages)
          continue;
        key.ind_texmap[i] = static_cast<std::uint8_t>(bits(iref, 3, 6 * i));
        key.ind_texcoord[i] =
            static_cast<std::uint8_t>(bits(iref, 3, 6 * i + 3));
      }
    }
    if (bp_valid_[0xF3]) { // AlphaTest (BP 0xF3)
      const std::uint32_t at = bp_regs_[0xF3];
      key.alpha_comp0 = static_cast<std::uint8_t>(bits(at, 3, 16));
      key.alpha_comp1 = static_cast<std::uint8_t>(bits(at, 3, 19));
      key.alpha_logic = static_cast<std::uint8_t>(bits(at, 2, 22));
      static const bool s_no_atest = std::getenv("GXCORE_DEBUG_NO_ALPHATEST") != nullptr;
      if (s_no_atest) {
        key.alpha_comp0 = 7u;
        key.alpha_comp1 = 7u;
      }
    }
  }

  PipelineKey& pipe = plan.pipeline;
  pipe.cull_mode = static_cast<std::uint8_t>(cull);
  const std::uint32_t zmode = bp_valid_[0x40] ? bp_regs_[0x40] : 0x17u;
  pipe.depth_test = static_cast<std::uint8_t>(bits(zmode, 1, 0));
  pipe.depth_func = static_cast<std::uint8_t>(bits(zmode, 3, 1));
  pipe.depth_update = static_cast<std::uint8_t>(bits(zmode, 1, 4));
  const std::uint32_t cmode0 = bp_valid_[0x41] ? bp_regs_[0x41] : 0u;
  pipe.blend_enable = static_cast<std::uint8_t>(bits(cmode0, 1, 0));
  pipe.blend_subtract = static_cast<std::uint8_t>(bits(cmode0, 1, 11));
  pipe.dst_factor = static_cast<std::uint8_t>(bits(cmode0, 3, 5));
  pipe.src_factor = static_cast<std::uint8_t>(bits(cmode0, 3, 8));
  pipe.color_update = static_cast<std::uint8_t>(bits(cmode0, 1, 3));
  pipe.alpha_update = static_cast<std::uint8_t>(bits(cmode0, 1, 4));
  if (bits(cmode0, 1, 1) != 0u)
    ++counters.logic_op_ignored;

  // EFB pixel format (BP 0x43 PEControl bits 0-2, 1 = RGBA6_Z24). Only RGBA6
  // has an alpha plane: otherwise alpha writes are off and DstAlpha blend
  // factors read 1 (Dolphin BlendingState::Generate target_has_alpha,
  // RemoveDstAlphaUsage). Untouched when the trace never wrote the register.
  const bool target_has_alpha =
      !bp_valid_[0x43] || bits(bp_regs_[0x43], 3, 0) == 1u;
  if (!target_has_alpha) {
    pipe.alpha_update = 0;
    auto remove_dst_alpha = [](std::uint8_t& f) {
      if (f == 6u) // DstAlpha -> One
        f = 1u;
      else if (f == 7u) // InvDstAlpha -> Zero
        f = 0u;
    };
    remove_dst_alpha(pipe.src_factor);
    remove_dst_alpha(pipe.dst_factor);
  }

  // Destination alpha (BP 0x42 ConstantAlpha: alpha bits 0-7, enable bit 8).
  // Dolphin (PixelShaderGen WriteColor, RenderState BlendingState::Generate):
  // with an RGBA6 EFB and alpha update on, the EFB stores the constant alpha
  // while the alpha test and color blend keep using the TEV alpha (dual-source
  // ocol1), and the alpha blend factors become One/Zero. SMG2 builds its shadow
  // masks and the sky's EFB-alpha copy with it.
  if (bp_valid_[0x42] && bits(bp_regs_[0x42], 1, 8) != 0u &&
      pipe.alpha_update != 0u) {
    const std::uint8_t value =
        static_cast<std::uint8_t>(bits(bp_regs_[0x42], 8, 0));
    // SrcBlendFactor/DstBlendFactor SrcAlpha=4, InvSrcAlpha=5 (subtract mode
    // is ONE/ONE and never reads the source alpha).
    auto is_src_alpha = [](std::uint32_t f) { return f == 4u || f == 5u; };
    const bool color_reads_src_alpha =
        pipe.blend_enable != 0u && pipe.blend_subtract == 0u &&
        pipe.color_update != 0u &&
        (is_src_alpha(pipe.src_factor) || is_src_alpha(pipe.dst_factor));
    pipe.alpha_blend = static_cast<std::uint8_t>(AlphaBlend::Replace);
    if (!color_reads_src_alpha) {
      // The fragment can carry the constant itself.
      key.dst_alpha = 1u;
      key.dst_alpha_value = value;
    } else if (value == 0u) {
      // The color blend needs the TEV alpha in the output; a constant 0 is
      // still exact through Zero/Zero alpha factors.
      pipe.alpha_blend = static_cast<std::uint8_t>(AlphaBlend::Zero);
    } else {
      // Constant out of the first output, TEV alpha for the color blend out of
      // a second dual-source output.
      key.dst_alpha = 2u;
      key.dst_alpha_value = value;
      ++counters.dst_alpha_dual_source;
    }
  }

  if (const char* reason = decode_geometry(draw, layout, plan)) {
    ++counters.vertex_decode_failures;
    return skip(reason);
  }

  // Uniforms.
  VertexShaderConstants& c = plan.constants;
  // XF matrix memory as rows of 4: rows 0-29 are the position matrices and
  // rows 30-62 the texture matrices, both captured as 3 rows of 4 per matrix,
  // so the whole range copies as two blocks (row 63 stays zero).
  static_assert(DOL_GX_RECOMP_POSITION_MATRIX_COUNT * 3u == 30u &&
                DOL_GX_RECOMP_POSITION_MATRIX_WORDS == 12u &&
                DOL_GX_RECOMP_TEX_MATRIX_COUNT * 3u == 33u &&
                DOL_GX_RECOMP_TEX_MATRIX_WORDS == 12u);
  std::memcpy(c.transformmatrices[0], draw.position_matrices,
              sizeof draw.position_matrices);
  std::memcpy(c.transformmatrices[30], draw.tex_matrices,
              sizeof draw.tex_matrices);
  // One matrix-memory row (zeros past row 62), from the block above.
  auto matrix_row = [&](std::uint32_t row, float out[4]) {
    if (row < 63u)
      std::memcpy(out, c.transformmatrices[row], sizeof(float) * 4u);
    else
      out[0] = out[1] = out[2] = out[3] = 0.f;
  };
  const std::uint32_t pn_row = draw.current_pn_matrix * 3u;
  for (std::uint32_t k = 0; k < 3u; ++k)
    matrix_row(pn_row + k, c.posnormalmatrix[k]);
  // Normal matrix (XF 0x400): matrix M = current_pn_matrix, 3 rows of
  // 3 (Dolphin VertexShaderManager normalMatrices[3*(PosNormalMtxIdx&31)] == our
  // per-matrix [M] slot). Fall back to the position rows when it was never
  // captured (keeps the A1 behavior for uncaptured draws).
  {
    const std::uint32_t m = draw.current_pn_matrix;
    const bool nm_valid =
        m < DOL_GX_RECOMP_NORMAL_MATRIX_COUNT &&
        draw.normal_matrix_word_mask[m] ==
            ((1u << DOL_GX_RECOMP_NORMAL_MATRIX_WORDS) - 1u);
    for (std::uint32_t k = 0; k < 3u; ++k) {
      if (nm_valid) {
        c.posnormalmatrix[3u + k][0] = draw.normal_matrices[m][3u * k + 0u];
        c.posnormalmatrix[3u + k][1] = draw.normal_matrices[m][3u * k + 1u];
        c.posnormalmatrix[3u + k][2] = draw.normal_matrices[m][3u * k + 2u];
        c.posnormalmatrix[3u + k][3] = 0.f;
      } else {
        matrix_row(pn_row + k, c.posnormalmatrix[3u + k]);
      }
    }
  }

  // Per-vertex normal matrices (Dolphin I_NORMALMATRICES): only a lit draw
  // with per-vertex PNMTXIDX reads them. Matrix m (9 words) is rows 3m..3m+2;
  // an incompletely captured matrix falls back to its position rows, like the
  // current-matrix path above.
  if (uses_normal_matrices(key)) {
    for (std::uint32_t row = 0; row < 32u; ++row) {
      const std::uint32_t m = row / 3u, k = row % 3u;
      if (m < DOL_GX_RECOMP_NORMAL_MATRIX_COUNT &&
          draw.normal_matrix_word_mask[m] ==
              ((1u << DOL_GX_RECOMP_NORMAL_MATRIX_WORDS) - 1u)) {
        for (std::uint32_t col = 0; col < 3u; ++col)
          c.normalmatrices[row][col] = draw.normal_matrices[m][3u * k + col];
      } else {
        matrix_row(row, c.normalmatrices[row]);
        c.normalmatrices[row][3] = 0.f;
      }
    }
  }

  // Lighting uniforms (S15): 8 XF lights + 4 material/ambient registers. Light
  // words (gx_recomp.h): [3]=RGBA8 color, [4..6]=cosatt, [7..9]=distatt,
  // [10..12]=pos, [13..15]=dir (f32 bit patterns). Lights are read only when a
  // light is enabled (lit_valid); the material registers are read by any channel
  // taking the full path (register material/ambient or lighting). Both are left
  // zero otherwise — the WGSL for such a draw never references them.
  auto unpack_rgba8 = [](std::uint32_t col, std::int32_t out[4]) {
    out[0] = static_cast<std::int32_t>((col >> 24) & 0xFFu);
    out[1] = static_cast<std::int32_t>((col >> 16) & 0xFFu);
    out[2] = static_cast<std::int32_t>((col >> 8) & 0xFFu);
    out[3] = static_cast<std::int32_t>(col & 0xFFu);
  };
  if (key.lit_valid) {
    auto f32_of = [](std::uint32_t raw) {
      float f;
      std::memcpy(&f, &raw, sizeof f);
      return f;
    };
    for (std::uint32_t i = 0; i < 8u; ++i) {
      const std::uint32_t* w = draw.light_words[i];
      unpack_rgba8(w[3], c.lights[i].color);
      for (std::uint32_t k = 0; k < 3u; ++k) {
        c.lights[i].cosatt[k] = f32_of(w[4 + k]);
        c.lights[i].distatt[k] = f32_of(w[7 + k]);
        c.lights[i].pos[k] = f32_of(w[10 + k]);
        c.lights[i].dir[k] = f32_of(w[13 + k]);
      }
    }
  }
  if (channel_lit_path(key, 0u) || channel_lit_path(key, 1u)) {
    // I_MATERIALS: [0]=amb0(0x100A), [1]=amb1(0x100B), [2]=mat0(0x100C),
    // [3]=mat1(0x100D) — chan_regs slots 1..4.
    const std::uint32_t mat_slot[4] = {1u, 2u, 3u, 4u};
    for (std::uint32_t m = 0; m < 4u; ++m) {
      const std::uint32_t col = (draw.chan_reg_mask & (1u << mat_slot[m]))
                                    ? draw.chan_regs[mat_slot[m]]
                                    : 0u;
      unpack_rgba8(col, c.materials[m]);
    }
  }
  // Projection (GC 6-param form; Dolphin VertexShaderManager layout).
  const float* pr = draw.projection;
  if (draw.projection_type == 1u) { // orthographic
    c.projection[0][0] = pr[0];
    c.projection[0][3] = pr[1];
    c.projection[1][1] = pr[2];
    c.projection[1][3] = pr[3];
    c.projection[2][2] = pr[4];
    c.projection[2][3] = pr[5];
    c.projection[3][3] = 1.f;
  } else { // perspective
    c.projection[0][0] = pr[0];
    c.projection[0][2] = pr[1];
    c.projection[1][1] = pr[2];
    c.projection[1][2] = pr[3];
    c.projection[2][2] = pr[4];
    c.projection[2][3] = pr[5];
    c.projection[3][2] = -1.f;
  }
  // Per-texgen matrix rows via XF MatrixIndexA/B (CPMemory.h TMatrixIndexA/B).
  const bool mat_idx_a_valid = (draw.xf_reg_mask & 0x1ull) != 0ull;
  const bool mat_idx_b_valid = (draw.xf_reg_mask & 0x2ull) != 0ull;
  const std::uint32_t mat_idx_a = draw.xf_regs[0];
  const std::uint32_t mat_idx_b = draw.xf_regs[1];
  for (std::uint32_t i = 0; i < key.num_tex_gens; ++i) {
    std::uint32_t row = 60u; // GX_IDENTITY row when never configured
    bool row_known = false;
    if (i < 4u && mat_idx_a_valid) {
      row = bits(mat_idx_a, 6, 6 + 6 * i);
      row_known = true;
    } else if (i >= 4u && mat_idx_b_valid) {
      row = bits(mat_idx_b, 6, 6 * (i - 4u));
      row_known = true;
    }
    // A row is resolved when it was captured: a position row needs its matrix
    // valid, a texture row all four of its words.
    auto row_valid = [&](std::uint32_t r) {
      if (r < 30u)
        return (draw.position_matrix_valid_mask & (1u << (r / 3u))) != 0u;
      if (r < 63u) {
        const std::uint32_t rel = r - 30u;
        return ((draw.tex_matrix_word_mask[rel / 3u] >> ((rel % 3u) * 4u)) &
                0xFu) == 0xFu;
      }
      return false;
    };
    float(*rows)[4] = &c.texmatrices[3u * i];
    bool resolved = row_known;
    for (std::uint32_t k = 0; k < 3u; ++k) {
      matrix_row(row + k, rows[k]);
      resolved = row_valid(row + k) && resolved;
    }
    if (!resolved) {
      // Never-written matrix memory: pass raw ST through (identity) and
      // count it loudly instead of collapsing every UV to zero.
      identity_rows(rows);
      ++counters.unresolved_tex_matrix;
    }
  }

  // Debug: GXCORE_DUMP_DRAWS="first,count" prints the decoded first vertex,
  // its position matrix and the projection for those draws (0-based order).
  {
    static long long s_dump_first = -1, s_dump_count = 0, s_draw_no = 0;
    static bool s_dump_init = false;
    if (!s_dump_init) {
      s_dump_init = true;
      if (const char* e = std::getenv("GXCORE_DUMP_DRAWS"))
        std::sscanf(e, "%lld,%lld", &s_dump_first, &s_dump_count);
    }
    const long long n = s_draw_no++;
    static long long s_cut = -1;
    static bool s_cut_init = false;
    if (!s_cut_init) {
      s_cut_init = true;
      if (const char* e = std::getenv("GXCORE_DEBUG_CUT"))
        s_cut = std::atoll(e);
    }
    if (s_cut >= 0 && n > s_cut)
      return skip("debug cut");
    // GXCORE_DEBUG_SKIP=a[,b]: drop the draws with these global indices.
    static const long long s_skip_a = std::getenv("GXCORE_DEBUG_SKIP") ? std::atoll(std::getenv("GXCORE_DEBUG_SKIP")) : -1;
    static const long long s_skip_b = [] {
      const char* e = std::getenv("GXCORE_DEBUG_SKIP");
      const char* c = e ? std::strchr(e, ',') : nullptr;
      return c ? std::atoll(c + 1) : s_skip_a;
    }();
    if (s_skip_a >= 0 && n >= s_skip_a && n <= s_skip_b)
      return skip("debug skip");
    // GXCORE_DUMP_IND: one line per draw with an indirect op (stage config,
    // IREF, matrices) to locate indirect effects; GXCORE_DEBUG_NO_IND drops them.
    static const bool s_dump_ind = std::getenv("GXCORE_DUMP_IND") != nullptr;
    static const bool s_no_ind = std::getenv("GXCORE_DEBUG_NO_IND") != nullptr;
    if (key_uses_indirect(key)) {
      if (s_dump_ind) {
        std::fprintf(stderr, "[gxind] n=%lld stages=%u ind=%u iref=%06x texgens=%u tex=%u used=%x mtx0=%06x,%06x,%06x ss=%06x,%06x",
                     n, key.num_tev_stages, key.num_ind_stages, bp_regs_[0x27], key.num_tex_gens,
                     key.textured, used_texmap_mask(key), bp_regs_[0x06], bp_regs_[0x07], bp_regs_[0x08],
                     bp_regs_[0x25], bp_regs_[0x26]);
        for (std::uint32_t k = 0; k < key.num_tev_stages; ++k)
          std::fprintf(stderr, " s%u[cmd=%06x map=%u tc=%u en=%u cc=%06x ac=%06x]", k, bp_regs_[0x10u + k],
                       key.tev_stages[k].tevorders_texmap, key.tev_stages[k].tevorders_texcoord,
                       key.tev_stages[k].tevorders_enable, bp_regs_[0xC0u + 2u * k], bp_regs_[0xC1u + 2u * k]);
        std::fprintf(stderr, "\n");
      }
      if (s_no_ind)
        return skip("debug no indirect");
    }
    if (s_dump_first >= 0 && n >= s_dump_first && n < s_dump_first + s_dump_count &&
        plan.vertex_count > 0) {
      const float* v0 = plan.vertices.data();
      std::uint32_t row;
      std::memcpy(&row, v0 + 3, sizeof row);
      std::fprintf(stderr,
                   "[gxdraw] n=%lld verts=%u pn=%u row=%u pos=%g,%g,%g proj%u=%g,%g,%g,%g,%g,%g\n",
                   n, plan.vertex_count, draw.current_pn_matrix, row, v0[0], v0[1], v0[2],
                   draw.projection_type, draw.projection[0], draw.projection[1], draw.projection[2],
                   draw.projection[3], draw.projection[4], draw.projection[5]);
      if (row < 61u)
        for (std::uint32_t k = 0; k < 3u; ++k)
          std::fprintf(stderr, "[gxdraw]   m%u=%g,%g,%g,%g valid=%d\n", k, c.transformmatrices[row + k][0],
                       c.transformmatrices[row + k][1], c.transformmatrices[row + k][2],
                       c.transformmatrices[row + k][3],
                       row < 30u ? int((draw.position_matrix_valid_mask >> (row / 3u)) & 1u) : -1);
      std::fprintf(stderr,
                   "[gxdraw]   pipe cull=%u zt=%u zf=%u zu=%u blend=%u sub=%u sf=%u df=%u cu=%u au=%u "
                   "tev=%u/%u acmp=%u,%u,%u tex=%u lit=%u chans=%u texgens=%u\n",
                   plan.pipeline.cull_mode, plan.pipeline.depth_test, plan.pipeline.depth_func,
                   plan.pipeline.depth_update, plan.pipeline.blend_enable, plan.pipeline.blend_subtract,
                   plan.pipeline.src_factor, plan.pipeline.dst_factor, plan.pipeline.color_update,
                   plan.pipeline.alpha_update, key.tev_valid, key.num_tev_stages, key.alpha_comp0,
                   key.alpha_comp1, key.alpha_logic, key.textured, key.lit_valid, key.num_color_chans,
                   key.num_tex_gens);
      std::fprintf(stderr, "[gxdraw]   bp40=%06x f4=%06x(%d) f5=%06x(%d) 43=%06x tex=%08x fmt=%u %ux%u\n",
                   bp_regs_[0x40], bp_regs_[0xF4], int(bp_valid_[0xF4]), bp_regs_[0xF5], int(bp_valid_[0xF5]),
                   bp_regs_[0x43], draw.texture.address, draw.texture.format, draw.texture.width,
                   draw.texture.height);
      for (std::uint32_t k = 0; k < key.num_tev_stages; ++k)
        std::fprintf(stderr, "[gxdraw]   s%u[cmd=%06x map=%u tc=%u en=%u cc=%06x ac=%06x ks=%06x]\n", k, bp_regs_[0x10u + k],
                     key.tev_stages[k].tevorders_texmap, key.tev_stages[k].tevorders_texcoord,
                     key.tev_stages[k].tevorders_enable, bp_regs_[0xC0u + 2u * k], bp_regs_[0xC1u + 2u * k],
                     bp_regs_[0xF6u + k / 2u]);
      for (std::uint32_t t = 0; t < 8u; ++t)
        if (used_texmap_mask(key) & (1u << t)) {
          const ar::ConsumedTexture& tx = draw.textures[t];
          std::fprintf(stderr, "[gxdraw]   texmap%u addr=%08x fmt=%u %ux%u valid=%d resolved=%d tlut=%d mode0=%06x mode1=%06x\n", t,
                       tx.address, tx.format, tx.width, tx.height, int(tx.valid), int(tx.resolved), int(tx.has_tlut),
                       bp_regs_[(t < 4u ? 0x80u + t : 0xA0u + t - 4u)], bp_regs_[(t < 4u ? 0x84u + t : 0xA4u + t - 4u)]);
        }
      for (std::uint32_t g = 0; g < key.num_tex_gens && g < 8u; ++g)
        std::fprintf(stderr, "[gxdraw]   texgen%u type=%u row=%u form=%u proj=%u mtxidx=%u\n", g, key.tex_gens[g].texgentype,
                     key.tex_gens[g].sourcerow, key.tex_gens[g].inputform, key.tex_gens[g].projection,
                     (key.tex_mtx_idx_mask >> g) & 1u);
      std::fprintf(stderr, "[gxdraw]   atest f3=%06x(%d) c0=%u c1=%u logic=%u refs=%d,%d\n", bp_regs_[0xF3], int(bp_valid_[0xF3]),
                   key.alpha_comp0, key.alpha_comp1, key.alpha_logic, int(bp_regs_[0xF3] & 0xFFu),
                   int((bp_regs_[0xF3] >> 8u) & 0xFFu));
      std::fprintf(stderr, "[gxdraw]   used_texmaps=%x texgens=%u konst/c: c0=%06x,%06x c1=%06x,%06x c2=%06x,%06x c3=%06x,%06x\n",
                   used_texmap_mask(key), key.num_tex_gens, bp_regs_[0xE0], bp_regs_[0xE1], bp_regs_[0xE2], bp_regs_[0xE3],
                   bp_regs_[0xE4], bp_regs_[0xE5], bp_regs_[0xE6], bp_regs_[0xE7]);
      std::fprintf(stderr, "[gxdraw]   vp=%g,%g,%g,%g,%g,%g\n", draw.viewport[0], draw.viewport[1],
                   draw.viewport[2], draw.viewport[3], draw.viewport[4], draw.viewport[5]);
      std::fprintf(stderr, "[gxdraw]   scissor 20=%06x(%d) 21=%06x(%d) 59=%06x(%d)\n", bp_regs_[0x20],
                   int(bp_valid_[0x20]), bp_regs_[0x21], int(bp_valid_[0x21]), bp_regs_[0x59], int(bp_valid_[0x59]));
    }
  }
  // Viewport + texture.
  if ((draw.transform_flags & ar::kDrawTransformViewportValid) != 0u) {
    plan.viewport_valid = true;
    std::memcpy(plan.viewport, draw.viewport, sizeof plan.viewport);
  }
  // Scissor (BP 0x20 top-left, 0x21 bottom-right, 0x59 offset). Both corners
  // carry GX's +342 bias, the offset's bias cancels it only when the game set
  // the offset too; Dolphin (BPFunctions ComputeScissorRects) evaluates the
  // registers literally and wraps the offset by 1024 EFB pixels.
  // The scissor search below is a pure function of the three registers, the
  // 0x59 validity and the viewport extent, which repeat across most draws:
  // reuse the previous result when they match.
  struct ScissorMemo {
    bool used = false;
    bool off_valid = false;
    std::uint32_t tl = 0, br = 0, off = 0;
    float vp[4]{};
    std::int32_t scissor[4]{};
    std::int32_t offset[2]{};
    bool empty = false;
  };
  static thread_local ScissorMemo s_scissor;
  const float scissor_vp[4] = {draw.viewport[0], draw.viewport[1],
                               draw.viewport[3], draw.viewport[4]};
  if (bp_valid_[0x20] && bp_valid_[0x21] && s_scissor.used &&
      s_scissor.tl == bp_regs_[0x20] && s_scissor.br == bp_regs_[0x21] &&
      s_scissor.off == bp_regs_[0x59] && s_scissor.off_valid == bp_valid_[0x59] &&
      std::memcmp(s_scissor.vp, scissor_vp, sizeof scissor_vp) == 0) {
    plan.scissor_valid = true;
    std::memcpy(plan.scissor, s_scissor.scissor, sizeof plan.scissor);
    std::memcpy(plan.scissor_offset, s_scissor.offset, sizeof plan.scissor_offset);
    plan.scissor_empty = s_scissor.empty;
  } else if (bp_valid_[0x20] && bp_valid_[0x21]) {
    const std::uint32_t tl = bp_regs_[0x20], br = bp_regs_[0x21], off = bp_regs_[0x59];
    const int left = static_cast<int>((tl >> 12u) & 0xFFFu), top = static_cast<int>(tl & 0xFFFu);
    const int right = static_cast<int>((br >> 12u) & 0xFFFu), bottom = static_cast<int>(br & 0xFFFu);
    const int x_off = static_cast<int>(off & 0x3FFu) << 1;
    const int y_off = static_cast<int>((off >> 10u) & 0x3FFu) << 1;
    struct Range { int off, start, end; };
    struct Ranges {
      Range r[9];
      int n = 0;
      const Range* begin() const { return r; }
      const Range* end() const { return r + n; }
    };
    auto ranges = [](int start, int end, int offset, int dim) {
      Ranges out;
      for (int extra = -4096; extra <= 4096; extra += 1024) {
        const int o = offset + extra;
        const int s = std::clamp(start - o, 0, dim);
        const int e = std::clamp(end - o + 1, 0, dim);
        if (s < e)
          out.r[out.n++] = {o, s, e};
      }
      return out;
    };
    plan.scissor_valid = true;
    if (left <= right && top <= bottom) {
      const auto xr = ranges(left, right, x_off, 640), yr = ranges(top, bottom, y_off, 528);
      // Best = largest overlap with the viewport, then largest area.
      const float vx0 = draw.viewport[3] - std::fabs(draw.viewport[0]);
      const float vx1 = draw.viewport[3] + std::fabs(draw.viewport[0]);
      const float vy0 = draw.viewport[4] - std::fabs(draw.viewport[1]);
      const float vy1 = draw.viewport[4] + std::fabs(draw.viewport[1]);
      long best_vp = -1, best_area = -1;
      for (const Range& x : xr)
        for (const Range& y : yr) {
          auto cl = [](int v, float lo, float hi) { return static_cast<int>(std::clamp(static_cast<float>(v), lo, hi)); };
          const long vp = static_cast<long>(cl(x.end + x.off, vx0, vx1) - cl(x.start + x.off, vx0, vx1)) *
                          (cl(y.end + y.off, vy0, vy1) - cl(y.start + y.off, vy0, vy1));
          const long area = static_cast<long>(x.end - x.start) * (y.end - y.start);
          if (vp > best_vp || (vp == best_vp && area >= best_area)) {
            best_vp = vp;
            best_area = area;
            plan.scissor[0] = x.start;
            plan.scissor[1] = y.start;
            plan.scissor[2] = x.end - x.start;
            plan.scissor[3] = y.end - y.start;
            if (bp_valid_[0x59]) {
              plan.scissor_offset[0] = x.off;
              plan.scissor_offset[1] = y.off;
            }
          }
        }
    }
    plan.scissor_empty = plan.scissor[2] <= 0 || plan.scissor[3] <= 0;
    s_scissor.used = true;
    s_scissor.tl = tl;
    s_scissor.br = br;
    s_scissor.off = off;
    s_scissor.off_valid = bp_valid_[0x59];
    std::memcpy(s_scissor.vp, scissor_vp, sizeof scissor_vp);
    std::memcpy(s_scissor.scissor, plan.scissor, sizeof plan.scissor);
    std::memcpy(s_scissor.offset, plan.scissor_offset, sizeof plan.scissor_offset);
    s_scissor.empty = plan.scissor_empty;
  } else if (bp_valid_[0x59]) {
    const std::uint32_t off = bp_regs_[0x59];
    plan.scissor_offset[0] = static_cast<int>(off & 0x3FFu) << 1;
    plan.scissor_offset[1] = static_cast<int>((off >> 10u) & 0x3FFu) << 1;
  }
  if (key.textured != 0u) {
    // TX_SETMODE0 lives at BP 0x80-0x83 (texmaps 0-3) and 0xA0-0xA3 (4-7);
    // TX_SETMODE1 (min/max LOD) at 0x84-0x87 and 0xA4-0xA7.
    auto mode0_reg = [](std::uint32_t t) -> std::uint32_t {
      return t < 4u ? 0x80u + t : 0xA0u + (t - 4u);
    };
    auto mode1_reg = [](std::uint32_t t) -> std::uint32_t {
      return t < 4u ? 0x84u + t : 0xA4u + (t - 4u);
    };
    // The single-texmap path samples the one texmap the TEV uses: take that
    // slot's bound texture, not merely the most recently loaded one.
    const std::uint32_t used_single = used_texmap_mask(key);
    std::uint32_t single_slot = draw.texture.slot;
    if (texmap_popcount(used_single) == 1u) {
      for (std::uint32_t t = 0; t < 8u; ++t)
        if (used_single & (1u << t))
          single_slot = t;
    }
    const ar::ConsumedTexture& single =
        single_slot < ar::ConsumedDraw::kMaxTexmaps && draw.textures[single_slot].valid
            ? draw.textures[single_slot]
            : draw.texture;
    plan.has_texture = true;
    plan.tex_address = single.address;
    plan.tex_size = single.size;
    plan.tex_format = single.format;
    plan.tex_width = single.width;
    plan.tex_height = single.height;
    plan.tex_data = single.host_data;
    plan.tex_available = single.host_available;
    if (single_slot < 8u && bp_valid_[mode0_reg(single_slot)]) {
      plan.tex_mode0_valid = true;
      plan.tex_mode0 = bp_regs_[mode0_reg(single_slot)];
    }
    if (single_slot < 8u && bp_valid_[mode1_reg(single_slot)]) {
      plan.tex_mode1_valid = true;
      plan.tex_mode1 = bp_regs_[mode1_reg(single_slot)];
    }
    // Carry the resolved TLUT palette for CI-format textures (A3 decode
    // consumer). Frontend leaves has_tlut false for non-CI/unresolved.
    plan.has_tlut = single.has_tlut;
    plan.tlut_address = single.tlut_address;
    plan.tlut_format = single.tlut_format;
    plan.tlut_entries = single.tlut_entries;
    plan.tlut_data = single.tlut_host_data;
    plan.tlut_available = single.tlut_host_available;
    // Multi-texmap (63/Mfin): when a TEV combines >1 texmap (THP YUV Y/U/V) the
    // single flat texture above is not enough. Populate the per-texmap set from
    // the per-slot bound textures. texmap_mask stays 0 for <=1 distinct texmap
    // so single-texmap draws keep the flat fast path byte-for-byte.
    const std::uint32_t used = used_texmap_mask(key);
    if (texmap_popcount(used) > 1u) {
      plan.texmap_mask = used;
      for (std::uint32_t t = 0; t < 8u; ++t) {
        if ((used & (1u << t)) == 0u)
          continue;
        const ar::ConsumedTexture& src = draw.textures[t];
        PlanTexture& dst = plan.textures[t];
        dst.valid = src.valid && src.resolved && src.width > 0u &&
                    src.height > 0u;
        dst.address = src.address;
        dst.size = src.size;
        dst.format = src.format;
        dst.width = src.width;
        dst.height = src.height;
        dst.data = src.host_data;
        dst.available = src.host_available;
        dst.has_tlut = src.has_tlut;
        dst.tlut_address = src.tlut_address;
        dst.tlut_format = src.tlut_format;
        dst.tlut_entries = src.tlut_entries;
        dst.tlut_data = src.tlut_host_data;
        if (bp_valid_[mode0_reg(t)]) {
          dst.mode0_valid = true;
          dst.mode0 = bp_regs_[mode0_reg(t)];
        }
        if (bp_valid_[mode1_reg(t)]) {
          dst.mode1_valid = true;
          dst.mode1 = bp_regs_[mode1_reg(t)];
        }
        dst.tlut_available = src.tlut_host_available;
      }
    }
  }

  // Pixel-shader uniforms (S14): TEV color/konst registers + alpha refs.
  for (std::uint32_t r = 0; r < 4u; ++r)
    for (std::uint32_t ch = 0; ch < 4u; ++ch) {
      plan.pixel_constants.colors[r][ch] = tev_color_[r][ch];
      plan.pixel_constants.kcolors[r][ch] = konst_color_[r][ch];
    }
  if (key.ztex_op != 0u && bp_valid_[0xF4])
    plan.pixel_constants.alpha_ref[2] =
        static_cast<std::int32_t>(bits(bp_regs_[0xF4], 24, 0));
  if (bp_valid_[0xF3]) {
    plan.pixel_constants.alpha_ref[0] =
        static_cast<std::int32_t>(bits(bp_regs_[0xF3], 8, 0));
    plan.pixel_constants.alpha_ref[1] =
        static_cast<std::int32_t>(bits(bp_regs_[0xF3], 8, 8));
  }

  // Indirect texturing constants (Dolphin PixelShaderManager SetTexDims,
  // SetTexCoordChanged, SetIndTexScaleChanged, SetIndMatrixChanged).
  if (key_uses_indirect(key)) {
    PixelShaderConstants& pc = plan.pixel_constants;
    for (std::uint32_t t = 0; t < 8u; ++t) {
      const ar::ConsumedTexture& tex =
          draw.textures[t].valid ? draw.textures[t] : draw.texture;
      pc.texdims[t][0] = static_cast<std::int32_t>(tex.width > 0u ? tex.width : 1u);
      pc.texdims[t][1] = static_cast<std::int32_t>(tex.height > 0u ? tex.height : 1u);
    }
    // Texcoord scale (SU_SSIZE/SU_TSIZE, BP 0x30+2i / 0x31+2i, scale_minus_1
    // in bits 0-15). The SDK writes it from the texmap a TEV order pairs with
    // the texcoord; when never captured, take that texmap's size.
    for (std::uint32_t i = 0; i < 8u; ++i) {
      std::uint32_t fallback_map = i;
      for (std::uint32_t n = 0; n < key.num_tev_stages; ++n)
        if (key.tev_stages[n].tevorders_texcoord == i) {
          fallback_map = key.tev_stages[n].tevorders_texmap & 7u;
          break;
        }
      const std::uint32_t ss = 0x30u + 2u * i;
      const std::uint32_t ts = 0x31u + 2u * i;
      pc.texdims[i][2] = bp_valid_[ss]
                             ? static_cast<std::int32_t>(bits(bp_regs_[ss], 16, 0) + 1u)
                             : pc.texdims[fallback_map][0];
      pc.texdims[i][3] = bp_valid_[ts]
                             ? static_cast<std::int32_t>(bits(bp_regs_[ts], 16, 0) + 1u)
                             : pc.texdims[fallback_map][1];
    }
    for (std::uint32_t h = 0; h < 2u; ++h) {
      const std::uint32_t sc = bp_valid_[0x25u + h] ? bp_regs_[0x25u + h] : 0u;
      pc.indtexscale[h][0] = static_cast<std::int32_t>(bits(sc, 4, 0));
      pc.indtexscale[h][1] = static_cast<std::int32_t>(bits(sc, 4, 4));
      pc.indtexscale[h][2] = static_cast<std::int32_t>(bits(sc, 4, 8));
      pc.indtexscale[h][3] = static_cast<std::int32_t>(bits(sc, 4, 12));
    }
    auto s11 = [](std::uint32_t v) {
      return static_cast<std::int32_t>(v << 21) >> 21; // sign-extend 11 bits
    };
    for (std::uint32_t m = 0; m < 3u; ++m) {
      const std::uint32_t a = bp_regs_[0x06u + 3u * m]; // IND_MTXA: ma, mb, s0
      const std::uint32_t b = bp_regs_[0x07u + 3u * m]; // IND_MTXB: mc, md, s1
      const std::uint32_t c3 = bp_regs_[0x08u + 3u * m]; // IND_MTXC: me, mf, s2
      const std::int32_t scale = static_cast<std::int32_t>(
          bits(a, 2, 22) | (bits(b, 2, 22) << 2) | (bits(c3, 1, 22) << 4));
      std::int32_t* r0 = pc.indtexmtx[2u * m];
      std::int32_t* r1 = pc.indtexmtx[2u * m + 1u];
      r0[0] = s11(bits(a, 11, 0));
      r0[1] = s11(bits(b, 11, 0));
      r0[2] = s11(bits(c3, 11, 0));
      r0[3] = 17 - scale;
      r1[0] = s11(bits(a, 11, 11));
      r1[1] = s11(bits(b, 11, 11));
      r1[2] = s11(bits(c3, 11, 11));
      r1[3] = 17 - scale;
    }
  }

  // Fog (S16, Dolphin PixelShaderManager fog constants). The fog uniform lives
  // in PixelShaderConstants, bound only on the TEV path, so fog emits on TEV
  // draws; a fog-enabled non-TEV draw is counted and renders fog-free.
  if (bp_valid_[0xF1]) {
    const std::uint32_t p3 = bp_regs_[0xF1];
    const std::uint32_t fsel = bits(p3, 3, 21);
    if (fsel != 0u) {
      if (key.tev_valid) {
        key.fog_fsel = static_cast<std::uint8_t>(fsel);
        key.fog_proj = static_cast<std::uint8_t>(bits(p3, 1, 20));
        // A (FogParam0 0xEE) and C (FogParam3 0xF1); the inf/inf NaN case
        // (Dolphin FogParams::GetA/GetC) maps to A=0, C=+-inf.
        const std::uint32_t p0 = bp_valid_[0xEE] ? bp_regs_[0xEE] : 0u;
        const bool nan_case =
            bits(p0, 8, 11) == 255u && bits(p3, 8, 11) == 255u;
        const float inf = std::numeric_limits<float>::infinity();
        plan.pixel_constants.fogf[0] = nan_case ? 0.f : fog_param_float(p0);
        plan.pixel_constants.fogf[1] =
            nan_case ? ((bits(p0, 1, 19) == 0u && bits(p3, 1, 19) == 0u) ? -inf
                                                                         : inf)
                     : fog_param_float(p3);
        plan.pixel_constants.fogi[1] = static_cast<std::int32_t>(
            bp_valid_[0xEF] ? (bp_regs_[0xEF] & 0xFFFFFFu) : 1u);
        plan.pixel_constants.fogi[3] = static_cast<std::int32_t>(
            bp_valid_[0xF0] ? (bp_regs_[0xF0] & 0xFFFFFFu) : 1u);
        const std::uint32_t col = bp_valid_[0xF2] ? bp_regs_[0xF2] : 0u;
        plan.pixel_constants.fogcolor[0] = static_cast<std::int32_t>(bits(col, 8, 16));
        plan.pixel_constants.fogcolor[1] = static_cast<std::int32_t>(bits(col, 8, 8));
        plan.pixel_constants.fogcolor[2] = static_cast<std::int32_t>(bits(col, 8, 0));
        // Range adjust (fogRange base 0xE8 + K[0..4] 0xE9..0xED). Center/width
        // need the viewport (Dolphin PixelShaderManager); fall back to Dolphin's
        // disabled default (center 0, width 1) when off or viewport-less.
        const std::uint32_t base = bp_valid_[0xE8] ? bp_regs_[0xE8] : 0u;
        if (bits(base, 1, 10) != 0u && plan.viewport_valid) {
          key.fog_range = 1;
          const float two_wd = 4.f * plan.viewport[0]; // viewport[0] = wd/2
          const int center = static_cast<int>(bits(base, 10, 0)) - 342;
          float ssc = two_wd != 0.f ? static_cast<float>(center) / two_wd : 0.f;
          plan.pixel_constants.fogf[2] = ssc * 2.f - 1.f;
          plan.pixel_constants.fogf[3] = two_wd;
          for (std::uint32_t i = 0, vi = 0; i < 5u; ++i) {
            const std::uint32_t kw =
                bp_valid_[0xE9u + i] ? bp_regs_[0xE9u + i] : 0u;
            // FogRangeKElement HI=bits(0,12) LO=bits(12,12); GetValue*scale(4).
            plan.pixel_constants.fogrange[vi / 4][vi % 4] =
                static_cast<float>(bits(kw, 12, 12)) / 256.f * 4.f; // LO
            ++vi;
            plan.pixel_constants.fogrange[vi / 4][vi % 4] =
                static_cast<float>(bits(kw, 12, 0)) / 256.f * 4.f; // HI
            ++vi;
          }
        } else {
          plan.pixel_constants.fogf[2] = 0.f;
          plan.pixel_constants.fogf[3] = 1.f;
        }
      } else {
        ++counters.fog_ignored;
      }
    }
  }

  apply_cached_attrs(walk, cached, plan);

  plan.ok = true;
  ++counters.draws_planned;
  return true;
}

GxCoreState::Rebuild GxCoreState::rebuild_draw_geometry(
    const ar::ConsumedDraw& draw, CachedVertexAttrs* cached,
    DrawPlan& plan) const {
  if (draw.payload().empty() || draw.vtx_fmt >= 8u)
    return Rebuild::Failed;
  const CachedLayout* layout =
      cached_layout(vcd_lo_, vcd_hi_, vat_[draw.vtx_fmt]);
  if (layout == nullptr || layout->walk.vertex_size != draw.vertex_size ||
      decode_geometry(draw, *layout, plan) != nullptr)
    return Rebuild::Failed;
  return apply_cached_attrs(layout->walk, cached, plan)
             ? Rebuild::ConstantsChanged
             : Rebuild::Same;
}

// --- Sink ---------------------------------------------------------------------

namespace {

// GXCORE_PROF=1: wall time spent in the sink, printed at exit. "build" is
// build_draw_plan, "observer" the plan observer (GPU submission), "sink" all of
// GxCoreSink::submit_packet including both.
struct SinkProfile {
  using Clock = std::chrono::steady_clock;
  bool on = std::getenv("GXCORE_PROF") != nullptr;
  double build_ms = 0, observer_ms = 0, sink_ms = 0;
  unsigned long long draws = 0, packets = 0;
  static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }
  ~SinkProfile() {
    if (on)
      std::fprintf(stderr,
                   "[gxcore-prof] packets=%llu draws=%llu sink=%.1f ms build=%.1f ms "
                   "observer=%.1f ms sink-other=%.1f ms\n",
                   packets, draws, sink_ms, build_ms, observer_ms,
                   sink_ms - build_ms - observer_ms);
  }
};
SinkProfile g_sink_profile;

} // namespace

GxCoreSink::GxCoreSink() {
  consumer_.set_streaming(true);
  // Nothing reads the consumer's assembly statistics here; skip their
  // per-vertex walk.
  consumer_.set_assembly_stats(false);
  consumer_.set_borrow_payload(true);
  consumer_.set_draw_observer(&GxCoreSink::on_consumed_draw, this);
}

namespace {

static_assert(sizeof(GapCounters) % sizeof(unsigned long long) == 0u);

unsigned long long counter_at(const GapCounters& c, std::size_t offset) {
  unsigned long long v;
  std::memcpy(&v, reinterpret_cast<const char*>(&c) + offset, sizeof v);
  return v;
}

// Plan reuse is on unless GXCORE_PLAN_REUSE=0, and off under the debug
// switches that act per build_draw_plan call (they count draws).
bool plan_reuse_enabled() {
  const char* v = std::getenv("GXCORE_PLAN_REUSE");
  if (v != nullptr && v[0] == '0')
    return false;
  for (const char* name : {"GXCORE_DUMP_DRAWS", "GXCORE_DEBUG_CUT",
                           "GXCORE_DEBUG_SKIP", "GXCORE_DUMP_IND",
                           "GXCORE_DEBUG_NO_IND"})
    if (std::getenv(name) != nullptr)
      return false;
  return true;
}

} // namespace

void GxCoreSink::plan_draw(const ar::ConsumedDraw& draw) {
  static const bool s_reuse = plan_reuse_enabled();
  const PlanInputs inputs{
      .state_serial = pending_state_.value_serial(),
      .transform_serial = draw.transform_serial,
      .texture_serial = draw.texture_serial,
      .current_pn_matrix = draw.current_pn_matrix,
      .transform_flags = draw.transform_flags,
      .vtx_fmt = draw.vtx_fmt,
      .vertex_size = draw.vertex_size,
      .cull_all = draw.cull_all ? 1u : 0u,
  };
  // Same register values, transform snapshot, texture binds and per-draw
  // scalars as the last full build: its plan state holds, and only the
  // geometry (and the cached N/B/T it advances) is redone. The counters get
  // what that build added, so they match a build per draw.
  if (s_reuse && plan_reusable_ && inputs == plan_inputs_ &&
      inputs.state_serial != 0u && inputs.transform_serial != 0u &&
      inputs.texture_serial != 0u) {
    const GxCoreState::Rebuild r =
        pending_state_.rebuild_draw_geometry(draw, &cached_attrs_, plan_);
    if (r != GxCoreState::Rebuild::Failed) {
      char* counters = reinterpret_cast<char*>(&counters_);
      for (std::uint32_t i = 0; i < plan_count_n_; ++i) {
        const unsigned long long v =
            counter_at(counters_, plan_count_offset_[i]) + plan_count_delta_[i];
        std::memcpy(counters + plan_count_offset_[i], &v, sizeof v);
      }
      if (r == GxCoreState::Rebuild::ConstantsChanged)
        plan_.state_serial = next_serial();
      return;
    }
  }
  const GapCounters before = counters_;
  pending_state_.build_draw_plan(draw, counters_, &cached_attrs_, plan_);
  plan_.state_serial = next_serial();
  plan_reusable_ = plan_.ok;
  plan_inputs_ = inputs;
  plan_count_n_ = 0;
  for (std::size_t i = 0; i < kGapCounterCount; ++i) {
    const std::size_t offset = i * sizeof(unsigned long long);
    const unsigned long long d =
        counter_at(counters_, offset) - counter_at(before, offset);
    if (d != 0u) {
      plan_count_offset_[plan_count_n_] = static_cast<std::uint16_t>(offset);
      plan_count_delta_[plan_count_n_++] = d;
    }
  }
}

void GxCoreSink::on_consumed_draw(const ar::ConsumedDraw& draw,
                                  unsigned long long, void* user) {
  auto* self = static_cast<GxCoreSink*>(user);
  if (self->plan_observer_ == nullptr)
    return;
  SinkProfile& prof = g_sink_profile;
  if (prof.on) {
    const auto t0 = SinkProfile::Clock::now();
    self->plan_draw(draw);
    const auto t1 = SinkProfile::Clock::now();
    self->plan_observer_(self->plan_, self->plan_observer_user_);
    const auto t2 = SinkProfile::Clock::now();
    prof.build_ms += SinkProfile::ms(t0, t1);
    prof.observer_ms += SinkProfile::ms(t1, t2);
    ++prof.draws;
    return;
  }
  // GXCORE_DEBUG_PLAN_CHECK: every plan (reused or built into the reused
  // plan) must equal a fresh build, with the same counters.
  static const bool s_plan_check =
      std::getenv("GXCORE_DEBUG_PLAN_CHECK") != nullptr;
  if (s_plan_check) {
    GapCounters scratch_counters = self->counters_;
    CachedVertexAttrs scratch_cached = self->cached_attrs_;
    const DrawPlan fresh = self->pending_state_.build_draw_plan(
        draw, scratch_counters, &scratch_cached);
    self->plan_draw(draw);
    static unsigned long long s_checked = 0, s_mismatched = 0;
    ++s_checked;
    const bool same_cached =
        std::memcmp(&scratch_cached, &self->cached_attrs_,
                    sizeof scratch_cached) == 0;
    const bool same_counters =
        std::memcmp(&scratch_counters, &self->counters_,
                    sizeof scratch_counters) == 0;
    if ((fresh.ok != self->plan_.ok ||
         (self->plan_.ok && !plans_equal(fresh, self->plan_)) ||
         !same_cached || !same_counters) &&
        ++s_mismatched <= 10u)
      std::fprintf(stderr,
                   "[gxcore] plan check: draw %llu differs from a fresh build "
                   "(plan %d, cached %d, counters %d)\n",
                   s_checked, int(fresh.ok == self->plan_.ok), int(same_cached),
                   int(same_counters));
    self->plan_observer_(self->plan_, self->plan_observer_user_);
    return;
  }
  self->plan_draw(draw);
  self->plan_observer_(self->plan_, self->plan_observer_user_);
}

bool GxCoreSink::submit_packet(const ar::RenderPacket& packet) {
  if (g_sink_profile.on) {
    const auto t0 = SinkProfile::Clock::now();
    const bool ok = submit_packet_impl(packet);
    g_sink_profile.sink_ms += SinkProfile::ms(t0, SinkProfile::Clock::now());
    ++g_sink_profile.packets;
    return ok;
  }
  return submit_packet_impl(packet);
}

bool GxCoreSink::submit_packet_impl(const ar::RenderPacket& packet) {
  if (packet.kind == ar::RenderPacketKind::State) {
    live_state_.apply(packet.state);
    // A BP 0x52 with no copy observer (headless Mode A) is a stubbed copy;
    // when an observer is registered the copy is performed (counted below on
    // its resolved CopyDestination packet, which carries the real params).
    if (packet.state.kind == ar::RenderStateKind::BpReg &&
        packet.state.index == 0x52u && copy_observer_ == nullptr)
      ++counters_.efb_copy_ignored;
  }
  // EFB copy: the resolved CopyDestination carries the copy params. Flush the
  // pending draw FIRST (its geometry must be in the pass the copy resolves),
  // then perform the copy at its true stream position.
  if (packet.kind == ar::RenderPacketKind::Resource &&
      packet.resource.kind == ar::RenderResourceKind::CopyDestination &&
      copy_observer_ != nullptr) {
    consumer_.flush_assembly();
    const ar::RenderResourcePacket& r = packet.resource;
    // BP 0x4F clear R/A, 0x50 clear B/G, 0x51 clear Z (GXSetCopyClear encoding).
    const std::uint32_t c0 = live_state_.bp(0x4Fu);
    const std::uint32_t c1 = live_state_.bp(0x50u);
    const std::uint32_t cz = live_state_.bp(0x51u);
    // Clear write masks (Dolphin BPStructs ClearScreen): cmode0 bits 3/4,
    // zmode bit 4. Default enabled when the trace never wrote the reg
    // (GXInit leaves color/alpha/z update on).
    const bool cmode0_seen = live_state_.bp_valid(0x41u);
    const bool zmode_seen = live_state_.bp_valid(0x40u);
    const std::uint32_t cmode0 = live_state_.bp(0x41u);
    const std::uint32_t zmode = live_state_.bp(0x40u);
    EfbCopyCommand cmd{
        .dest_address = r.address,
        .byte_size = r.size,
        .format = r.format,
        .src_x = r.copy_src_x,
        .src_y = r.copy_src_y,
        .width = r.width,
        .height = r.height,
        .clear = r.copy_clear != 0u,
        .clear_r = (c0 >> 0u) & 0xFFu,
        .clear_g = (c1 >> 8u) & 0xFFu,
        .clear_b = (c1 >> 0u) & 0xFFu,
        .clear_a = (c0 >> 8u) & 0xFFu,
        .clear_z = cz & 0xFFFFFFu,
        .color_update = !cmode0_seen || ((cmode0 >> 3u) & 1u) != 0u,
        .alpha_update = !cmode0_seen || ((cmode0 >> 4u) & 1u) != 0u,
        .depth_update = !zmode_seen || ((zmode >> 4u) & 1u) != 0u,
        .xfb_stride = (live_state_.bp(0x4Du) & 0x3FFu) << 5u,
        .y_scale = [&] {
          const float raw = static_cast<float>(live_state_.bp(0x4Eu) & 0xFFFFFFu);
          if (raw == 0.0f)
            return 1.0f;
          return ((live_state_.bp(0x52u) >> 10u) & 1u) != 0u ? 256.0f / raw
                                                              : raw / 256.0f;
        }(),
    };
    DolGuestResolvedRange dest{};
    if (r.format != 0xFu && resolver_ != nullptr && r.size != 0u &&
        dol_guest_address_resolver_resolve(
            resolver_, r.address, r.size, DOL_GUEST_ADDRESS_AUTO,
            DOL_GUEST_RESOURCE_COPY_DESTINATION, &dest) &&
        dest.data != nullptr) {
      cmd.dest_data = static_cast<const std::uint8_t*>(dest.data);
      cmd.dest_available = dest.available;
    }
    copy_observer_(cmd, copy_observer_user_);
    if (r.format == 0xFu) {
      ++counters_.efb_display_copies;
    } else {
      ++counters_.efb_copies;
      // The frontend folds PE_CONTROL Z24 into the format's GXTexFmt Z bit.
      if ((r.format & 0x10u) != 0u)
        ++counters_.efb_copy_depth;
    }
  }
  // Forward first: a Draw packet makes the PREVIOUS draw span-complete and
  // fires the observer, which must see the state that was current at that
  // previous draw (pending_state_), not this packet's.
  const bool ok = consumer_.submit_packet(packet);
  if (packet.kind == ar::RenderPacketKind::Draw) {
    live_state_.snapshot_into(pending_state_);
    static const bool s_state_check =
        std::getenv("GXCORE_DEBUG_PLAN_CHECK") != nullptr;
    if (s_state_check && !pending_state_.same_registers(live_state_))
      std::fprintf(stderr, "[gxcore] plan check: state snapshot differs\n");
  }
  return ok;
}

void GxCoreSink::flush_frame() { consumer_.flush_assembly(); }

} // namespace gxruntime::gxcore
