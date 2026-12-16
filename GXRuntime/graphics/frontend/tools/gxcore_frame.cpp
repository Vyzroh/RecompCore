// SPDX-License-Identifier: GPL-3.0-or-later
// Shared gxcore frame helpers (dolgx_replay --core and gxlive.dll); see
// gxcore_frame.hpp.

#include "gxcore_frame.hpp"
#include "dolgx_replay_pixels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

namespace gxruntime::aurora_recomp::gxcore_frame {

namespace gxc = gxruntime::gxcore;

namespace {

constexpr std::uint64_t kFnvBasis = 1469598103934665603ull;
constexpr std::uint64_t kFnvPrime = 1099511628211ull;

} // namespace

std::uint64_t fnv1a(const std::uint8_t* data, std::size_t size) {
  std::uint64_t hash = kFnvBasis;
  for (std::size_t i = 0; i < size; ++i) {
    hash ^= data[i];
    hash *= kFnvPrime;
  }
  return hash;
}

bool guest_memory_resolver(void* user, u32 address, u32 size,
                           DolGuestAddressSpace space,
                           DolGuestResourceKind resource,
                           DolGuestResolvedRange* out) {
  auto* mem = static_cast<GuestMemory*>(user);
  if (out == nullptr || size == 0u)
    return false;
  u32 available = 0;
  std::uint8_t* data =
      mem->at(dol_gx_recomp_guest_to_physical(address), size, &available);
  if (data == nullptr)
    return false;
  *out = {
      .data = data,
      .address = address,
      .size = size,
      .available = available,
      .space = space,
      .resource = resource,
  };
  return true;
}

// The image Dolphin presents is the game's display copy (XFB), not the whole
// EFB target: BP 0x49/0x4A source rect, scaled vertically by BP 0x4E into
// stride/2 x (1 + (height-1) * yscale) pixels (BP 0x4D stride, Dolphin
// BPStructs RenderToXFB). The frame buffer is the logical EFB scaled by
// (width/640, height/480), so crop that rect out of the readback and box-filter
// it to the XFB size; at 640x480 this is an exact copy.
std::vector<std::uint8_t> crop_to_xfb(const std::uint8_t* rgba, u32 width,
                                      u32 height,
                                      const gxruntime::gxcore::EfbCopyCommand& c,
                                      u32& out_w, u32& out_h) {
  out_w = c.xfb_stride != 0u ? c.xfb_stride / 2u : c.width;
  out_h = static_cast<u32>(1.0f + static_cast<float>(c.height - 1u) * c.y_scale);
  std::vector<std::uint8_t> out(static_cast<std::size_t>(out_w) * out_h * 4u);
  const float sx = static_cast<float>(width) / kLogicalEfbWidth;
  const float sy = static_cast<float>(height) / kLogicalEfbHeight;
  const float rx = static_cast<float>(c.src_x) * sx;
  const float ry = static_cast<float>(c.src_y) * sy;
  const float rw = static_cast<float>(c.width) * sx;
  const float rh = static_cast<float>(c.height) * sy;
  // Last fully covered pixel of the copy rect.
  const int last_x = std::max(0, static_cast<int>(std::floor(rx + rw + 1e-3f)) - 1);
  const int last_y = std::max(0, static_cast<int>(std::floor(ry + rh + 1e-3f)) - 1);
  const float step_x = rw / static_cast<float>(out_w);
  const float step_y = rh / static_cast<float>(out_h);
  for (u32 y = 0; y < out_h; ++y) {
    const float y0 = ry + static_cast<float>(y) * step_y;
    const float y1 = y0 + step_y;
    for (u32 x = 0; x < out_w; ++x) {
      const float x0 = rx + static_cast<float>(x) * step_x;
      const float x1 = x0 + step_x;
      float acc[4] = {};
      float wsum = 0.0f;
      const int iy0 = std::max(0, static_cast<int>(std::floor(y0)));
      const int iy1 = std::min(static_cast<int>(height),
                               static_cast<int>(std::ceil(y1)));
      const int ix0 = std::max(0, static_cast<int>(std::floor(x0)));
      const int ix1 = std::min(static_cast<int>(width),
                               static_cast<int>(std::ceil(x1)));
      for (int iy = iy0; iy < iy1; ++iy) {
        const float wy = std::min(y1, static_cast<float>(iy + 1)) -
                         std::max(y0, static_cast<float>(iy));
        // The copy rect ends inside a pixel at fractional render scales (e.g.
        // 456 * 1.6 = 729.6) but the rasteriser never draws that last partial
        // pixel (centre outside the viewport); read the last drawn one instead
        // of the stale clear colour.
        const int sy = std::min(iy, last_y);
        for (int ix = ix0; ix < ix1; ++ix) {
          const float w = wy * (std::min(x1, static_cast<float>(ix + 1)) -
                                std::max(x0, static_cast<float>(ix)));
          const int sx = std::min(ix, last_x);
          const std::uint8_t* p =
              rgba + (static_cast<std::size_t>(sy) * width + sx) * 4u;
          for (int k = 0; k < 4; ++k)
            acc[k] += w * p[k];
          wsum += w;
        }
      }
      std::uint8_t* o = out.data() + (static_cast<std::size_t>(y) * out_w + x) * 4u;
      for (int k = 0; k < 4; ++k)
        o[k] = wsum > 0.0f ? static_cast<std::uint8_t>(acc[k] / wsum + 0.5f) : 0u;
    }
  }
  return out;
}

void xfb_source_rect(const gxc::EfbCopyCommand& c, float out[4]) {
  out[0] = static_cast<float>(c.src_x) / kLogicalEfbWidth;
  out[1] = static_cast<float>(c.src_y) / kLogicalEfbHeight;
  out[2] = static_cast<float>(c.src_x + c.width) / kLogicalEfbWidth;
  out[3] = static_cast<float>(c.src_y + c.height) / kLogicalEfbHeight;
}

void print_gap_counters(const char* tag, const gxc::GapCounters& c) {
  std::fprintf(stderr,
               "%s: gxcore plans=%llu skipped=%llu cull_all=%llu "
               "efb_copies=%llu (depth %llu, display %llu)\n",
               tag, c.draws_planned, c.draws_skipped, c.cull_all_draws,
               c.efb_copies, c.efb_copy_depth, c.efb_display_copies);
  struct {
    const char* name;
    unsigned long long value;
  } gaps[] = {
      {"missing_vcd", c.missing_vcd},
      {"vertex_decode_failures", c.vertex_decode_failures},
      {"unsupported_texgen", c.unsupported_texgen},
      {"per_vertex_tex_mtx", c.per_vertex_tex_mtx},
      {"unresolved_tex_matrix", c.unresolved_tex_matrix},
      {"normals_ignored", c.normals_ignored},
      {"lighting_ignored", c.lighting_ignored},
      {"tlut_texture", c.tlut_texture},
      {"alpha_compare_ignored", c.alpha_compare_ignored},
      {"efb_copy_ignored", c.efb_copy_ignored},
      {"fog_ignored", c.fog_ignored},
      {"indirect_ignored", c.indirect_ignored},
      {"dst_alpha_dual_source", c.dst_alpha_dual_source},
      {"logic_op_ignored", c.logic_op_ignored},
  };
  for (const auto& gap : gaps) {
    if (gap.value != 0)
      std::fprintf(stderr, "%s: gxcore GAP %s=%llu\n", tag, gap.name,
                   gap.value);
  }
}

std::string frontend_error_detail(const RetailGxFrontend& frontend) {
  char buf[160];
  std::snprintf(buf, sizeof buf,
                "%s (opcode=0x%02X offset=%zu detail=%u,%u,%u,%u)",
                frontend.last_error() != nullptr ? frontend.last_error()
                                                 : "unknown",
                static_cast<unsigned>(frontend.last_error_opcode()),
                frontend.last_error_offset(), frontend.last_error_a(),
                frontend.last_error_b(), frontend.last_error_c(),
                frontend.last_error_d());
  return buf;
}

} // namespace gxruntime::aurora_recomp::gxcore_frame

namespace {

// --- Minimal deterministic PNG writer (RGBA8, stored-deflate zlib) -------

std::uint32_t crc32_update(std::uint32_t crc, const std::uint8_t* data,
                           std::size_t size) {
  static std::uint32_t table[256];
  static bool table_ready = false;
  if (!table_ready) {
    for (std::uint32_t n = 0; n < 256u; ++n) {
      std::uint32_t c = n;
      for (int k = 0; k < 8; ++k)
        c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[n] = c;
    }
    table_ready = true;
  }
  crc ^= 0xFFFFFFFFu;
  for (std::size_t i = 0; i < size; ++i)
    crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

void put_be32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  out.push_back(static_cast<std::uint8_t>(value >> 24));
  out.push_back(static_cast<std::uint8_t>(value >> 16));
  out.push_back(static_cast<std::uint8_t>(value >> 8));
  out.push_back(static_cast<std::uint8_t>(value));
}

void put_chunk(std::vector<std::uint8_t>& out, const char type[4],
               const std::vector<std::uint8_t>& payload) {
  put_be32(out, static_cast<std::uint32_t>(payload.size()));
  const std::size_t crc_begin = out.size();
  out.insert(out.end(), type, type + 4);
  out.insert(out.end(), payload.begin(), payload.end());
  const std::uint32_t crc =
      crc32_update(0u, out.data() + crc_begin, out.size() - crc_begin);
  put_be32(out, crc);
}

} // namespace

bool dolgx_replay_write_png(const std::string& path, const std::uint8_t* rgba,
                            std::uint32_t width, std::uint32_t height) {
  // Raw image stream: one filter byte (0 = None) per row.
  std::vector<std::uint8_t> raw;
  raw.reserve((static_cast<std::size_t>(width) * 4u + 1u) * height);
  for (u32 y = 0; y < height; ++y) {
    raw.push_back(0u);
    const std::uint8_t* row = rgba + static_cast<std::size_t>(y) * width * 4u;
    raw.insert(raw.end(), row, row + static_cast<std::size_t>(width) * 4u);
  }
  // zlib stream with stored (uncompressed) deflate blocks.
  std::vector<std::uint8_t> zlib;
  zlib.push_back(0x78u);
  zlib.push_back(0x01u);
  std::size_t offset = 0;
  while (offset < raw.size()) {
    const std::size_t block = std::min<std::size_t>(65535u, raw.size() - offset);
    const bool final_block = offset + block == raw.size();
    zlib.push_back(final_block ? 1u : 0u);
    zlib.push_back(static_cast<std::uint8_t>(block & 0xFFu));
    zlib.push_back(static_cast<std::uint8_t>(block >> 8));
    zlib.push_back(static_cast<std::uint8_t>(~block & 0xFFu));
    zlib.push_back(static_cast<std::uint8_t>(~(block >> 8) & 0xFFu));
    zlib.insert(zlib.end(), raw.begin() + offset, raw.begin() + offset + block);
    offset += block;
  }
  std::uint32_t adler_a = 1u, adler_b = 0u;
  for (const std::uint8_t byte : raw) {
    adler_a = (adler_a + byte) % 65521u;
    adler_b = (adler_b + adler_a) % 65521u;
  }
  put_be32(zlib, (adler_b << 16) | adler_a);

  std::vector<std::uint8_t> png = {0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au,
                                   0x0Au};
  std::vector<std::uint8_t> ihdr;
  put_be32(ihdr, width);
  put_be32(ihdr, height);
  ihdr.push_back(8u);  // bit depth
  ihdr.push_back(6u);  // color type RGBA
  ihdr.push_back(0u);  // compression
  ihdr.push_back(0u);  // filter
  ihdr.push_back(0u);  // interlace
  put_chunk(png, "IHDR", ihdr);
  put_chunk(png, "IDAT", zlib);
  put_chunk(png, "IEND", {});

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out)
    return false;
  out.write(reinterpret_cast<const char*>(png.data()),
            static_cast<std::streamsize>(png.size()));
  return static_cast<bool>(out);
}
