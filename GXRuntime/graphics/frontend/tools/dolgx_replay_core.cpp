// SPDX-License-Identifier: GPL-3.0-or-later
// dolgx_replay --core — Mode B2 gxcore pixel replay.
//
// Same replay shape as --pixels, but the live Aurora gx layer never sees the
// stream: records feed a local RetailGxFrontend whose normalized packets a
// GxCoreSink turns into DrawPlans, submitted through the fork's gxcore_draw
// module onto the Aurora substrate (device/passes/present/EFB readback).
// This is the S12 vertical slice; visual gaps against --pixels or Dolphin
// are the S13-S16 flip inventory, and every stubbed feature reports through
// the gap counters printed at exit.

#include "gxruntime/aurora_recomp/guest_memory.hpp"
#include "dolgx_replay_pixels.hpp"
#include "gxcore_frame.hpp"

#include "gxruntime/aurora_backend.h"
#include "gxruntime/aurora_recomp/retail_gx_frontend.hpp"
#include "gxruntime/aurora_recomp/trace.hpp"
#include "gxruntime/gxcore/gxcore.hpp"

#include "gfx/gxcore_draw.hpp" // fork-internal (aurora lib dir on this target)

#include <aurora/gfx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
// POSIX environment calls used below.
static inline int setenv(const char* name, const char* value, int overwrite) {
  if (!overwrite && std::getenv(name)) return 0;
  return _putenv_s(name, value);
}
static inline int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <thread>
#include <vector>

extern "C" {
void aurora_backend_present(void);
bool aurora_backend_should_quit(void);
void aurora_backend_configure_vi(u32 tv_mode, u16 fb_width, u16 efb_height,
                                 u16 xfb_height, u16 vi_width, u16 vi_height);
}

namespace {

namespace trace = gxruntime::aurora_recomp::trace;
namespace ar = gxruntime::aurora_recomp;
namespace gxc = gxruntime::gxcore;
namespace frame = gxruntime::aurora_recomp::gxcore_frame;

struct CoreContext {
  gxruntime::aurora_recomp::GuestMemory mem;
  unsigned long long submitted = 0;
  unsigned long long submit_rejected = 0;
  // Last display copy (XFB) of the open frame; see frame::crop_to_xfb.
  bool have_xfb = false;
  gxruntime::gxcore::EfbCopyCommand xfb;
  // The frontend's GX state, to pass its texture invalidates on to the renderer.
  const DolGxRecompState* gx = nullptr;
  std::uint32_t invalidates_seen = 0;
};

void plan_observer(const gxc::DrawPlan& plan, void* user) {
  auto* ctx = static_cast<CoreContext*>(user);
  if (!plan.ok)
    return; // skip reasons are tallied in the sink's gap counters
  if (ctx->gx != nullptr &&
      ctx->gx->texture_invalidate_count != ctx->invalidates_seen) {
    ctx->invalidates_seen = ctx->gx->texture_invalidate_count;
    aurora::gfx::gxcore::note_texture_invalidate();
  }
  if (aurora::gfx::gxcore::submit_draw_plan(plan))
    ++ctx->submitted;
  else
    ++ctx->submit_rejected;
}

// EFB copy-to-texture: resolve the current EFB into a texture at the
// copy destination so later binds sample it (the sink flushed the pending draw
// first, so the pass holds the copied geometry).
void copy_observer(const gxc::EfbCopyCommand& cmd, void* user) {
  if (cmd.format == 0xFu) {
    auto* ctx = static_cast<CoreContext*>(user);
    ctx->xfb = cmd;
    ctx->have_xfb = true;
  }
  aurora::gfx::gxcore::copy_efb_to_texture(cmd);
}



} // namespace

int dolgx_replay_core_main(const char* trace_path,
                           const PixelReplayOptions& options) {
  // Same determinism requirements as --pixels: pipelines ready at encode
  // time, and never re-record or shadow-decode inside a replay.
  setenv("AURORA_SYNC_PIPELINES", "1", 0);
  unsetenv("DOL_AURORA_RECOMP_TRACE_OUT");
  unsetenv("DOL_AURORA_RECOMP_TRACE_FRAMES");
  unsetenv("DOL_AURORA_RECOMP_FRONTEND_SHADOW");

  trace::TraceReader reader;
  if (!reader.open(trace_path)) {
    std::fprintf(stderr, "dolgx_replay: cannot open trace %s\n", trace_path);
    return 2;
  }
  const trace::TraceHeader& header = reader.header();

  CoreContext ctx;
  ctx.mem.reset(header.mem1_size);

  // Render size of the frame buffer; DOLGX_WINDOW=640x480 renders at Dolphin's
  // 1x internal resolution (then the XFB crop is an exact copy).
  unsigned window_w = 1024, window_h = 768;
  if (const char* v = std::getenv("DOLGX_WINDOW")) {
    unsigned w = 0, h = 0;
    if (std::sscanf(v, "%ux%u", &w, &h) == 2 && w != 0u && h != 0u) {
      window_w = w;
      window_h = h;
    }
  }
  const AuroraBackendConfig config = {
      .app_name = "dolgx_replay",
      .window_width = window_w,
      .window_height = window_h,
      .vsync = false,
      .allow_texture_dumps = false,
      .info_logging = false,
      .graphics_logging = false,
      .force_untextured = false,
  };
  char arg0[] = "dolgx_replay";
  char* fake_argv[] = {arg0, nullptr};
  if (!dol_aurora_initialize(1, fake_argv, &config)) {
    std::fprintf(stderr, "dolgx_replay: aurora initialization failed\n");
    return 2;
  }
  aurora_backend_configure_vi(0, static_cast<u16>(frame::kLogicalEfbWidth),
                              static_cast<u16>(frame::kLogicalEfbHeight), 456, 640, 480);
  aurora::gfx::gxcore::reset_texture_cache();

  // The gxcore path re-decodes everything from the trace stream itself; no
  // GXInit/SDK baseline is fed (that would drive the live gx layer). From-boot
  // and dff-converted traces carry their own initial state by construction.
  ar::RetailGxFrontend frontend;
  DolGuestAddressResolver resolver;
  dol_guest_address_resolver_init_callback(&resolver,
                                           frame::guest_memory_resolver, &ctx.mem);
  frontend.reset(&resolver);
  frontend.set_packet_drain_enabled(true);
  ctx.gx = &frontend.state();

  gxc::GxCoreSink sink;
  sink.set_guest_resolver(&frontend.state().resolver);
  sink.set_plan_observer(plan_observer, &ctx);
  sink.set_copy_observer(copy_observer, &ctx);

  std::vector<std::string> lines;
  std::uint32_t current_frame = 0;
  bool frame_open = false;
  unsigned long long record_index = 0;
  bool ok = true;
  std::string error;

  auto fail = [&](const std::string& message) {
    ok = false;
    char prefix[64];
    std::snprintf(prefix, sizeof prefix, "record %llu frame %u: ",
                  record_index, current_frame);
    error = prefix + message;
  };

  // Frame boundary: plan the frame's final draw, then present with a
  // readback armed, waiting by pumping GPU events only (see --pixels notes).
  auto present_and_capture = [&]() {
    frame_open = false;
    sink.flush_frame();
    aurora_request_framebuffer_readback();
    aurora_backend_present();
    const std::uint8_t* rgba = nullptr;
    u32 width = 0;
    u32 height = 0;
    bool got_pixels = false;
    for (int attempt = 0; attempt < 20000; ++attempt) {
      if (aurora_take_framebuffer_readback(&rgba, &width, &height)) {
        got_pixels = true;
        break;
      }
      aurora_pump_framebuffer_readback();
      std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    if (!got_pixels) {
      fail("EFB readback never completed");
      return;
    }
    // Frames line up with Dolphin's: the XFB, not the whole target. The old
    // whole-target image stays available with DOLGX_FRAME=raw.
    static const bool raw_frames = [] {
      const char* v = std::getenv("DOLGX_FRAME");
      return v != nullptr && std::strcmp(v, "raw") == 0;
    }();
    std::vector<std::uint8_t> xfb_pixels;
    if (!raw_frames && ctx.have_xfb && ctx.xfb.width != 0u &&
        ctx.xfb.height != 0u) {
      xfb_pixels = frame::crop_to_xfb(rgba, width, height, ctx.xfb, width, height);
      rgba = xfb_pixels.data();
    }
    ctx.have_xfb = false;
    const std::uint64_t hash =
        frame::fnv1a(rgba, static_cast<std::size_t>(width) * height * 4u);
    char line[96];
    std::snprintf(line, sizeof line, "frame %u pixels %ux%u fnv %016llx",
                  current_frame, width, height,
                  static_cast<unsigned long long>(hash));
    lines.push_back(line);
    if (!options.quiet)
      std::printf("%s\n", line);
    if (options.png_dir != nullptr &&
        (options.png_every <= 1u || current_frame % options.png_every == 0u)) {
      char path[1024];
      std::snprintf(path, sizeof path, "%s/frame_%05u.png", options.png_dir,
                    current_frame);
      if (!dolgx_replay_write_png(path, rgba, width, height))
        std::fprintf(stderr, "dolgx_replay: cannot write %s\n", path);
    }
  };

  trace::RecordView record;
  while (ok && reader.next(record)) {
    ++record_index;
    switch (record.kind) {
    case trace::RecordKind::FrameBegin: {
      std::uint32_t frame_index = 0;
      if (!trace::decode_frame_begin(record, frame_index)) {
        fail("malformed FRAME_BEGIN");
        break;
      }
      if (frame_open)
        present_and_capture();
      current_frame = frame_index;
      frame_open = true;
      break;
    }
    case trace::RecordKind::GxWrite: {
      std::uint8_t size = 0;
      std::uint64_t value = 0;
      if (!trace::decode_gx_write(record, size, value)) {
        fail("malformed GX_WRITE");
        break;
      }
      std::uint8_t bytes[8] = {};
      if (size != 1u && size != 2u && size != 4u && size != 8u) {
        fail("GX_WRITE with unsupported size");
        break;
      }
      for (unsigned i = 0; i < size; ++i)
        bytes[i] =
            static_cast<std::uint8_t>(value >> ((size - 1u - i) * 8u));
      if (!frontend.write_fifo({bytes, size}) || !frontend.flush(&sink)) {
        fail("frontend rejected FIFO: " + frame::frontend_error_detail(frontend));
        break;
      }
      break;
    }
    case trace::RecordKind::CallDisplayList: {
      std::uint32_t guest_addr = 0;
      std::span<const std::uint8_t> bytes;
      if (!trace::decode_call_display_list(record, guest_addr, bytes)) {
        fail("malformed CALL_DL");
        break;
      }
      if (!frontend.write_display_list(bytes, &sink)) {
        fail("frontend rejected display list: " +
             frame::frontend_error_detail(frontend));
        break;
      }
      break;
    }
    case trace::RecordKind::SetArray: {
      std::uint8_t attr = 0;
      std::uint32_t guest_addr = 0;
      std::uint16_t stride = 0;
      if (!trace::decode_set_array(record, attr, guest_addr, stride) ||
          stride > 0xFFu) {
        fail("malformed SET_ARRAY");
        break;
      }
      if (!frontend.set_cp_array(attr, guest_addr,
                                 static_cast<std::uint8_t>(stride))) {
        fail("set_cp_array rejected");
        break;
      }
      break;
    }
    case trace::RecordKind::MemUpdate: {
      std::uint32_t guest_addr = 0;
      std::span<const std::uint8_t> bytes;
      if (!trace::decode_mem_update(record, guest_addr, bytes)) {
        fail("malformed MEM_UPDATE");
        break;
      }
      std::uint8_t* dst = ctx.mem.at(dol_gx_recomp_guest_to_physical(guest_addr),
                                     static_cast<u32>(bytes.size()));
      if (dst == nullptr) {
        fail("MEM_UPDATE outside guest RAM");
        break;
      }
      std::memcpy(dst, bytes.data(), bytes.size());
      break;
    }
    case trace::RecordKind::PresentStats: {
      present_and_capture();
      break;
    }
    default:
      break; // unknown kinds are forward-compatible
    }
    if (aurora_backend_should_quit()) {
      fail("window closed during replay");
      break;
    }
  }
  if (ok && frame_open)
    present_and_capture();
  if (reader.truncated())
    std::fprintf(stderr,
                 "dolgx_replay: trace ends mid-record (interrupted "
                 "recording); replayed the complete prefix\n");

  frame::print_gap_counters("dolgx_replay", sink.counters());
  std::fprintf(stderr, "dolgx_replay: gxcore submitted=%llu rejected=%llu\n",
               ctx.submitted, ctx.submit_rejected);
  const auto& tex = aurora::gfx::gxcore::texture_cache_stats();
  std::fprintf(stderr,
               "dolgx_replay: gxcore texture uploads=%llu hits=%llu "
               "ci_uploads=%llu raw_fallback=%llu\n",
               tex.uploads, tex.hits, tex.ci_uploads, tex.raw_fallback);
  if (sink.failure_reason() != nullptr) {
    std::fprintf(stderr, "dolgx_replay: consumer failure: %s\n",
                 sink.failure_reason());
    ok = false;
    if (error.empty())
      error = sink.failure_reason();
  }

  dol_aurora_shutdown();

  if (!ok) {
    std::fprintf(stderr, "dolgx_replay: core FAIL %s\n", error.c_str());
    return 1;
  }

  if (options.write_path != nullptr) {
    std::ofstream out(options.write_path, std::ios::trunc);
    if (!out) {
      std::fprintf(stderr, "dolgx_replay: cannot write %s\n",
                   options.write_path);
      return 2;
    }
    for (const std::string& line : lines)
      out << line << '\n';
  }

  int exit_code = 0;
  if (options.golden_path != nullptr) {
    std::ifstream golden(options.golden_path);
    if (!golden) {
      std::fprintf(stderr, "dolgx_replay: cannot open golden %s\n",
                   options.golden_path);
      return 2;
    }
    std::size_t line_index = 0;
    bool digest_ok = true;
    std::string golden_line;
    while (std::getline(golden, golden_line)) {
      if (line_index >= lines.size() || golden_line != lines[line_index]) {
        std::fprintf(stderr,
                     "dolgx_replay: pixel digest FAIL line %zu\n  golden: %s\n"
                     "  replay: %s\n",
                     line_index + 1u, golden_line.c_str(),
                     line_index < lines.size() ? lines[line_index].c_str()
                                               : "(missing)");
        digest_ok = false;
        break;
      }
      ++line_index;
    }
    if (digest_ok && line_index != lines.size()) {
      std::fprintf(stderr,
                   "dolgx_replay: pixel digest FAIL golden has %zu lines, "
                   "replay produced %zu\n",
                   line_index, lines.size());
      digest_ok = false;
    }
    if (digest_ok)
      std::fprintf(stderr, "dolgx_replay: pixel digest OK (%zu lines)\n",
                   line_index);
    else
      exit_code = 1;
  }
  return exit_code;
}
