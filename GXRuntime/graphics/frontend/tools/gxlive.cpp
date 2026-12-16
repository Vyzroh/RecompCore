// SPDX-License-Identifier: GPL-3.0-or-later
// gxlive.dll — the dolgx_replay --core pipeline (RetailGxFrontend ->
// GxCoreSink -> aurora gxcore submit/copy) as a live library (gxlive.h).
//
// Differences from the offline replay, all because the stream is live:
// - Guest RAM is the host's, read in place (GuestMemory::attach); there are no
//   MEM_UPDATE records. Texture binds already key the decode cache by a
//   content hash of the texels (+ TLUT), CP arrays and display lists are read
//   at parse/draw time, and an EFB-copy texture is retired when RAM at its
//   destination changes (gxcore_draw copy_efb_to_texture), so nothing needs an
//   explicit invalidation.
// - A display copy presents the frame (window cropped to the XFB), instead of
//   the trace's FRAME_BEGIN records. No readback in that path; frame pacing is
//   the host's job. GXLIVE_PNG_DIR adds a readback per dumped frame.
// - A frontend failure must not stop the host: it is logged once, kept for
//   gxlive_last_error, and the failed command is skipped (resync).
//
// Threading. The renderer (Aurora window + device, frontend, sink, submit,
// present) runs on a render thread owned by this library. gxlive_write_fifo
// only copies the bytes into 64 KiB chunks and hands full chunks to that
// thread; the render thread parses and draws them in stream order, and pumps
// the window's events (they belong to the thread that created the window).
// Like Dolphin's dual-core mode, guest RAM (vertex arrays, display lists,
// textures, TLUTs) is therefore read later than the game wrote it. The bound
// is the lag limit: gxlive_pump, which the host calls once per VI, returns
// only once the render thread has consumed everything written before the
// GXLIVE_MAX_LAG'th previous pump (default 1). So while the game builds VI k+1
// the render thread may still be reading VI k's data, never older. A buffer
// the game rewrites in the VI right after the one that drew it (single
// buffered dynamic data) can be read with the new contents; double-buffered
// per-frame data and static model data are safe. GXLIVE_MAX_LAG=0 waits for
// the render thread at every pump (still off the game thread between pumps);
// Expansion. The race above is not only across VIs: the game rewrites some
// buffers within a frame (J3D matrix arrays read by indexed XF loads, packet
// display lists) right after the commands that use them, so a render thread
// reading them later drew whole scenes with the wrong matrices (terrain and
// sky missing in levels). gxlive_write_fifo therefore runs a light command
// walker on the host thread (CP state only, for vertex sizes and array
// pointers) that rewrites each indexed XF load (0x20/0x28/0x30/0x38) into a
// plain XF load (0x10) with the words copied from RAM now, and inlines every
// display list call (0x40) with the list's commands, expanded the same way.
// Vertex arrays, textures and TLUTs are still read late. GXLIVE_EXPAND=0
// turns this off.
// Sync points (GXLIVE_SYNC_POINTS=1, off by default): on a GXSetDrawDone
// (61 45 00 00 02) or GXSetDrawSync (61 48 00 xx xx) BP write in the raw
// stream, wait until the render thread has consumed everything written so far,
// as the host GPU reports those points done at once. Raw byte match without
// parsing; a false match only costs a wait.
// GXLIVE_SYNC=1 renders on the calling thread inside gxlive_write_fifo, as
// before, for debugging.
//
// EFB peeks (gxlive_peek_color / gxlive_peek_depth). A peek must see every
// draw the game wrote before it, so the host thread publishes its partial
// chunk and posts a job behind the queued chunks; the render thread, once it
// has consumed them, flushes the sink's pending draw and calls
// aurora::gfx::snapshot_efb, which submits the frame recorded so far (no
// present), samples the whole logical EFB (colour + Z24) with one compute
// pass, reads it back and continues in a new frame that loads the EFB. The
// snapshot is cached until the stream changes the EFB: the host walker counts
// draw commands and EFB-copy triggers (BP 0x52) as efb_seq, and peeks at an
// unchanged efb_seq are answered from the cache without touching the render
// thread. GXLIVE_STATS prints the peek counts and the time spent.
// GXLIVE_PEEK_MODE=sync keeps that: the host waits for the snapshot (the
// whole frame so far has to be drawn first, so the game thread cannot run a
// frame ahead of the render thread). The default, GXLIVE_PEEK_MODE=lagged,
// answers from the newest completed snapshot and, if none is outstanding,
// posts a request for the next one at the end of the bytes written so far; the
// render thread takes it as soon as it has consumed up to that position (it
// does not wait for the queue to drain), starts the readback without waiting
// for it and keeps rendering, and publishes the result when the map completes.
// The host never waits (only the very first peek takes a synchronous
// snapshot); an answer is typically one to two frames old, like a CPU read of
// the EFB while the GPU is still behind the CPU on the console.

#define GXLIVE_BUILD 1
#include "gxruntime/aurora_recomp/gxlive.h"

#include "dolgx_replay_pixels.hpp" // dolgx_replay_write_png
#include "gxcore_frame.hpp"

#include "gxruntime/aurora_backend.h"
#include "gxruntime/aurora_recomp/guest_memory.hpp"
#include "gxruntime/aurora_recomp/retail_gx_frontend.hpp"
#include "gxruntime/gxcore/gxcore.hpp"

#include "gfx/gxcore_draw.hpp" // fork-internal (aurora lib dir on this target)

#include <aurora/aurora.h>
#include <aurora/event.h>
#include <aurora/gfx.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

#ifdef _WIN32
static inline int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif

extern "C" {
void aurora_backend_present(void);
bool aurora_backend_should_quit(void);
void aurora_backend_configure_vi(u32 tv_mode, u16 fb_width, u16 efb_height,
                                 u16 xfb_height, u16 vi_width, u16 vi_height);
}

namespace {

namespace ar = gxruntime::aurora_recomp;
namespace gxc = gxruntime::gxcore;
namespace frame = gxruntime::aurora_recomp::gxcore_frame;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;

// gxlive_write_fifo is called per 32-byte write-gather burst (~65k calls per
// busy frame), where two steady_clock reads would cost more than the call
// itself: GXLIVE_STATS times it with the TSC, scaled to ms against
// steady_clock over the run.
inline std::uint64_t cycle_count() {
#if defined(_M_X64) || defined(__x86_64__)
  return __rdtsc();
#else
  return static_cast<std::uint64_t>(Clock::now().time_since_epoch().count());
#endif
}

// FIFO bytes parsed per frontend flush. The frontend records every command in
// a bounded trace (8192 events) and FIFO log (256 KiB) between flushes, so a
// host writing a whole frame at once is fed in slices; the offline replay
// flushes every 8-byte record.
constexpr std::size_t kFlushSlice = 4096u;

// Host -> render thread handoff unit. A busy frame is ~2 MB of FIFO, so ~30
// handoffs per frame; gxlive_pump hands over a partial chunk.
constexpr std::size_t kChunkBytes = 64u * 1024u;
// Bytes queued but not yet consumed, before gxlive_write_fifo itself waits: a
// safety net for a host that never calls gxlive_pump (the lag limit is the
// normal bound, ~1-2 frames of FIFO).
constexpr std::uint64_t kMaxQueuedBytes = 64ull * 1024u * 1024u;
// The render thread pumps window events at least this often while busy or
// idle (presents pump them too).
constexpr auto kEventPumpInterval = std::chrono::milliseconds(8);
// Lagged EFB peeks: a completed snapshot older than this many frames (XFB
// copies) is replaced by a synchronous one before it is used to answer.
constexpr unsigned long long kLagMaxAgeFrames = 6;

// A queued run of FIFO bytes: a kChunkBytes buffer (never zeroed) and how
// much of it is written.
struct Chunk {
  std::unique_ptr<std::uint8_t[]> data;
  std::size_t size = 0;
};

struct InitParams {
  std::string title; // Aurora keeps the app name pointer
  std::uint32_t width = 0, height = 0;
  bool vsync = false;
};

struct Live {
  InitParams params;
  ar::GuestMemory mem;
  DolGuestAddressResolver resolver{};
  ar::RetailGxFrontend frontend;
  gxc::GxCoreSink sink;
  std::uint32_t invalidates_seen = 0; // texture invalidates passed to gxcore

  // ---- Shared between the host and the render thread ----
  std::atomic<std::uint64_t> frames{0};
  std::atomic<bool> quit{false};
  // Render-thread busy time (frontend/sink/submit/present, no PNG dumps).
  std::atomic<std::int64_t> render_busy_ns{0};

  std::mutex error_mutex;
  std::string last_error; // latest frontend/sink failure (error_mutex)
  bool has_error = false; // (error_mutex)

  std::mutex queue_mutex;
  std::condition_variable work_cv;     // render thread: chunk queued / stop
  std::condition_variable consumed_cv; // host: consumed advanced
  std::deque<Chunk> chunks;                           // (queue_mutex)
  std::vector<std::unique_ptr<std::uint8_t[]>> spare; // recycled buffers (queue_mutex)
  std::uint64_t published = 0;  // bytes handed to the render thread (queue_mutex)
  std::uint64_t consumed = 0;   // bytes the render thread has parsed (queue_mutex)
  bool stop = false;            // (queue_mutex)
  // (queue_mutex) pending frontend resets, as `published` positions in order.
  std::deque<std::uint64_t> stream_resets;
  // (queue_mutex) bumped by gxlive_reset_stream; a lagged snapshot requested
  // under an older value belongs to the old stream and is dropped.
  std::uint64_t stream_gen = 0;

  // ---- Host thread only ----
  bool threaded = true;
  bool in_write = false;
  bool sync_points = false;
  bool expand = true;
  std::unique_ptr<DolGxRecompState> walk; // expander CP state (host thread)
  std::vector<std::uint8_t> walk_pending; // bytes of an incomplete command
  bool skip_to_boundary = false; // dropping bytes until a safe command start
  std::uint8_t boundary_state = 0; // 0 none, 1 after 0x61, 2..4 BP 0x52 data left
  unsigned long long boundary_skipped = 0; // bytes dropped before a stream start
  unsigned long long expanded_xf = 0, inlined_dls = 0, walk_failures = 0;
  std::uint8_t tail[4] = {}; // last bytes written, for matches across bursts
  std::uint8_t tail_size = 0;
  unsigned long long sync_waits = 0;     // sync points that had to wait
  unsigned long long sync_points_seen = 0;
  Clock::duration host_sync_wait_time{};
  Chunk fill; // the chunk being filled
  std::deque<std::uint64_t> pump_marks; // `published` at the last pumps
  unsigned max_lag = 1;
  std::thread render_thread;
  std::string error_copy; // what gxlive_last_error returned last
  std::uint64_t host_write_cycles = 0; // GXLIVE_STATS only
  Clock::time_point cycles_since{};
  std::uint64_t cycles_at_init = 0;
  Clock::duration host_pump_time{};
  Clock::duration host_lag_wait_time{};   // part of the pumps spent blocked
  Clock::duration host_queue_wait_time{}; // write_fifo blocked on the byte cap
  Clock::duration host_drain_time{};      // gxlive_drain_for_test
  unsigned long long pumps = 0;
  unsigned long long lag_waits = 0;
  unsigned long long drains = 0;
  Clock::time_point stats_since{};
  std::uint64_t stats_write_mark = 0;
  Clock::duration stats_pump_mark{};
  std::uint64_t stats_frames_mark = 0;
  std::int64_t stats_busy_mark = 0;
  unsigned long long stats_pumps_mark = 0;

  // ---- EFB peeks ----
  // Host thread: bumped for every draw command and EFB copy trigger written.
  std::uint64_t efb_seq = 0;
  // GXLIVE_PEEK_TRACE: where in the frame the peeks fall.
  unsigned draws_since_xfb = 0, copies_since_xfb = 0;
  unsigned long long xfb_copies = 0;
  bool peek_trace = false;
  unsigned long long peek_trace_lines = 0;
  std::uint64_t snap_seq = 0;
  bool snap_valid = false;
  aurora::gfx::EfbSnapshot snap; // render thread fills it while the host waits
  bool peek_requested = false;   // (queue_mutex)
  bool peek_done = false;        // (queue_mutex)
  bool peek_ok = false;          // (queue_mutex)
  std::condition_variable peek_cv;
  unsigned long long peek_calls = 0, peek_hits = 0, peek_snapshots = 0,
                     peek_failures = 0;
  Clock::duration host_peek_time{}; // snapshots (the host waiting), not hits
  Clock::duration peek_job_time{};  // part of it the snapshot job itself (render thread)
  // Lagged mode (GXLIVE_PEEK_MODE=lagged, the default).
  bool peek_lagged = true;
  aurora::gfx::EfbSnapshot snap_ready; // newest completed snapshot (queue_mutex)
  bool snap_ready_valid = false;       // (queue_mutex)
  unsigned long long snap_ready_xfb = 0; // xfb_copies when it was requested
  bool lag_outstanding = false;        // requested, not yet delivered (queue_mutex)
  bool lag_req = false;                // posted, render thread has not started it (queue_mutex)
  std::uint64_t lag_req_pos = 0;       // stream position (bytes published) of the request
  unsigned long long lag_req_xfb = 0;
  std::uint64_t lag_req_gen = 0;       // stream_gen of the request (queue_mutex)
  // Render thread only.
  aurora::gfx::EfbSnapshot snap_work;
  bool lag_inflight = false;
  std::uint64_t lag_retry_mark = ~std::uint64_t{0}; // `consumed` at the last failed start
  unsigned long long lag_inflight_xfb = 0;
  std::uint64_t lag_inflight_gen = 0;
  unsigned long long lag_requests = 0, lag_delivered = 0, lag_failures = 0, lag_start_failures = 0;
  unsigned long long lag_answers = 0, lag_age_sum = 0, lag_age_max = 0; // host thread

  // ---- Renderer (render thread, or the host with GXLIVE_SYNC) ----
  // Errors: the first one is printed, all are counted.
  unsigned long long errors = 0;
  unsigned long long bytes_skipped = 0;
  bool sink_failure_seen = false;

  unsigned long long submitted = 0;
  unsigned long long submit_rejected = 0;

  // Optional frame dump (GXLIVE_PNG_DIR / GXLIVE_PNG_EVERY).
  std::string png_dir;
  unsigned png_every = 1;

  // GXLIVE_STATS: renderer time per frame, the presents and PNG dumps.
  bool stats = false;
  Clock::duration render_time{};
  Clock::duration present_time{};
  Clock::duration dump_time{};
  unsigned long long fifo_bytes = 0;
  Clock::time_point last_event_pump{};
};

Live* g_live = nullptr;

void note_error(Live& live, const std::string& message) {
  ++live.errors;
  {
    std::lock_guard lock(live.error_mutex);
    live.last_error = message;
    live.has_error = true;
  }
  if (live.errors == 1u)
    std::fprintf(stderr,
                 "gxlive: %s (skipping the failed command; later errors are "
                 "only counted)\n",
                 message.c_str());
}

void plan_observer(const gxc::DrawPlan& plan, void* user) {
  auto* live = static_cast<Live*>(user);
  if (!plan.ok)
    return; // skip reasons are tallied in the sink's gap counters
  // Texture invalidates (BP 0x66) end the renderer's hold on texel hashes.
  const std::uint32_t invalidates =
      live->frontend.state().texture_invalidate_count;
  if (invalidates != live->invalidates_seen) {
    live->invalidates_seen = invalidates;
    aurora::gfx::gxcore::note_texture_invalidate();
  }
  if (aurora::gfx::gxcore::submit_draw_plan(plan))
    ++live->submitted;
  else
    ++live->submit_rejected;
}

// Window events (renderer thread). Presents pump them too; this covers long
// frames and an idle stream.
void pump_events(Live& live) {
  const AuroraEvent* event = aurora_update();
  while (event != nullptr && event->type != AURORA_NONE) {
    if (event->type == AURORA_EXIT)
      live.quit.store(true, std::memory_order_relaxed);
    ++event;
  }
  if (aurora_backend_should_quit())
    live.quit.store(true, std::memory_order_relaxed);
  live.last_event_pump = Clock::now();
}

// Read the presented frame back and write the XFB as dolgx_replay --core does.
void dump_frame(Live& live, const gxc::EfbCopyCommand& xfb) {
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
    note_error(live, "frame dump: EFB readback never completed");
    return;
  }
  std::vector<std::uint8_t> xfb_pixels;
  if (xfb.width != 0u && xfb.height != 0u) {
    xfb_pixels = frame::crop_to_xfb(rgba, width, height, xfb, width, height);
    rgba = xfb_pixels.data();
  }
  char path[1024];
  std::snprintf(path, sizeof path, "%s/frame_%05llu.png", live.png_dir.c_str(),
                static_cast<unsigned long long>(
                    live.frames.load(std::memory_order_relaxed)));
  if (!dolgx_replay_write_png(path, rgba, width, height))
    std::fprintf(stderr, "gxlive: cannot write %s\n", path);
}

// Display copy: show the XFB rect of the frame and start the next one. The
// sink already flushed the pending draw, so the pass holds the whole frame.
void present_frame(Live& live, const gxc::EfbCopyCommand& xfb) {
  const Clock::time_point start = Clock::now();
  float rect[4];
  frame::xfb_source_rect(xfb, rect);
  aurora_set_present_crop(rect[0], rect[1], rect[2], rect[3]);
  const std::uint64_t presented = live.frames.load(std::memory_order_relaxed);
  const bool dump =
      !live.png_dir.empty() &&
      (live.png_every <= 1u || (presented + 1u) % live.png_every == 0u);
  if (dump)
    aurora_request_framebuffer_readback();
  aurora_backend_present(); // also pumps window events
  live.frames.store(presented + 1u, std::memory_order_release);
  if (aurora_backend_should_quit())
    live.quit.store(true, std::memory_order_relaxed);
  live.last_event_pump = Clock::now();
  const Clock::time_point after_present = live.last_event_pump;
  live.present_time += after_present - start;
  if (dump) {
    dump_frame(live, xfb);
    live.dump_time += Clock::now() - after_present;
  }
}

void copy_observer(const gxc::EfbCopyCommand& cmd, void* user) {
  auto* live = static_cast<Live*>(user);
  aurora::gfx::gxcore::copy_efb_to_texture(cmd);
  if (cmd.format == 0xFu)
    present_frame(*live, cmd);
}

// Parse what is buffered; on a failure skip the failed command and go on, so
// one bad command costs one command, not the stream.
void flush_frontend(Live& live) {
  for (int attempt = 0; attempt < 65536; ++attempt) {
    if (live.frontend.flush(&live.sink))
      break;
    note_error(live, "frontend rejected FIFO: " +
                         frame::frontend_error_detail(live.frontend));
    const std::size_t dropped = live.frontend.skip_failed_command(&live.sink);
    live.bytes_skipped += dropped;
    if (dropped == 0u && live.frontend.pending_fifo_size() == 0u)
      break;
  }
  if (!live.sink_failure_seen && live.sink.failure_reason() != nullptr) {
    live.sink_failure_seen = true; // the sink keeps its first failure only
    note_error(live, std::string("sink: ") + live.sink.failure_reason());
  }
}

// Renderer: frontend -> sink -> submit, presenting at display copies.
void render_bytes(Live& live, const std::uint8_t* bytes, std::size_t size) {
  // With GXLIVE_SYNC every write_fifo call (~65k a busy frame) lands here, and
  // two clock reads per call are a few ms per frame: time it only for stats.
  const bool timed = live.threaded || live.stats;
  const Clock::time_point start = timed ? Clock::now() : Clock::time_point{};
  const Clock::duration dumps_before = live.dump_time;
  live.fifo_bytes += size;
  std::size_t pos = 0;
  while (pos < size) {
    const std::size_t slice = std::min<std::size_t>(kFlushSlice, size - pos);
    live.frontend.write_fifo(std::span<const std::uint8_t>{bytes + pos, slice});
    flush_frontend(live);
    pos += slice;
  }
  if (!timed)
    return;
  const Clock::duration busy =
      (Clock::now() - start) - (live.dump_time - dumps_before);
  live.render_time += busy;
  live.render_busy_ns.fetch_add(
      std::chrono::duration_cast<std::chrono::nanoseconds>(busy).count(),
      std::memory_order_relaxed);
}

// Creates the window and device on the calling thread (the render thread, or
// the host's with GXLIVE_SYNC).
bool init_renderer(Live& live, const InitParams& params) {
  const AuroraBackendConfig backend_config = {
      .app_name = params.title.c_str(),
      .window_width = params.width,
      .window_height = params.height,
      .vsync = params.vsync,
      .allow_texture_dumps = false,
      .info_logging = false,
      .graphics_logging = false,
      .force_untextured = false,
  };
  char arg0[] = "gxlive";
  char* fake_argv[] = {arg0, nullptr};
  if (!dol_aurora_initialize(1, fake_argv, &backend_config)) {
    std::fprintf(stderr, "gxlive: aurora initialization failed\n");
    return false;
  }
  aurora_backend_configure_vi(0, static_cast<u16>(frame::kLogicalEfbWidth),
                              static_cast<u16>(frame::kLogicalEfbHeight), 456,
                              640, 480);
  aurora::gfx::gxcore::reset_texture_cache();

  dol_guest_address_resolver_init_callback(
      &live.resolver, frame::guest_memory_resolver, &live.mem);
  live.frontend.reset(&live.resolver);
  live.frontend.set_packet_drain_enabled(true);
  // Nothing here reads the recorded FIFO bytes or the stream packets.
  live.frontend.set_fifo_recording(false);
  live.sink.set_guest_resolver(&live.frontend.state().resolver);
  live.sink.set_plan_observer(plan_observer, &live);
  live.sink.set_copy_observer(copy_observer, &live);
  live.last_event_pump = Clock::now();
  return true;
}

void print_render_stats(const Live& live) {
  frame::print_gap_counters("gxlive", live.sink.counters());
  std::fprintf(stderr, "gxlive: gxcore submitted=%llu rejected=%llu\n",
               live.submitted, live.submit_rejected);
  const auto& tex = aurora::gfx::gxcore::texture_cache_stats();
  std::fprintf(stderr,
               "gxlive: gxcore texture uploads=%llu hits=%llu ci_uploads=%llu "
               "raw_fallback=%llu copies_retired=%llu\n",
               tex.uploads, tex.hits, tex.ci_uploads, tex.raw_fallback,
               tex.copies_retired);
  const std::uint64_t presented = live.frames.load(std::memory_order_relaxed);
  const double frames = presented != 0u ? static_cast<double>(presented) : 1.0;
  const double render_ms = Ms(live.render_time).count();
  const double present_ms = Ms(live.present_time).count();
  std::fprintf(stderr,
               "gxlive: frames=%llu fifo_bytes=%llu errors=%llu skipped_bytes=%llu "
               "%s %.3f ms/frame (present %.3f ms/frame, rest %.3f), "
               "png dumps %.1f ms total\n",
               static_cast<unsigned long long>(presented), live.fifo_bytes,
               live.errors, live.bytes_skipped,
               live.threaded ? "render thread" : "write_fifo", render_ms / frames,
               present_ms / frames, (render_ms - present_ms) / frames,
               Ms(live.dump_time).count());
}

// Host cycle_count() ticks as ms.
double cycles_to_ms(const Live& live, std::uint64_t cycles) {
  const double elapsed_ms = Ms(Clock::now() - live.cycles_since).count();
  const std::uint64_t elapsed = cycle_count() - live.cycles_at_init;
  if (elapsed == 0u || elapsed_ms <= 0.0)
    return 0.0;
  return static_cast<double>(cycles) * elapsed_ms / static_cast<double>(elapsed);
}

void print_host_stats(const Live& live) {
  const std::uint64_t presented = live.frames.load(std::memory_order_relaxed);
  const double frames = presented != 0u ? static_cast<double>(presented) : 1.0;
  std::fprintf(stderr,
               "gxlive: host thread write_fifo %.3f ms/frame (blocked on the "
               "queue cap %.3f), pump %.3f ms/frame (blocked on the lag limit "
               "%.3f, %llu of %llu pumps), max lag %u; sync points %llu "
               "(%llu waited, %.3f ms/frame); expanded xf %llu, inlined dls "
               "%llu, walk failures %llu; test drains %llu, "
               "%.3f ms/frame; efb peeks %llu (%llu from cache, %llu snapshots, "
               "%llu failed, %.3f ms/frame, of it %.3f for the snapshot itself); "
               "lagged peeks: %llu requested, %llu delivered, %llu failed, %llu "
               "start retries, answer age %.2f frames avg, %llu max; boundary "
               "skipped %llu bytes\n",
               cycles_to_ms(live, live.host_write_cycles) / frames,
               Ms(live.host_queue_wait_time).count() / frames,
               Ms(live.host_pump_time).count() / frames,
               Ms(live.host_lag_wait_time).count() / frames, live.lag_waits,
               live.pumps, live.max_lag, live.sync_points_seen,
               live.sync_waits, Ms(live.host_sync_wait_time).count() / frames,
               live.expanded_xf, live.inlined_dls, live.walk_failures,
               live.drains,
               Ms(live.host_drain_time).count() / frames, live.peek_calls,
               live.peek_hits, live.peek_snapshots, live.peek_failures,
               Ms(live.host_peek_time).count() / frames,
               Ms(live.peek_job_time).count() / frames, live.lag_requests,
               live.lag_delivered, live.lag_failures, live.lag_start_failures,
               live.lag_answers != 0u
                   ? static_cast<double>(live.lag_age_sum) / static_cast<double>(live.lag_answers)
                   : 0.0,
               live.lag_age_max, live.boundary_skipped);
}

// GXLIVE_STATS, live: one line every ~5 s from gxlive_pump with the host and
// render-thread cost per presented frame over that interval.
void maybe_print_interval_stats(Live& live) {
  const Clock::time_point now = Clock::now();
  if (now - live.stats_since < std::chrono::seconds(5))
    return;
  const std::uint64_t frames = live.frames.load(std::memory_order_acquire);
  const std::int64_t busy = live.render_busy_ns.load(std::memory_order_relaxed);
  const double df = static_cast<double>(frames - live.stats_frames_mark);
  const double secs = std::chrono::duration<double>(now - live.stats_since).count();
  const double per = df > 0.0 ? df : 1.0;
  std::fprintf(stderr,
               "gxlive: %.1f fps over %.1fs | host write_fifo %.3f + pump %.3f "
               "ms/frame | render thread %.3f ms/frame | %llu VIs\n",
               df / secs, secs,
               cycles_to_ms(live, live.host_write_cycles - live.stats_write_mark) / per,
               Ms(live.host_pump_time - live.stats_pump_mark).count() / per,
               static_cast<double>(busy - live.stats_busy_mark) / 1e6 / per,
               live.pumps - live.stats_pumps_mark);
  live.stats_since = now;
  live.stats_write_mark = live.host_write_cycles;
  live.stats_pump_mark = live.host_pump_time;
  live.stats_frames_mark = frames;
  live.stats_busy_mark = busy;
  live.stats_pumps_mark = live.pumps;
}

// Render thread (or the host with GXLIVE_SYNC), the stream consumed up to the
// peek: plan the sink's pending draw, then snapshot the EFB.
bool take_efb_snapshot(Live& live) {
  const Clock::time_point start = Clock::now();
  live.sink.flush_frame();
  const bool ok = aurora::gfx::snapshot_efb(live.snap);
  if (ok && live.peek_trace) {
    std::size_t nonclear = 0;
    for (const std::uint32_t z : live.snap.depth)
      nonclear += z != 0xFFFFFFu;
    std::fprintf(stderr, "[snap] depth pixels not cleared: %zu of %zu\n", nonclear, live.snap.depth.size());
  }
  live.peek_job_time += Clock::now() - start; // host waits meanwhile
  if (!ok)
    note_error(live, "EFB peek: snapshot failed");
  return ok;
}

// Render thread: start the lagged snapshot requested by the host (the stream
// has been consumed up to its position).
void start_lag_snapshot(Live& live) {
  {
    // A reset may have cancelled the request since it was picked.
    std::lock_guard lock(live.queue_mutex);
    if (!live.lag_req)
      return;
  }
  live.sink.flush_frame();
  if (aurora::gfx::snapshot_efb_begin()) {
    live.lag_inflight = true;
    std::lock_guard lock(live.queue_mutex);
    live.lag_req = false;
    live.lag_inflight_xfb = live.lag_req_xfb;
    live.lag_inflight_gen = live.lag_req_gen;
    live.lag_retry_mark = ~std::uint64_t{0};
  } else {
    // No frame or pass to close right now: try again once more bytes are in.
    ++live.lag_start_failures;
    std::lock_guard lock(live.queue_mutex);
    live.lag_retry_mark = live.consumed;
  }
}

// Render thread: publish the in-flight lagged snapshot once its readback is
// complete (or give up on it).
void poll_lag_snapshot(Live& live) {
  if (!live.lag_inflight)
    return;
  const int status = aurora::gfx::snapshot_efb_poll(live.snap_work);
  if (status == 1)
    return;
  live.lag_inflight = false;
  if (status == 2 && live.peek_trace) {
    std::size_t nonclear = 0;
    for (const std::uint32_t z : live.snap_work.depth)
      nonclear += z != 0xFFFFFFu;
    std::fprintf(stderr, "[snap] lagged: depth pixels not cleared: %zu of %zu\n", nonclear,
                 live.snap_work.depth.size());
  }
  {
    std::lock_guard lock(live.queue_mutex);
    if (status == 2 && live.lag_inflight_gen != live.stream_gen) {
      ++live.lag_failures; // taken from the stream before a reset: not an answer
    } else if (status == 2) {
      std::swap(live.snap_ready, live.snap_work);
      live.snap_ready_valid = true;
      live.snap_ready_xfb = live.lag_inflight_xfb;
      ++live.lag_delivered;
    } else {
      ++live.lag_failures;
    }
    live.lag_outstanding = false;
  }
  if (status != 2)
    note_error(live, "EFB peek: lagged snapshot failed");
}

// ---- Render thread ----

void render_main(Live* live, std::promise<bool> ready) {
  const bool ok = init_renderer(*live, live->params);
  ready.set_value(ok);
  if (!ok)
    return;
  Chunk chunk;
  for (;;) {
    bool do_peek = false;
    bool do_lag = false;
    bool do_reset = false;
    {
      std::unique_lock lock(live->queue_mutex);
      if (chunk.data != nullptr) // recycle the buffer just parsed
        live->spare.push_back(std::move(chunk.data));
      chunk = {};
      // A lagged request starts as soon as the stream is consumed up to its
      // position (and before the next chunk is parsed), one at a time.
      const auto lag_due = [&] {
        return live->lag_req && !live->lag_inflight && live->consumed >= live->lag_req_pos &&
               live->consumed != live->lag_retry_mark;
      };
      const auto reset_due = [&] {
        return !live->stream_resets.empty() && live->consumed >= live->stream_resets.front();
      };
      if (live->chunks.empty() && !live->stop && !lag_due() && !reset_due()) {
        // While a readback is pending, look at it every millisecond.
        const auto deadline = live->lag_inflight
                                  ? Clock::now() + std::chrono::milliseconds(1)
                                  : live->last_event_pump + kEventPumpInterval;
        live->work_cv.wait_until(lock, deadline, [&] {
          return !live->chunks.empty() || live->stop || live->peek_requested || lag_due() ||
                 reset_due();
        });
      }
      if (reset_due()) {
        live->stream_resets.pop_front();
        do_reset = true;
      } else if (lag_due()) {
        do_lag = true;
      } else if (!live->chunks.empty()) {
        chunk = std::move(live->chunks.front());
        live->chunks.pop_front();
      } else if (live->peek_requested) {
        live->peek_requested = false;
        do_peek = true;
      } else if (live->stop) {
        break;
      }
    }
    if (do_reset)
      live->frontend.reset(&live->resolver);
    if (do_lag)
      start_lag_snapshot(*live);
    poll_lag_snapshot(*live);
    if (do_peek) {
      const bool ok = take_efb_snapshot(*live);
      {
        std::lock_guard lock(live->queue_mutex);
        live->peek_ok = ok;
        live->peek_done = true;
      }
      live->peek_cv.notify_all();
    }
    if (chunk.data != nullptr) {
      render_bytes(*live, chunk.data.get(), chunk.size);
      {
        std::lock_guard lock(live->queue_mutex);
        live->consumed += chunk.size;
      }
      live->consumed_cv.notify_all();
    }
    if (Clock::now() - live->last_event_pump >= kEventPumpInterval)
      pump_events(*live);
  }
  if (live->stats)
    print_render_stats(*live);
  else if (live->errors > 1u)
    std::fprintf(stderr, "gxlive: %llu frontend/sink errors in total\n",
                 live->errors);
  dol_aurora_shutdown();
}

// ---- Host side of the queue ----

// Hand the filled chunk to the render thread.
void publish(Live& live) {
  const std::size_t size = live.fill.size;
  if (size == 0u)
    return;
  std::unique_lock lock(live.queue_mutex);
  if (live.published - live.consumed + size > kMaxQueuedBytes) {
    const Clock::time_point start = Clock::now();
    live.consumed_cv.wait(lock, [&] {
      return live.published - live.consumed + size <= kMaxQueuedBytes;
    });
    live.host_queue_wait_time += Clock::now() - start;
  }
  live.published += size;
  live.chunks.push_back(std::move(live.fill));
  live.fill = {};
  if (!live.spare.empty()) {
    live.fill.data = std::move(live.spare.back());
    live.spare.pop_back();
  }
  lock.unlock();
  live.work_cv.notify_one();
  if (live.fill.data == nullptr)
    live.fill.data.reset(new std::uint8_t[kChunkBytes]);
}

// Block until the render thread has consumed `target` bytes; true if it had
// to wait.
bool wait_consumed(Live& live, std::uint64_t target, Clock::duration& waited) {
  std::unique_lock lock(live.queue_mutex);
  if (live.consumed >= target)
    return false;
  const Clock::time_point start = Clock::now();
  live.consumed_cv.wait(lock, [&] { return live.consumed >= target; });
  waited += Clock::now() - start;
  return true;
}

// True when bytes (preceded by the previous call's tail) contain a draw-done
// or draw-sync token BP write; updates the tail.
bool scan_sync_point(Live& live, const std::uint8_t* bytes, std::size_t size) {
  std::uint8_t buf[4 + 64];
  bool found = false;
  std::size_t pos = 0;
  while (pos < size) {
    const std::size_t n = std::min<std::size_t>(64u, size - pos);
    const std::size_t t = live.tail_size;
    std::memcpy(buf, live.tail, t);
    std::memcpy(buf + t, bytes + pos, n);
    const std::size_t len = t + n;
    for (std::size_t i = 0; i + 5u <= len && !found; ++i) {
      if (buf[i] != 0x61u)
        continue;
      const std::uint8_t reg = buf[i + 1u];
      if (reg == 0x45u)
        found = buf[i + 2u] == 0u && buf[i + 3u] == 0u && buf[i + 4u] == 2u;
      else if (reg == 0x48u)
        found = buf[i + 2u] == 0u;
    }
    const std::size_t keep = std::min<std::size_t>(4u, len);
    std::memcpy(live.tail, buf + len - keep, keep);
    live.tail_size = static_cast<std::uint8_t>(keep);
    pos += n;
  }
  return found;
}

// Appends bytes to the chunk being filled, publishing full chunks.
void emit(Live& live, const std::uint8_t* bytes, std::size_t size) {
  std::size_t pos = 0;
  while (pos < size) {
    const std::size_t used = live.fill.size;
    const std::size_t n = std::min<std::size_t>(kChunkBytes - used, size - pos);
    std::memcpy(live.fill.data.get() + used, bytes + pos, n);
    live.fill.size = used + n;
    pos += n;
    if (live.fill.size == kChunkBytes)
      publish(live);
  }
}

inline std::uint32_t be32_at(const std::uint8_t* p) {
  return (std::uint32_t{p[0]} << 24u) | (std::uint32_t{p[1]} << 16u) |
         (std::uint32_t{p[2]} << 8u) | std::uint32_t{p[3]};
}

// Walks complete commands in [bytes, bytes+size), emitting them (expanded) and
// returns how many bytes were consumed; an incomplete trailing command is left
// (only possible at depth 0). See "Expansion" at the top.
std::size_t walk_commands(Live& live, const std::uint8_t* bytes,
                          std::size_t size, unsigned depth) {
  DolGxRecompState* gx = live.walk.get();
  std::size_t pos = 0;
  std::size_t run = 0; // start of the pending pass-through run
  auto flush_run = [&](std::size_t end) {
    if (end > run)
      emit(live, bytes + run, end - run);
  };
  while (pos < size) {
    const std::uint8_t cmd = bytes[pos];
    std::size_t len = 1;
    if (cmd == 0x08u) {
      len = 6;
      if (pos + len > size)
        break;
      (void)dol_gx_recomp_load_cp_reg(gx, bytes[pos + 1u], be32_at(bytes + pos + 2u));
      gx->trace_count = 0;
    } else if (cmd == 0x10u) {
      if (pos + 5u > size)
        break;
      const std::uint32_t count = (be32_at(bytes + pos + 1u) >> 16u) + 1u;
      len = 5u + 4u * count;
      if (pos + len > size)
        break;
    } else if (cmd == 0x20u || cmd == 0x28u || cmd == 0x30u || cmd == 0x38u) {
      len = 5;
      if (pos + len > size)
        break;
      const std::uint32_t value = be32_at(bytes + pos + 1u);
      const std::uint32_t index = value >> 16u;
      const std::uint32_t base = value & 0x0FFFu;
      const std::uint32_t count = ((value >> 12u) & 0xFu) + 1u;
      const std::uint8_t attr = static_cast<std::uint8_t>(12u + (cmd - 0x20u) / 8u);
      const auto& array = gx->arrays[attr];
      DolGxRecompResolvedArray resolved;
      if (array.base_valid && array.stride_valid &&
          dol_gx_recomp_resolve_cp_array(gx, attr, index * array.stride + count * 4u,
                                         &resolved)) {
        flush_run(pos);
        std::uint8_t out[5 + 16 * 4];
        out[0] = 0x10u;
        const std::uint32_t header = ((count - 1u) << 16u) | base;
        out[1] = static_cast<std::uint8_t>(header >> 24u);
        out[2] = static_cast<std::uint8_t>(header >> 16u);
        out[3] = static_cast<std::uint8_t>(header >> 8u);
        out[4] = static_cast<std::uint8_t>(header);
        std::memcpy(out + 5,
                    static_cast<const std::uint8_t*>(resolved.range.data) +
                        index * array.stride,
                    count * 4u);
        emit(live, out, 5u + count * 4u);
        run = pos + len;
        ++live.expanded_xf;
      } else {
        ++live.walk_failures;
      }
      gx->trace_count = 0;
    } else if (cmd == 0x40u) {
      len = 9;
      if (pos + len > size)
        break;
      const std::uint32_t address = be32_at(bytes + pos + 1u);
      const std::uint32_t dl_size = be32_at(bytes + pos + 5u);
      DolGuestResolvedRange range;
      if (depth < 2u && dl_size != 0u &&
          dol_gx_recomp_resolve_display_list(gx, address, dl_size, &range)) {
        flush_run(pos);
        const auto* dl = static_cast<const std::uint8_t*>(range.data);
        const std::size_t used = walk_commands(live, dl, range.size, depth + 1u);
        if (used < range.size) // truncated last command: pass it on as is
          emit(live, dl + used, range.size - used);
        run = pos + len;
        ++live.inlined_dls;
      } else if (dl_size != 0u) {
        ++live.walk_failures;
      }
      gx->trace_count = 0;
    } else if (cmd == 0x61u) {
      len = 5;
      if (pos + len > size)
        break;
      if (bytes[pos + 1u] == 0x52u) { // EFB copy trigger (may clear the EFB)
        ++live.efb_seq;
        const std::uint32_t value = (std::uint32_t{bytes[pos + 2u]} << 16u) |
                                    (std::uint32_t{bytes[pos + 3u]} << 8u) |
                                    bytes[pos + 4u];
        if ((value & 0x4000u) != 0u) { // copy to XFB
          ++live.xfb_copies;
          live.draws_since_xfb = 0;
          live.copies_since_xfb = 0;
        } else {
          ++live.copies_since_xfb;
        }
      }
    } else if ((cmd & 0xC0u) == 0x80u) {
      ++live.efb_seq; // a primitive draws into the EFB
      ++live.draws_since_xfb;
      if (pos + 3u > size)
        break;
      const std::uint32_t count = (std::uint32_t{bytes[pos + 1u]} << 8u) | bytes[pos + 2u];
      const DolGxRecompVertexLayout& layout = gx->vertex_layouts[cmd & 7u];
      if (layout.valid && layout.vertex_size != 0u && layout.vertex_size != 0xFFFFFFFFu) {
        len = 3u + static_cast<std::size_t>(count) * layout.vertex_size;
        if (pos + len > size)
          break;
      } else {
        ++live.walk_failures; // unknown layout: pass on byte by byte
      }
    }
    // 0x00 NOP, 0x44, 0x48 INVL_VC and unknown bytes: one byte.
    pos += len;
  }
  flush_run(pos);
  return pos;
}

void expand_write(Live& live, const std::uint8_t* bytes, std::size_t size) {
  if (live.walk_pending.empty()) {
    const std::size_t used = walk_commands(live, bytes, size, 0u);
    if (used < size)
      live.walk_pending.assign(bytes + used, bytes + size);
    return;
  }
  live.walk_pending.insert(live.walk_pending.end(), bytes, bytes + size);
  const std::size_t used =
      walk_commands(live, live.walk_pending.data(), live.walk_pending.size(), 0u);
  live.walk_pending.erase(live.walk_pending.begin(),
                          live.walk_pending.begin() + static_cast<std::ptrdiff_t>(used));
}

bool env_set(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

} // namespace

extern "C" {

GXLIVE_API int gxlive_init(const GxLiveConfig* config) {
  if (g_live != nullptr)
    return 1;
  if (config == nullptr || config->struct_size < sizeof(GxLiveConfig) ||
      config->mem1 == nullptr || config->mem1_size == 0u) {
    std::fprintf(stderr, "gxlive: init rejected (bad config or no MEM1)\n");
    return 0;
  }
  // The backend would otherwise arm its own trace recorder / shadow decoder,
  // which this library never feeds.
  unsetenv("DOL_AURORA_RECOMP_TRACE_OUT");
  unsetenv("DOL_AURORA_RECOMP_TRACE_FRAMES");
  unsetenv("DOL_AURORA_RECOMP_FRONTEND_SHADOW");

  auto* live = new (std::nothrow) Live;
  if (live == nullptr)
    return 0;
  live->mem.attach(config->mem1, config->mem1_size, config->mem2,
                   config->mem2_size);

  if (const char* dir = std::getenv("GXLIVE_PNG_DIR"); dir != nullptr && dir[0] != '\0')
    live->png_dir = dir;
  if (const char* every = std::getenv("GXLIVE_PNG_EVERY")) {
    const long n = std::strtol(every, nullptr, 10);
    live->png_every = n > 1 ? static_cast<unsigned>(n) : 1u;
  }
  if (const char* lag = std::getenv("GXLIVE_MAX_LAG"); lag != nullptr && lag[0] != '\0') {
    const long n = std::strtol(lag, nullptr, 10);
    live->max_lag = static_cast<unsigned>(std::clamp(n, 0l, 8l));
  }
  live->stats = env_set("GXLIVE_STATS");
  live->peek_trace = env_set("GXLIVE_PEEK_TRACE");
  if (const char* mode = std::getenv("GXLIVE_PEEK_MODE"))
    live->peek_lagged = std::string_view(mode) != "sync";
  live->threaded = !env_set("GXLIVE_SYNC");
  live->sync_points = env_set("GXLIVE_SYNC_POINTS");
  if (const char* ex = std::getenv("GXLIVE_EXPAND"); ex != nullptr && std::strcmp(ex, "0") == 0)
    live->expand = false;
  live->stats_since = Clock::now();
  live->cycles_since = live->stats_since;
  live->cycles_at_init = cycle_count();

  InitParams& params = live->params;
  params.title = config->window_title != nullptr && config->window_title[0] != '\0'
                     ? config->window_title
                     : "gxlive";
  params.width = config->window_width != 0u ? config->window_width : 1024u;
  params.height = config->window_height != 0u ? config->window_height : 768u;
  params.vsync = config->vsync != 0;

  if (!live->threaded) {
    if (!init_renderer(*live, params)) {
      delete live;
      return 0;
    }
  } else {
    live->fill.data.reset(new std::uint8_t[kChunkBytes]);
    if (live->expand) {
      live->walk.reset(new (std::nothrow) DolGxRecompState);
      if (live->walk != nullptr) {
        DolGuestAddressResolver walk_resolver{};
        dol_guest_address_resolver_init_callback(
            &walk_resolver, frame::guest_memory_resolver, &live->mem);
        dol_gx_recomp_init(live->walk.get(), &walk_resolver);
      }
    }
    std::promise<bool> ready;
    std::future<bool> ready_result = ready.get_future();
    try {
      live->render_thread =
          std::thread(render_main, live, std::move(ready));
    } catch (...) {
      std::fprintf(stderr, "gxlive: cannot start the render thread\n");
      delete live;
      return 0;
    }
    if (!ready_result.get()) {
      live->render_thread.join();
      delete live;
      return 0;
    }
  }
  g_live = live;
  return 1;
}

GXLIVE_API void gxlive_write_fifo(const uint8_t* bytes, uint32_t size) {
  Live* live = g_live;
  if (live == nullptr || bytes == nullptr || size == 0u || live->in_write)
    return;
  live->in_write = true;
  const std::uint64_t start = live->stats ? cycle_count() : 0u;
  if (live->skip_to_boundary) {
    // Unknown boundary: drop bytes until a complete BP write of register 0x52
    // (61 52 xx xx xx); the stream starts right after it.
    std::size_t pos = 0;
    while (pos < size && live->skip_to_boundary) {
      const std::uint8_t b = bytes[pos++];
      ++live->boundary_skipped;
      if (live->boundary_state == 0u) {
        if (b == 0x61u)
          live->boundary_state = 1u;
      } else if (live->boundary_state == 1u) {
        if (b == 0x52u)
          live->boundary_state = 2u;
        else if (b != 0x61u)
          live->boundary_state = 0u;
      } else if (live->boundary_state == 4u) {
        live->boundary_state = 0u;
        live->skip_to_boundary = false;
      } else {
        ++live->boundary_state;
      }
    }
    bytes += pos;
    size -= static_cast<uint32_t>(pos);
  }
  if (size != 0u) {
    if (!live->threaded) {
      ++live->efb_seq;
      render_bytes(*live, bytes, size);
    } else {
      if (live->walk != nullptr) {
        expand_write(*live, bytes, size);
      } else {
        ++live->efb_seq; // not parsed: any write may change the EFB
        emit(*live, bytes, size);
      }
      if (live->sync_points && scan_sync_point(*live, bytes, size)) {
        ++live->sync_points_seen;
        publish(*live);
        if (wait_consumed(*live, live->published, live->host_sync_wait_time))
          ++live->sync_waits;
      }
    }
  }
  if (live->stats)
    live->host_write_cycles += cycle_count() - start;
  live->in_write = false;
}

GXLIVE_API void gxlive_reset_stream(int unknown_boundary) {
  Live* live = g_live;
  if (live == nullptr)
    return;
  // Fresh host-side expander state: CP state reset as at init, and no partial
  // command carried over.
  if (live->threaded && live->walk != nullptr) {
    DolGuestAddressResolver walk_resolver{};
    dol_guest_address_resolver_init_callback(
        &walk_resolver, frame::guest_memory_resolver, &live->mem);
    dol_gx_recomp_init(live->walk.get(), &walk_resolver);
  }
  live->walk_pending.clear();
  live->tail_size = 0;
  live->snap_valid = false;
  ++live->efb_seq;
  live->boundary_state = 0;
  live->skip_to_boundary = unknown_boundary != 0;
  if (!live->threaded) {
    live->frontend.reset(&live->resolver);
    return;
  }
  // Drop the render thread's partial command at the end of the bytes written
  // so far (a chunk boundary between the old and the new stream).
  publish(*live);
  {
    std::lock_guard lock(live->queue_mutex);
    live->stream_resets.push_back(live->published);
    // Answers from the old stream must not be reused: drop the newest
    // snapshot and let an in-flight or queued lagged request be discarded.
    ++live->stream_gen;
    live->snap_ready_valid = false;
    if (live->lag_req) { // not started yet: cancel it, the host re-requests
      live->lag_req = false;
      live->lag_outstanding = false;
    }
  }
  live->work_cv.notify_one();
}

GXLIVE_API void gxlive_pump(void) {
  Live* live = g_live;
  if (live == nullptr)
    return;
  const Clock::time_point start = Clock::now();
  ++live->pumps;
  if (!live->threaded) {
    pump_events(*live);
  } else {
    // Backpressure: everything written before the max_lag'th previous pump
    // must be consumed before the host runs on.
    publish(*live);
    live->pump_marks.push_back(live->published);
    if (live->pump_marks.size() > live->max_lag) {
      if (wait_consumed(*live,
                        live->pump_marks[live->pump_marks.size() - 1u -
                                         live->max_lag],
                        live->host_lag_wait_time))
        ++live->lag_waits;
      while (live->pump_marks.size() > live->max_lag)
        live->pump_marks.pop_front();
    }
  }
  live->host_pump_time += Clock::now() - start;
  if (live->stats)
    maybe_print_interval_stats(*live);
}

// Host thread: a synchronous snapshot at the end of the bytes written so far,
// into live->snap. False if the renderer could not take one.
static bool snapshot_now(Live& live) {
  const Clock::time_point start = Clock::now();
  bool ok;
  if (!live.threaded) {
    ok = take_efb_snapshot(live);
  } else {
    publish(live);
    std::unique_lock lock(live.queue_mutex);
    live.peek_done = false;
    live.peek_requested = true;
    lock.unlock();
    live.work_cv.notify_one();
    lock.lock();
    live.peek_cv.wait(lock, [&] { return live.peek_done; });
    ok = live.peek_ok;
  }
  live.host_peek_time += Clock::now() - start;
  ++live.peek_snapshots;
  if (!ok)
    ++live.peek_failures;
  return ok;
}

// Host thread, lagged mode: answer from the newest completed snapshot and make
// sure the next one is requested. Only the very first peek (nothing to answer
// from yet) takes a synchronous snapshot.
static int peek_efb_lagged(bool depth, std::uint32_t x, std::uint32_t y,
                           std::uint32_t* out) {
  Live& live = *g_live;
  bool have;
  {
    std::lock_guard lock(live.queue_mutex);
    // A snapshot from long before (the game stopped peeking for a while) is
    // not an answer: take a fresh one, once, when none is on its way.
    have = live.snap_ready_valid &&
           (live.lag_outstanding || live.xfb_copies - live.snap_ready_xfb <= kLagMaxAgeFrames);
  }
  if (!have) {
    if (!snapshot_now(live))
      return 0;
    std::lock_guard lock(live.queue_mutex);
    std::swap(live.snap_ready, live.snap);
    live.snap_ready_valid = true;
    live.snap_ready_xfb = live.xfb_copies;
  }
  // Request the next snapshot at the end of the stream written so far.
  bool want;
  {
    std::lock_guard lock(live.queue_mutex);
    want = !live.lag_outstanding;
  }
  if (want) {
    if (live.threaded)
      publish(live); // the request position must fall on a chunk boundary
    {
      std::lock_guard lock(live.queue_mutex);
      if (!live.lag_outstanding) {
        live.lag_outstanding = true;
        live.lag_req = true;
        live.lag_req_pos = live.published;
        live.lag_req_xfb = live.xfb_copies;
        live.lag_req_gen = live.stream_gen;
        ++live.lag_requests;
      }
    }
    live.work_cv.notify_one();
  }
  std::lock_guard lock(live.queue_mutex);
  const aurora::gfx::EfbSnapshot& snap = live.snap_ready;
  if (x >= snap.width || y >= snap.height)
    return 0;
  const std::size_t index = static_cast<std::size_t>(y) * snap.width + x;
  *out = depth ? snap.depth[index] : snap.color[index];
  const unsigned long long age = live.xfb_copies - live.snap_ready_xfb;
  ++live.lag_answers;
  live.lag_age_sum += age;
  live.lag_age_max = std::max(live.lag_age_max, age);
  if (live.peek_trace && live.peek_trace_lines++ < 3000)
    std::fprintf(stderr, "[peek] %c %u %u = %08x xfb=%llu age=%llu draws_since_xfb=%u tex_copies_since_xfb=%u\n",
                 depth ? 'Z' : 'C', x, y, *out, live.xfb_copies, age,
                 live.draws_since_xfb, live.copies_since_xfb);
  return 1;
}

// One EFB sample on the logical grid; 0 if there is no snapshot to read.
static int peek_efb(bool depth, std::uint32_t x, std::uint32_t y,
                    std::uint32_t* out) {
  Live* live = g_live;
  if (live == nullptr || out == nullptr)
    return 0;
  ++live->peek_calls;
  if (live->peek_lagged && live->threaded)
    return peek_efb_lagged(depth, x, y, out);
  if (live->snap_valid && live->snap_seq == live->efb_seq) {
    ++live->peek_hits;
  } else {
    const bool ok = snapshot_now(*live);
    live->snap_valid = ok;
    live->snap_seq = live->efb_seq;
    if (!ok)
      return 0;
  }
  const aurora::gfx::EfbSnapshot& snap = live->snap;
  if (x >= snap.width || y >= snap.height)
    return 0;
  const std::size_t index = static_cast<std::size_t>(y) * snap.width + x;
  *out = depth ? snap.depth[index] : snap.color[index];
  if (live->peek_trace && live->peek_trace_lines++ < 3000)
    std::fprintf(stderr, "[peek] %c %u %u = %08x xfb=%llu draws_since_xfb=%u tex_copies_since_xfb=%u\n",
                 depth ? 'Z' : 'C', x, y, *out, live->xfb_copies,
                 live->draws_since_xfb, live->copies_since_xfb);
  return 1;
}

GXLIVE_API int gxlive_peek_color(uint32_t x, uint32_t y, uint32_t* out_argb) {
  return peek_efb(false, x, y, out_argb);
}

GXLIVE_API int gxlive_peek_depth(uint32_t x, uint32_t y, uint32_t* out_z24) {
  return peek_efb(true, x, y, out_z24);
}

GXLIVE_API void gxlive_drain_for_test(void) {
  Live* live = g_live;
  if (live == nullptr || !live->threaded)
    return;
  publish(*live);
  wait_consumed(*live, live->published, live->host_drain_time);
  ++live->drains;
}

GXLIVE_API uint64_t gxlive_frames_presented(void) {
  return g_live != nullptr ? g_live->frames.load(std::memory_order_acquire) : 0u;
}

GXLIVE_API int gxlive_should_quit(void) {
  Live* live = g_live;
  if (live == nullptr)
    return 0;
  return live->quit.load(std::memory_order_relaxed) ? 1 : 0;
}

GXLIVE_API const char* gxlive_last_error(void) {
  Live* live = g_live;
  if (live == nullptr)
    return nullptr;
  std::lock_guard lock(live->error_mutex);
  if (!live->has_error)
    return nullptr;
  live->error_copy = live->last_error;
  return live->error_copy.c_str();
}

GXLIVE_API void gxlive_shutdown(void) {
  Live* live = g_live;
  if (live == nullptr)
    return;
  if (live->threaded) {
    // The render thread finishes what was written, then tears Aurora down.
    publish(*live);
    {
      std::lock_guard lock(live->queue_mutex);
      live->stop = true;
    }
    live->work_cv.notify_one();
    live->render_thread.join();
    if (live->stats)
      print_host_stats(*live);
  } else {
    if (live->stats)
      print_render_stats(*live);
    else if (live->errors > 1u)
      std::fprintf(stderr, "gxlive: %llu frontend/sink errors in total\n",
                   live->errors);
    dol_aurora_shutdown();
  }
  g_live = nullptr;
  delete live;
}

} // extern "C"
