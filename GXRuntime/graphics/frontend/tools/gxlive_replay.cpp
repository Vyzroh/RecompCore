// SPDX-License-Identifier: GPL-3.0-or-later
// gxlive_replay — drives gxlive.dll from a .dolt trace through the DLL API
// only, the way a game host would: it owns the guest RAM (24 MiB MEM1 +
// 64 MiB MEM2), writes MEM_UPDATE records into it as the CPU would have, and
// feeds the FIFO bytes. CALL_DL / SET_ARRAY records (Aurora-recorded traces)
// become the raw FIFO commands the game would have written (0x40 CALL_DL with
// the list placed in guest RAM, CP array base/stride loads). FRAME_BEGIN only
// pumps the window: frames are presented by the display copies in the FIFO.
// gxlive renders on its own thread and reads guest RAM late, so before every
// RAM write (MEM_UPDATE, CALL_DL list, --scribble) the replay waits for the
// render thread to consume what was written so far (gxlive_drain_for_test):
// the output is the same as a synchronous feed's.
//
// gxlive_replay <log>.dolt [--png-dir DIR] [--png-every N] [--batch BYTES]
//               [--inject OFFSET:HEX] [--scribble FRAME:ADDR:SIZE] [--no-drain]
//   --batch    FIFO bytes per gxlive_write_fifo call (default 32, the size of
//              a write-gather burst; 0 = one call per run of FIFO records)
//   --inject   test the resync: insert raw bytes (hex) into the FIFO stream
//              before stream byte OFFSET (repeatable)
//   --scribble test the live RAM path: at trace frame FRAME the "CPU"
//              overwrites guest RAM [ADDR, ADDR+SIZE) with a pattern
//              (e.g. over an EFB copy destination; repeatable)
//   --no-drain timing only: write RAM without waiting for the render thread,
//              like a live host (frames may differ from the synchronous feed)
// Prints the host ("game") thread time per frame: inside gxlive_write_fifo,
// inside gxlive_pump (the lag limit's waits) and, separately, the test-only
// drains. GXLIVE_STATS=1 adds the render thread's time per frame.

#include "gxruntime/aurora_recomp/gxlive.h"
#include "gxruntime/aurora_recomp/trace.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

#ifdef _WIN32
static inline int setenv(const char* name, const char* value, int) {
  return _putenv_s(name, value);
}
#endif

namespace {

namespace trace = gxruntime::aurora_recomp::trace;
using Clock = std::chrono::steady_clock;

// The writes are timed per call (~65k per busy frame); two steady_clock reads
// would cost more than a queued write, so they use the TSC, scaled to ms
// against steady_clock over the run.
inline std::uint64_t cycle_count() {
#if defined(_M_X64) || defined(__x86_64__)
  return __rdtsc();
#else
  return static_cast<std::uint64_t>(Clock::now().time_since_epoch().count());
#endif
}

constexpr std::uint32_t kMem1Size = 0x01800000u;
constexpr std::uint32_t kMem2Base = 0x10000000u;
constexpr std::uint32_t kMem2Size = 0x04000000u;
constexpr std::uint32_t kPhysicalMask = 0x1FFFFFFFu;

struct Host {
  std::vector<std::uint8_t> mem1;
  std::vector<std::uint8_t> mem2;

  std::uint8_t* at(std::uint32_t address, std::size_t size) {
    const std::uint32_t physical = address & kPhysicalMask;
    if (physical < mem1.size() && size <= mem1.size() - physical)
      return mem1.data() + physical;
    if (physical >= kMem2Base && physical - kMem2Base < mem2.size() &&
        size <= mem2.size() - (physical - kMem2Base))
      return mem2.data() + (physical - kMem2Base);
    return nullptr;
  }
};

void push_be32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v >> 24));
  out.push_back(static_cast<std::uint8_t>(v >> 16));
  out.push_back(static_cast<std::uint8_t>(v >> 8));
  out.push_back(static_cast<std::uint8_t>(v));
}

} // namespace

int main(int argc, char** argv) {
  const char* trace_path = nullptr;
  const char* png_dir = nullptr;
  const char* png_every = nullptr;
  std::size_t batch = 32u;
  bool drain = true;
  struct Inject {
    unsigned long long offset;
    std::vector<std::uint8_t> bytes;
  };
  struct Scribble {
    unsigned long long frame;
    std::uint32_t address, size;
  };
  std::vector<Inject> injects;
  std::vector<Scribble> scribbles;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--inject") == 0 && i + 1 < argc) {
      Inject inj{};
      char hex[512] = {};
      if (std::sscanf(argv[++i], "%llu:%511s", &inj.offset, hex) != 2)
        return 2;
      for (std::size_t k = 0; hex[k] != '\0' && hex[k + 1] != '\0'; k += 2) {
        const char pair[3] = {hex[k], hex[k + 1], '\0'};
        inj.bytes.push_back(static_cast<std::uint8_t>(std::strtoul(pair, nullptr, 16)));
      }
      injects.push_back(inj);
    } else if (std::strcmp(argv[i], "--scribble") == 0 && i + 1 < argc) {
      Scribble sc{};
      if (std::sscanf(argv[++i], "%llu:%x:%x", &sc.frame, &sc.address, &sc.size) != 3)
        return 2;
      scribbles.push_back(sc);
    } else if (std::strcmp(argv[i], "--png-dir") == 0 && i + 1 < argc)
      png_dir = argv[++i];
    else if (std::strcmp(argv[i], "--png-every") == 0 && i + 1 < argc)
      png_every = argv[++i];
    else if (std::strcmp(argv[i], "--no-drain") == 0)
      drain = false;
    else if (std::strcmp(argv[i], "--batch") == 0 && i + 1 < argc)
      batch = static_cast<std::size_t>(std::strtoul(argv[++i], nullptr, 10));
    else if (trace_path == nullptr && argv[i][0] != '-')
      trace_path = argv[i];
    else {
      std::fprintf(stderr,
                   "usage: gxlive_replay <log>.dolt [--png-dir DIR] "
                   "[--png-every N] [--batch BYTES]\n");
      return 2;
    }
  }
  if (trace_path == nullptr) {
    std::fprintf(stderr, "usage: gxlive_replay <log>.dolt [--png-dir DIR]\n");
    return 2;
  }

  trace::TraceReader reader;
  if (!reader.open(trace_path)) {
    std::fprintf(stderr, "gxlive_replay: cannot open trace %s\n", trace_path);
    return 2;
  }
  Host host;
  host.mem1.assign(reader.header().mem1_size != 0u ? reader.header().mem1_size
                                                   : kMem1Size,
                   0u);
  host.mem2.assign(kMem2Size, 0u);

  // The DLL takes its frame dump settings from the environment.
  if (png_dir != nullptr)
    setenv("GXLIVE_PNG_DIR", png_dir, 1);
  if (png_every != nullptr)
    setenv("GXLIVE_PNG_EVERY", png_every, 1);

  GxLiveConfig config{};
  config.struct_size = sizeof config;
  config.window_title = "gxlive_replay";
  config.window_width = 0;
  config.window_height = 0;
  config.vsync = 0;
  config.mem1 = host.mem1.data();
  config.mem1_size = static_cast<std::uint32_t>(host.mem1.size());
  config.mem2 = host.mem2.data();
  config.mem2_size = static_cast<std::uint32_t>(host.mem2.size());
  if (gxlive_init(&config) != 1) {
    std::fprintf(stderr, "gxlive_replay: gxlive_init failed\n");
    return 2;
  }

  // Host thread time per trace frame (FRAME_BEGIN starts the next one; the
  // logs have no draws between a display copy and the next FRAME_BEGIN):
  // inside gxlive_write_fifo, inside gxlive_pump, inside the drains.
  struct FrameCost {
    std::uint64_t write_cycles = 0;
    double pump_ms = 0.0, drain_ms = 0.0;
  };
  std::vector<FrameCost> frame_cost;
  unsigned long long trace_frames = 0;
  auto cost = [&]() -> FrameCost& {
    const std::size_t frame =
        trace_frames != 0u ? static_cast<std::size_t>(trace_frames - 1u) : 0u;
    if (frame_cost.size() <= frame)
      frame_cost.resize(frame + 1u);
    return frame_cost[frame];
  };
  auto since = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  std::vector<std::uint8_t> pending;
  unsigned long long write_calls = 0;
  unsigned long long drains = 0;
  const Clock::time_point run_start = Clock::now();
  const std::uint64_t run_start_cycles = cycle_count();
  // What an empty timed region reads (the timer's own cost), taken off every
  // write: per call it is about as large as a queued write.
  std::uint64_t timer_cycles = ~0ull;
  for (int k = 0; k < 100000; ++k) {
    const std::uint64_t a = cycle_count();
    const std::uint64_t b = cycle_count();
    timer_cycles = std::min<std::uint64_t>(timer_cycles, b - a);
  }
  auto write = [&](const std::uint8_t* bytes, std::size_t size) {
    const std::uint64_t start = cycle_count();
    gxlive_write_fifo(bytes, static_cast<std::uint32_t>(size));
    const std::uint64_t spent = cycle_count() - start;
    cost().write_cycles += spent > timer_cycles ? spent - timer_cycles : 0u;
    ++write_calls;
  };
  auto flush_pending = [&] {
    if (!pending.empty())
      write(pending.data(), pending.size());
    pending.clear();
  };
  // Everything written so far must be rendered before the "CPU" changes RAM.
  auto sync_ram = [&] {
    flush_pending();
    if (!drain)
      return;
    const Clock::time_point start = Clock::now();
    gxlive_drain_for_test();
    cost().drain_ms += since(start);
    ++drains;
  };
  auto pump = [&] {
    const Clock::time_point start = Clock::now();
    gxlive_pump();
    cost().pump_ms += since(start);
  };
  unsigned long long stream_pos = 0;
  auto feed = [&](const std::uint8_t* bytes, std::size_t size) {
    for (const Inject& inj : injects) {
      if (inj.offset >= stream_pos && inj.offset < stream_pos + size) {
        const std::size_t split = static_cast<std::size_t>(inj.offset - stream_pos);
        pending.insert(pending.end(), bytes, bytes + split);
        pending.insert(pending.end(), inj.bytes.begin(), inj.bytes.end());
        bytes += split;
        size -= split;
        stream_pos += split;
      }
    }
    stream_pos += size;
    pending.insert(pending.end(), bytes, bytes + size);
    if (batch != 0u && pending.size() >= batch) {
      const std::size_t whole = pending.size() - pending.size() % batch;
      for (std::size_t pos = 0; pos < whole; pos += batch)
        write(pending.data() + pos, batch);
      pending.erase(pending.begin(),
                    pending.begin() + static_cast<std::ptrdiff_t>(whole));
    }
  };

  int exit_code = 0;
  trace::RecordView record;
  while (reader.next(record)) {
    switch (record.kind) {
    case trace::RecordKind::FrameBegin:
      pump(); // the VI that ends the frame
      ++trace_frames;
      for (const Scribble& sc : scribbles) {
        if (sc.frame != trace_frames)
          continue;
        sync_ram();
        if (std::uint8_t* dst = host.at(sc.address, sc.size))
          for (std::uint32_t k = 0; k < sc.size; ++k)
            dst[k] = static_cast<std::uint8_t>(0x5Au ^ k ^ (k >> 8));
      }
      break;
    case trace::RecordKind::GxWrite: {
      std::uint8_t size = 0;
      std::uint64_t value = 0;
      if (!trace::decode_gx_write(record, size, value) || size == 0u || size > 8u) {
        std::fprintf(stderr, "gxlive_replay: malformed GX_WRITE\n");
        exit_code = 1;
        break;
      }
      std::uint8_t bytes[8];
      for (unsigned i = 0; i < size; ++i)
        bytes[i] = static_cast<std::uint8_t>(value >> ((size - 1u - i) * 8u));
      feed(bytes, size);
      break;
    }
    case trace::RecordKind::MemUpdate: {
      std::uint32_t address = 0;
      std::span<const std::uint8_t> bytes;
      if (!trace::decode_mem_update(record, address, bytes)) {
        std::fprintf(stderr, "gxlive_replay: malformed MEM_UPDATE\n");
        exit_code = 1;
        break;
      }
      // The CPU writes RAM between GX writes: everything before it goes first.
      sync_ram();
      std::uint8_t* dst = host.at(address, bytes.size());
      if (dst != nullptr)
        std::memcpy(dst, bytes.data(), bytes.size());
      break;
    }
    case trace::RecordKind::CallDisplayList: {
      std::uint32_t address = 0;
      std::span<const std::uint8_t> bytes;
      if (!trace::decode_call_display_list(record, address, bytes)) {
        std::fprintf(stderr, "gxlive_replay: malformed CALL_DL\n");
        exit_code = 1;
        break;
      }
      sync_ram();
      std::uint8_t* dst = host.at(address, bytes.size());
      if (dst != nullptr && !bytes.empty()) {
        std::memcpy(dst, bytes.data(), bytes.size());
        std::vector<std::uint8_t> cmd{0x40u};
        push_be32(cmd, address);
        push_be32(cmd, static_cast<std::uint32_t>(bytes.size()));
        feed(cmd.data(), cmd.size());
      }
      break;
    }
    case trace::RecordKind::SetArray: {
      std::uint8_t attr = 0;
      std::uint32_t address = 0;
      std::uint16_t stride = 0;
      if (!trace::decode_set_array(record, attr, address, stride) || attr >= 16u) {
        std::fprintf(stderr, "gxlive_replay: malformed SET_ARRAY\n");
        exit_code = 1;
        break;
      }
      std::vector<std::uint8_t> cmd;
      cmd.push_back(0x08u);
      cmd.push_back(static_cast<std::uint8_t>(0xA0u + attr));
      push_be32(cmd, address);
      cmd.push_back(0x08u);
      cmd.push_back(static_cast<std::uint8_t>(0xB0u + attr));
      push_be32(cmd, stride);
      feed(cmd.data(), cmd.size());
      break;
    }
    default:
      break; // PRESENT_STATS etc.: the FIFO's display copies present
    }
    if (exit_code != 0 || gxlive_should_quit())
      break;
  }
  flush_pending();
  pump();
  gxlive_drain_for_test(); // not timed: the render thread finishing up
  const double ms_per_cycle =
      std::chrono::duration<double, std::milli>(Clock::now() - run_start).count() /
      static_cast<double>(std::max<std::uint64_t>(cycle_count() - run_start_cycles, 1u));

  const std::uint64_t presented = gxlive_frames_presented();
  std::printf("gxlive_replay: trace frames=%llu presented=%llu write calls=%llu "
              "drains=%llu\n",
              trace_frames, static_cast<unsigned long long>(presented),
              write_calls, drains);
  double sum = 0.0, worst = 0.0, pump_sum = 0.0, drain_sum = 0.0;
  std::size_t counted = 0;
  for (std::size_t f = 0; f < frame_cost.size(); ++f) {
    const FrameCost& c = frame_cost[f];
    const double write_ms = static_cast<double>(c.write_cycles) * ms_per_cycle;
    std::printf("gxlive_replay: frame %zu write_fifo %.3f ms pump %.3f ms "
                "drain %.3f ms\n",
                f + 1u, write_ms, c.pump_ms, c.drain_ms);
    // Frame 1 compiles pipelines and fills caches; the tail after the last
    // display copy is not a whole frame.
    if (f >= 1u && f < presented) {
      sum += write_ms;
      worst = std::max(worst, write_ms);
      pump_sum += c.pump_ms;
      drain_sum += c.drain_ms;
      ++counted;
    }
  }
  if (counted != 0u) {
    const double n = static_cast<double>(counted);
    std::printf("gxlive_replay: write_fifo mean %.3f ms/frame, worst %.3f "
                "(frames 2..%llu)\n",
                sum / n, worst, static_cast<unsigned long long>(presented));
    std::printf("gxlive_replay: host thread write_fifo+pump %.3f ms/frame "
                "(pump %.3f), test drains %.3f ms/frame\n",
                (sum + pump_sum) / n, pump_sum / n, drain_sum / n);
  }
  if (const char* error = gxlive_last_error()) {
    std::printf("gxlive_replay: last error: %s\n", error);
    exit_code = exit_code != 0 ? exit_code : 1;
  }
  std::fflush(stdout);
  gxlive_shutdown();
  return exit_code;
}
