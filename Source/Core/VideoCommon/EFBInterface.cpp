// Copyright 2025 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "VideoCommon/EFBInterface.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>

#include "Common/MsgHandler.h"

#include "Core/Config/ConfigManager.h"
#include "Core/CoreTiming.h"
#include "Core/System.h"

#include "VideoCommon/AsyncRequests.h"
#include "VideoCommon/FramebufferManager.h"
#include "VideoCommon/PixelEngine.h"
#include "VideoCommon/Statistics.h"
#include "VideoCommon/VideoBackendBase.h"
#include "VideoCommon/VideoCommon.h"
#include "VideoCommon/VideoConfig.h"

std::unique_ptr<EFBInterfaceBase> g_efb_interface;

// SMG2: SMG2_EFB_PEEK_STATS=1 prints a peek summary every ~2 s of guest time,
// SMG2_EFB_PEEK_LOG=<file> logs every peek as "field kind x y value". Both
// are off by default.
namespace
{
struct PeekStats
{
  bool stats = std::getenv("SMG2_EFB_PEEK_STATS") != nullptr;
  std::FILE* log = nullptr;
  unsigned long long log_lines = 0;
  u64 window_start = 0;
  u64 window_color = 0, window_depth = 0, total_color = 0, total_depth = 0;
  u16 min_x = 0xFFFF, max_x = 0, min_y = 0xFFFF, max_y = 0;
  std::set<u32> distinct;
  std::set<u64> fields_with_peeks;
  u64 first_field = 0;

  PeekStats()
  {
    if (const char* path = std::getenv("SMG2_EFB_PEEK_LOG"); path != nullptr && path[0] != '\0')
      log = std::fopen(path, "w");
  }
  ~PeekStats()
  {
    if (log)
      std::fclose(log);
  }

  void Note(bool depth, u16 x, u16 y, u32 value)
  {
    if (!stats && !log)
      return;
    const u64 ticks = Core::System::GetInstance().GetCoreTiming().GetTicks();
    const u64 field = ticks / 8100000u; // ~486 MHz / 60 Hz
    if (log && log_lines < 400000)
    {
      std::fprintf(log, "%llu %c %u %u %08x\n", static_cast<unsigned long long>(field),
                   depth ? 'Z' : 'C', x, y, value);
      ++log_lines;
    }
    if (!stats)
      return;
    if (window_start == 0)
      window_start = ticks;
    (depth ? window_depth : window_color)++;
    (depth ? total_depth : total_color)++;
    min_x = std::min(min_x, x);
    max_x = std::max(max_x, x);
    min_y = std::min(min_y, y);
    max_y = std::max(max_y, y);
    distinct.insert((u32(y) << 16) | x);
    fields_with_peeks.insert(field);
    if (ticks - window_start >= 972000000ull) // ~2 s
    {
      const double fields = double(ticks - window_start) / 8100000.0;
      std::fprintf(stderr,
                   "[efbpeek] %.0f fields: color=%llu depth=%llu (%.2f/field) fields-with-peeks=%zu "
                   "x=[%u,%u] y=[%u,%u] distinct-xy=%zu total color=%llu depth=%llu\n",
                   fields, static_cast<unsigned long long>(window_color),
                   static_cast<unsigned long long>(window_depth),
                   double(window_color + window_depth) / fields, fields_with_peeks.size(), min_x,
                   max_x, min_y, max_y, distinct.size(),
                   static_cast<unsigned long long>(total_color),
                   static_cast<unsigned long long>(total_depth));
      std::fflush(stderr);
      window_start = ticks;
      window_color = window_depth = 0;
      min_x = min_y = 0xFFFF;
      max_x = max_y = 0;
      distinct.clear();
      fields_with_peeks.clear();
    }
  }
};

PeekStats& GetPeekStats()
{
  static PeekStats stats;
  return stats;
}
}  // namespace

EFBInterfaceBase::~EFBInterfaceBase() = default;

bool EFBInterfaceBase::ShouldSkipAccess(u16 x, u16 y) const
{
  return !g_ActiveConfig.bEFBAccessEnable || x >= EFB_WIDTH || y >= EFB_HEIGHT;
}

void HardwareEFBInterface::ReinterpretPixelData(EFBReinterpretType convtype)
{
  g_framebuffer_manager->ReinterpretPixelData(convtype);
}

u32 HardwareEFBInterface::PeekColorInternal(u16 x, u16 y)
{
  u32 color = AsyncRequests::GetInstance()->PushBlockingEvent([&] {
    INCSTAT(g_stats.this_frame.num_efb_peeks);
    return g_framebuffer_manager->PeekEFBColor(x, y);
  });

  // a little-endian value is expected to be returned
  color = ((color & 0xFF00FF00) | ((color >> 16) & 0xFF) | ((color << 16) & 0xFF0000));

  if (bpmem.zcontrol.pixel_format == PixelFormat::RGBA6_Z24)
  {
    color = RGBA8ToRGBA6ToRGBA8(color);
  }
  else if (bpmem.zcontrol.pixel_format == PixelFormat::RGB565_Z16)
  {
    color = RGBA8ToRGB565ToRGBA8(color);
  }
  if (bpmem.zcontrol.pixel_format != PixelFormat::RGBA6_Z24)
  {
    color |= 0xFF000000;
  }

  return color;
}

u32 EFBInterfaceBase::PeekColor(u16 x, u16 y)
{
  if (ShouldSkipAccess(x, y))
    return 0;

  u32 color = PeekColorInternal(x, y);
  u32 result;

  // check what to do with the alpha channel (GX_PokeAlphaRead)
  PixelEngine::AlphaReadMode alpha_read_mode =
      Core::System::GetInstance().GetPixelEngine().GetAlphaReadMode();

  if (alpha_read_mode == PixelEngine::AlphaReadMode::ReadNone)
  {
    result = color;
  }
  else if (alpha_read_mode == PixelEngine::AlphaReadMode::ReadFF)
  {
    result = color | 0xFF000000;
  }
  else
  {
    if (alpha_read_mode != PixelEngine::AlphaReadMode::Read00)
    {
      PanicAlertFmt("Invalid PE alpha read mode: {}", static_cast<u16>(alpha_read_mode));
    }
    result = color & 0x00FFFFFF;
  }
  GetPeekStats().Note(false, x, y, result);
  return result;
}

u32 HardwareEFBInterface::PeekDepthInternal(u16 x, u16 y)
{
  float depth = AsyncRequests::GetInstance()->PushBlockingEvent([&] {
    INCSTAT(g_stats.this_frame.num_efb_peeks);
    return g_framebuffer_manager->PeekEFBDepth(x, y);
  });

  // Depth buffer is inverted for improved precision near far plane
  if (!g_backend_info.bSupportsReversedDepthRange)
    depth = 1.0f - depth;

  // Convert to 24bit depth
  u32 z24depth = std::clamp<u32>(static_cast<u32>(depth * 16777216.0f), 0, 0xFFFFFF);

  if (bpmem.zcontrol.pixel_format == PixelFormat::RGB565_Z16)
  {
    // When in RGB565_Z16 mode, EFB Z peeks return a 16bit value, which is presumably a
    // resolved sample from the MSAA buffer.
    // Dolphin doesn't currently emulate the 3 sample MSAA mode (and potentially never will)
    // it just transparently upgrades the framebuffer to 24bit depth and color and whatever
    // level of MSAA and higher Internal Resolution the user has configured.

    // This is mostly transparent, unless the game does an EFB read.
    // But we can simply convert the 24bit depth on the fly to the 16bit depth the game expects.

    return CompressZ16(z24depth, bpmem.zcontrol.zformat);
  }

  return z24depth;
}

u32 EFBInterfaceBase::PeekDepth(u16 x, u16 y)
{
  if (ShouldSkipAccess(x, y))
    return 0;

  const u32 result = PeekDepthInternal(x, y);
  GetPeekStats().Note(true, x, y, result);
  return result;
}

void HardwareEFBInterface::PokeColor(u16 x, u16 y, u32 poke_data)
{
  if (ShouldSkipAccess(x, y))
    return;

  // Convert to expected format (BGRA->RGBA)
  // TODO: Check alpha, depending on mode?
  const u32 color =
      ((poke_data & 0xFF00FF00) | ((poke_data >> 16) & 0xFF) | ((poke_data << 16) & 0xFF0000));

  AsyncRequests::GetInstance()->PushEvent([x, y, color] {
    INCSTAT(g_stats.this_frame.num_efb_pokes);
    g_framebuffer_manager->PokeEFBColor(x, y, color);
  });
}

void HardwareEFBInterface::PokeDepth(u16 x, u16 y, u32 poke_data)
{
  if (ShouldSkipAccess(x, y))
    return;

  // Convert to floating-point depth.
  float depth = float(poke_data & 0xFFFFFF) / 16777216.0f;
  if (!g_backend_info.bSupportsReversedDepthRange)
    depth = 1.0f - depth;

  AsyncRequests::GetInstance()->PushEvent([x, y, depth] {
    INCSTAT(g_stats.this_frame.num_efb_pokes);
    g_framebuffer_manager->PokeEFBDepth(x, y, depth);
  });
}
