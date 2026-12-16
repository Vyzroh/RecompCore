// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Pieces of the gxcore frame path shared by dolgx_replay --core and gxlive.dll
// (the live library): guest RAM resolution, the XFB crop of a frame readback,
// pixel digests and the exit diagnostics. One copy so the live renderer and
// the offline replay cannot drift apart.

#include "gxruntime/aurora_recomp/guest_memory.hpp"
#include "gxruntime/aurora_recomp/retail_gx_frontend.hpp"
#include "gxruntime/gxcore/gxcore.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gxruntime::aurora_recomp::gxcore_frame {

// Logical EFB size the draws are mapped from: Dolphin / Wii hardware EFB is
// 640x528 (games render into hidden rows 464..528 via BP 0x59 scissor offset
// for off-screen effects while copying 640x456 to XFB).
constexpr float kLogicalEfbWidth = 640.0f;
constexpr float kLogicalEfbHeight = 528.0f;

std::uint64_t fnv1a(const std::uint8_t* data, std::size_t size);

// DolGuestAddressResolver callback over a GuestMemory (user = GuestMemory*):
// guest address -> physical -> MEM1 or MEM2, anything else rejected.
bool guest_memory_resolver(void* user, u32 address, u32 size,
                           DolGuestAddressSpace space,
                           DolGuestResourceKind resource,
                           DolGuestResolvedRange* out);

// The image Dolphin presents is the game's display copy (XFB), not the whole
// EFB target: crop the copy's source rect out of a width x height readback of
// the logical EFB and box-filter it to the XFB size (see the .cpp).
std::vector<std::uint8_t> crop_to_xfb(const std::uint8_t* rgba, u32 width,
                                      u32 height,
                                      const gxruntime::gxcore::EfbCopyCommand& c,
                                      u32& out_w, u32& out_h);

// XFB source rect of a display copy in normalized frame-buffer coordinates
// (u0, v0, u1, v1), the same rect crop_to_xfb reads; for a GPU-side crop.
void xfb_source_rect(const gxruntime::gxcore::EfbCopyCommand& c, float out[4]);

void print_gap_counters(const char* tag, const gxruntime::gxcore::GapCounters& c);

std::string frontend_error_detail(const RetailGxFrontend& frontend);

} // namespace gxruntime::aurora_recomp::gxcore_frame
