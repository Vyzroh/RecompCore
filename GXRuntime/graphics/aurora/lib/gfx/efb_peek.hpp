#pragma once

#include "common.hpp"

#include <cstdint>
#include <vector>

// GXRuntime recomp patch: synchronous CPU snapshot of the EFB (colour and Z24)
// for EFB peeks (gxlive_peek_*). One compute pass samples the EFB at the
// logical EFB grid (vi::configured_fb_size, same mapping as depth_peek) into a
// storage buffer that is copied to a readback buffer.
namespace aurora::gfx::efb_peek {

// Flag that the next encoded peek pass should capture. Recording thread.
void arm() noexcept;

// Render worker, after a pass that has been flagged: sample the EFB.
void encode(const wgpu::CommandEncoder& cmd, const wgpu::TextureView& colorView,
            const wgpu::TextureView& depthView, wgpu::Extent3D sourceSize, uint32_t msaaSamples) noexcept;

// Render worker, after the queue submit: start mapping the readback buffer.
void after_submit() noexcept;

// Recording thread: true once the map completed; moves the data out.
bool take(EfbSnapshot& out) noexcept;

// Recording thread: 2 = data ready, 1 = still pending, 0 = failed.
int status() noexcept;

// Recording thread: drop an unfinished request (error path).
void cancel() noexcept;

void shutdown() noexcept;

} // namespace aurora::gfx::efb_peek
