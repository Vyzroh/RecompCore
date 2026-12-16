/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef GXRUNTIME_AURORA_RECOMP_GXLIVE_H
#define GXRUNTIME_AURORA_RECOMP_GXLIVE_H

/*
 * gxlive: the gxcore renderer (the dolgx_replay --core pipeline) as a live
 * library. A host (the game runner) feeds it the guest's raw GX FIFO stream;
 * textures, vertex arrays and display lists are read in place from the host's
 * guest RAM through the mem1/mem2 pointers. Every display copy (EFB copy to
 * XFB) presents one frame in the gxlive window.
 *
 * All calls on the thread that called gxlive_init (the host thread). Plain C;
 * no C++ types cross the boundary.
 *
 * Threading: the window, the GPU device and all rendering live on a render
 * thread the library owns. gxlive_write_fifo only queues the bytes;
 * the render thread parses and draws them later, reading guest RAM at that
 * time (as Dolphin's dual-core mode does). gxlive_pump is the backpressure
 * point: it returns once the render thread has consumed everything written
 * before the GXLIVE_MAX_LAG'th previous pump, so with the default lag of 1 the
 * render thread reads RAM the game wrote at most one VI earlier. A host that
 * rewrites a buffer within a VI of the draw that used it can see that draw
 * render with the new contents.
 *
 * Environment: GXLIVE_PNG_DIR=<dir> dumps presented frames as
 * frame_NNNNN.png (the XFB, as dolgx_replay --core --png-dir writes it; reads
 * the frame back, so it stalls), GXLIVE_PNG_EVERY=n keeps every nth frame.
 * GXLIVE_STATS=1 prints the frontend/texture counters and the host/render
 * thread time per frame at shutdown, and a cost line every ~5 s from
 * gxlive_pump. GXLIVE_MAX_LAG=n (0..8, default 1) is the lag limit in pumps;
 * 0 waits for the render thread at every pump. GXLIVE_SYNC=1 renders on the
 * host thread inside gxlive_write_fifo (no render thread), for debugging.
 */

#include <stdint.h>

#if defined(_WIN32)
#if defined(GXLIVE_BUILD)
#define GXLIVE_API __declspec(dllexport)
#else
#define GXLIVE_API __declspec(dllimport)
#endif
#else
#define GXLIVE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GxLiveConfig {
  uint32_t struct_size;                 /* sizeof(GxLiveConfig) */
  const char* window_title;
  uint32_t window_width, window_height; /* 0 = 1024x768 */
  int vsync;
  uint8_t* mem1;
  uint32_t mem1_size; /* host pointer for guest physical 0x00000000 (24 MB on Wii) */
  uint8_t* mem2;
  uint32_t mem2_size; /* host pointer for guest physical 0x10000000 (64 MB), NULL on GameCube */
} GxLiveConfig;

/* 1 = ok. Starts the render thread, which creates the window and GPU device
 * (with GXLIVE_SYNC=1: on the calling thread). */
GXLIVE_API int gxlive_init(const GxLiveConfig* config);
/* Raw GX FIFO bytes in stream order, any split (partial commands allowed).
 * Copies them into the render thread's queue and returns; blocks only if
 * 64 MiB are queued (a host that never pumps). */
GXLIVE_API void gxlive_write_fifo(const uint8_t* bytes, uint32_t size);
/* Host thread: start a fresh stream when the FIFO tap is (re)installed or after
 * a save-state load. Clears the host expander's partial command and CP state,
 * and drops the render thread's buffered partial command at the end of the
 * bytes written so far. If unknown_boundary is non-zero, incoming bytes are
 * dropped until a complete BP write of register 0x52 (61 52 xx xx xx) has been
 * seen; the stream starts right after it. */
GXLIVE_API void gxlive_reset_stream(int unknown_boundary);
/* Call once per guest VI. Hands queued bytes to the render thread and waits
 * while it is more than GXLIVE_MAX_LAG pumps behind (the limit counts pumps,
 * so pumping more often shortens it). Window events are pumped on the render
 * thread. */
GXLIVE_API void gxlive_pump(void);
/* Test hosts only (gxlive_replay): returns once the render thread has
 * consumed every byte written so far, so the host may then change guest RAM
 * as if rendering were synchronous. A no-op with GXLIVE_SYNC=1. */
GXLIVE_API void gxlive_drain_for_test(void);
/* EFB peeks (host thread, on the logical 640x528 EFB grid). They see every
 * draw written before the call: the call waits for the render thread to
 * consume the queued stream, then reads one cached EFB snapshot (colour and Z24
 * read back together); the snapshot is reused until the stream draws or copies
 * again. Returns 1 and stores the value, 0 if there is nothing to read (not
 * initialized, x/y outside the EFB, readback failed).
 * color: a<<24 | r<<16 | g<<8 | b, as Dolphin's PeekColorInternal returns it
 * before the pixel format conversion. depth: Z24 (0..0xFFFFFF). */
GXLIVE_API int gxlive_peek_color(uint32_t x, uint32_t y, uint32_t* out_argb);
GXLIVE_API int gxlive_peek_depth(uint32_t x, uint32_t y, uint32_t* out_z24);
/* Number of XFB presents so far (by the render thread; lags the writes). */
GXLIVE_API uint64_t gxlive_frames_presented(void);
/* 1 after the user closed the gxlive window. */
GXLIVE_API int gxlive_should_quit(void);
/* NULL if none; the most recent frontend/sink failure text. The string stays
 * valid until the next gxlive_last_error or gxlive_shutdown call. */
GXLIVE_API const char* gxlive_last_error(void);
GXLIVE_API void gxlive_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
