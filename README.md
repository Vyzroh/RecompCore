# RecompCore

## About this fork

This is Vyzroh's fork of [ExpansionPak/RecompCore](https://github.com/ExpansionPak/RecompCore), used by the [Super Mario Galaxy 2 recomp](https://github.com/Vyzroh/smg2-recomp). Its changes are on the `smg2-native` branch. The goal is to run the game with no emulation: first the CPU (done), then each hardware piece in turn, starting with the renderer. It differs from upstream in these ways:

**CPU: no PowerPC emulation**
- `RECOMPCORE_NATIVE_ONLY` builds the core without Jit64, JitArm64, the cached interpreter or the interpreter, so StaticRecomp is the only CPU core.
- Strict mode is always on in native-only builds; elsewhere it is set by `StaticRecompFallback`, or `STATICRECOMP_FALLBACK=0`. Code the module lacks stops the game with a report instead of being emulated.
- Exception vectors get real-mode PC mapping. Guest cycles are flushed before timer reads. HID0.ICFI and real-mode `icbi` retire native chunks.
- A native exception ends the burst, so its handler starts from a full sync.
- `CBoot::RunNativeWiiApploader` replaces interpreting the disc's apploader.
- `STATICRECOMP_REPORT` reports fallback and JIT-entry counters. `STATICRECOMP_WATCHDOG` turns on an optional hang watchdog.
- `DolRecomp` points at [Vyzroh/DolRecomp](https://github.com/Vyzroh/DolRecomp) (`smg2-native`).

**Graphics test tools**
- `CountFifoFramePrimitives` (FifoPlaybackAnalyzer) gives Dolphin's per-frame primitive, vertex and vertex byte counts for a FIFO log.

**Input**
- InputOverrider adds `WIIMOTE_SHAKE` and `NUNCHUK_SHAKE`, and `EmulateShake` honours them, so scripts can shake the Wii Remote and Nunchuk.

**GXRuntime (native renderer)**
- `GuestMemory` gives the replayers a MEM2 bank at 0x10000000. `dff2dolt` keeps MEM2 updates, so Wii FIFO logs replay; they used to fail at the first texture.
- The offline tools build on Windows. The fixes are an `_fseeki64` shim in `dvd.c`, a `setenv` shim, and Dawn's member order in `gxcore_draw.cpp`.
- Larger per-frame staging buffers in Aurora: uniform 128 MB, vertex, index and storage 32 MB, texture upload 48 MB. A Super Mario Galaxy 2 hub frame needs about 50 MB of uniforms. An overflow now reports the size it needed.
- A texgen that reads a texture coordinate the vertex format omits now reads zero instead of aborting.
- `DOLGX_LOG` and `DOLGX_LOG_RECORDS` add diagnostics to `dolgx_replay --pixels`.
- Known gap: the display copy (EFB to XFB) is still a stub, so pixel replay does not show the game's image yet.


todo: explain the goals here or smth