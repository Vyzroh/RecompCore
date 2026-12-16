// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// gxcore consumer side: accumulates the normalized packet stream's
// register state (BP regs, CP VCD/VAT) and turns each span-complete
// ConsumedDraw into a DrawPlan — decoded vertices (Dolphin VertexLoader
// semantics), topology indices, packed uniforms, pipeline key. Headless: the
// GPU submission layer lives in the fork (lib/gfx/gxcore_draw.*).

#include "gxruntime/gxcore/shader.hpp"

#include "gxruntime/aurora_recomp/render_sink.hpp"

#include <cstdint>

namespace gxruntime::gxcore {

// Loud-counter taxonomy for everything the slice does not implement yet.
// Consumers print non-zero counters after a replay; a growing counter is the
// demand signal that schedules the S13-S16 module work.
struct GapCounters {
  unsigned long long draws_planned = 0;
  unsigned long long draws_skipped = 0;         // plan.ok == false
  unsigned long long cull_all_draws = 0;        // culled by state, not a gap
  unsigned long long missing_vcd = 0;           // draw before VCD/VAT seen
  unsigned long long vertex_decode_failures = 0;
  unsigned long long unsupported_texgen = 0;    // emboss/SRTG or >kMaxTexGens
  unsigned long long per_vertex_tex_mtx = 0;    // TEXMTXIDX attrs (stubbed)
  unsigned long long unresolved_tex_matrix = 0; // matrix rows never written
  unsigned long long normals_ignored = 0;       // decoded past, not lit (S15)
  unsigned long long lighting_ignored = 0;      // chanctrl wants lighting (S15)
  unsigned long long tlut_texture = 0;          // C4/C8/C14X2 binds (S13)
  unsigned long long alpha_compare_ignored = 0; // BP 0xF3 non-always, no TEV
  unsigned long long tev_stages_over = 0;        // numtevstages > kMaxTevStages
  unsigned long long tev_multi_texmap = 0;       // stage reads texmap != 0
  unsigned long long efb_copy_ignored = 0;      // BP 0x52 copies, no observer
  unsigned long long efb_copies = 0;            // EFB copies performed (S16)
  unsigned long long efb_copy_depth = 0;        // of which Z-source (PE Z24)
  unsigned long long efb_display_copies = 0;    // GXCopyDisp (clear-only, 0xF)
  unsigned long long fog_ignored = 0;           // fog enabled on a non-TEV draw
  unsigned long long indirect_ignored = 0;      // genMode ind stages (nonscope)
  unsigned long long dst_alpha_dual_source = 0; // BP 0x42 const alpha needing dual-source
  unsigned long long logic_op_ignored = 0;      // cmode0 logic-op enable
};

// Cross-draw cached vertex attributes (Dolphin VertexLoaderManager::
// normal_cache / tangent_cache / binormal_cache): the RAW object-space N/B/T of
// the LAST vertex of the most recent draw that decoded that attribute. A later
// draw whose vertex format omits the attribute reuses this value (Dolphin's
// I_CACHED_NORMAL fallback). Persists across draws in stream order, so it lives
// in the sink (not a per-draw state snapshot). Seeded to zero, matching
// Dolphin's zero-initialized caches before any normal is decoded.
struct CachedVertexAttrs {
  float normal[3]{0.f, 0.f, 0.f};
  float tangent[3]{0.f, 0.f, 0.f};
  float binormal[3]{0.f, 0.f, 0.f};
};

// Register-state model rebuilt from RenderStatePacket stream. Only the
// registers the slice consumes are decoded; everything arrives raw so later
// modules extend decode without frontend changes.
class GxCoreState {
public:
  void reset();
  void apply(const gxruntime::aurora_recomp::RenderStatePacket& state);

  // Build the plan for one span-complete draw. `counters` collects gap
  // signals; the plan is self-contained (vertices/indices/uniforms copied).
  // `cached` (optional) carries the cross-draw N/B/T fallback: it is READ to
  // fill the uniform when this draw's format omits an attribute, and UPDATED
  // to this draw's last-vertex value when the format carries it (Dolphin
  // VertexLoaderManager normal_cache write on m_remaining==0). nullptr in unit
  // tests that don't exercise the fallback (fields stay zero, matching a fresh
  // cache).
  DrawPlan build_draw_plan(const gxruntime::aurora_recomp::ConsumedDraw& draw,
                           GapCounters& counters,
                           CachedVertexAttrs* cached = nullptr) const;
  // Same plan, built into `plan` (the sink's reused plan, or a default-
  // constructed one): on success (returns true) it equals the by-value plan,
  // and the vertex/index vectors keep their capacity, so a steady stream of
  // draws allocates nothing. A skipped plan (returns false) has ok false and
  // its skip_reason; its other fields are unspecified. `plan` must only ever
  // be written by this function (its previous key says which uniform blocks
  // to clear).
  bool build_draw_plan(const gxruntime::aurora_recomp::ConsumedDraw& draw,
                       GapCounters& counters, CachedVertexAttrs* cached,
                       DrawPlan& plan) const;

  // Result of rebuild_draw_geometry.
  enum class Rebuild { Failed, Same, ConstantsChanged };
  // Rebuild only the geometry of `plan` for `draw`: `plan` was built (ok) from
  // this same state for a draw that differs from `draw` in nothing
  // build_draw_plan reads besides the primitive, vertex count, payload and
  // array inputs. Writes vertices/indices/vertex_count and the cached N/B/T
  // part of the uniforms (advancing `cached` like build_draw_plan);
  // ConstantsChanged says that part changed. Failed (the geometry would make
  // build_draw_plan skip) leaves `cached` untouched; rebuild with
  // build_draw_plan then, which also counts the skip.
  Rebuild rebuild_draw_geometry(
      const gxruntime::aurora_recomp::ConsumedDraw& draw,
      CachedVertexAttrs* cached, DrawPlan& plan) const;

  std::uint32_t bp(std::uint8_t reg) const { return bp_regs_[reg]; }
  bool bp_valid(std::uint8_t reg) const { return bp_valid_[reg]; }

  // Make `dst` equal to this state. `dst` must only ever be written by
  // snapshot_into from this same state: then only what apply() changed since
  // the previous snapshot is copied (a draw usually follows a few BP writes).
  void snapshot_into(GxCoreState& dst);
  // Set by snapshot_into on the destination: a new value (never repeated)
  // whenever the copied registers changed value, so equal serials mean equal
  // register contents. 0 = never snapshotted.
  std::uint32_t value_serial() const { return value_serial_; }
  // Register contents equal (GXCORE_DEBUG_PLAN_CHECK snapshot check).
  bool same_registers(const GxCoreState& other) const;

private:
  // apply() changes since the last snapshot_into: one bit per BP register,
  // misc_dirty_ for TEV/konst colors, VCD and VAT; all_dirty_ (a fresh or
  // reset state) forces a full copy.
  std::uint64_t bp_dirty_[4]{};
  bool misc_dirty_ = true;
  bool all_dirty_ = true;
  std::uint32_t value_serial_ = 0;
  std::uint32_t bp_regs_[256]{};
  bool bp_valid_[256]{};
  // TEV color registers (BP 0xE0-0xE7). Konst and tev-color writes alias the
  // same BP address, disambiguated only by the TevRegType bit; tracking them
  // separately at write time (not from the last bp_regs_ snapshot) keeps both.
  std::int32_t tev_color_[4][4]{};  // I_COLORS: [0] prev seed, [1..3] c0/c1/c2
  std::int32_t konst_color_[4][4]{}; // I_KCOLORS: K0-K3
  std::uint32_t vcd_lo_ = 0;
  std::uint32_t vcd_hi_ = 0;
  bool vcd_lo_valid_ = false;
  bool vcd_hi_valid_ = false;
  std::uint32_t vat_[8][3]{};
  std::uint8_t vat_valid_[8]{}; // bit per group
};

// AuroraRenderSink that owns a ConsumingAuroraRenderSink (streaming mode) and
// pairs every span-complete draw with the register state that was current at
// its Draw packet. The observer receives (plan-ready) ConsumedDraws; the
// register snapshot is taken when the Draw packet passes through — state
// packets that arrive later belong to the NEXT draw.
class GxCoreSink final : public gxruntime::aurora_recomp::AuroraRenderSink {
public:
  using PlanObserver = void (*)(const DrawPlan& plan, void* user);
  // Fires when a CopyDestination packet arrives, AFTER the pending draw is
  // flushed (its geometry is in the pass) — so a GPU observer can resolve the
  // EFB into a texture at the copy's stream position.
  using CopyObserver = void (*)(const EfbCopyCommand& cmd, void* user);

  GxCoreSink();

  void set_guest_resolver(const DolGuestAddressResolver* resolver) {
    consumer_.set_guest_resolver(resolver);
    resolver_ = resolver;
  }
  void set_plan_observer(PlanObserver observer, void* user) {
    plan_observer_ = observer;
    plan_observer_user_ = user;
  }
  void set_copy_observer(CopyObserver observer, void* user) {
    copy_observer_ = observer;
    copy_observer_user_ = user;
  }

  bool submit_packet(
      const gxruntime::aurora_recomp::RenderPacket& packet) override;
  bool takes_inline_spans() const override { return true; }
  // The frontend has emitted a flush's packets: plan the pending draw now,
  // while its payload (not copied, see ConsumingAuroraRenderSink::
  // set_borrow_payload) is still there. The state it sees is the one at its
  // own Draw packet, as when the next draw arrives.
  void packets_done() override { consumer_.flush_assembly(); }
  // Frame boundary: plan the final pending draw of the frame.
  void flush_frame();

  const GapCounters& counters() const { return counters_; }
  GapCounters& counters() { return counters_; }
  const gxruntime::aurora_recomp::ConsumingAuroraRenderSink& consumer() const {
    return consumer_;
  }
  const char* failure_reason() const { return consumer_.failure_reason(); }

private:
  bool submit_packet_impl(const gxruntime::aurora_recomp::RenderPacket& packet);
  static void on_consumed_draw(
      const gxruntime::aurora_recomp::ConsumedDraw& draw,
      unsigned long long cumulative_draw, void* user);
  // Plan `draw` into plan_: reuse the previous plan's state when nothing it
  // was built from changed (most draws are the next strip of the same mesh).
  void plan_draw(const gxruntime::aurora_recomp::ConsumedDraw& draw);

  // What a plan's non-geometry part is built from (besides constants of the
  // run). Equal keys with nonzero serials mean equal inputs.
  struct PlanInputs {
    std::uint32_t state_serial = 0;
    std::uint32_t transform_serial = 0;
    std::uint32_t texture_serial = 0;
    std::uint32_t current_pn_matrix = 0;
    std::uint32_t transform_flags = 0;
    std::uint32_t vtx_fmt = 0;
    std::uint32_t vertex_size = 0;
    std::uint32_t cull_all = 0;
    bool operator==(const PlanInputs&) const = default;
  };
  PlanInputs plan_inputs_{};   // of the last full build
  bool plan_reusable_ = false; // that build succeeded
  // What that build added to counters_: plan_count_delta_[i] to the counter
  // at byte offset plan_count_offset_[i] (only the counters it changed).
  static constexpr std::size_t kGapCounterCount =
      sizeof(GapCounters) / sizeof(unsigned long long);
  std::uint32_t plan_count_n_ = 0;
  std::uint16_t plan_count_offset_[kGapCounterCount]{};
  unsigned long long plan_count_delta_[kGapCounterCount]{};

  gxruntime::aurora_recomp::ConsumingAuroraRenderSink consumer_;
  GxCoreState live_state_;    // updated by every state packet
  GxCoreState pending_state_; // snapshot paired with the pending draw
  CachedVertexAttrs cached_attrs_{}; // cross-draw N/B/T fallback (stream order)
  DrawPlan plan_{}; // reused for every draw (keeps vertex/index capacity)
  PlanObserver plan_observer_ = nullptr;
  void* plan_observer_user_ = nullptr;
  CopyObserver copy_observer_ = nullptr;
  void* copy_observer_user_ = nullptr;
  const DolGuestAddressResolver* resolver_ = nullptr;
  GapCounters counters_{};
};

} // namespace gxruntime::gxcore
