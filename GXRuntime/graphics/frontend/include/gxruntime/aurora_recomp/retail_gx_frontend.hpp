// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "gxruntime/aurora_recomp/render_sink.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

extern "C" {
#include "gxruntime/gx_recomp.h"
}

namespace gxruntime::aurora_recomp {

// The transform state captured at draw time. Draws between two XF loads share
// one snapshot (same `serial`); current_pn_matrix and payload_pn_matrix_mask
// are per draw and are kept in the draw record instead.
struct DrawTransformSnapshot {
  std::uint32_t serial = 0;
  std::uint32_t transform_flags = 0;
  std::uint32_t current_pn_matrix = 0;
  std::uint32_t payload_pn_matrix_mask = 0;
  std::uint32_t position_matrix_valid_mask = 0;
  float viewport[6]{};
  float projection[6]{};
  std::uint32_t projection_type = 0;
  float position_matrices[DOL_GX_RECOMP_POSITION_MATRIX_COUNT]
                         [DOL_GX_RECOMP_POSITION_MATRIX_WORDS]{};
  float normal_matrices[DOL_GX_RECOMP_NORMAL_MATRIX_COUNT]
                       [DOL_GX_RECOMP_NORMAL_MATRIX_WORDS]{};
  std::uint16_t normal_matrix_word_mask[DOL_GX_RECOMP_NORMAL_MATRIX_COUNT]{};
  // XF lighting state at draw time (raw words; per-word validity in the
  // masks). Same layout as DolGxRecompState — see gx_recomp.h.
  std::uint32_t light_words[DOL_GX_RECOMP_LIGHT_COUNT]
                           [DOL_GX_RECOMP_LIGHT_WORDS]{};
  std::uint16_t light_word_mask[DOL_GX_RECOMP_LIGHT_COUNT]{};
  std::uint32_t chan_regs[DOL_GX_RECOMP_CHAN_REG_COUNT]{};
  std::uint32_t chan_reg_mask = 0;
  // Texture matrices + raw XF register window at draw time (gxcore
  // texgen inputs). Layouts match DolGxRecompState — see gx_recomp.h.
  float tex_matrices[DOL_GX_RECOMP_TEX_MATRIX_COUNT]
                    [DOL_GX_RECOMP_TEX_MATRIX_WORDS]{};
  std::uint16_t tex_matrix_word_mask[DOL_GX_RECOMP_TEX_MATRIX_COUNT]{};
  std::uint32_t xf_regs[DOL_GX_RECOMP_XF_REG_COUNT]{};
  std::uint64_t xf_reg_mask = 0;
};

class RetailGxFrontend {
public:
  RetailGxFrontend();
  explicit RetailGxFrontend(const DolGuestAddressResolver& resolver);

  void reset(const DolGuestAddressResolver* resolver = nullptr);

  bool set_vertex_layout(std::uint8_t vtx_fmt, std::uint32_t vertex_size);
  bool set_indexed_attr(std::uint8_t vtx_fmt, std::uint8_t attr,
                        std::uint32_t vertex_offset, std::uint8_t index_size,
                        std::uint32_t element_size,
                        std::uint32_t element_bias);
  bool derive_vertex_layout(std::uint8_t vtx_fmt);
  bool set_cp_array(std::uint8_t attr, std::uint32_t physical_base,
                    std::uint8_t stride);
  bool load_cp_reg(std::uint8_t reg, std::uint32_t value);
  void set_packet_drain_enabled(bool enabled);
  // Keep a copy of the raw FIFO commands and a FIFO_BYTES trace event for each
  // (the default). A live host that does not read them turns this off: the
  // sinks ignore stream packets, and the copy is one more pass over the data.
  void set_fifo_recording(bool enabled) { fifo_recording_ = enabled; }

  // Read-only tap on the decode event stream (histograms): invoked
  // for every trace event a successful flush/write_display_list/replay_fifo
  // produced, before drain reclaims the ring. Never affects decode.
  using TraceEventObserver = void (*)(const DolGxRecompTraceEvent& event,
                                      void* user);
  void set_event_observer(TraceEventObserver observer, void* user) {
    event_observer_ = observer;
    event_observer_user_ = user;
  }

  bool write_fifo(std::span<const std::uint8_t> bytes);
  bool flush(AuroraRenderSink* sink = nullptr);
  // Parse a display list from caller-provided bytes through the SAME internal
  // path as the in-stream 0x40 CALL_DL opcode, minus the guest resolution
  // (the bytes are already host-visible). Entry point for trace replay
  // (CALL_DL records) and the backend's DL mirror; keep it
  // byte-path-identical to the opcode branch.
  bool write_display_list(std::span<const std::uint8_t> bytes,
                          AuroraRenderSink* sink = nullptr);
  std::size_t pending_fifo_size() const { return fifo_buffer_.size(); }
  // Live-stream recovery after flush() failed (gxlive): the FIFO has no sync
  // markers, so drop the failed top-level command (its whole length when the
  // parser knew it, else one byte, as Dolphin's opcode decoder skips an
  // unknown opcode) together with the trace events it left half recorded,
  // then emit the events of the commands before it that did parse. Returns
  // the bytes dropped; 0 when the failure was in the sink, not the parser
  // (its pending events are dropped instead so none is submitted twice).
  std::size_t skip_failed_command(AuroraRenderSink* sink);

  bool replay_fifo(std::span<const std::uint8_t> bytes,
                   AuroraRenderSink* sink = nullptr);

  const DolGxRecompState& state() const { return state_; }
  DolGxRecompState& state() { return state_; }

  std::span<const DolGxRecompTraceEvent> trace_events() const;
  // Cumulative zero-vertex draw headers consumed as no-ops (s56 conformance:
  // the frontend emits no Draw packet for them, but Aurora's live decoder
  // counts each unmerged one in drawCallCount). Replay adds this to its draw
  // count when gating against recorded PRESENT_STATS.
  std::uint64_t zero_vertex_draws() const { return zero_vertex_draws_; }
  const char* last_error() const { return last_error_; }
  std::size_t last_error_offset() const { return last_error_offset_; }
  std::uint8_t last_error_opcode() const { return last_error_opcode_; }
  std::uint32_t last_error_a() const { return last_error_a_; }
  std::uint32_t last_error_b() const { return last_error_b_; }
  std::uint32_t last_error_c() const { return last_error_c_; }
  std::uint32_t last_error_d() const { return last_error_d_; }

private:
  bool fail_parse(const char* reason, std::uint8_t opcode,
                  std::size_t offset, std::uint32_t a = 0,
                  std::uint32_t b = 0, std::uint32_t c = 0,
                  std::uint32_t d = 0);
  bool parse_stream(std::span<const std::uint8_t> bytes, bool allow_partial,
                    bool record_fifo_bytes, std::uint32_t depth,
                    std::size_t* consumed);
  bool handle_bp(std::uint32_t raw);
  bool maybe_resolve_texture(std::uint8_t slot);
  bool handle_copy_trigger(std::uint32_t value);
  bool handle_draw(std::uint8_t command,
                   std::span<const std::uint8_t> vertex_data,
                   std::uint16_t vertex_count,
                   std::size_t command_offset);
  bool emit_new_packets(AuroraRenderSink& sink, std::uint32_t first_event);
  bool emit_packets(AuroraRenderSink& sink, std::uint32_t first_event);
  void drain_emitted_packets(std::uint32_t emitted_count);

  DolGxRecompState state_{};
  std::vector<std::uint8_t> fifo_buffer_;
  // Raw per-vertex payload bytes for each parsed draw, in trace order. Popped in
  // lockstep as Draw events are emitted (emit_new_packets) so each Draw packet
  // references its own bytes; cleared on full drain/reset. Each element is its
  // own buffer, so the outer vector reallocating during parse does not move the
  // inner heap storage the emitted packets point at.
  struct DrawRecord {
    std::uint32_t snapshot = 0; // index into snapshots_
    std::uint32_t current_pn_matrix = 0;
    std::uint32_t payload_pn_matrix_mask = 0;
    std::uint32_t payload_offset = 0; // into payload_arena_
    std::uint32_t payload_size = 0;
  };
  std::vector<DrawRecord> draw_queue_;
  // Raw vertex bytes of every queued draw back to back. Packets point into it
  // while they are submitted, so it must not grow during an emit. Growing never
  // clears the new bytes (a vector's resize would), and an append is one copy.
  class PayloadArena {
  public:
    std::size_t size() const { return size_; }
    const std::uint8_t* data() const { return data_.get(); }
    void clear() { size_ = 0; }
    void shrink_to(std::size_t size) {
      if (size < size_)
        size_ = size;
    }
    void append(const std::uint8_t* bytes, std::size_t count) {
      if (size_ + count > capacity_) {
        std::size_t capacity = capacity_ != 0u ? capacity_ : 4096u;
        while (capacity < size_ + count)
          capacity *= 2u;
        std::unique_ptr<std::uint8_t[]> grown(new std::uint8_t[capacity]);
        if (size_ != 0u)
          std::memcpy(grown.get(), data_.get(), size_);
        data_ = std::move(grown);
        capacity_ = capacity;
      }
      std::memcpy(data_.get() + size_, bytes, count);
      size_ += count;
    }

  private:
    std::unique_ptr<std::uint8_t[]> data_;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
  };
  PayloadArena payload_arena_;
  std::vector<DrawTransformSnapshot> snapshots_;
  std::uint32_t snapshot_generation_ = 0; // state_.transform_generation of snapshots_.back()
  std::size_t draw_head_ = 0;
  bool fifo_recording_ = true;
  // Packets are rebuilt in place: a RenderPacket is several KB, almost all of it
  // the draw snapshot, and most events are not draws. draw_packet_ keeps the
  // transform snapshot of the last draw (draw_packet_serial_); other_packet_'s
  // draw part stays zero.
  RenderPacket draw_packet_{};
  RenderPacket other_packet_{};
  std::uint32_t draw_packet_serial_ = 0;
  // Per CP array: a resolve of [physical_base, +available) that succeeded, so a
  // draw whose span fits is known to resolve without asking the resolver again.
  struct ArrayResolveCache {
    std::uint32_t base = 0;
    std::uint32_t available = 0; // 0 = nothing cached
  };
  ArrayResolveCache array_resolve_[DOL_GX_RECOMP_CP_ARRAY_COUNT]{};
  void notify_events(std::uint32_t first_event);

  // Start of the command being parsed (stream order) for skip_failed_command:
  // the top-level command's offset and size (0 = not known yet), and the
  // trace/payload/FIFO-record fill before the innermost command began.
  std::size_t command_pos_ = 0;
  std::size_t command_size_ = 0;
  std::uint32_t command_trace_mark_ = 0;
  std::size_t command_draw_mark_ = 0;    // draw_queue_ size
  std::size_t command_payload_mark_ = 0; // payload_arena_ size
  std::uint32_t command_fifo_mark_ = 0;
  bool parse_failed_ = false;

  bool packet_drain_enabled_ = false;
  std::uint64_t zero_vertex_draws_ = 0;
  TraceEventObserver event_observer_ = nullptr;
  void* event_observer_user_ = nullptr;
  std::uint32_t emitted_trace_count_ = 0;
  std::uint32_t next_packet_sequence_ = 0;
  const char* last_error_ = nullptr;
  std::size_t last_error_offset_ = 0;
  std::uint8_t last_error_opcode_ = 0;
  std::uint32_t last_error_a_ = 0;
  std::uint32_t last_error_b_ = 0;
  std::uint32_t last_error_c_ = 0;
  std::uint32_t last_error_d_ = 0;
};

} // namespace gxruntime::aurora_recomp
