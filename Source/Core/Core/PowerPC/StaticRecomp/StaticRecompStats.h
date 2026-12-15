// RecompCore: StaticRecomp CPU core - fallback accounting.
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <string>
#include <unordered_map>
#include <vector>

#include "Common/CommonTypes.h"

// Records every way guest execution leaves generated code, so a play session
// can show exactly how much of the CPU is still emulated. Instrumentation only:
// nothing here may change what the guest observes.
class StaticRecompStats
{
public:
  // Why the run loop could not dispatch a PC into the module.
  enum class Reason : u8
  {
    ModuleInactive,       // no module, or the running title is not the module's
    LowMemory,            // exception vectors and OS stubs below 0x80003000
    OutsideModule,        // not covered by any module code range
    ChunkFailed,          // covered, but guest RAM no longer matches the module
    ForcedRange,          // StaticRecompFallbackRanges
    HostCallPassthrough,  // a mod hook declined its address
    UnknownInstruction,   // the recompiler could not translate an instruction
    Count,
  };

  struct SmcFailure
  {
    u32 chunk_start;
    u32 chunk_end;
    u32 guest_pc;
    u64 expected_hash;
    u64 actual_hash;
    u64 count;
  };

  void Start();
  void RecordJit(Reason reason, u32 entry_pc, u32 exit_pc, u64 cycles, u64 host_ns);
  void RecordInterpreterStep(Reason reason, u32 pc);
  void RecordInstructionFallback(u32 raw, u32 cia);
  void RecordSmcFailure(const SmcFailure& failure);
  void RecordSingleStep() { ++m_single_steps; }
  void RecordStop(Reason reason, u32 pc);
  static const char* ReasonName(Reason reason);

  u64 JitEntries() const { return m_jit_total.entries; }
  u64 JitCycles() const { return m_jit_total.cycles; }

  struct NativeTotals
  {
    u64 dispatches;
    u64 bursts;
    u64 cycles;
    u64 exceptions;
    u64 verifications;
    u64 reverify_events;
    u32 chunks_failed_at_exit;
  };

  // Writes the JSON report. Returns false if the file could not be written.
  bool WriteReport(const std::string& path, const std::string& game_id,
                   const NativeTotals& native) const;

private:
  struct JitSite
  {
    u64 entries = 0;
    u64 cycles = 0;
    u64 host_ns = 0;
    u32 last_exit_pc = 0;
    Reason reason = Reason::OutsideModule;
  };
  struct InstructionSite
  {
    u64 count = 0;
    u32 raw = 0;
  };
  struct StepSite
  {
    u64 count = 0;
    Reason reason = Reason::OutsideModule;
  };

  std::chrono::steady_clock::time_point m_start{};
  JitSite m_jit_total;
  std::array<JitSite, static_cast<std::size_t>(Reason::Count)> m_jit_by_reason{};
  std::unordered_map<u32, JitSite> m_jit_sites;
  std::unordered_map<u32, StepSite> m_step_sites;
  std::unordered_map<u32, InstructionSite> m_instruction_sites;
  std::vector<SmcFailure> m_smc_failures;
  u64 m_single_steps = 0;
  bool m_stopped = false;
  Reason m_stop_reason = Reason::OutsideModule;
  u32 m_stop_pc = 0;
};
