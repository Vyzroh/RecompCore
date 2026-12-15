// RecompCore: StaticRecomp CPU core - Main execution loop.
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/StaticRecomp/StaticRecompCore.h"
#include "Core/System.h"
#include "Core/PowerPC/PowerPC.h"
#ifndef RECOMPCORE_NATIVE_ONLY
#include "Core/PowerPC/Interpreter/Interpreter.h"
#endif
#include "Core/PowerPC/StaticRecomp/StaticRecompLockstep.h"
#include "Core/CoreTiming.h"
#include "Core/Host.h"
#include "Core/HW/CPU.h"
#include "Core/Config/MainSettings.h"
#include "Core/Config/ConfigManager.h"
#include "Core/HW/SystemTimers.h"

#include <fmt/format.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>

extern std::string g_static_recomp_stop_message;

namespace
{
constexpr u32 SYNC_EXCEPTION_MASK = ~static_cast<u32>(
    EXCEPTION_EXTERNAL_INT | EXCEPTION_DECREMENTER | EXCEPTION_PERFORMANCE_MONITOR);

struct FileCloser
{
  void operator()(std::FILE* file) const
  {
    if (file)
      std::fclose(file);
  }
};

using FilePtr = std::unique_ptr<std::FILE, FileCloser>;

FilePtr OpenDispatchTrace()
{
  const char* path = std::getenv("STATICRECOMP_TRACE_FILE");
  if (!path || !*path)
    return {};

  FilePtr file(std::fopen(path, "w"));
  if (file)
  {
    std::fprintf(file.get(), "dispatch,pc,lr,ctr,cr,timebase,ppc_downcount\n");
    std::fflush(file.get());
  }
  return file;
}
}

void StaticRecompCore::Run()
{
  auto& core_timing = m_system.GetCoreTiming();
  auto& power_pc = m_system.GetPowerPC();
  auto& ppc = power_pc.GetPPCState();
#ifndef RECOMPCORE_NATIVE_ONLY
  auto& interpreter = m_system.GetInterpreter();
#endif
  auto& memory = m_system.GetMemory();
  const CPU::State* state_ptr = m_system.GetCPU().GetStatePtr();
  FilePtr dispatch_trace = OpenDispatchTrace();

  m_guest.ram = memory.GetRAM();
  m_guest.ram_size = memory.GetRamSizeReal();
  m_guest.exram = memory.GetEXRAM();
  m_guest.exram_size = memory.GetExRamSizeReal();
  InitLookupTable(m_guest.ram_size, m_guest.exram_size);
  const bool lockstep_enabled = m_lockstep_verifier->IsEnabled();
  const auto fast_dispatchable_at = [this](u32 address) {
    if (m_has_rel_modules || !m_forced_fallback_ranges.empty())
      return FastDispatchableAt(address);
    if (!m_module_active || m_chunk_lookup_table.empty())
      return false;

    int lookup_index = -1;
    if (address >= 0x80000000u && address < 0x80000000u + m_lookup_ram_size)
    {
      lookup_index = static_cast<int>((address - 0x80000000u) >> 2);
    }
    else if (address >= 0x90000000u && address < 0x90000000u + m_lookup_exram_size)
    {
      lookup_index = static_cast<int>((m_lookup_ram_size >> 2) + ((address - 0x90000000u) >> 2));
    }
    if (lookup_index < 0 || lookup_index >= static_cast<int>(m_chunk_lookup_table.size()))
      return false;
    const int chunk = m_chunk_lookup_table[lookup_index];
    return chunk >= 0 && m_chunk_state[chunk] == CHUNK_VERIFIED;
  };

  const std::string initial_game_id = SConfig::GetInstance().GetGameID();
  const auto after_mtmsr = [this](u32 pc) {
    if (pc < 4u || (pc & 3u) != 0)
      return false;

    const u32 instruction_pc = pc - 4u;
    const u8* code = nullptr;
    if (instruction_pc >= 0x80000000u &&
        instruction_pc - 0x80000000u + 4u <= m_guest.ram_size)
    {
      code = m_guest.ram + instruction_pc - 0x80000000u;
    }
    else if (instruction_pc >= 0x90000000u &&
             instruction_pc - 0x90000000u + 4u <= m_guest.exram_size)
    {
      code = m_guest.exram + instruction_pc - 0x90000000u;
    }
    if (!code)
      return false;

    const u32 raw = static_cast<u32>(code[0]) << 24 | static_cast<u32>(code[1]) << 16 |
                    static_cast<u32>(code[2]) << 8 | code[3];
    return (raw & 0xFC0007FEu) == 0x7C000124u;
  };
  m_module_active = m_module && (initial_game_id.empty() || initial_game_id == m_module->game_id);

  if (!m_module_active && !m_allow_fallback)
  {
    StopUncovered(StaticRecompStats::Reason::ModuleInactive, ppc.pc);
    return;
  }
  if (!m_module_active && m_fallback_jit && !m_guest.host_call)
  {
    RunFallbackJit(StaticRecompStats::Reason::ModuleInactive);
    return;
  }

  while (*state_ptr == CPU::State::Running)
  {
    core_timing.Advance();
    const std::string current_game_id = SConfig::GetInstance().GetGameID();
    m_module_active = m_module && (current_game_id.empty() || current_game_id == m_module->game_id);

    do
    {
      // MSR.FP needs no gate here: generated FPU instructions raise the
      // FP-unavailable exception themselves (ppc_fp_available).
      if (m_module_active && DispatchableAt(ModuleAddress(ppc.pc, ppc.msr.Hex)) &&
          (!(m_guest.host_call && IsHostCallAddress(ppc.pc)) ||
           (!m_allow_fallback && m_host_call_passthrough && m_host_call_passthrough_pc == ppc.pc)))
      {
        m_host_call_passthrough = false;
        SyncIn();
        ++m_bursts;
        do
        {
          if (dispatch_trace && (m_native_dispatches & 0xFFFFFu) == 0)
          {
            std::fprintf(dispatch_trace.get(), "%llu,%08x,%08x,%08x,%08x,%llu,%d\n",
                         static_cast<unsigned long long>(m_native_dispatches), m_guest.pc,
                         m_guest.lr, m_guest.ctr, m_guest.cr,
                         static_cast<unsigned long long>(m_guest.timebase), ppc.downcount);
            std::fflush(dispatch_trace.get());
          }
          // The verifier replays through translated fetches, so skip real mode.
          const bool do_ls = lockstep_enabled && (m_guest.msr & 0x20u) != 0 &&
                             m_lockstep_verifier->ShouldCheck(m_guest.pc);
          if (do_ls)
          {
            m_lockstep_verifier->Prepare(m_guest);
          }

          if (m_collect_dispatch_samples && (m_native_dispatches & 4095u) == 0)
            ++m_dispatch_samples[m_guest.pc];
          const u32 runtime_dispatch_address = m_guest.pc;
          u32 linked_dispatch_address = runtime_dispatch_address;
          if (m_has_rel_modules)
            ResolveNativeAddress(runtime_dispatch_address, &linked_dispatch_address, nullptr);
          m_guest.pc = linked_dispatch_address;
          m_module->dispatch(&m_guest, linked_dispatch_address);
          if (m_has_rel_modules)
            m_guest.pc = TranslateRelAddress(m_guest.pc);
          m_guest.pc = ModuleAddress(m_guest.pc, m_guest.msr);
          ++m_native_dispatches;

          if (do_ls)
          {
            m_lockstep_verifier->Verify(m_guest);
          }

          // Flush the module's per-block cycle charges into Dolphin's
          // downcount. A dispatch that charged nothing (PC-switch default,
          // pure embedded data) still costs 1 so the burst always makes
          // downcount progress; this per-dispatch flush is also the
          // dispatcher back-edge timing check — CoreTiming regains control
          // with at least CachedInterpreter's per-block frequency, so
          // external-interrupt latency matches stock.
          if (m_guest.downcount >= 0 && m_flushed_cycles == 0)
            m_guest.downcount = -1;
          FlushGuestCycles();
          m_guest.downcount = 0;
          m_flushed_cycles = 0;

          // Idle loop skipping for configured target loops (e.g. Wii Menu OSIdleThread)
          if (m_guest.pc == m_idle_pc && m_idle_pc != 0)
          {
            m_system.GetCoreTiming().Idle();
          }

          // ctx->timebase is refreshed at burst start (SyncIn), and here we
          // incrementally advance it by the exact block cycle charges to
          // prevent guest busy-wait loops from spinning on a stale timebase.
          if (m_guest.exception)
          {
            // DolRecomp's runtime already redirected pc/msr/srr to the guest
            // exception vector; the flag only signals that it happened.
            m_guest.exception = 0;
            m_guest.program_exception = 0;
            ++m_native_exceptions;
            // Enter the handler from a full sync, as Dolphin's own cores end a
            // block on an exception. Running the floating-point unavailable
            // handler (0x800) straight on inside the burst hangs the game at
            // its first frames; the root cause is not yet isolated.
            break;
          }
          if (m_pending_stop)
          {
            SyncOut();
            StopUncovered(StaticRecompStats::Reason::UnknownInstruction, m_pending_stop_pc);
            return;
          }
          if ((ppc.Exceptions & SYNC_EXCEPTION_MASK) != 0)
            break;  // Hook-raised synchronous exception: deliver via Dolphin below.
          if ((ppc.Exceptions & EXCEPTION_EXTERNAL_INT) != 0 &&
              (m_guest.msr & 0x8000u) != 0 && after_mtmsr(m_guest.pc))
            break;
        } while (m_module_active && fast_dispatchable_at(m_guest.pc) &&
                 !(m_guest.host_call && IsHostCallAddress(m_guest.pc)) && ppc.downcount > 0 &&
                 *state_ptr == CPU::State::Running);
        SyncOut();
        if ((ppc.Exceptions & SYNC_EXCEPTION_MASK) != 0)
          power_pc.CheckExceptions();
        else if ((ppc.Exceptions & EXCEPTION_EXTERNAL_INT) != 0 && ppc.msr.EE &&
                 after_mtmsr(ppc.pc))
          power_pc.CheckExternalExceptions();
      }
      else
      {
        StaticRecompStats::Reason reason = ClassifyUndispatchable(ppc.pc);
        if (m_guest.host_call && IsHostCallAddress(ppc.pc))
        {
          reason = StaticRecompStats::Reason::HostCallPassthrough;
          SyncIn();
          bool handled = m_guest.host_call(&m_guest, m_guest.pc);
          if (!handled && m_guest.pc < m_guest.ram_size)
            handled = m_guest.host_call(&m_guest, m_guest.pc | 0x80000000u);
          if (m_fallback_jit && IsHostCallAddress(m_guest.lr))
            m_fallback_jit->GetBlockCache()->InvalidateICache(m_guest.lr, 4, true);
          if (handled)
          {
            const s64 charge = -m_guest.downcount;
            m_guest.downcount = 0;
            const u64 effective_charge = static_cast<u64>(charge > 0 ? charge : 1);
            ppc.downcount -= static_cast<int>(effective_charge);
            AdvanceGuestTimebase(effective_charge);
            SyncOut();
            continue;
          }
          SyncOut();
          m_host_call_passthrough_pc = ppc.pc;
          m_host_call_passthrough = true;
          // Without a fallback the original code runs natively on the next pass.
          if (!m_allow_fallback && m_module_active &&
              DispatchableAt(ModuleAddress(ppc.pc, ppc.msr.Hex)))
            continue;
        }
        if (!m_allow_fallback)
        {
          StopUncovered(reason, ppc.pc);
          return;
        }
#ifndef RECOMPCORE_NATIVE_ONLY
        // SingleStepInner delivers synchronous exceptions itself; external
        // interrupts are delivered at slice start, as in Interpreter::Run.
        if (m_module_active && IsForcedFallbackAddress(ppc.pc))
        {
          m_stats.RecordInterpreterStep(reason, ppc.pc);
          ppc.downcount -= interpreter.SingleStepInner();
          ++m_fallback_steps;
        }
        else if (m_fallback_jit)
        {
          RunFallbackJit(reason);
        }
        else
        {
          do
          {
            m_stats.RecordInterpreterStep(reason, ppc.pc);
            ppc.downcount -= interpreter.SingleStepInner();
            ++m_fallback_steps;
          } while (!(m_module_active && DispatchableAt(ModuleAddress(ppc.pc, ppc.msr.Hex))) &&
                   !IsHostCallAddress(ppc.pc) && ppc.downcount > 0 &&
                   *state_ptr == CPU::State::Running);
        }
#endif
      }
    } while (ppc.downcount > 0 && *state_ptr == CPU::State::Running);
  }
}

StaticRecompStats::Reason StaticRecompCore::ClassifyUndispatchable(u32 address)
{
  using Reason = StaticRecompStats::Reason;
  if (!m_module_active)
    return Reason::ModuleInactive;
  if (IsForcedFallbackAddress(address))
    return Reason::ForcedRange;
  if (ChunkIndexOf(ModuleAddress(address, m_system.GetPPCState().msr.Hex)) >= 0)
    return Reason::ChunkFailed;
  // Exception handlers run translated or not, so accept both views of the
  // area below the first DOL section.
  if ((address & 0x7FFFFFFFu) < 0x3000u)
    return Reason::LowMemory;
  return Reason::OutsideModule;
}

void StaticRecompCore::StopUncovered(StaticRecompStats::Reason reason, u32 address)
{
  const auto& ppc = m_system.GetPPCState();
  // Exception vectors are not missing code: the game faulted at SRR0.
  const bool guest_fault = reason == StaticRecompStats::Reason::LowMemory;
  g_static_recomp_stop_message = fmt::format(
      "{} pc=0x{:08X} ({}) msr=0x{:08X} lr=0x{:08X} ctr=0x{:08X} srr0=0x{:08X} srr1=0x{:08X} "
      "dar=0x{:08X} r1=0x{:08X}",
      guest_fault ? "the game crashed:" : "no native code for", address,
      StaticRecompStats::ReasonName(reason), ppc.msr.Hex, ppc.spr[SPR_LR], ppc.spr[SPR_CTR],
      ppc.spr[SPR_SRR0], ppc.spr[SPR_SRR1], ppc.spr[SPR_DAR], ppc.gpr[1]);
  std::fprintf(stderr, "[staticrecomp] STOP: %s\n", g_static_recomp_stop_message.c_str());
  std::fflush(stderr);
  m_stats.RecordStop(reason, address);
  m_system.GetCPU().Break();
  Host_Message(HostMessageID::WMUserStop);
}

void StaticRecompCore::RunFallbackJit(StaticRecompStats::Reason reason)
{
  // The JIT runs its own CoreTiming::Advance loop, so downcount alone cannot
  // measure it; global ticks span slice boundaries.
  auto& core_timing = m_system.GetCoreTiming();
  const auto& ppc = m_system.GetPPCState();
  const u32 entry_pc = ppc.pc;
  const u64 start_ticks = core_timing.GetTicks();
  const auto start_time = std::chrono::steady_clock::now();
  m_fallback_jit->Run();
  const auto host_time = std::chrono::steady_clock::now() - start_time;
  m_stats.RecordJit(reason, entry_pc, ppc.pc, core_timing.GetTicks() - start_ticks,
                    std::chrono::duration_cast<std::chrono::nanoseconds>(host_time).count());
}

void StaticRecompCore::SingleStep()
{
  m_stats.RecordSingleStep();
  // Debugger stepping runs through the interpreter; state outside Run() lives
  // in PowerPCState, so no sync is needed.
  auto& system = m_system;
  system.GetCoreTiming().Advance();
#ifdef RECOMPCORE_NATIVE_ONLY
  // Only a disc's own apploader and the debugger single-step, and this build
  // loads the game natively instead. A zero PC ends CBoot::RunFunction.
  StopUncovered(StaticRecompStats::Reason::OutsideModule, system.GetPPCState().pc);
  system.GetPPCState().pc = 0;
#else
  system.GetPPCState().downcount -= system.GetInterpreter().SingleStepInner();
#endif
}
