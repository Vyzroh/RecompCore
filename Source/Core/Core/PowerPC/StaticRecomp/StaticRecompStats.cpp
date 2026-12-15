// RecompCore: StaticRecomp CPU core - fallback accounting.
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/StaticRecomp/StaticRecompStats.h"

#include <algorithm>
#include <map>
#include <utility>

#include <fmt/format.h>
#include <picojson.h>

#include "Common/JsonUtil.h"

const char* StaticRecompStats::ReasonName(Reason reason)
{
  switch (reason)
  {
  case Reason::ModuleInactive:
    return "module_inactive";
  case Reason::LowMemory:
    return "low_memory";
  case Reason::OutsideModule:
    return "outside_module";
  case Reason::ChunkFailed:
    return "chunk_failed";
  case Reason::ForcedRange:
    return "forced_range";
  case Reason::HostCallPassthrough:
    return "host_call_passthrough";
  case Reason::UnknownInstruction:
    return "unknown_instruction";
  case Reason::Count:
    break;
  }
  return "unknown";
}

void StaticRecompStats::RecordStop(Reason reason, u32 pc)
{
  m_stopped = true;
  m_stop_reason = reason;
  m_stop_pc = pc;
}

namespace
{
std::string InstructionName(u32 raw)
{
  const u32 opcode = raw >> 26;
  if (opcode != 31)
    return fmt::format("op{}", opcode);

  const u32 xo = (raw >> 1) & 0x3FFu;
  const u32 spr = ((raw >> 16) & 0x1Fu) | (((raw >> 11) & 0x1Fu) << 5);
  switch (xo)
  {
  case 54:
    return "dcbst";
  case 86:
    return "dcbf";
  case 470:
    return "dcbi";
  case 982:
    return "icbi";
  case 339:
    return fmt::format("mfspr {}", spr);
  case 467:
    return fmt::format("mtspr {}", spr);
  default:
    return fmt::format("op31 xo{}", xo);
  }
}

picojson::value Number(u64 value)
{
  return picojson::value(static_cast<double>(value));
}

picojson::value Address(u32 value)
{
  return picojson::value(fmt::format("0x{:08X}", value));
}

template <typename Map, typename Key>
auto SortedBy(const Map& map, Key key)
{
  std::vector<std::pair<typename Map::key_type, typename Map::mapped_type>> entries(map.begin(),
                                                                                    map.end());
  std::sort(entries.begin(), entries.end(), [&](const auto& left, const auto& right) {
    const auto left_key = key(left.second);
    const auto right_key = key(right.second);
    return left_key != right_key ? left_key > right_key : left.first < right.first;
  });
  return entries;
}
}  // namespace

void StaticRecompStats::Start()
{
  *this = {};
  m_start = std::chrono::steady_clock::now();
}

void StaticRecompStats::RecordJit(Reason reason, u32 entry_pc, u32 exit_pc, u64 cycles,
                                  u64 host_ns)
{
  const auto add = [&](JitSite& site) {
    ++site.entries;
    site.cycles += cycles;
    site.host_ns += host_ns;
    site.last_exit_pc = exit_pc;
    site.reason = reason;
  };
  add(m_jit_total);
  add(m_jit_by_reason[static_cast<std::size_t>(reason)]);
  add(m_jit_sites[entry_pc]);
}

void StaticRecompStats::RecordInterpreterStep(Reason reason, u32 pc)
{
  StepSite& site = m_step_sites[pc];
  ++site.count;
  site.reason = reason;
}

void StaticRecompStats::RecordInstructionFallback(u32 raw, u32 cia)
{
  InstructionSite& site = m_instruction_sites[cia];
  ++site.count;
  site.raw = raw;
}

void StaticRecompStats::RecordSmcFailure(const SmcFailure& failure)
{
  const auto it = std::find_if(m_smc_failures.begin(), m_smc_failures.end(), [&](const auto& seen) {
    return seen.chunk_start == failure.chunk_start && seen.actual_hash == failure.actual_hash;
  });
  if (it != m_smc_failures.end())
    ++it->count;
  else
    m_smc_failures.push_back(failure);
}

bool StaticRecompStats::WriteReport(const std::string& path, const std::string& game_id,
                                    const NativeTotals& native) const
{
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - m_start).count();

  picojson::object root;
  root["game_id"] = picojson::value(game_id);
  root["wall_seconds"] = picojson::value(seconds);

  picojson::object native_json;
  native_json["dispatches"] = Number(native.dispatches);
  native_json["bursts"] = Number(native.bursts);
  native_json["cycles"] = Number(native.cycles);
  native_json["exceptions"] = Number(native.exceptions);
  native_json["chunk_verifications"] = Number(native.verifications);
  native_json["reverify_events"] = Number(native.reverify_events);
  native_json["chunks_failed_at_exit"] = Number(native.chunks_failed_at_exit);
  root["native"] = picojson::value(native_json);

  picojson::object jit;
  jit["entries"] = Number(m_jit_total.entries);
  jit["cycles"] = Number(m_jit_total.cycles);
  jit["host_ms"] = picojson::value(m_jit_total.host_ns / 1e6);
  picojson::object by_reason;
  for (std::size_t i = 0; i < m_jit_by_reason.size(); ++i)
  {
    const JitSite& site = m_jit_by_reason[i];
    if (site.entries == 0)
      continue;
    picojson::object entry;
    entry["entries"] = Number(site.entries);
    entry["cycles"] = Number(site.cycles);
    entry["host_ms"] = picojson::value(site.host_ns / 1e6);
    by_reason[ReasonName(static_cast<Reason>(i))] = picojson::value(entry);
  }
  jit["by_reason"] = picojson::value(by_reason);
  picojson::array jit_sites;
  for (const auto& [pc, site] : SortedBy(m_jit_sites, [](const JitSite& s) { return s.entries; }))
  {
    picojson::object entry;
    entry["pc"] = Address(pc);
    entry["reason"] = picojson::value(std::string(ReasonName(site.reason)));
    entry["entries"] = Number(site.entries);
    entry["cycles"] = Number(site.cycles);
    entry["last_exit_pc"] = Address(site.last_exit_pc);
    jit_sites.emplace_back(entry);
  }
  jit["sites"] = picojson::value(jit_sites);
  root["jit"] = picojson::value(jit);

  picojson::object instructions;
  u64 instruction_total = 0;
  std::map<std::string, u64> by_name;
  picojson::array instruction_sites;
  for (const auto& [cia, site] :
       SortedBy(m_instruction_sites, [](const InstructionSite& s) { return s.count; }))
  {
    instruction_total += site.count;
    by_name[InstructionName(site.raw)] += site.count;
    picojson::object entry;
    entry["pc"] = Address(cia);
    entry["raw"] = Address(site.raw);
    entry["instruction"] = picojson::value(InstructionName(site.raw));
    entry["count"] = Number(site.count);
    instruction_sites.emplace_back(entry);
  }
  picojson::object by_instruction;
  for (const auto& [name, count] : by_name)
    by_instruction[name] = Number(count);
  instructions["total"] = Number(instruction_total);
  instructions["by_instruction"] = picojson::value(by_instruction);
  instructions["sites"] = picojson::value(instruction_sites);
  root["instruction_fallbacks"] = picojson::value(instructions);

  picojson::object steps;
  u64 step_total = 0;
  picojson::array step_sites;
  for (const auto& [pc, site] : SortedBy(m_step_sites, [](const StepSite& s) { return s.count; }))
  {
    step_total += site.count;
    picojson::object entry;
    entry["pc"] = Address(pc);
    entry["reason"] = picojson::value(std::string(ReasonName(site.reason)));
    entry["count"] = Number(site.count);
    step_sites.emplace_back(entry);
  }
  steps["total"] = Number(step_total);
  steps["sites"] = picojson::value(step_sites);
  root["interpreter_steps"] = picojson::value(steps);

  // Dolphin's emulated BS2 runs the apploader through SingleStep().
  root["single_steps"] = Number(m_single_steps);

  if (m_stopped)
  {
    picojson::object stop;
    stop["pc"] = Address(m_stop_pc);
    stop["reason"] = picojson::value(std::string(ReasonName(m_stop_reason)));
    root["stopped"] = picojson::value(stop);
  }

  picojson::array smc;
  for (const SmcFailure& failure : m_smc_failures)
  {
    picojson::object entry;
    entry["chunk_start"] = Address(failure.chunk_start);
    entry["chunk_end"] = Address(failure.chunk_end);
    entry["first_pc"] = Address(failure.guest_pc);
    entry["expected_hash"] = picojson::value(fmt::format("{:016X}", failure.expected_hash));
    entry["actual_hash"] = picojson::value(fmt::format("{:016X}", failure.actual_hash));
    entry["count"] = Number(failure.count);
    smc.emplace_back(entry);
  }
  root["smc_failures"] = picojson::value(smc);

  return JsonToFile(path, picojson::value(root), true);
}
