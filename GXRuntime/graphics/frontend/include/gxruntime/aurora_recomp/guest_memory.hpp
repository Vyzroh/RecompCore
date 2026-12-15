#pragma once

// Shadow copy of guest RAM for offline replay. GameCube titles have only MEM1
// (24 MiB at physical 0); Wii titles add MEM2 (64 MiB at physical 0x10000000),
// where SMG2 and other Wii games keep textures, vertex arrays and EFB copy
// targets. Addresses here are physical (dol_gx_recomp_guest_to_physical).

#include <cstdint>
#include <vector>

namespace gxruntime::aurora_recomp {

class GuestMemory {
public:
  static constexpr std::uint32_t kMem1DefaultSize = 0x01800000u;
  static constexpr std::uint32_t kMem2Base = 0x10000000u;
  static constexpr std::uint32_t kMem2Size = 0x04000000u;

  // mem1_size 0 means the retail 24 MiB. MEM2 is always present so Wii
  // traces resolve; GameCube traces simply never touch it.
  void reset(std::uint32_t mem1_size) {
    mem1_.assign(mem1_size != 0u ? mem1_size : kMem1DefaultSize, 0u);
    mem2_.assign(kMem2Size, 0u);
  }

  // Pointer to `physical`, with the bytes left in that RAM bank in
  // *available. Null when the address is in neither bank or fewer than
  // `size` bytes remain there.
  std::uint8_t* at(std::uint32_t physical, std::uint32_t size,
                   std::uint32_t* available = nullptr) {
    std::vector<std::uint8_t>* bank = nullptr;
    std::uint32_t offset = 0;
    if (physical < mem1_.size()) {
      bank = &mem1_;
      offset = physical;
    } else if (physical >= kMem2Base && physical - kMem2Base < mem2_.size()) {
      bank = &mem2_;
      offset = physical - kMem2Base;
    } else {
      return nullptr;
    }
    const auto left = static_cast<std::uint32_t>(bank->size() - offset);
    if (size > left)
      return nullptr;
    if (available != nullptr)
      *available = left;
    return bank->data() + offset;
  }

  static bool in_mem2(std::uint32_t physical) {
    return physical >= kMem2Base && physical - kMem2Base < kMem2Size;
  }

private:
  std::vector<std::uint8_t> mem1_;
  std::vector<std::uint8_t> mem2_;
};

} // namespace gxruntime::aurora_recomp
