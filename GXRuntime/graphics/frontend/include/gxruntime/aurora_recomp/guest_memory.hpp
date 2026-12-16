#pragma once

// Guest RAM for the replayers: a shadow copy for offline replay, or the
// host's live banks (attach) for gxlive. GameCube titles have only MEM1
// (24 MiB at physical 0); Wii titles add MEM2 (64 MiB at physical 0x10000000),
// where SMG2 and other Wii games keep textures, vertex arrays and EFB copy
// targets. Addresses here are physical (dol_gx_recomp_guest_to_physical).

#include <algorithm>
#include <cstdint>
#include <vector>

namespace gxruntime::aurora_recomp {

class GuestMemory {
public:
  static constexpr std::uint32_t kMem1DefaultSize = 0x01800000u;
  static constexpr std::uint32_t kMem2Base = 0x10000000u;
  static constexpr std::uint32_t kMem2Size = 0x04000000u;

  GuestMemory() = default;
  // The bank pointers may point into this object's own storage.
  GuestMemory(const GuestMemory&) = delete;
  GuestMemory& operator=(const GuestMemory&) = delete;

  // mem1_size 0 means the retail 24 MiB. MEM2 is always present so Wii
  // traces resolve; GameCube traces simply never touch it.
  void reset(std::uint32_t mem1_size) {
    mem1_.assign(mem1_size != 0u ? mem1_size : kMem1DefaultSize, 0u);
    mem2_.assign(kMem2Size, 0u);
    mem1_ptr_ = mem1_.data();
    mem1_size_ = static_cast<std::uint32_t>(mem1_.size());
    mem2_ptr_ = mem2_.data();
    mem2_size_ = static_cast<std::uint32_t>(mem2_.size());
  }

  // Live mode: read the host's guest RAM in place instead of a shadow copy
  // (gxlive). mem2 may be null (GameCube); sizes are clamped to the banks.
  void attach(std::uint8_t* mem1, std::uint32_t mem1_size, std::uint8_t* mem2,
              std::uint32_t mem2_size) {
    mem1_.clear();
    mem2_.clear();
    mem1_ptr_ = mem1;
    mem1_size_ = mem1 != nullptr ? mem1_size : 0u;
    mem2_ptr_ = mem2;
    mem2_size_ = mem2 != nullptr ? std::min(mem2_size, kMem2Size) : 0u;
  }

  // Pointer to `physical`, with the bytes left in that RAM bank in
  // *available. Null when the address is in neither bank or fewer than
  // `size` bytes remain there.
  std::uint8_t* at(std::uint32_t physical, std::uint32_t size,
                   std::uint32_t* available = nullptr) {
    std::uint8_t* bank = nullptr;
    std::uint32_t bank_size = 0;
    std::uint32_t offset = 0;
    if (physical < mem1_size_) {
      bank = mem1_ptr_;
      bank_size = mem1_size_;
      offset = physical;
    } else if (physical >= kMem2Base && physical - kMem2Base < mem2_size_) {
      bank = mem2_ptr_;
      bank_size = mem2_size_;
      offset = physical - kMem2Base;
    } else {
      return nullptr;
    }
    const std::uint32_t left = bank_size - offset;
    if (size > left)
      return nullptr;
    if (available != nullptr)
      *available = left;
    return bank + offset;
  }

  static bool in_mem2(std::uint32_t physical) {
    return physical >= kMem2Base && physical - kMem2Base < kMem2Size;
  }

private:
  std::vector<std::uint8_t> mem1_;
  std::vector<std::uint8_t> mem2_;
  std::uint8_t* mem1_ptr_ = nullptr;
  std::uint32_t mem1_size_ = 0;
  std::uint8_t* mem2_ptr_ = nullptr;
  std::uint32_t mem2_size_ = 0;
};

} // namespace gxruntime::aurora_recomp
