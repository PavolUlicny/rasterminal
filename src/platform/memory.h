#pragma once

#include <cstdint>

namespace platform
{
    // The machine's physical memory in bytes, or 0 when the OS does not report it.
    [[nodiscard]] uint64_t physical_memory() noexcept;
} // namespace platform
