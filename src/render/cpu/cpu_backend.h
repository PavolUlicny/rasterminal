#pragma once

#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace platform
{
    class ThreadPool;
}

namespace render::cpu
{
    // What the CPU backend's converted textures, environments and render targets may take, from
    // the machine's physical memory in bytes (0 when the OS does not report it) and the size of a
    // pointer, which bounds the address space.
    [[nodiscard]] uint64_t memory_budget(uint64_t physical_memory, size_t pointer_bytes = sizeof(void *)) noexcept;

    // create_cpu_backend with each thread's transparent fragments capped at `arena_bytes` when
    // that is below the default, so tests can make tiles composite in bands of rows.
    [[nodiscard]] platform::Expected<std::unique_ptr<Backend>, std::string>
    create_cpu_backend(platform::ThreadPool &pool, const CpuOptions &options, uint64_t arena_bytes);
} // namespace render::cpu
