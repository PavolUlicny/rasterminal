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
    // the memory the process may use in bytes (platform::memory_limit, 0 when unknown) and the
    // size of a pointer, which bounds the address space.
    [[nodiscard]] uint64_t memory_budget(uint64_t memory, size_t pointer_bytes = sizeof(void *)) noexcept;

    // create_cpu_backend with each thread's transparent fragments capped at `arena_bytes` when
    // that is below the default, so tests can make tiles composite in bands of rows.
    [[nodiscard]] platform::Expected<std::unique_ptr<Backend>, std::string>
    create_cpu_backend(platform::ThreadPool &pool, const CpuOptions &options, uint64_t arena_bytes);
} // namespace render::cpu
