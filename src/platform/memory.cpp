#include "src/platform/memory.h"

#include <cstdint>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace platform
{
    uint64_t physical_memory() noexcept
    {
#ifdef _WIN32
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        return GlobalMemoryStatusEx(&status) != 0 ? status.ullTotalPhys : 0;
#else
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long page_size = sysconf(_SC_PAGESIZE);
        if (pages <= 0 || page_size <= 0)
        {
            return 0;
        }
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
#endif
    }

    void set_allocator_policy() noexcept
    {
#ifdef __GLIBC__
        // glibc raises its mmap threshold whenever it frees a block it had mapped, up to 32 MiB on
        // 64-bit targets. Decode and preparation buffers then come from the per-thread arenas,
        // where free space below an arena's highest live block stays resident. A fixed threshold,
        // here glibc's own starting value, maps every block of 128 KiB or more on its own and
        // unmaps it on free, at the cost of first-touch page faults each time. Sponza on the CPU
        // backend: peak RSS 726 to 473 MB, startup 276 to 356 ms, frame time within 0.2%.
        // Thresholds of 1 to 16 MiB kept about the default's peak.
        constexpr int MMAP_THRESHOLD_BYTES = 128 * 1024;
        // NOLINTNEXTLINE(concurrency-mt-unsafe): no other thread exists yet.
        mallopt(M_MMAP_THRESHOLD, MMAP_THRESHOLD_BYTES);
#endif
    }
} // namespace platform
