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
} // namespace platform
