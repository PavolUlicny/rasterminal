#include "src/platform/limits.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <charconv>
#include <exception>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#ifdef __linux__
#include <sched.h>
#endif

namespace platform
{
    namespace
    {
        std::optional<std::string> first_line(const std::string &path)
        {
            std::ifstream in(path);
            std::string line;
            if (!in || !std::getline(in, line))
            {
                return std::nullopt;
            }
            return line;
        }

        // A decimal number filling `text`; "max" and "-1", the unlimited values, are none.
        std::optional<uint64_t> number(std::string_view text)
        {
            uint64_t value = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (error != std::errc{} || end != text.data() + text.size())
            {
                return std::nullopt;
            }
            return value;
        }

        bool in_list(std::string_view list, std::string_view name)
        {
            while (!list.empty())
            {
                const size_t comma = list.find(',');
                if (list.substr(0, comma) == name)
                {
                    return true;
                }
                list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
            }
            return false;
        }

        // Calls visit with each directory of the cgroups listed in `membership` (a
        // /proc/<pid>/cgroup) that can hold a limit of the cgroup v1 `controller`: the process's
        // own directory and every one above it, in the unified (v2) hierarchy at `root` and in the
        // controller's v1 hierarchy at root/controller. A container without a cgroup namespace
        // sees the host's path there, which its own mount lacks, so the walk ends at the mount's
        // root and its limit there.
        template <class Visit>
        void for_each_cgroup(
            const std::string &membership, const std::string &root, std::string_view controller, Visit visit
        )
        {
            std::ifstream in(membership);
            std::string line;
            // hierarchy-ID:controller-list:path, with an empty list for v2.
            while (std::getline(in, line))
            {
                const size_t first = line.find(':');
                const size_t second = first == std::string::npos ? first : line.find(':', first + 1);
                if (second == std::string::npos)
                {
                    continue;
                }
                const std::string_view controllers = std::string_view(line).substr(first + 1, second - first - 1);
                if (!controllers.empty() && !in_list(controllers, controller))
                {
                    continue;
                }
                const std::string mount = controllers.empty() ? root : root + "/" + std::string(controller);
                std::string path = line.substr(second + 1);
                for (;;)
                {
                    visit(mount + path + "/");
                    const size_t slash = path.rfind('/');
                    if (slash == std::string::npos || path.size() <= 1)
                    {
                        break;
                    }
                    path.resize(slash);
                }
            }
        }
    } // namespace

    // Reading the limits allocates. Without the memory to do so, the limits found so far stand.
    uint64_t detail::cgroup_memory_limit(const std::string &membership, const std::string &root) noexcept
    {
        uint64_t limit = std::numeric_limits<uint64_t>::max();
        try
        {
            for_each_cgroup(
                membership, root, "memory",
                [&](const std::string &dir)
                {
                    for (const char *file : { "memory.max", "memory.limit_in_bytes" })
                    {
                        if (const std::optional<std::string> line = first_line(dir + file))
                        {
                            limit = std::min(limit, number(*line).value_or(limit));
                        }
                    }
                }
            );
        }
        catch (const std::exception &)
        {
            return limit;
        }
        return limit;
    }

    // ceil(quota / period), from v2's "quota period" in cpu.max or v1's two files.
    size_t detail::cgroup_cpu_limit(const std::string &membership, const std::string &root) noexcept
    {
        size_t limit = std::numeric_limits<size_t>::max();
        const auto apply = [&](std::optional<uint64_t> quota, std::optional<uint64_t> period)
        {
            if (quota && period && *period != 0)
            {
                const uint64_t cpus = std::max<uint64_t>((*quota / *period) + (*quota % *period != 0 ? 1 : 0), 1);
                limit = static_cast<size_t>(std::min<uint64_t>(limit, cpus));
            }
        };
        try
        {
            for_each_cgroup(
                membership, root, "cpu",
                [&](const std::string &dir)
                {
                    if (const std::optional<std::string> line = first_line(dir + "cpu.max"))
                    {
                        const size_t space = line->find(' ');
                        if (space != std::string::npos)
                        {
                            const std::string_view text(*line);
                            apply(number(text.substr(0, space)), number(text.substr(space + 1)));
                        }
                    }
                    const std::optional<std::string> quota = first_line(dir + "cpu.cfs_quota_us");
                    const std::optional<std::string> period = first_line(dir + "cpu.cfs_period_us");
                    if (quota && period)
                    {
                        apply(number(*quota), number(*period));
                    }
                }
            );
        }
        catch (const std::exception &)
        {
            return limit;
        }
        return limit;
    }

    uint64_t memory_limit() noexcept
    {
#ifdef _WIN32
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        return GlobalMemoryStatusEx(&status) != 0 ? status.ullTotalPhys : 0;
#else
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long page_size = sysconf(_SC_PAGESIZE);
        uint64_t memory = pages > 0 && page_size > 0 ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size)
                                                     : std::numeric_limits<uint64_t>::max();
#ifdef __linux__
        memory = std::min(memory, detail::cgroup_memory_limit("/proc/self/cgroup", "/sys/fs/cgroup"));
#endif
        return memory == std::numeric_limits<uint64_t>::max() ? 0 : memory;
#endif
    }

    size_t cpu_limit() noexcept
    {
        size_t cpus = std::thread::hardware_concurrency();
#ifdef __linux__
        cpu_set_t set;
        CPU_ZERO(&set);
        // Fails with EINVAL past CPU_SETSIZE (1024) CPUs, where the logical count stands.
        if (sched_getaffinity(0, sizeof set, &set) == 0)
        {
            cpus = static_cast<size_t>(CPU_COUNT(&set));
        }
        cpus = std::min(cpus, detail::cgroup_cpu_limit("/proc/self/cgroup", "/sys/fs/cgroup"));
#endif
        return std::max<size_t>(cpus, 1);
    }
} // namespace platform
