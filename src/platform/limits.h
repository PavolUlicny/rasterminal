#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace platform
{
    // The memory this process may use in bytes: the machine's physical memory, capped on Linux by
    // the limit of the process's cgroup or any cgroup above it. 0 when the OS reports neither.
    [[nodiscard]] uint64_t memory_limit() noexcept;

    // The CPUs this process may keep busy, at least 1: on Linux the CPUs its affinity mask allows,
    // capped by the CPU quota of its cgroups and rounded up; elsewhere the logical CPUs.
    [[nodiscard]] size_t cpu_limit() noexcept;

    namespace detail
    {
        // The smallest memory limit in bytes and CPU quota in CPUs, rounded up, of the cgroups
        // `membership` (a /proc/<pid>/cgroup) lists, with the hierarchies mounted at `root`; the
        // type's maximum without one.
        [[nodiscard]] uint64_t cgroup_memory_limit(const std::string &membership, const std::string &root) noexcept;
        [[nodiscard]] size_t cgroup_cpu_limit(const std::string &membership, const std::string &root) noexcept;
    } // namespace detail
} // namespace platform
