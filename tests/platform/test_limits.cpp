#include "tests/test.h"
#include "src/platform/limits.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>

namespace
{
    constexpr uint64_t GIB = uint64_t{ 1 } << 30u;

    // A cgroup tree and membership file under the temp directory, removed afterwards.
    struct FakeCgroups
    {
        std::filesystem::path root;

        explicit FakeCgroups(const std::string &name)
            : root(std::filesystem::temp_directory_path() / ("rasterminal_limits_" + name))
        {
            std::filesystem::remove_all(root);
        }
        ~FakeCgroups()
        {
            std::error_code ignored;
            std::filesystem::remove_all(root, ignored);
        }
        FakeCgroups(const FakeCgroups &) = delete;
        FakeCgroups &operator=(const FakeCgroups &) = delete;
        FakeCgroups(FakeCgroups &&) = delete;
        FakeCgroups &operator=(FakeCgroups &&) = delete;

        void write(const std::string &relative, const std::string &text) const
        {
            const std::filesystem::path path = root / relative;
            std::filesystem::create_directories(path.parent_path());
            std::ofstream(path) << text << '\n';
        }
        [[nodiscard]] std::string membership() const { return (root / "self_cgroup").string(); }
        [[nodiscard]] std::string mount() const { return (root / "fs").string(); }
    };
} // namespace

// The tightest limit anywhere up the tree applies, and "max" is no limit. It is in the middle here,
// so neither the first nor the last value read passes for it.
TEST(limits, cgroup_v2_takes_the_smallest_limit_up_the_tree)
{
    const FakeCgroups cgroups("v2");
    cgroups.write("self_cgroup", "0::/a/b/c");
    cgroups.write("fs/memory.max", std::to_string(3 * GIB));
    cgroups.write("fs/a/memory.max", std::to_string(GIB));
    cgroups.write("fs/a/b/memory.max", std::to_string(2 * GIB));
    cgroups.write("fs/a/b/c/memory.max", "max");
    cgroups.write("fs/cpu.max", "800000 100000");
    cgroups.write("fs/a/cpu.max", "250000 100000");
    cgroups.write("fs/a/b/cpu.max", "max 100000");
    cgroups.write("fs/a/b/c/cpu.max", "400000 100000");
    ASSERT_EQ(platform::detail::cgroup_memory_limit(cgroups.membership(), cgroups.mount()), GIB);
    ASSERT_EQ(platform::detail::cgroup_cpu_limit(cgroups.membership(), cgroups.mount()), size_t{ 3 });
}

// Docker on cgroup v1 without a cgroup namespace: /proc/self/cgroup names the host's path, which
// the container's mount lacks, so the limit comes from the mount's root. A quota of -1 is none.
TEST(limits, cgroup_v1_container_reads_the_mount_root)
{
    const FakeCgroups cgroups("v1");
    cgroups.write("self_cgroup", "5:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n0::/");
    cgroups.write("fs/memory/memory.limit_in_bytes", std::to_string(2 * GIB));
    cgroups.write("fs/cpu/cpu.cfs_quota_us", "-1");
    cgroups.write("fs/cpu/cpu.cfs_period_us", "100000");
    ASSERT_EQ(platform::detail::cgroup_memory_limit(cgroups.membership(), cgroups.mount()), 2 * GIB);
    ASSERT_EQ(
        platform::detail::cgroup_cpu_limit(cgroups.membership(), cgroups.mount()), std::numeric_limits<size_t>::max()
    );
    cgroups.write("fs/cpu/cpu.cfs_quota_us", "50000");
    ASSERT_EQ(platform::detail::cgroup_cpu_limit(cgroups.membership(), cgroups.mount()), size_t{ 1 });
}

TEST(limits, no_cgroups_is_no_limit)
{
    const FakeCgroups cgroups("none");
    ASSERT_EQ(
        platform::detail::cgroup_memory_limit(cgroups.membership(), cgroups.mount()),
        std::numeric_limits<uint64_t>::max()
    );
    ASSERT_EQ(
        platform::detail::cgroup_cpu_limit(cgroups.membership(), cgroups.mount()), std::numeric_limits<size_t>::max()
    );
    ASSERT_TRUE(platform::cpu_limit() >= 1);
}
