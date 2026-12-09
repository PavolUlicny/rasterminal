#include "src/render/cpu/isa.h"

#include "src/platform/expected.h"
#include "src/render/backend.h"
#include "src/render/cpu/kernels.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace render::cpu
{
    namespace
    {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
        struct Cpuid
        {
            uint32_t eax, ebx, ecx;
        };
        Cpuid cpuid(uint32_t leaf) noexcept
        {
            std::array<int, 4> r{};
            __cpuidex(r.data(), static_cast<int>(leaf), 0);
            return { static_cast<uint32_t>(r[0]), static_cast<uint32_t>(r[1]), static_cast<uint32_t>(r[2]) };
        }
        uint64_t xcr0() noexcept
        {
            return _xgetbv(0);
        }
#elif defined(__x86_64__) || defined(__i386__)
        struct Cpuid
        {
            uint32_t eax, ebx, ecx, edx;
        };
        Cpuid cpuid(uint32_t leaf) noexcept
        {
            Cpuid r{};
            __cpuid_count(leaf, 0, r.eax, r.ebx, r.ecx, r.edx);
            return r;
        }
        // GCC and Clang compile _xgetbv only for targets with XSAVE. detect() calls this only
        // after CPUID reports OSXSAVE. GCC declares the result signed on 32-bit targets.
        __attribute__((target("xsave"))) uint64_t xcr0() noexcept
        {
            return static_cast<uint64_t>(_xgetbv(0));
        }
#endif

        Level detect() noexcept
        {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
            if (cpuid(0).eax < 7)
            {
                return Level::Baseline;
            }
            const uint32_t features = cpuid(1).ecx;
            const bool osxsave = (features & (1u << 27u)) != 0;
            // xgetbv faults unless the OS enabled XSAVE. XCR0 bits 1 and 2: the OS saves XMM
            // and YMM registers on a context switch, without which AVX code loses state.
            if (!osxsave || (xcr0() & 6u) != 6u)
            {
                return Level::Baseline;
            }
            // Every extension the avx2 level's target("avx2,fma,f16c") enables, implied ones
            // included: SSE3, SSSE3, FMA, SSE4.1, SSE4.2, POPCNT, AVX and F16C. The compiler turns
            // bit-counting loops into POPCNT there, and a virtual CPU can report AVX2 without it.
            constexpr uint32_t avx2_level = (1u << 0u) | (1u << 9u) | (1u << 12u) | (1u << 19u) | (1u << 20u) |
                                            (1u << 23u) | (1u << 28u) | (1u << 29u);
            const bool avx2 = (cpuid(7).ebx & (1u << 5u)) != 0;
            return avx2 && (features & avx2_level) == avx2_level ? Level::Avx2 : Level::Baseline;
#elif defined(__aarch64__) || defined(_M_ARM64)
            return Level::Neon;
#else
            return Level::Baseline;
#endif
        }

        constexpr std::array tables = {
#ifdef RASTERMINAL_CPU_LEVEL_BASELINE
            &baseline::kernels,
#endif
#ifdef RASTERMINAL_CPU_LEVEL_AVX2
            &avx2::kernels,
#endif
#ifdef RASTERMINAL_CPU_LEVEL_NEON
            &neon::kernels,
#endif
#ifdef RASTERMINAL_CPU_LEVEL_NATIVE
            &native::kernels,
#endif
        };
    } // namespace

    Level detect_level() noexcept
    {
        static const Level level = detect();
        return level;
    }

    bool level_runs(Level level) noexcept
    {
        switch (level)
        {
        case Level::Baseline:
        case Level::Native:
            return true;
        case Level::Avx2:
        case Level::Neon:
            return detect_level() == level;
        }
        return false;
    }

    // cppcheck-suppress unusedFunction -- tests call it until the CPU backend does.
    std::span<const Kernels *const> compiled_kernels() noexcept
    {
        return tables;
    }

    platform::Expected<const Kernels *, std::string> select_kernels(CpuIsa requested)
    {
        bool lowest = requested == CpuIsa::Baseline;
        // Read when the backend is created, before any thread that could change the environment.
        const char *forced = std::getenv("RASTERMINAL_CPU_ISA"); // NOLINT(concurrency-mt-unsafe)
        // Empty counts as unset: Windows cannot tell the two apart.
        if (forced != nullptr && *forced != '\0')
        {
            if (std::string_view(forced) != "baseline")
            {
                return platform::Unexpected{ "RASTERMINAL_CPU_ISA=" + std::string(forced) +
                                             " is not a CPU level; the one accepted value is baseline" };
            }
            lowest = true;
        }
        if (lowest)
        {
            return tables.front();
        }
        for (size_t i = tables.size(); i-- > 0;)
        {
            if (level_runs(tables[i]->level))
            {
                return tables[i];
            }
        }
        return tables.front();
    }

    std::string_view level_name(Level level) noexcept
    {
        switch (level)
        {
        case Level::Baseline:
            return "baseline";
        case Level::Avx2:
            return "avx2";
        case Level::Neon:
            return "neon";
        case Level::Native:
            return "native";
        }
        return "unknown";
    }
} // namespace render::cpu
