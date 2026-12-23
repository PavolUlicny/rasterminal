#include "src/render/cpu/levels.h"

#include "src/platform/expected.h"
#include "src/render/backend.h"
#include "src/render/cpu/kernels.h"

#include "hwy/detect_compiler_arch.h"
#include "hwy/detect_targets.h"
#include "hwy/targets.h"
#include "hwy/x86_cpuid.h" // IWYU pragma: keep

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace render::cpu
{
    namespace
    {
        // Highway's sets of targets are signed.
        constexpr uint64_t bits(int64_t targets) noexcept
        {
            return static_cast<uint64_t>(targets);
        }

        constexpr uint64_t PLAIN_TARGETS = bits(HWY_SCALAR) | bits(HWY_EMU128);

        // The levels Highway would pick on this CPU although it lacks an instruction their code has.
        // Compilers turn bit-counting loops into POPCNT from SSE4 up, and Highway does not look for
        // it. Real CPUs with SSE4 have it, but a virtual one can report AVX2 without it.
        int64_t broken_targets() noexcept
        {
#if HWY_ARCH_X86
            uint32_t leaf[4];
            hwy::x86::Cpuid(1, 0, leaf);
            constexpr int POPCNT = 23;
            if (!hwy::x86::IsBitSet(leaf[2], POPCNT))
            {
                return HWY_SSE4 | (HWY_SSE4 - 1); // a better target has a lower bit
            }
#endif
            return 0;
        }

        const Kernels *best_kernels()
        {
            static const Kernels *const kernels = []
            {
                // Nothing may ask Highway for its supported targets between these two: that would
                // undo the disabling.
                hwy::DisableTargets(broken_targets());
                return dispatched_kernels();
            }();
            return kernels;
        }

        std::string names(std::span<const Kernels *const> levels)
        {
            std::string list = "baseline";
            for (const Kernels *k : levels)
            {
                list.append(", ").append(level_name(*k));
            }
            return list;
        }
    } // namespace

    std::span<const Kernels *const> available_kernels()
    {
        static const std::vector<const Kernels *> levels = []
        {
            const Kernels *best = best_kernels(); // before Highway's choice is forced below
            std::vector<const Kernels *> found;
            for (uint64_t targets = bits(hwy::SupportedTargets()) & bits(compiled_targets()); targets != 0;)
            {
                const uint64_t lowest_level = std::bit_floor(targets);
                targets ^= lowest_level;
                hwy::SetSupportedTargetsForTest(static_cast<int64_t>(lowest_level));
                found.push_back(dispatched_kernels());
            }
            hwy::SetSupportedTargetsForTest(0);
            return found.empty() ? std::vector{ best } : found;
        }();
        return levels;
    }

    platform::Expected<const Kernels *, std::string> select_kernels(CpuIsa requested)
    {
        std::string_view name = requested.name;
        std::string source;
        // Read when the backend is created, before any thread that could change the environment.
        const char *variable = std::getenv("RASTERMINAL_CPU_ISA"); // NOLINT(concurrency-mt-unsafe)
        // Empty counts as unset: Windows cannot tell the two apart.
        if (name.empty() && variable != nullptr && *variable != '\0')
        {
            name = variable;
            source = "RASTERMINAL_CPU_ISA=";
        }
        if (name.empty())
        {
            return best_kernels();
        }
        const std::span<const Kernels *const> levels = available_kernels();
        const auto found = std::ranges::find_if(
            levels,
            [name](const Kernels *k) { return name == CpuIsa::Baseline.name ? !k->plain : name == level_name(*k); }
        );
        if (found != levels.end())
        {
            return *found;
        }
        if (name == CpuIsa::Baseline.name)
        {
            return levels.front();
        }
        return platform::Unexpected{ source.append(name) + ": not a level this build has and this CPU runs (" +
                                     names(levels) + ")" };
    }

    std::string_view level_name(const Kernels &kernels) noexcept
    {
        return kernels.plain ? target_name(HWY_SCALAR) : target_name(kernels.target);
    }

    std::string_view target_name(int64_t target) noexcept
    {
        if ((bits(target) & PLAIN_TARGETS) != 0)
        {
            return "plain";
        }
        return (bits(target) & bits(HWY_ALL_NEON)) != 0 ? "NEON" : hwy::TargetName(target);
    }
} // namespace render::cpu
