#include "src/simd/levels.h"

#include "hwy/detect_compiler_arch.h"
#include "hwy/detect_targets.h"
#include "hwy/targets.h"
#include "hwy/x86_cpuid.h" // IWYU pragma: keep

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace simd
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

        std::mutex &choice()
        {
            static std::mutex mutex;
            return mutex;
        }
    } // namespace

    std::span<const int64_t> levels()
    {
        static const std::vector<int64_t> found = []
        {
            const std::scoped_lock lock(choice());
            // Nothing may ask Highway for its supported targets before: that would undo the disabling.
            hwy::DisableTargets(broken_targets());
            std::vector<int64_t> runs;
            for (uint64_t targets = bits(hwy::SupportedTargets()) & bits(HWY_TARGETS); targets != 0;)
            {
                const uint64_t lowest_level = std::bit_floor(targets);
                targets ^= lowest_level;
                runs.push_back(static_cast<int64_t>(lowest_level));
            }
            return runs.empty() ? std::vector<int64_t>{ HWY_STATIC_TARGET } : runs;
        }();
        return found;
    }

    int64_t level()
    {
        static const int64_t chosen = []
        {
            const std::span<const int64_t> all = levels();
            const std::optional<std::string_view> asked = asked_for();
            const auto found = std::ranges::find_if(
                all, [&asked](int64_t l) { return asked == BASELINE ? name(l) != PLAIN : asked == name(l); }
            );
            return found != all.end() ? *found : asked == BASELINE ? all.front() : all.back();
        }();
        return chosen;
    }

    std::optional<std::string_view> asked_for()
    {
        // Read before any thread that could change the environment.
        const char *variable = std::getenv("RASTERMINAL_CPU_ISA"); // NOLINT(concurrency-mt-unsafe)
        return variable != nullptr && *variable != '\0' ? std::optional<std::string_view>(variable) : std::nullopt;
    }

    std::string_view name(int64_t level) noexcept
    {
        if ((bits(level) & PLAIN_TARGETS) != 0)
        {
            return PLAIN;
        }
        return (bits(level) & bits(HWY_ALL_NEON)) != 0 ? "NEON" : hwy::TargetName(level);
    }

    detail::Forced::Forced(int64_t level) : m_lock((static_cast<void>(levels()), choice()))
    {
        hwy::SetSupportedTargetsForTest(level);
    }

    detail::Forced::~Forced()
    {
        hwy::SetSupportedTargetsForTest(0);
    }
} // namespace simd
