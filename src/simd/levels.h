#pragma once

// The CPU levels: what the compiler may use beyond the baseline, once per version of the vector
// instructions. Highway compiles the per-ISA sources (begin.h) once per level and knows which levels
// the CPU runs. Its choice is one per process, so everything that has kernels gets them through here.

#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>

namespace simd
{
    // The level names besides Highway's: the lowest one with vectors, and code without any.
    inline constexpr std::string_view BASELINE = "baseline";
    inline constexpr std::string_view PLAIN = "plain";

    // The levels of this build that this CPU runs, as Highway's bits, lowest first. At least one.
    [[nodiscard]] std::span<const int64_t> levels();

    // The level RASTERMINAL_CPU_ISA names, when it is one of levels(), else the best one.
    [[nodiscard]] int64_t level();

    // RASTERMINAL_CPU_ISA, unless it is unset or empty, which Windows cannot tell apart.
    [[nodiscard]] std::optional<std::string_view> asked_for();

    // The name users see: Highway's, but `NEON` for any of its NEON targets.
    [[nodiscard]] std::string_view name(int64_t level) noexcept;

    namespace detail
    {
        // While it lives, Highway dispatches to one level. One at a time in the process.
        class Forced
        {
          public:
            explicit Forced(int64_t level);
            ~Forced();
            Forced(const Forced &) = delete;
            Forced &operator=(const Forced &) = delete;
            Forced(Forced &&) = delete;
            Forced &operator=(Forced &&) = delete;

          private:
            std::scoped_lock<std::mutex> m_lock;
        };
    } // namespace detail

    // What `dispatch`, which calls through HWY_DYNAMIC_DISPATCH, returns at `level`, one of levels().
    template <class Dispatch> [[nodiscard]] auto at(int64_t level, const Dispatch &dispatch)
    {
        const detail::Forced forced(level);
        return dispatch();
    }
} // namespace simd
