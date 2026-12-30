#pragma once

// The CPU backend's kernels at the CPU levels of src/simd/levels.h: one table (kernels.h) per level,
// compiled into render::cpu::N_<level>.

#include "src/platform/expected.h"

#include <span>
#include <string>
#include <string_view>

namespace render
{
    struct CpuIsa;
}

namespace render::cpu
{
    struct Kernels;

    // The tables of simd::levels(), in the same order: `plain` below the others where a build has both.
    [[nodiscard]] std::span<const Kernels *const> available_kernels();

    // The table `requested` names, or the one RASTERMINAL_CPU_ISA names when it asks for the best
    // level. An error names the value and the levels available: nothing falls back to another level.
    [[nodiscard]] platform::Expected<const Kernels *, std::string> select_kernels(CpuIsa requested);

    // simd::name of the table's level, but `plain` for one that computes with simd/plain.h, whatever
    // its target.
    [[nodiscard]] std::string_view level_name(const Kernels &kernels) noexcept;
} // namespace render::cpu
