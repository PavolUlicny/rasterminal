#pragma once

// The CPU levels and the choice between them. The hot code is compiled once per level, into
// render::cpu::N_<level>, each level with one table of kernels (kernels.h). Highway compiles the
// levels and picks the best one the CPU runs; this takes its choice or a level asked for by name.

#include "src/platform/expected.h"

#include <cstdint>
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

    // The tables of the levels in this build that this CPU runs, lowest level first: `plain` below
    // the others where a build has both. At least one.
    [[nodiscard]] std::span<const Kernels *const> available_kernels();

    // The table `requested` names, or the one RASTERMINAL_CPU_ISA names when it asks for the best
    // level. An error names the value and the levels available: nothing falls back to another level.
    [[nodiscard]] platform::Expected<const Kernels *, std::string> select_kernels(CpuIsa requested);

    // The name users see: Highway's, but `NEON` for any of its NEON targets, and `plain` for a level
    // that computes with simd/plain.h, whatever its target.
    [[nodiscard]] std::string_view level_name(const Kernels &kernels) noexcept;
    // The same for one bit of compiled_targets().
    [[nodiscard]] std::string_view target_name(int64_t target) noexcept;
} // namespace render::cpu
