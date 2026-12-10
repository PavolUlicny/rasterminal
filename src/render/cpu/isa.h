#pragma once

// CPU ISA levels and the choice between them (PLAN 5.10). The hot code is compiled once per level
// into render::cpu::<level>, each level exporting one table of kernels (kernels.h); this picks the
// table the CPU can run.

#include "src/platform/expected.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace render
{
    enum class CpuIsa : uint8_t;
}

// The calling convention of every function a per-ISA object exports through a table. On 32-bit
// MSVC those objects compile with /Gv (CMakeLists.txt), and their exports stay __cdecl so the
// rest of the program calls them as it declares them.
#if defined(_MSC_VER) && defined(_M_IX86)
#define RASTERMINAL_KERNEL_CALL __cdecl
#else
#define RASTERMINAL_KERNEL_CALL
#endif

// Keeps a rarely taken path out of the hot per-ISA function that calls it.
#if defined(_MSC_VER) && !defined(__clang__)
#define RASTERMINAL_NOINLINE __declspec(noinline)
#else
#define RASTERMINAL_NOINLINE __attribute__((noinline))
#endif

namespace render::cpu
{
    // Portable builds compile Baseline and Avx2 on x86-64, Baseline on 32-bit x86 and other
    // architectures, and Neon on arm64. Developer builds (-march=native) compile only Native.
    enum class Level : uint8_t
    {
        Baseline,
        Avx2,
        Neon,
        Native,
    };

    struct Kernels;

    // The best level this CPU and OS run: on x86, Avx2 when the CPU has AVX2, FMA, F16C and the
    // extensions they imply, POPCNT included, and the OS saves YMM state, else Baseline; Neon on
    // arm64; Baseline elsewhere. Detected once.
    [[nodiscard]] Level detect_level() noexcept;

    // Whether code compiled for `level` runs here. Native always does: the build targets this
    // machine.
    [[nodiscard]] bool level_runs(Level level) noexcept;

    // The kernel tables in this build, lowest level first.
    [[nodiscard]] std::span<const Kernels *const> compiled_kernels() noexcept;

    // The table to use: the highest compiled level that runs here, or the lowest compiled one
    // when `requested` is CpuIsa::Baseline or RASTERMINAL_CPU_ISA is `baseline`. Any other
    // nonempty value of the variable is an error naming it.
    [[nodiscard]] platform::Expected<const Kernels *, std::string> select_kernels(CpuIsa requested);

    // "baseline", "avx2", "neon" or "native", for --bench and --info.
    [[nodiscard]] std::string_view level_name(Level level) noexcept;
} // namespace render::cpu
