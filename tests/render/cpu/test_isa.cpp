#include "tests/test.h"

#include "src/render/backend.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/kernels.h"

#include <array>
#include <cstdlib>
#include <initializer_list>
#include <string>

namespace
{
    using render::CpuIsa;
    using render::cpu::Kernels;
    using render::cpu::Level;

    // The test binary is single-threaded, so environment mutation is safe.
    void set_env(const char *name, const char *value)
    {
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 1); // NOLINT(concurrency-mt-unsafe)
#endif
    }

    void unset_env(const char *name)
    {
#ifdef _WIN32
        _putenv_s(name, "");
#else
        unsetenv(name); // NOLINT(concurrency-mt-unsafe)
#endif
    }

    // Restores the variable even after a failed assertion.
    struct ScopedEnv
    {
        const char *name;
        std::string saved;
        bool was_set;
        explicit ScopedEnv(const char *n) : name(n)
        {
            const char *v = getenv(name); // NOLINT(concurrency-mt-unsafe)
            was_set = v != nullptr;
            saved = was_set ? v : "";
        }
        ~ScopedEnv()
        {
            if (was_set)
            {
                set_env(name, saved.c_str());
            }
            else
            {
                unset_env(name);
            }
        }
        ScopedEnv(const ScopedEnv &) = delete;
        ScopedEnv &operator=(const ScopedEnv &) = delete;
        ScopedEnv(ScopedEnv &&) = delete;
        ScopedEnv &operator=(ScopedEnv &&) = delete;
    };

    constexpr const char *ISA_VAR = "RASTERMINAL_CPU_ISA";

    const Kernels *best_runnable()
    {
        const Kernels *best = nullptr;
        for (const Kernels *k : render::cpu::compiled_kernels())
        {
            if (render::cpu::level_runs(k->level))
            {
                best = k;
            }
        }
        return best;
    }
} // namespace

TEST(cpu_isa, detection_finds_a_level_this_machine_runs)
{
    const Level level = render::cpu::detect_level();
    ASSERT_TRUE(level != Level::Native);
    ASSERT_TRUE(render::cpu::level_runs(level));
    ASSERT_TRUE(render::cpu::level_runs(Level::Baseline));
#if defined(__aarch64__) || defined(_M_ARM64)
    ASSERT_TRUE(level == Level::Neon);
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    // The compiler's own detection, which also checks that the OS saves YMM state. clang-cl
    // leaves it out: its data lives in compiler-rt, which clang-cl does not link. The avx2
    // level's target enables the SSE extensions and POPCNT too; an emulator such as
    // `qemu-x86_64 -cpu Haswell,-popcnt` reports AVX2 without them.
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                      __builtin_cpu_supports("f16c") && __builtin_cpu_supports("sse3") &&
                      __builtin_cpu_supports("ssse3") && __builtin_cpu_supports("sse4.1") &&
                      __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("popcnt");
    ASSERT_EQ(level == Level::Avx2, avx2);
    ASSERT_EQ(render::cpu::level_runs(Level::Avx2), avx2);
#endif
}

TEST(cpu_isa, best_picks_the_highest_compiled_level_that_runs)
{
    ScopedEnv guard(ISA_VAR);
    unset_env(ISA_VAR);
    const auto chosen = render::cpu::select_kernels(CpuIsa::Best);
    ASSERT_TRUE(chosen.has_value());
    ASSERT_TRUE(*chosen == best_runnable());

    // An empty variable counts as unset.
    set_env(ISA_VAR, "");
    const auto empty = render::cpu::select_kernels(CpuIsa::Best);
    ASSERT_TRUE(empty.has_value());
    ASSERT_TRUE(*empty == best_runnable());
}

TEST(cpu_isa, baseline_is_forced_by_the_option_and_by_the_variable)
{
    ScopedEnv guard(ISA_VAR);
    const Kernels *lowest = render::cpu::compiled_kernels().front();
    unset_env(ISA_VAR);
    const auto by_option = render::cpu::select_kernels(CpuIsa::Baseline);
    ASSERT_TRUE(by_option.has_value());
    ASSERT_TRUE(*by_option == lowest);

    set_env(ISA_VAR, "baseline");
    const auto by_variable = render::cpu::select_kernels(CpuIsa::Best);
    ASSERT_TRUE(by_variable.has_value());
    ASSERT_TRUE(*by_variable == lowest);
}

TEST(cpu_isa, any_other_value_of_the_variable_is_an_error_naming_it)
{
    ScopedEnv guard(ISA_VAR);
    for (const char *value : { "avx2", "Baseline", "native", "avx512 " })
    {
        set_env(ISA_VAR, value);
        for (const CpuIsa isa : { CpuIsa::Best, CpuIsa::Baseline })
        {
            const auto chosen = render::cpu::select_kernels(isa);
            ASSERT_FALSE(chosen.has_value());
            ASSERT_TRUE(chosen.error().find(std::string("RASTERMINAL_CPU_ISA=") + value) != std::string::npos);
        }
    }
}

TEST(cpu_isa, levels_have_their_names)
{
    ASSERT_TRUE(render::cpu::level_name(Level::Baseline) == "baseline");
    ASSERT_TRUE(render::cpu::level_name(Level::Avx2) == "avx2");
    ASSERT_TRUE(render::cpu::level_name(Level::Neon) == "neon");
    ASSERT_TRUE(render::cpu::level_name(Level::Native) == "native");
}

TEST(cpu_isa, every_runnable_compiled_level_evaluates_the_shared_math_table)
{
    // Eleven elements: one full group of eight and a partial one for the wide entry.
    constexpr size_t count = 11;
    const auto compiled = render::cpu::compiled_kernels();
    ASSERT_FALSE(compiled.empty());
    for (const Kernels *k : compiled)
    {
        ASSERT_TRUE(k->shared_scalar != nullptr && k->shared_wide != nullptr);
        if (!render::cpu::level_runs(k->level))
        {
            continue;
        }
        for (const auto entry : { k->shared_scalar, k->shared_wide })
        {
            std::array<float, count> in{};
            std::array<float, count + 1> out{};
            for (size_t i = 0; i < count; ++i)
            {
                in[i] = static_cast<float>(i) / 10.0f;
            }
            out.back() = -1.0f;
            render::cpu::SharedArrays arrays;
            arrays.in = { in.data(), in.data(), in.data() };
            arrays.out = { out.data(), out.data(), out.data() };
            arrays.count = count;
            entry(render::cpu::SharedFn::TonemapNone, arrays);
            for (size_t i = 0; i < count; ++i)
            {
                ASSERT_EQ(out[i], in[i]);
            }
            // Nothing past count is written.
            ASSERT_EQ(out.back(), -1.0f);
        }
    }
}
