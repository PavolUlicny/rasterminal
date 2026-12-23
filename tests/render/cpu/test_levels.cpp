#include "tests/test.h"

#include "src/render/backend.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#elif defined(__linux__) && (defined(__powerpc__) || defined(__loongarch__) || defined(__s390x__))
#include <sys/auxv.h>
#endif

// Which levels a build has and which one it picks. A level that is too high crashes and one that is
// too low is only slow, so nobody would notice it: these tests work out both from the compiler's
// predefined macros and the CPU's own feature bits, and ask neither Highway nor its headers.

namespace
{
    using render::CpuIsa;
    using render::cpu::Kernels;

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

    struct Rung
    {
        std::string_view name;
        bool in_baseline; // the compiler's flags allow it everywhere
        bool cpu_has;
    };

#if defined(__x86_64__) || defined(__i386__)
    // The levels of this processor family, lowest first.
    std::vector<Rung> ladder()
    {
        uint32_t a = 0;
        uint32_t b = 0;
        uint32_t c = 0;
        uint32_t d = 0;
        const auto bit = [](uint32_t reg, int n) { return ((reg >> n) & 1u) != 0; };
        ASSERT_TRUE(__get_cpuid(1, &a, &b, &c, &d) != 0);
        // SSE3, SSSE3, SSE4.1, SSE4.2 and POPCNT, which compilers use from SSE4 up.
        const bool sse4 = bit(c, 0) && bit(c, 9) && bit(c, 19) && bit(c, 20) && bit(c, 23);
        const bool avx_and_f16c = bit(c, 28) && bit(c, 29);
        bool ymm_saved = false;
        if (bit(c, 27)) // OSXSAVE: without it XGETBV is an invalid instruction
        {
            uint32_t low = 0;
            uint32_t high = 0;
            // NOLINTNEXTLINE(hicpp-no-assembler) the intrinsic needs -mxsave for the whole file
            __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
            ymm_saved = (low & 6u) == 6u;
        }
        const bool avx2 = __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && bit(b, 5);
        const bool lzcnt = __get_cpuid(0x80000001u, &a, &b, &c, &d) != 0 && bit(c, 5);
#if defined(__SSE4_1__) && defined(__SSE4_2__)
        constexpr bool built_for_sse4 = true;
#else
        constexpr bool built_for_sse4 = false;
#endif
#if defined(__AVX2__) && defined(__F16C__) && defined(__LZCNT__)
        constexpr bool built_for_avx2 = true;
#else
        constexpr bool built_for_avx2 = false;
#endif
        return { { "SSE2", true, true },
                 { "SSE4", built_for_sse4, sse4 },
                 { "AVX2", built_for_avx2, sse4 && avx_and_f16c && ymm_saved && avx2 && lzcnt } };
    }
#elif defined(__aarch64__)
    std::vector<Rung> ladder()
    {
        return { { "NEON", true, true } };
    }
#elif defined(__powerpc__) && defined(_ARCH_PWR8) && defined(__VSX__)
    std::vector<Rung> ladder()
    {
#ifdef _ARCH_PWR9
        constexpr bool power9 = true;
#else
        constexpr bool power9 = false;
#endif
#ifdef _ARCH_PWR10
        constexpr bool power10 = true;
#else
        constexpr bool power10 = false;
#endif
#ifdef __linux__
        const unsigned long has = getauxval(AT_HWCAP2);
        return { { "PPC8", true, true },
                 { "PPC9", power9, (has & 0x00800000ul) != 0 },
                 { "PPC10", power10, (has & 0x00040000ul) != 0 } };
#else
        return { { "PPC8", true, true }, { "PPC9", power9, power9 }, { "PPC10", power10, power10 } };
#endif
    }
#elif defined(__loongarch_sx)
    std::vector<Rung> ladder()
    {
#ifdef __loongarch_asx
        return { { "LSX", true, true }, { "LASX", true, true } };
#elif defined(__clang__)
        return { { "LSX", true, true }, { "LASX", false, (getauxval(AT_HWCAP) & (1ul << 5)) != 0 } };
#else
        return { { "LSX", true, true } };
#endif
    }
#elif defined(__s390x__) && defined(__VEC__) && __ARCH__ >= 12
    std::vector<Rung> ladder()
    {
#if __ARCH__ >= 13
        return { { "Z14", true, true }, { "Z15", true, true } };
#else
        return { { "Z14", true, true }, { "Z15", false, (getauxval(AT_HWCAP) & 32768ul) != 0 } };
#endif
    }
#elif defined(__wasm_simd128__)
    std::vector<Rung> ladder()
    {
        return { { "WASM", true, true } };
    }
#else
    // No vectors that fit the renderer's types.
    std::vector<Rung> ladder()
    {
        return { { "plain", true, true } };
    }
#endif

    // The levels this build should have that this CPU runs, lowest first.
    std::vector<std::string_view> expected_levels()
    {
        const std::vector<Rung> all = ladder();
        // The compiler may use the instructions of its best baseline level everywhere, so a lower
        // one would be the same code again.
        const auto best_in_baseline =
            std::ranges::find_if(all.rbegin(), all.rend(), [](const Rung &r) { return r.in_baseline; }).base() - 1;
        std::vector<std::string_view> names;
#ifdef RASTERMINAL_CPU_ALL_LEVELS
        if (all.front().name != "plain")
        {
            names.emplace_back("plain");
        }
#endif
        for (auto r = best_in_baseline; r != all.end(); ++r)
        {
#ifdef RASTERMINAL_TEST_DEVELOPER_BUILD
            if (r != best_in_baseline)
            {
                break;
            }
#endif
            if (r->cpu_has)
            {
                names.push_back(r->name);
            }
        }
        return names;
    }

    std::vector<std::string_view> names_of(std::span<const Kernels *const> levels)
    {
        std::vector<std::string_view> names;
        for (const Kernels *k : levels)
        {
            names.push_back(render::cpu::level_name(*k));
        }
        return names;
    }

    std::string joined(const std::vector<std::string_view> &names)
    {
        std::string all;
        for (const std::string_view n : names)
        {
            all.append(all.empty() ? "" : ", ").append(n);
        }
        return all;
    }

    // The level `name` gives through the option, or nothing after an error that names it.
    std::optional<std::string_view> chosen(std::string_view name)
    {
        const auto kernels = render::cpu::select_kernels(CpuIsa{ name });
        if (!kernels)
        {
            ASSERT_TRUE(kernels.error().starts_with(std::string(name) + ":"));
            return std::nullopt;
        }
        return render::cpu::level_name(**kernels);
    }

    // The same through the variable.
    std::optional<std::string_view> chosen_by_variable(const std::string &name)
    {
        set_env(ISA_VAR, name.c_str());
        const auto kernels = render::cpu::select_kernels(CpuIsa::Best);
        if (!kernels)
        {
            ASSERT_TRUE(kernels.error().starts_with("RASTERMINAL_CPU_ISA=" + name + ":"));
            return std::nullopt;
        }
        return render::cpu::level_name(**kernels);
    }
} // namespace

TEST(cpu_levels, expected)
{
    const std::vector<std::string_view> want = expected_levels();
    const std::vector<std::string_view> got = names_of(render::cpu::available_kernels());
    if (got != want)
    {
        ASSERT_FAIL("levels " + joined(got) + ", expected " + joined(want));
    }
    const ScopedEnv guard(ISA_VAR);
    unset_env(ISA_VAR);
    ASSERT_TRUE(chosen("") == want.back());
    // An empty variable counts as unset.
    ASSERT_TRUE(chosen_by_variable("") == want.back());
}

TEST(cpu_levels, names)
{
    const ScopedEnv guard(ISA_VAR);
    const std::vector<std::string_view> levels = expected_levels();
    const std::string_view baseline = levels.size() > 1 && levels.front() == "plain" ? levels[1] : levels.front();
    unset_env(ISA_VAR);
    ASSERT_TRUE(chosen("baseline") == baseline);
    ASSERT_TRUE(chosen_by_variable("baseline") == baseline);
    // Highway would answer a level this CPU lacks with a lower one.
    for (const std::string_view name :
         { "plain", "SSE2",   "SSSE3",  "SSE4",     "AVX2", "AVX3",  "NEON",  "NEON_WITHOUT_AES",
           "SVE",   "PPC8",   "PPC9",   "PPC10",    "LSX",  "LASX",  "Z14",   "Z15",
           "RVV",   "SCALAR", "EMU128", "Baseline", "avx2", "AVX2 ", "native" })
    {
        const bool available = std::ranges::find(levels, name) != levels.end();
        const std::optional<std::string_view> want = available ? std::optional(name) : std::nullopt;
        unset_env(ISA_VAR);
        if (chosen(name) != want || chosen_by_variable(std::string(name)) != want)
        {
            ASSERT_FAIL(std::string(name) + (available ? " is refused" : " is accepted"));
        }
    }
    // A level the caller names wins over the variable.
    set_env(ISA_VAR, "native");
    ASSERT_TRUE(chosen("baseline") == baseline);
    ASSERT_FALSE(render::cpu::select_kernels(CpuIsa::Best).has_value());
}
