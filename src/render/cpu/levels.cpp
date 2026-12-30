#include "src/render/cpu/levels.h"

#include "src/platform/expected.h"
#include "src/render/backend.h"
#include "src/render/cpu/kernels.h"
#include "src/simd/levels.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace render::cpu
{
    static_assert(CpuIsa::Baseline.name == simd::BASELINE);

    std::span<const Kernels *const> available_kernels()
    {
        static const std::vector<const Kernels *> tables = []
        {
            std::vector<const Kernels *> found;
            std::ranges::transform(
                simd::levels(), std::back_inserter(found),
                [](int64_t level) { return simd::at(level, dispatched_kernels); }
            );
            return found;
        }();
        return tables;
    }

    platform::Expected<const Kernels *, std::string> select_kernels(CpuIsa requested)
    {
        std::string_view name = requested.name;
        std::string source;
        const std::optional<std::string_view> variable = simd::asked_for();
        if (name.empty() && variable)
        {
            name = *variable;
            source = "RASTERMINAL_CPU_ISA=";
        }
        const std::span<const Kernels *const> tables = available_kernels();
        if (name.empty())
        {
            return tables.back();
        }
        const auto found = std::ranges::find_if(
            tables, [name](const Kernels *k) { return name == simd::BASELINE ? !k->plain : name == level_name(*k); }
        );
        if (found != tables.end())
        {
            return *found;
        }
        if (name == simd::BASELINE)
        {
            return tables.front();
        }
        std::string names(simd::BASELINE);
        for (const Kernels *k : tables)
        {
            names.append(", ").append(level_name(*k));
        }
        return platform::Unexpected{ source.append(name) + ": not a level this build has and this CPU runs (" + names +
                                     ")" };
    }

    std::string_view level_name(const Kernels &kernels) noexcept
    {
        return kernels.plain ? simd::PLAIN : simd::name(kernels.target);
    }
} // namespace render::cpu
