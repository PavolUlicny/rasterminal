#include "src/app/terminal/supersample.h"

#include "src/output/protocol.h"
#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace app
{
    namespace
    {
        constexpr uint64_t MIB = uint64_t{ 1 } << 20U;

        std::string size_text(uint64_t width, uint64_t height)
        {
            return std::to_string(width) + "x" + std::to_string(height);
        }

        // Rounded up, so a budget shortfall never reads as equal sizes.
        std::string mib(uint64_t bytes)
        {
            return std::to_string((bytes + MIB - 1) / MIB) + " MiB";
        }

        // Why a factor does not fit, or empty when it does.
        std::string overflow(uint32_t factor, uint32_t width, uint32_t height, const render::Limits &limits)
        {
            const uint64_t w = uint64_t{ width } * factor;
            const uint64_t h = uint64_t{ height } * factor;
            if (w > limits.max_dimension || h > limits.max_dimension)
            {
                return "a " + size_text(w, h) + " render exceeds the backend's limit of " +
                       std::to_string(limits.max_dimension) + " pixels per axis";
            }
            if (w * h > limits.max_render_pixels)
            {
                return "a " + size_text(w, h) + " render exceeds the backend's limit of " +
                       std::to_string(limits.max_render_pixels) + " pixels per frame";
            }
            const uint64_t bytes = w * h * limits.target_bytes_per_pixel;
            if (bytes > limits.target_budget)
            {
                return "a " + size_text(w, h) + " render needs " + mib(bytes) +
                       " of render targets, above the backend's budget of " + mib(limits.target_budget);
            }
            return {};
        }
    } // namespace

    platform::Expected<SupersampleFit, std::string>
    fit_supersample(uint32_t requested, uint32_t width, uint32_t height, const render::Limits &limits)
    {
        SupersampleFit fit;
        for (uint32_t factor = std::max(requested, 1U); factor >= 1; --factor)
        {
            std::string why = overflow(factor, width, height, limits);
            if (why.empty())
            {
                fit.factor = factor;
                return fit;
            }
            if (factor == 1)
            {
                return platform::Unexpected{ std::move(why) };
            }
            if (fit.reduced_by.empty())
            {
                fit.reduced_by = std::move(why);
            }
        }
        return fit;
    }

    uint64_t sample_budget(output::Protocol protocol, const render::Info &backend)
    {
        SampleBudgets budgets = KITTY_SAMPLE_BUDGETS;
        switch (protocol)
        {
        case output::Protocol::Blocks:
            budgets = BLOCKS_SAMPLE_BUDGETS;
            break;
        case output::Protocol::Sixel:
            budgets = SIXEL_SAMPLE_BUDGETS;
            break;
        case output::Protocol::Kitty:
            break;
        }
        return backend.kind == render::BackendKind::Gpu && !backend.software ? budgets.gpu : budgets.cpu;
    }

    uint32_t budget_factor(uint64_t budget, uint32_t width, uint32_t height, uint32_t max_factor)
    {
        uint32_t factor = 1;
        while (factor < max_factor && samples(width, height, factor + 1) <= budget)
        {
            ++factor;
        }
        return factor;
    }

    platform::Expected<SupersampleChoice, std::string> choose_supersample(
        std::optional<uint32_t> requested,
        uint64_t auto_budget,
        uint32_t width,
        uint32_t height,
        const render::Limits &limits
    )
    {
        const uint32_t wanted =
            requested ? *requested : budget_factor(auto_budget, width, height, limits.max_supersample);
        const auto fit = fit_supersample(wanted, width, height, limits);
        if (!fit)
        {
            return platform::Unexpected{ fit.error() };
        }
        SupersampleChoice choice;
        choice.factor = std::min(fit->factor, limits.max_supersample);
        if (choice.factor < wanted)
        {
            const std::string why = choice.factor == fit->factor
                                        ? fit->reduced_by
                                        : "the backend's largest factor is " + std::to_string(limits.max_supersample);
            const std::string asked = requested ? std::to_string(wanted) : "auto (" + std::to_string(wanted) + ")";
            choice.note = "--supersample " + asked + " reduced to " + std::to_string(choice.factor) + ": " + why;
        }
        return choice;
    }

    platform::Expected<SupersampleChoice, std::string> rechoose_supersample(
        std::optional<uint32_t> requested, uint64_t auto_budget, uint32_t width, uint32_t height, render::Limits limits
    )
    {
        auto choice = choose_supersample(requested, auto_budget, width, height, limits);
        if (choice)
        {
            return choice;
        }
        limits.target_budget = std::numeric_limits<uint64_t>::max();
        auto drawn = choose_supersample(1, auto_budget, width, height, limits);
        if (drawn)
        {
            drawn->note = choice.error();
        }
        return drawn;
    }
} // namespace app
