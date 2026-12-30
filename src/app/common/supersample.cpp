#include "src/app/common/supersample.h"

#include "src/frame/frame_input.h"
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

    void keep_samples(frame::FrameInput &input, const Sampling &sampling)
    {
        if (sampling.most_kept == 0)
        {
            return;
        }
        const uint32_t factor = input.supersample;
        input.output_width *= factor;
        input.output_height *= factor;
        input.look.line_width *= static_cast<float>(factor);
        input.look.point_size *= static_cast<float>(factor) * sampling.point_scale;
        input.supersample = 1;
    }

    uint64_t sample_budget(const SampleBudgets &budgets, const render::Info &backend)
    {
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
        const render::Limits &limits,
        uint32_t most_kept
    )
    {
        const uint32_t largest = most_kept == 0 ? limits.max_supersample : most_kept;
        const uint32_t asked = most_kept == 0 ? requested.value_or(0) : std::min(requested.value_or(0), most_kept);
        const uint32_t wanted = requested ? asked : budget_factor(auto_budget, width, height, largest);
        const auto fit = fit_supersample(wanted, width, height, limits);
        if (!fit)
        {
            return platform::Unexpected{ fit.error() };
        }
        SupersampleChoice choice;
        choice.factor = std::min(fit->factor, largest);
        if (choice.factor < wanted)
        {
            const std::string why = choice.factor == fit->factor
                                        ? fit->reduced_by
                                        : "the backend's largest factor is " + std::to_string(largest);
            const std::string which = requested ? std::to_string(wanted) : "auto (" + std::to_string(wanted) + ")";
            choice.note = "--supersample " + which + " reduced to " + std::to_string(choice.factor) + ": " + why;
        }
        return choice;
    }

    platform::Expected<SupersampleChoice, std::string> rechoose_supersample(
        std::optional<uint32_t> requested,
        uint64_t auto_budget,
        uint32_t width,
        uint32_t height,
        render::Limits limits,
        uint32_t most_kept
    )
    {
        auto choice = choose_supersample(requested, auto_budget, width, height, limits, most_kept);
        if (choice)
        {
            return choice;
        }
        limits.target_budget = std::numeric_limits<uint64_t>::max();
        auto drawn = choose_supersample(1, auto_budget, width, height, limits, most_kept);
        if (drawn)
        {
            drawn->note = choice.error();
        }
        return drawn;
    }
} // namespace app
