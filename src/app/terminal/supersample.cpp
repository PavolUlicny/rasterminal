#include "src/app/terminal/supersample.h"

#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace app
{
    namespace
    {
        // TODO(4.7): pick auto's factor per presenter, and name the backend's largest factor in
        // the note, once the backends supersample.
        constexpr uint32_t AUTO_SUPERSAMPLE = 1;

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

    platform::Expected<SupersampleChoice, std::string>
    choose_supersample(std::optional<uint32_t> requested, uint32_t width, uint32_t height, const render::Limits &limits)
    {
        const uint32_t wanted = requested.value_or(AUTO_SUPERSAMPLE);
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
                                        : std::string("this build renders without supersampling");
            choice.note =
                "--supersample " + std::to_string(wanted) + " reduced to " + std::to_string(choice.factor) + ": " + why;
        }
        return choice;
    }
} // namespace app
