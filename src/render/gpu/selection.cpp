#include "src/render/gpu/selection.h"

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/metal/create.h"
#include "src/render/gpu/vulkan/create.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace render::gpu
{
    namespace
    {
        constexpr Api APIS[] = { Api::Metal, Api::Vulkan };

        const char *type_name(DeviceType type)
        {
            switch (type)
            {
            case DeviceType::Discrete:
                return "discrete";
            case DeviceType::Integrated:
                return "integrated";
            case DeviceType::Virtual:
                return "virtual";
            case DeviceType::Cpu:
                return "cpu";
            case DeviceType::Other:
                break;
            }
            return "other";
        }

        bool same_folded(char a, char b)
        {
            return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
        }

        bool contains_folded(std::string_view text, std::string_view part)
        {
            return !std::ranges::search(text, part, same_folded).empty() || part.empty();
        }

        std::optional<Api> api_named(std::string_view selector)
        {
            const auto *found = std::ranges::find_if(
                APIS, [selector](Api api)
                { return std::ranges::equal(selector, std::string_view(api_name(api)), same_folded); }
            );
            if (found == std::end(APIS))
            {
                return std::nullopt;
            }
            return *found;
        }

        std::optional<size_t> index_of(std::string_view selector)
        {
            size_t index = 0;
            const char *end = selector.data() + selector.size();
            // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): from_chars stops at `end`
            const auto parsed = std::from_chars(selector.data(), end, index);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
            {
                return std::nullopt;
            }
            return index;
        }

        platform::Unexpected<SelectionError> lacks(const Candidate &candidate)
        {
            return platform::Unexpected{ SelectionError{ .message = candidate.name + " lacks " + candidate.missing } };
        }

        bool any_name_contains(std::span<const Candidate> candidates, std::string_view selector)
        {
            return std::ranges::any_of(
                candidates, [selector](const Candidate &candidate) { return contains_folded(candidate.name, selector); }
            );
        }

        // Whether no listed Metal device can be what `selector` means, so only a Vulkan device
        // could be.
        bool only_vulkan_meant(std::string_view selector, std::span<const Candidate> metal)
        {
            if (selector.empty())
            {
                return false;
            }
            if (const std::optional<size_t> index = index_of(selector))
            {
                return *index >= metal.size();
            }
            return !any_name_contains(metal, selector) && api_named(selector) != Api::Metal;
        }

        std::vector<std::string> describe_all(std::span<const Candidate> candidates)
        {
            std::vector<std::string> lines;
            lines.reserve(candidates.size());
            for (size_t i = 0; i < candidates.size(); i++)
            {
                lines.push_back(describe(candidates[i], i));
            }
            return lines;
        }

        // A switch hook: off when unset or empty (Windows cannot tell the two apart), on when it
        // reads `on`, and an error naming the variable and its value otherwise.
        platform::Expected<bool, std::string> switch_hook(const char *name, std::string_view on)
        {
            // Read when the device is created, and no thread changes the environment.
            const char *value = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
            if (value == nullptr || *value == '\0')
            {
                return false;
            }
            if (value == on)
            {
                return true;
            }
            return platform::Unexpected{ std::string(name) + "=" + value + " is not " + std::string(on) };
        }
    } // namespace

    const char *api_name(Api api)
    {
        switch (api)
        {
        case Api::Metal:
            return "Metal";
        case Api::Vulkan:
            break;
        }
        return "Vulkan";
    }

    std::string describe(const Candidate &candidate, size_t index)
    {
        std::string text = std::to_string(index) + ": " + candidate.name + " (" + api_name(candidate.api) + ", " +
                           type_name(candidate.type) + ")";
        if (!candidate.missing.empty())
        {
            text += ", lacks " + candidate.missing;
        }
        return text;
    }

    platform::Expected<size_t, SelectionError>
    choose_device(std::span<const Candidate> candidates, std::string_view selector)
    {
        if (candidates.empty())
        {
            return platform::Unexpected{ SelectionError{ .message = "no GPU device found" } };
        }
        if (selector.empty())
        {
            for (size_t i = 0; i < candidates.size(); i++)
            {
                if (candidates[i].type != DeviceType::Cpu && candidates[i].missing.empty())
                {
                    return i;
                }
            }
            return platform::Unexpected{ SelectionError{
                .message = "no hardware GPU has the features the GPU backend needs" } };
        }

        if (const std::optional<size_t> index = index_of(selector))
        {
            if (*index >= candidates.size())
            {
                return platform::Unexpected{ SelectionError{
                    .message = "no GPU device has index " + std::string(selector), .unmatched = true } };
            }
            if (!candidates[*index].missing.empty())
            {
                return lacks(candidates[*index]);
            }
            return *index;
        }

        const Candidate *first_match = nullptr;
        for (size_t i = 0; i < candidates.size(); i++)
        {
            if (!contains_folded(candidates[i].name, selector))
            {
                continue;
            }
            if (candidates[i].missing.empty())
            {
                return i;
            }
            if (first_match == nullptr)
            {
                first_match = &candidates[i];
            }
        }
        if (first_match != nullptr)
        {
            return lacks(*first_match);
        }

        if (const std::optional<Api> api = api_named(selector))
        {
            const Candidate *first_of_api = nullptr;
            for (size_t i = 0; i < candidates.size(); i++)
            {
                if (candidates[i].api != *api)
                {
                    continue;
                }
                if (candidates[i].missing.empty())
                {
                    return i;
                }
                if (first_of_api == nullptr)
                {
                    first_of_api = &candidates[i];
                }
            }
            if (first_of_api != nullptr)
            {
                return lacks(*first_of_api);
            }
            return platform::Unexpected{ SelectionError{
                .message = std::string("no ") + api_name(*api) + " device found", .unmatched = true } };
        }
        return platform::Unexpected{ SelectionError{
            .message = "no GPU device name contains '" + std::string(selector) + "'", .unmatched = true } };
    }

    platform::Expected<Choice, DeviceError> choose_across_apis(
        const DeviceRequest &request,
        const std::function<Listing()> &list_metal,
        const std::function<Listing()> &list_vulkan
    )
    {
        const std::string_view selector = request.selector;
        Listing metal = request.hide_metal ? Listing{ std::vector<Candidate>{} } : list_metal();
        const std::optional<std::string> metal_failure =
            metal ? std::nullopt : std::optional<std::string>{ metal.error() };
        std::vector<Candidate> candidates = metal ? std::move(*metal) : std::vector<Candidate>{};
        const size_t metal_count = candidates.size();
        // Metal's devices come first, so a choice among them alone is the choice among all, unless
        // the selector is an API name no Metal device's name contains: names match before APIs, and
        // a Vulkan device's name may contain it.
        const bool only_an_api_name = api_named(selector).has_value() && !any_name_contains(candidates, selector);
        if (metal_count != 0 && !only_an_api_name)
        {
            if (const auto chosen = choose_device(candidates, selector))
            {
                return Choice{ .candidates = std::move(candidates), .index = *chosen, .api_index = *chosen };
            }
        }

        Listing vulkan = list_vulkan();
        const std::optional<std::string> vulkan_failure =
            vulkan ? std::nullopt : std::optional<std::string>{ vulkan.error() };
        if (vulkan)
        {
            std::ranges::move(*vulkan, std::back_inserter(candidates));
        }
        const auto chosen = choose_device(candidates, selector);
        if (!chosen)
        {
            std::optional<std::string> reason;
            if (candidates.empty() && metal_failure && vulkan_failure)
            {
                reason = *metal_failure + "; " + *vulkan_failure;
            }
            else if (candidates.empty())
            {
                reason = metal_failure ? metal_failure : vulkan_failure;
            }
            else if (vulkan_failure && only_vulkan_meant(selector, std::span(candidates).first(metal_count)))
            {
                reason = vulkan_failure;
            }
            else if (metal_failure && api_named(selector) == Api::Metal && !any_name_contains(candidates, selector))
            {
                reason = metal_failure;
            }
            return platform::Unexpected{ DeviceError{ .message = reason.value_or(chosen.error().message),
                                                      .devices = describe_all(candidates),
                                                      .unmatched = !reason && chosen.error().unmatched } };
        }
        const size_t api_index = candidates[*chosen].api == Api::Metal ? *chosen : *chosen - metal_count;
        return Choice{ .candidates = std::move(candidates), .index = *chosen, .api_index = api_index };
    }

    std::optional<std::string> apply_device_hooks(DeviceRequest &request)
    {
        const auto hide_metal = switch_hook("RASTERMINAL_GPU_HIDE_METAL", "1");
        if (!hide_metal)
        {
            return hide_metal.error();
        }
        const auto residency_fallback = switch_hook("RASTERMINAL_GPU_METAL_RESIDENCY", "fallback");
        if (!residency_fallback)
        {
            return residency_fallback.error();
        }
        const auto fallbacks = switch_hook("RASTERMINAL_GPU_VULKAN_FALLBACKS", "1");
        if (!fallbacks)
        {
            return fallbacks.error();
        }
        request.hide_metal = *hide_metal;
        request.metal_residency_fallback = *residency_fallback;
        request.vulkan_fallbacks =
            *fallbacks ? VulkanFallbacks{ .render_passes = true, .pulled_triangles = true, .single_draws = true }
                       : VulkanFallbacks{};
        return std::nullopt;
    }

    platform::Expected<std::unique_ptr<Device>, DeviceError> create_device(const DeviceRequest &request)
    {
        auto choice = choose_across_apis(
            request, metal::list_metal_candidates,
            [&request] { return vulkan::list_vulkan_candidates(request.validation); }
        );
        if (!choice)
        {
            return platform::Unexpected{ std::move(choice.error()) };
        }
        const Candidate &chosen = choice->candidates[choice->index];
        auto created = chosen.api == Api::Metal ? metal::create_metal_device(choice->api_index, chosen, request)
                                                : vulkan::create_vulkan_device(choice->api_index, chosen, request);
        if (!created)
        {
            created.error().devices = describe_all(choice->candidates);
        }
        return created;
    }
} // namespace render::gpu
