#include "src/render/gpu/vulkan/selection.h"

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

namespace render::gpu::vulkan
{
    namespace
    {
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

        bool contains_folded(std::string_view text, std::string_view part)
        {
            const auto fold = [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
            const auto found = std::ranges::search(text, part, [&fold](char a, char b) { return fold(a) == fold(b); });
            return !found.empty() || part.empty();
        }
    } // namespace

    std::string describe(const Candidate &candidate, size_t index)
    {
        std::string text = std::to_string(index) + ": " + candidate.name + " (" + type_name(candidate.type) + ")";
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
            return platform::Unexpected{ SelectionError{ .message = "no Vulkan device found" } };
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

        size_t index = 0;
        const char *end = selector.data() + selector.size();
        // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): from_chars stops at `end`
        const auto parsed = std::from_chars(selector.data(), end, index);
        if (parsed.ec == std::errc{} && parsed.ptr == end)
        {
            if (index >= candidates.size())
            {
                return platform::Unexpected{ SelectionError{
                    .message = "no Vulkan device has index " + std::string(selector), .unmatched = true } };
            }
            if (!candidates[index].missing.empty())
            {
                return platform::Unexpected{ SelectionError{ .message = candidates[index].name + " lacks " +
                                                                        candidates[index].missing } };
            }
            return index;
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
            return platform::Unexpected{ SelectionError{ .message =
                                                             first_match->name + " lacks " + first_match->missing } };
        }
        return platform::Unexpected{ SelectionError{
            .message = "no Vulkan device name contains '" + std::string(selector) + "'", .unmatched = true } };
    }
} // namespace render::gpu::vulkan
