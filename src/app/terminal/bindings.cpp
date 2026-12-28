#include "src/app/terminal/bindings.h"

#include "src/input/bindings.h"
#include "src/platform/control.h"
#include "src/platform/expected.h"
#include "src/ui/hud.h"
#include "src/viewer/actions.h"
#include "src/viewer/config.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace app
{
    namespace
    {
        input::ActionKind action_kind(viewer::Payload payload)
        {
            switch (payload)
            {
            case viewer::Payload::None:
                return input::ActionKind::Trigger;
            case viewer::Payload::Held:
                return input::ActionKind::Held;
            case viewer::Payload::Drag:
                return input::ActionKind::Drag;
            case viewer::Payload::Wheel:
                return input::ActionKind::Wheel;
            case viewer::Payload::Point:
                return input::ActionKind::Point;
            }
            return input::ActionKind::Trigger;
        }
    } // namespace

    platform::Expected<input::Bindings, std::string> make_bindings(const viewer::Config &config)
    {
        input::Bindings bindings;
        for (const viewer::ActionInfo &action : viewer::ACTIONS)
        {
            const input::Layer layer =
                action.section == viewer::Section::FirstPerson ? input::Layer::FirstPerson : input::Layer::Orbit;
            bindings.add(action.name, action_kind(action.payload), layer);
        }
        std::vector<input::ConfigLine> lines;
        lines.reserve(config.bindings.size());
        std::ranges::transform(
            config.bindings, std::back_inserter(lines),
            [&config](const viewer::KeyBinding &binding)
            {
                return input::ConfigLine{ .action = std::string(viewer::info(binding.action).name),
                                          .key = binding.key,
                                          .file = config.file,
                                          .line = static_cast<int>(binding.line) };
            }
        );
        if (std::optional<std::string> error = bindings.apply(lines))
        {
            return platform::Unexpected{ std::move(*error) };
        }
        return bindings;
    }

    std::string_view section_name(viewer::Section section)
    {
        switch (section)
        {
        case viewer::Section::Camera:
            return "Camera";
        case viewer::Section::FirstPerson:
            return "First person (only in that mode)";
        case viewer::Section::Look:
            return "Look";
        case viewer::Section::Lighting:
            return "Lighting";
        case viewer::Section::Animation:
            return "Animation";
        case viewer::Section::Files:
            return "Files";
        case viewer::Section::Interface:
            return "Interface";
        }
        return {};
    }

    std::string bound_keys(const input::Bindings &bindings, const viewer::ActionInfo &action)
    {
        std::string keys;
        const std::optional<input::ActionId> id = bindings.find(action.name);
        if (!id)
        {
            return keys;
        }
        for (const input::Binding &binding : bindings.bindings(*id))
        {
            keys += keys.empty() ? "" : ", ";
            keys += input::describe(binding);
        }
        return keys;
    }

    std::string first_key(const input::Bindings &bindings, std::string_view action)
    {
        const std::optional<input::ActionId> id = bindings.find(action);
        if (!id || bindings.bindings(*id).empty())
        {
            return {};
        }
        return input::describe(bindings.bindings(*id).front());
    }

    std::vector<ui::HelpEntry> help_entries(const input::Bindings &bindings)
    {
        std::vector<ui::HelpEntry> entries;
        for (const viewer::ActionInfo &action : viewer::ACTIONS)
        {
            std::string keys = bound_keys(bindings, action);
            if (!keys.empty())
            {
                entries.push_back({ std::string(section_name(action.section)), std::move(keys),
                                    std::string(action.help) });
            }
        }
        const std::string interface_section(section_name(viewer::Section::Interface));
        entries.push_back({ interface_section, "Ctrl+C", "Quit" });
        if constexpr (platform::JOB_CONTROL)
        {
            entries.push_back({ interface_section, "Ctrl+Z", "Suspend to the shell" });
        }
        return entries;
    }
} // namespace app
