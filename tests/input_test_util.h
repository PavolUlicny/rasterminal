#pragma once

#include "src/input/bindings.h"
#include "src/viewer/actions.h"

#include <optional>
#include <string>
#include <string_view>

// Every viewer action registered as the app registers them: the kind from the payload, the
// first-person layer for the FirstPerson section.
inline input::Bindings viewer_bindings()
{
    input::Bindings bindings;
    for (const viewer::ActionInfo &action : viewer::ACTIONS)
    {
        input::ActionKind kind = input::ActionKind::Trigger;
        switch (action.payload)
        {
        case viewer::Payload::None:
            kind = input::ActionKind::Trigger;
            break;
        case viewer::Payload::Held:
            kind = input::ActionKind::Held;
            break;
        case viewer::Payload::Drag:
            kind = input::ActionKind::Drag;
            break;
        case viewer::Payload::Wheel:
            kind = input::ActionKind::Wheel;
            break;
        case viewer::Payload::Point:
            kind = input::ActionKind::Point;
            break;
        }
        const input::Layer layer =
            action.section == viewer::Section::FirstPerson ? input::Layer::FirstPerson : input::Layer::Orbit;
        bindings.add(action.name, kind, layer);
    }
    return bindings;
}

// The name an optional id stands for, empty for none, so failures print the action.
inline std::string action_name(const input::Bindings &bindings, std::optional<input::ActionId> id)
{
    return id ? std::string(bindings.name(*id)) : std::string();
}
