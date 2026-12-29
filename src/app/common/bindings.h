#pragma once

#include "src/input/bindings.h"
#include "src/platform/expected.h"
#include "src/ui/hud.h"
#include "src/viewer/actions.h"
#include "src/viewer/config.h"

#include <string>
#include <string_view>
#include <vector>

namespace app
{
    // Every viewer action registered with input in table order, so an action's id is its index
    // in viewer::ACTIONS, then the config's `key.<action>` lines. Errors name the file and line.
    [[nodiscard]] platform::Expected<input::Bindings, std::string> make_bindings(const viewer::Config &config);

    [[nodiscard]] std::string_view section_name(viewer::Section section);

    // The keys bound to `action`, comma separated; empty when it has none.
    [[nodiscard]] std::string bound_keys(const input::Bindings &bindings, const viewer::ActionInfo &action);

    // The first key bound to the action named `action`; empty when it has none.
    [[nodiscard]] std::string first_key(const input::Bindings &bindings, std::string_view action);

    // The help screen's entries: each bound action with its keys by section, then the keys the
    // bindings cannot change.
    [[nodiscard]] std::vector<ui::HelpEntry> help_entries(const input::Bindings &bindings);
} // namespace app
