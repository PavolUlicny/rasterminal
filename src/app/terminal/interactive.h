#pragma once

#include "src/input/bindings.h"
#include "src/platform/expected.h"
#include "src/viewer/config.h"
#include "src/viewer/settings.h"

#include <string>
#include <vector>

namespace app
{
    // Every viewer action registered with input in table order, so an action's id is its index
    // in viewer::ACTIONS, then the config's `key.<action>` lines. Errors name the file and line.
    [[nodiscard]] platform::Expected<input::Bindings, std::string> make_bindings(const viewer::Config &config);

    // PLAN 4.2 for a terminal: startup with the progress line for the first of `files`, then step
    // 5 (query the terminal, choose the presenter, enter the alternate screen) and the loop until
    // quit. The file keys load the others in the background. Errors print to stderr, after the
    // terminal is restored. The status goes through platform::finish_termination, which re-raises
    // a terminating signal the loop stopped for.
    [[nodiscard]] int run_interactive(
        const viewer::Settings &settings, const std::vector<std::string> &files, const input::Bindings &bindings
    );
} // namespace app
