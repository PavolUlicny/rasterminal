#pragma once

#include "src/input/bindings.h"
#include "src/viewer/settings.h"

#include <string>
#include <vector>

namespace app
{
    // Starts up with the progress line for the first of `files`, then queries the terminal,
    // chooses the presenter, enters the alternate screen and runs the loop until quit. The file
    // keys load the others in the background. Errors print to stderr, after the terminal is
    // restored. The status goes through platform::finish_termination, which re-raises a
    // terminating signal the loop stopped for.
    [[nodiscard]] int run_interactive(
        const viewer::Settings &settings, const std::vector<std::string> &files, const input::Bindings &bindings
    );
} // namespace app
