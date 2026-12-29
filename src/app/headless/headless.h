#pragma once

#include "src/viewer/settings.h"

#include <cstdint>
#include <string>

namespace app
{
    // An image sequence's animation times in viewer seconds: from `start` in steps of `step`
    // until one pass of the playback range is done. The animation loops, so the pass is
    // half-open: from the offset o = start mod span, forward stops before span and backward stops
    // before 0, or covers a whole pass when o is 0.
    struct FrameSequence
    {
        double start = 0.0;
        double step = 0.0;
        uint64_t count = 1;

        [[nodiscard]] double time(uint64_t frame) const noexcept { return start + (static_cast<double>(frame) * step); }
    };

    // `step` is nonzero; one frame when `span`, the playback range's length, is not positive.
    [[nodiscard]] FrameSequence output_sequence(double start, double step, double span);

    // --output: loads `file` and renders at --size (1920x1080 when unset), writing the PNG to
    // `path` after expanding its templates ("-" is stdout). With {frame} it renders one pass of
    // the animation from --animation-time at --output-fps, frames numbered from 0. Never queries
    // the terminal or reads stdin. Returns the exit status.
    [[nodiscard]] int render_output(const viewer::Settings &settings, const std::string &path, const std::string &file);
} // namespace app
