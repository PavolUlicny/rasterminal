#pragma once

#include "src/viewer/settings.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace app
{
    struct Summary
    {
        double median = 0.0;
        double p95 = 0.0; // nearest rank
        double max = 0.0;
    };

    // All zero for no samples.
    [[nodiscard]] Summary summarize(std::span<const double> samples);

    // A JSON string literal, quotes included.
    [[nodiscard]] std::string json_string(std::string_view text);

    // --bench (OPTIONS.md, Developer): loads `file` once, then renders --bench-warmup frames at
    // the launch pose and `frames` (--bench) measured frames at --bench-size, turning the orbit one full
    // turn of yaw around its pivot over the measured frames; a scene camera has no pivot and
    // stays put. With an animation playing, each frame advances its clock by 1/30 s. Reports
    // each stage's median, p95 and max on stderr, and with --bench-json as one JSON object on
    // stdout. Returns the exit status.
    [[nodiscard]] int run_bench(const viewer::Settings &settings, uint32_t frames, const std::string &file);
} // namespace app
