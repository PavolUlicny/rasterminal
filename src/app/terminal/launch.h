#pragma once

#include "src/app/terminal/startup.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/output/protocol.h"
#include "src/platform/expected.h"
#include "src/terminal/color.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>

namespace app
{
    struct Launch
    {
        viewer::LaunchCamera camera;
        frame::FrameInput input; // supersample fitted to the backend
    };

    // Between startup and the first frame: prints the load and backend notes to `err`, then
    // builds the launch camera and frame input for a width x height output and fits the
    // supersample factor to the backend (fit_supersample). Errors are the message to print after
    // "rasterminal: ".
    [[nodiscard]] platform::Expected<Launch, std::string> launch(
        const viewer::Settings &settings,
        const Loaded &loaded,
        const frame::Look &first_look,
        uint64_t auto_budget,
        uint32_t width,
        uint32_t height,
        std::FILE *err
    );

    // The look defaults `protocol` shows with; `color` is the blocks presenter's mode.
    [[nodiscard]] viewer::PresenterDefaults presenter_defaults(output::Protocol protocol, ColorMode color);

    // `prefix`, then `text` with its controls other than line feeds replaced, then a newline.
    // Messages carry names from model files, which must not reach the terminal as escape
    // sequences.
    void print_line(std::FILE *out, std::string_view prefix, std::string_view text);

    // "note: <message>" per line.
    void print_notes(std::span<const std::string> notes, std::FILE *err);

    // The import notes, then how many more were dropped.
    void print_import_notes(const importer::Diagnostics &notes, std::FILE *err);

    // The notes on the backend `loaded` holds: the devices its upload lost, why the CPU backend
    // runs, unless it runs because two devices were lost, and the upload's own notes.
    void print_backend_notes(const Loaded &loaded, std::FILE *err);

    // The supersample factor for a width x height output with `look` on `backend` (`auto_budget` for
    // --supersample auto), printing its note to `err` when the factor is reduced.
    [[nodiscard]] platform::Expected<uint32_t, std::string> fit_supersample(
        const viewer::Settings &settings,
        uint64_t auto_budget,
        uint32_t width,
        uint32_t height,
        const render::Backend &backend,
        const frame::Look &look,
        std::FILE *err
    );

    // Shown once per scene, and printed once per --output run, after a frame whose transparency
    // dropped fragments (render::FrameStats::truncated).
    inline constexpr std::string_view TRUNCATED_NOTE =
        "some transparent layers were dropped: one row of the frame has more than fit in memory";
} // namespace app
