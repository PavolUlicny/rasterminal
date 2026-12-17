#include "src/app/terminal/launch.h"

#include "src/app/terminal/startup.h"
#include "src/app/terminal/supersample.h"
#include "src/frame/animation.h"
#include "src/frame/frame_input.h"
#include "src/frame/look.h"
#include "src/frame/runtime.h"
#include "src/import/import.h"
#include "src/output/protocol.h"
#include "src/platform/expected.h"
#include "src/prep/prepared_scene.h"
#include "src/terminal/color.h"
#include "src/viewer/launch.h"
#include "src/viewer/settings.h"

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <utility>

namespace app
{
    viewer::PresenterDefaults presenter_defaults(output::Protocol protocol, ColorMode color)
    {
        switch (protocol)
        {
        case output::Protocol::Blocks:
            return color == ColorMode::Palette256 ? viewer::BLOCKS_256_DEFAULTS : viewer::BLOCKS_DEFAULTS;
        case output::Protocol::Sixel:
            return viewer::SIXEL_DEFAULTS;
        case output::Protocol::Kitty:
            break;
        }
        return viewer::KITTY_DEFAULTS;
    }

    void print_notes(std::span<const std::string> notes, std::FILE *err)
    {
        for (const std::string &note : notes)
        {
            std::fprintf(err, "note: %s\n", note.c_str());
        }
    }

    platform::Expected<Launch, std::string> launch(
        const viewer::Settings &settings,
        const Loaded &loaded,
        const frame::Look &first_look,
        uint64_t auto_budget,
        uint32_t width,
        uint32_t height,
        std::FILE *err
    )
    {
        if (loaded.fallback)
        {
            std::fprintf(err, "rasterminal: using the CPU backend: %s\n", loaded.fallback->c_str());
        }
        importer::print_diagnostics(loaded.import_notes, err);
        print_notes(loaded.scene.notes, err);
        print_notes(loaded.backend->upload_notes(), err);

        // The prepared scene has no bounds of its own: the frame module places it for --up.
        const prep::WorldBounds bounds = frame::world_bounds(loaded.scene, settings.up);
        const double aspect = static_cast<double>(width) / static_cast<double>(height);
        auto camera = viewer::launch_camera(settings, loaded.scene.metadata, bounds, aspect);
        if (!camera)
        {
            return platform::Unexpected{ std::move(camera.error()) };
        }
        auto input = viewer::launch_input(settings, loaded.scene.metadata, *camera, first_look, width, height);
        if (!input)
        {
            return platform::Unexpected{ std::move(input.error()) };
        }
        const auto supersample =
            choose_supersample(settings.supersample, auto_budget, width, height, loaded.backend->limits());
        if (!supersample)
        {
            return platform::Unexpected{ supersample.error() };
        }
        if (supersample->note)
        {
            std::fprintf(err, "note: %s\n", supersample->note->c_str());
        }
        input->supersample = supersample->factor;
        // The animation key skips "all" for such files; the option plays what it was asked.
        if (input->animation == frame::ALL_ANIMATIONS && !frame::animations_independent(loaded.scene.metadata))
        {
            std::fprintf(err, "note: --animation all: some animations move the same parts, where the last one wins\n");
        }
        return Launch{ .camera = *camera, .input = *input };
    }
} // namespace app
