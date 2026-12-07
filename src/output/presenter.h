#pragma once

// Turns finished images into terminal output, one implementation per graphics mode (PLAN 4.3):
// src/output/blocks, kitty and sixel. A presenter only appends bytes; the terminal session
// writes them, so presenters never touch the terminal.

#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace output
{
    struct PixelSize
    {
        uint32_t width = 0;
        uint32_t height = 0;
    };

    struct EncodeStats
    {
        double encode_ms = 0.0;
        size_t bytes = 0;
    };

    // A later GUI window presents a GPU image without readback (DECISIONS 2.5). That path gets
    // its own entry point when it is built; nothing here assumes Image is the only input.
    class Presenter
    {
      public:
        virtual ~Presenter() = default;

        Presenter(const Presenter &) = delete;
        Presenter &operator=(const Presenter &) = delete;
        Presenter(Presenter &&) = delete;
        Presenter &operator=(Presenter &&) = delete;

        // The image size to render for `area`: blocks use two pixels per cell vertically, kitty
        // the area in pixels, sixel the largest 1:1 image that fits, letterboxed.
        [[nodiscard]] virtual PixelSize render_size(terminal::CellRect area, terminal::CellMetrics cell) const = 0;

        // Appends the bytes that show `image` in `area`, rendered at render_size(area, cell). Kitty
        // over shared memory writes the shared-memory object here, reading the image in place.
        virtual void
        encode(const render::Image &image, terminal::CellRect area, terminal::CellMetrics cell, std::string &out) = 0;

        // The terminal lost what was shown (resize, resume from suspend): the next encode sends
        // a full image instead of a difference.
        virtual void forget() = 0;

        [[nodiscard]] virtual const EncodeStats &stats() const = 0;

      protected:
        Presenter() = default;
    };
} // namespace output
