#pragma once

// Turns finished images into terminal output, one implementation per graphics mode:
// src/output/blocks, kitty and sixel. A presenter only appends bytes; the terminal session
// writes them, so presenters never touch the terminal.

#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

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

    // What the app adapts to the presenter it runs.
    struct Traits
    {
        // Shows the image's alpha. The others composite over nothing, so the image they get
        // must be opaque.
        bool keeps_alpha = false;
        // render_size is empty without the cell's pixel size.
        bool needs_cell_size = false;
        // The image reaches the terminal as 8-bit pixels without compression, so dithering it
        // costs no bytes.
        bool dithers = false;
        // set_pixel_limit can change the image's size.
        bool pixel_limit = false;
        // Rows at the bottom of the terminal the image must stay off; the HUD's rows count
        // toward them.
        uint32_t reserved_rows = 0;
    };

    // Nothing here assumes Image is the only input: a GUI window would present a GPU image
    // without readback, through an entry point of its own.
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
        // a full image instead of a difference. `cut`: the last write stopped partway, which can
        // leave the terminal inside an image transmission.
        virtual void forget(bool cut) = 0;

        // Appends the bytes that remove what a screen clear leaves of the shown image, such as a
        // kitty image, which sits above the text. The next encode shows the image again.
        virtual void withdraw(std::string &out) = 0;

        // The bytes that do the same at any moment, even inside an image's transmission, for a
        // signal handler that ends the program; empty when leaving the screen removes the image.
        [[nodiscard]] virtual std::string_view emergency_removal() const = 0;

        // The largest image the terminal takes (XTSMGRAPHICS), as asked again after a resize:
        // WezTerm and iTerm2 answer with the window's size. Only sixel has such a limit. True
        // when the limit changed and the image needs laying out again.
        [[nodiscard]] virtual bool set_pixel_limit(PixelSize limit) = 0;

        [[nodiscard]] virtual Traits traits() const = 0;

        // The image pixels one cell covers, along each axis.
        [[nodiscard]] virtual PixelSize pixels_per_cell(terminal::CellMetrics cell) const = 0;

        [[nodiscard]] virtual const EncodeStats &stats() const = 0;

      protected:
        Presenter() = default;
    };
} // namespace output
