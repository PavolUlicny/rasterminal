#pragma once

// Turns finished images into terminal output, one implementation per graphics mode:
// src/output/blocks, kitty and sixel. A presenter only appends bytes; the terminal session
// writes them, so presenters never touch the terminal.

#include "src/output/rung.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <cstddef>
#include <cstdint>
#include <span>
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
        // What showing them costs the terminal beyond taking the bytes, as a number of bytes that would
        // take it as long.
        size_t extra_load = 0;
    };

    enum class Colors : uint8_t
    {
        Exact,
        Close, // off by at most 1 of 255
        Few,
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
        // The rung for moving frames until the link's speed is known.
        int first_rung = 0;
        // How many times as many bytes as the last one the next step of a resting picture has at
        // least, when the exact picture takes long.
        double rest_growth = 2.0;
        // The longest an exact picture may take to be sent without a rougher one before it, in seconds.
        double rest_alone = 1.2;
        // Bytes against a moving frame at the best rung. Of a resting picture in few colors, for a last
        // step before the best one; 0: there is none.
        double few_colors = 0.0;
        // Of the exact picture.
        double exact_cost = 1.0;
        // A resting picture with close colors takes no more than such a frame.
        bool close_colors = false;
        // A moving frame at the best rung is the resting picture, so nothing has to follow it.
        bool moving_is_exact = true;
        // Averages the pixels itself and can use an image this many times as large along each side as
        // render_size and motion_size say, whose samples are then pixels; 0: it takes no such images.
        uint32_t averages_up_to = 0;
        // Of points against --point-size, for pixels that are parts of a cell.
        float point_scale = 1.0F;
        // Holds on to memory between frames, which release_memory gives back.
        bool keeps_memory = false;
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

        // The image size to render for `area`: blocks use the samples of each cell, kitty the
        // area in pixels, sixel the largest 1:1 image that fits, letterboxed.
        [[nodiscard]] virtual PixelSize render_size(terminal::CellRect area, terminal::CellMetrics cell) const = 0;

        // The qualities a moving frame can have in a picture of `whole` pixels at full size, at least
        // one. The best is the full size. The same list always comes from the same place, where it stays.
        [[nodiscard]] virtual std::span<const Rung> rungs(PixelSize /*whole*/) const
        {
            static constexpr Rung ONLY[] = { {} };
            return ONLY;
        }
        // The image size to render for `area` at a rung.
        [[nodiscard]] virtual PixelSize
        motion_size(int /*rung*/, terminal::CellRect area, terminal::CellMetrics cell) const
        {
            return render_size(area, cell);
        }

        // What the next encode is for: a moving frame at a rung, or a step of a resting picture, whose
        // bytes go out in parts.
        virtual void set_rung(int /*rung*/, bool /*resting*/) {}
        // Other colors for the next picture than its rung has: Few and Close for a resting one where
        // Traits allow them, Close for a moving one where Rung::all_colors does.
        virtual void set_colors(Colors /*colors*/) {}
        // The first place at or after `from` where the bytes of the last resting picture may be
        // interrupted by other output. May change the bytes behind `from` to make one.
        [[nodiscard]] virtual size_t cut(std::string &picture, size_t /*from*/) const { return picture.size(); }
        // Appends a part of it up to such a place, with what the terminal needs around it.
        virtual void append_part(std::string &out, std::string_view part, bool /*last*/) { out += part; }
        // The rest of it will not be sent: appends the bytes that end it and take back what came. Call
        // it before the next encode unless the last part went out.
        virtual void abandon(std::string & /*out*/) { forget(false); }

        // Appends the bytes that show `image` in `area`, rendered at render_size or motion_size. Kitty
        // over shared memory writes the shared-memory object here, reading the image in place.
        virtual void
        encode(const render::Image &image, terminal::CellRect area, terminal::CellMetrics cell, std::string &out) = 0;

        // The terminal lost what was shown (resize, resume from suspend): the next encode sends
        // a full image instead of a difference. `cut`: the last write stopped partway, which can
        // leave the terminal inside an image transmission. `withdraw` has to follow before a picture that
        // can be abandoned, or the old image stays.
        virtual void forget(bool cut) = 0;

        // Appends the bytes that remove what a screen clear leaves of the shown image, such as a
        // kitty image, which sits above the text. The next encode shows the image again.
        virtual void withdraw(std::string &out) = 0;

        // The bytes that do the same at any moment, even inside an image's transmission, for a
        // signal handler that ends the program; empty when leaving the screen removes the image.
        [[nodiscard]] virtual std::string_view emergency_removal() const = 0;

        // Nothing has moved for a while.
        virtual void release_memory() {}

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
