#pragma once

#include "src/output/buffer.h"
#include "src/output/palette/map.h"
#include "src/output/palette/tracker.h"
#include "src/output/presenter.h"
#include "src/output/sixel/bands.h"
#include "src/output/sixel/changed_box.h"
#include "src/output/sixel/sixel_rungs.h"
#include "src/platform/thread_pool.h"
#include "src/render/image.h"
#include "src/terminal/cells.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace sixel
{
    // Turns pictures into the characters of sixel images. The bytes do not depend on the pool.
    class Encoder
    {
      public:
        // `boxes`: the terminal can show an image over a part of the last one.
        Encoder(platform::ThreadPool *pool, bool boxes);

        struct Frame
        {
            render::Image image; // one pixel for each of the look's
            output::PixelSize full;
            terminal::CellMetrics cell; // both sides at least 1
            Look look;
            bool whole = true; // else only what changed since the last frame, with `boxes`
            // Rows of a whole frame where an image can start besides those between two bands: the bands
            // start over there. In rising order, on pixels of the look.
            std::span<const uint32_t> starts;
        };
        void draw(const Frame &frame);

        // What the last frame drew, in the full picture.
        [[nodiscard]] const Box &box() const noexcept { return m_box; }
        // An image of the rows [top, bottom) of the box, with the registers it needs. Both are between
        // two bands.
        void append_image(std::string &out, uint32_t top, uint32_t bottom) const;

        // The screen does not show the last frame, so the next one is whole.
        void forget_screen() noexcept { m_changed.forget(); }
        // The next frame gets a palette of its own.
        void restart_palette() noexcept { m_tracker.restart(); }

      private:
        struct Band
        {
            uint32_t top = 0; // in the box
            uint32_t height = 0;
            const std::string *text = nullptr; // its group's
            size_t begin = 0;
            size_t end = 0;
            Registers used;
        };
        // Bands that one task draws.
        struct Group
        {
            uint32_t first = 0;
            uint32_t count = 0;
            std::string text;
        };
        struct Slot
        {
            output::detail::ByteBuffer numbers;
            BandWriter writer;
        };

        void lay_out(std::span<const uint32_t> starts, uint32_t pixel);
        [[nodiscard]] render::Image flattened(const Frame &frame);
        void draw_group(const render::Image &image, const Look &look, Group &group, size_t slot);

        platform::ThreadPool *m_pool;
        bool m_boxes;
        output::detail::ByteBuffer m_flat;
        palette::Tracker m_tracker;
        palette::Mapper m_mapper;
        ChangedBox m_changed;
        Box m_box;
        std::vector<Band> m_bands;
        std::vector<Group> m_groups; // more than the frame needs, for their memory
        size_t m_group_count = 0;
        std::vector<Slot> m_slots;
    };
} // namespace sixel
